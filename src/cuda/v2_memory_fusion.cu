#include "cuda_common.cuh"

// ============================================================================
// Constant Memory for V2 (and inherited by V3)
// ============================================================================
__constant__ float     c_v2_gauss_s1[5];
__constant__ float     c_v2_gauss_s2[5];
__constant__ BriefPair c_v2_brief_pattern[256];
__constant__ float     c_v2_H_inv[9];

void v2_upload_constants(const float h_gauss_s1[5], const float h_gauss_s2[5], const BriefPair h_pattern[256]) {
    CUDA_CHECK(cudaMemcpyToSymbol(c_v2_gauss_s1, h_gauss_s1, 5 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_v2_gauss_s2, h_gauss_s2, 5 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_v2_brief_pattern, h_pattern, 256 * sizeof(BriefPair)));
}

void v2_upload_homography_inv(const float h_H_inv_f32[9], cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyToSymbolAsync(c_v2_H_inv, h_H_inv_f32, 9 * sizeof(float), 0, cudaMemcpyHostToDevice, stream));
}

static constexpr int V2_BX = 32;
static constexpr int V2_BY = 16;

// ============================================================================
// Stage 1 (V2): Fused RGB->Gray + Horizontal Blur & Shared-Memory Vertical Blur
// ============================================================================
__global__ void k_fused_rgb2gray_hblur_v2(const uint8_t* __restrict__ rgb, float* __restrict__ hblur, int w, int h) {
    constexpr int RAD = 2;
    constexpr int TW = V2_BX + 2 * RAD; // 36
    constexpr int TH = V2_BY;           // 16
    __shared__ float s_gray[TH][TW];

    int bx0 = blockIdx.x * V2_BX;
    int by0 = blockIdx.y * V2_BY;
    int tid = threadIdx.y * V2_BX + threadIdx.x;

    for (int idx = tid; idx < TH * TW; idx += V2_BX * V2_BY) {
        int ty = idx / TW;
        int tx = idx % TW;
        int gx = bx0 - RAD + tx;
        int gy = by0 + ty;
        if (gx < 0) gx = 0; else if (gx >= w) gx = w - 1;
        if (gy < 0) gy = 0; else if (gy >= h) gy = h - 1;
        int p = (gy * w + gx) * 3;
        s_gray[ty][tx] = 0.299f * (float)rgb[p + 0] + 0.587f * (float)rgb[p + 1] + 0.114f * (float)rgb[p + 2];
    }
    __syncthreads();

    int x = bx0 + threadIdx.x;
    int y = by0 + threadIdx.y;
    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int k = 0; k < 5; ++k) {
        sum += c_v2_gauss_s1[k] * s_gray[threadIdx.y][threadIdx.x + k];
    }
    hblur[y * w + x] = sum;
}

__global__ void k_tiled_vblur_v2(const float* __restrict__ hblur, float* __restrict__ blur, int w, int h) {
    constexpr int RAD = 2;
    constexpr int TW = V2_BX;           // 32
    constexpr int TH = V2_BY + 2 * RAD; // 20
    __shared__ float s_tile[TH][TW + 1];

    int bx0 = blockIdx.x * V2_BX;
    int by0 = blockIdx.y * V2_BY;
    int tid = threadIdx.y * V2_BX + threadIdx.x;

    for (int idx = tid; idx < TH * TW; idx += V2_BX * V2_BY) {
        int ty = idx / TW;
        int tx = idx % TW;
        int gx = bx0 + tx;
        int gy = by0 - RAD + ty;
        if (gx < 0) gx = 0; else if (gx >= w) gx = w - 1;
        if (gy < 0) gy = 0; else if (gy >= h) gy = h - 1;
        s_tile[ty][tx] = hblur[gy * w + gx];
    }
    __syncthreads();

    int x = bx0 + threadIdx.x;
    int y = by0 + threadIdx.y;
    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int k = 0; k < 5; ++k) {
        sum += c_v2_gauss_s1[k] * s_tile[threadIdx.y + k][threadIdx.x];
    }
    blur[y * w + x] = sum;
}

void v2_stage1_preprocess(const GpuImageBranch& b, cudaStream_t stream) {
    dim3 block(V2_BX, V2_BY);
    dim3 grid((b.width + V2_BX - 1) / V2_BX, (b.height + V2_BY - 1) / V2_BY);
    k_fused_rgb2gray_hblur_v2<<<grid, block, 0, stream>>>(b.d_rgb, b.d_temp1, b.width, b.height);
    k_tiled_vblur_v2<<<grid, block, 0, stream>>>(b.d_temp1, b.d_blur, b.width, b.height);
}

// ============================================================================
// Stage 2 (V2): Shared-Memory Halo Tiling + Basic Fusion + Standard Reduction
// ============================================================================
__global__ void k_fused_sobel_tensor_v2(const float* __restrict__ blur, float3* __restrict__ tensor3, int w, int h) {
    constexpr int RAD = 1;
    constexpr int TW = V2_BX + 2 * RAD; // 34
    constexpr int TH = V2_BY + 2 * RAD; // 18
    __shared__ float s_blur[TH][TW];

    int bx0 = blockIdx.x * V2_BX;
    int by0 = blockIdx.y * V2_BY;
    int tid = threadIdx.y * V2_BX + threadIdx.x;

    for (int idx = tid; idx < TH * TW; idx += V2_BX * V2_BY) {
        int ty = idx / TW;
        int tx = idx % TW;
        int gx = bx0 - RAD + tx;
        int gy = by0 - RAD + ty;
        if (gx < 0) gx = 0; else if (gx >= w) gx = w - 1;
        if (gy < 0) gy = 0; else if (gy >= h) gy = h - 1;
        s_blur[ty][tx] = blur[gy * w + gx];
    }
    __syncthreads();

    int x = bx0 + threadIdx.x;
    int y = by0 + threadIdx.y;
    if (x >= w || y >= h) return;

    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    float p00 = s_blur[ty - 1][tx - 1];
    float p01 = s_blur[ty - 1][tx];
    float p02 = s_blur[ty - 1][tx + 1];
    float p10 = s_blur[ty][tx - 1];
    float p12 = s_blur[ty][tx + 1];
    float p20 = s_blur[ty + 1][tx - 1];
    float p21 = s_blur[ty + 1][tx];
    float p22 = s_blur[ty + 1][tx + 1];

    float ix = ((p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20)) * 0.125f;
    float iy = ((p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02)) * 0.125f;

    tensor3[y * w + x] = make_float3(ix * ix, iy * iy, ix * iy);
}

__global__ void k_tiled_tensor_hblur_v2(const float3* __restrict__ src, float3* __restrict__ dst, int w, int h) {
    constexpr int RAD = 2;
    constexpr int TW = V2_BX + 2 * RAD; // 36
    constexpr int TH = V2_BY;           // 16
    __shared__ float3 s_t[TH][TW];

    int bx0 = blockIdx.x * V2_BX;
    int by0 = blockIdx.y * V2_BY;
    int tid = threadIdx.y * V2_BX + threadIdx.x;

    for (int idx = tid; idx < TH * TW; idx += V2_BX * V2_BY) {
        int ty = idx / TW;
        int tx = idx % TW;
        int gx = bx0 - RAD + tx;
        int gy = by0 + ty;
        if (gx < 0) gx = 0; else if (gx >= w) gx = w - 1;
        if (gy < 0) gy = 0; else if (gy >= h) gy = h - 1;
        s_t[ty][tx] = src[gy * w + gx];
    }
    __syncthreads();

    int x = bx0 + threadIdx.x;
    int y = by0 + threadIdx.y;
    if (x >= w || y >= h) return;

    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < 5; ++k) {
        float wk = c_v2_gauss_s2[k];
        float3 v = s_t[threadIdx.y][threadIdx.x + k];
        sum.x += wk * v.x;
        sum.y += wk * v.y;
        sum.z += wk * v.z;
    }
    dst[y * w + x] = sum;
}

__global__ void k_fused_tensor_vblur_harris_v2(const float3* __restrict__ src,
                                               float* __restrict__ resp,
                                               float k_param, int w, int h) {
    constexpr int RAD = 2;
    constexpr int TW = V2_BX;           // 32
    constexpr int TH = V2_BY + 2 * RAD; // 20
    __shared__ float3 s_t[TH][TW];

    int bx0 = blockIdx.x * V2_BX;
    int by0 = blockIdx.y * V2_BY;
    int tid = threadIdx.y * V2_BX + threadIdx.x;

    for (int idx = tid; idx < TH * TW; idx += V2_BX * V2_BY) {
        int ty = idx / TW;
        int tx = idx % TW;
        int gx = bx0 + tx;
        int gy = by0 - RAD + ty;
        if (gx < 0) gx = 0; else if (gx >= w) gx = w - 1;
        if (gy < 0) gy = 0; else if (gy >= h) gy = h - 1;
        s_t[ty][tx] = src[gy * w + gx];
    }
    __syncthreads();

    int x = bx0 + threadIdx.x;
    int y = by0 + threadIdx.y;
    if (x >= w || y >= h) return;

    float xx = 0.0f, yy = 0.0f, xy = 0.0f;
    for (int k = 0; k < 5; ++k) {
        float wk = c_v2_gauss_s2[k];
        float3 v = s_t[threadIdx.y + k][threadIdx.x];
        xx += wk * v.x;
        yy += wk * v.y;
        xy += wk * v.z;
    }
    float det = xx * yy - xy * xy;
    float trace = xx + yy;
    resp[y * w + x] = det - k_param * (trace * trace);
}

__global__ void k_tiled_nms_v2(const float* __restrict__ resp, const float* __restrict__ d_max_score,
                               float threshold_rel, int border_margin,
                               Keypoint* __restrict__ candidates, int* __restrict__ d_count,
                               int max_cands, int w, int h) {
    constexpr int RAD = 3; // nms_window = 7
    constexpr int TW = V2_BX + 2 * RAD; // 38
    constexpr int TH = V2_BY + 2 * RAD; // 22
    __shared__ float s_resp[TH][TW];

    int bx0 = blockIdx.x * V2_BX;
    int by0 = blockIdx.y * V2_BY;
    int tid = threadIdx.y * V2_BX + threadIdx.x;

    for (int idx = tid; idx < TH * TW; idx += V2_BX * V2_BY) {
        int ty = idx / TW;
        int tx = idx % TW;
        int gx = bx0 - RAD + tx;
        int gy = by0 - RAD + ty;
        if (gx < 0) gx = 0; else if (gx >= w) gx = w - 1;
        if (gy < 0) gy = 0; else if (gy >= h) gy = h - 1;
        s_resp[ty][tx] = resp[gy * w + gx];
    }
    __syncthreads();

    int x = bx0 + threadIdx.x;
    int y = by0 + threadIdx.y;
    if (x < border_margin || x >= w - border_margin || y < border_margin || y >= h - border_margin) return;

    float abs_thresh = (*d_max_score) * threshold_rel;
    int tx = threadIdx.x + RAD;
    int ty = threadIdx.y + RAD;
    float val = s_resp[ty][tx];
    if (val <= abs_thresh) return;

    for (int dy = -RAD; dy <= RAD; ++dy) {
        for (int dx = -RAD; dx <= RAD; ++dx) {
            if (s_resp[ty + dy][tx + dx] > val) {
                return;
            }
        }
    }

    int out_idx = atomicAdd(d_count, 1);
    if (out_idx < max_cands) {
        Keypoint kp;
        kp.x = (float)x;
        kp.y = (float)y;
        kp.score = val;
        kp.angle = 0.0f;
        candidates[out_idx] = kp;
    }
}

void v2_stage2_detect_and_nms(const GpuImageBranch& b, cudaStream_t stream) {
    int w = b.width, h = b.height;
    int total = w * h;
    dim3 block(V2_BX, V2_BY);
    dim3 grid((w + V2_BX - 1) / V2_BX, (h + V2_BY - 1) / V2_BY);

    k_fused_sobel_tensor_v2<<<grid, block, 0, stream>>>(b.d_blur, b.d_tensor3, w, h);
    k_tiled_tensor_hblur_v2<<<grid, block, 0, stream>>>(b.d_tensor3, b.d_tensor3_tmp, w, h);
    k_fused_tensor_vblur_harris_v2<<<grid, block, 0, stream>>>(b.d_tensor3_tmp, b.d_resp, 0.04f, w, h);

    // Textbook Shared-Memory Tree Reduction (stride >>= 1)
    gpu_reduce_max_f32(b.d_resp, total, b.d_reduce_buf1, b.d_reduce_buf2, b.d_max_score, stream);

    CUDA_CHECK(cudaMemsetAsync(b.d_cand_count, 0, sizeof(int), stream));
    k_tiled_nms_v2<<<grid, block, 0, stream>>>(
        b.d_resp, b.d_max_score, 0.01f, 16, b.d_candidates, b.d_cand_count, MAX_CANDIDATES_GPU, w, h
    );
}

int v2_stage2_keypoints(const GpuImageBranch& b, cudaStream_t stream) {
    v2_stage2_detect_and_nms(b, stream);
    return gpu_sort_and_select_topk_keypoints(b, stream);
}

// ============================================================================
// Stage 3 (V2): Fused 1-Thread-Per-Keypoint IC Orientation + Constant-Memory ORB
// ============================================================================
__global__ void k_fused_orb_const_v2(const float* __restrict__ blur, Keypoint* __restrict__ kps,
                                     Descriptor256* __restrict__ desc, int kp_count,
                                     int patch_radius, int w, int h) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= kp_count) return;

    int cx = (int)roundf(kps[k].x);
    int cy = (int)roundf(kps[k].y);
    int r2 = patch_radius * patch_radius;

    float m10 = 0.0f, m01 = 0.0f;
    for (int dy = -patch_radius; dy <= patch_radius; ++dy) {
        int sy = cy + dy;
        if (sy < 0 || sy >= h) continue;
        int dy2 = dy * dy;
        for (int dx = -patch_radius; dx <= patch_radius; ++dx) {
            if (dx * dx + dy2 > r2) continue;
            int sx = cx + dx;
            if (sx < 0 || sx >= w) continue;
            float val = blur[sy * w + sx];
            m10 += (float)dx * val;
            m01 += (float)dy * val;
        }
    }
    float angle = atan2f(m01, m10);
    kps[k].angle = angle;

    float cos_t = cosf(angle);
    float sin_t = sinf(angle);

    Descriptor256 out_d;
    for (int i = 0; i < 32; ++i) out_d.bytes[i] = 0;

    for (int b = 0; b < 256; ++b) {
        BriefPair bp = c_v2_brief_pattern[b];
        int rx1 = (int)roundf(cos_t * bp.dx1 - sin_t * bp.dy1);
        int ry1 = (int)roundf(sin_t * bp.dx1 + cos_t * bp.dy1);
        int rx2 = (int)roundf(cos_t * bp.dx2 - sin_t * bp.dy2);
        int ry2 = (int)roundf(sin_t * bp.dx2 + cos_t * bp.dy2);

        int p1x = cx + rx1; if (p1x < 0) p1x = 0; else if (p1x >= w) p1x = w - 1;
        int p1y = cy + ry1; if (p1y < 0) p1y = 0; else if (p1y >= h) p1y = h - 1;
        int p2x = cx + rx2; if (p2x < 0) p2x = 0; else if (p2x >= w) p2x = w - 1;
        int p2y = cy + ry2; if (p2y < 0) p2y = 0; else if (p2y >= h) p2y = h - 1;

        if (blur[p1y * w + p1x] < blur[p2y * w + p2x]) {
            out_d.bytes[b >> 3] |= (uint8_t)(1u << (7 - (b & 7)));
        }
    }
    desc[k] = out_d;
}

void v2_stage3_descriptors(const GpuImageBranch& b, int kp_count, cudaStream_t stream) {
    if (kp_count <= 0) return;
    int grid = (kp_count + 255) / 256;
    k_fused_orb_const_v2<<<grid, 256, 0, stream>>>(b.d_blur, b.d_keypoints, b.d_descriptors, kp_count, 15, b.width, b.height);
}

// ============================================================================
// Stage 4 (V2): Shared-Memory Tiled All-Pairs Matching + 64-bit __popcll
// ============================================================================
static constexpr int MATCH_TILE = 128;

__global__ void k_tiled_match_ab_v2(const Descriptor256* __restrict__ desc_a, int count_a,
                                    const Descriptor256* __restrict__ desc_b, int count_b,
                                    int* __restrict__ best_b_out, int* __restrict__ d1_out, int* __restrict__ d2_out) {
    __shared__ unsigned long long s_b[MATCH_TILE][4];

    int tid = threadIdx.x;
    int i = blockIdx.x * MATCH_TILE + tid;

    unsigned long long a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (i < count_a) {
        const unsigned long long* pa = (const unsigned long long*)(desc_a[i].bytes);
        a0 = pa[0]; a1 = pa[1]; a2 = pa[2]; a3 = pa[3];
    }

    int best_b = -1;
    int d1 = 100000;
    int d2 = 100000;

    for (int tile_base = 0; tile_base < count_b; tile_base += MATCH_TILE) {
        int b_idx = tile_base + tid;
        if (b_idx < count_b) {
            const unsigned long long* pb = (const unsigned long long*)(desc_b[b_idx].bytes);
            s_b[tid][0] = pb[0];
            s_b[tid][1] = pb[1];
            s_b[tid][2] = pb[2];
            s_b[tid][3] = pb[3];
        }
        __syncthreads();

        if (i < count_a) {
            int tile_len = count_b - tile_base;
            if (tile_len > MATCH_TILE) tile_len = MATCH_TILE;
            for (int t = 0; t < tile_len; ++t) {
                int d = __popcll(a0 ^ s_b[t][0]) +
                        __popcll(a1 ^ s_b[t][1]) +
                        __popcll(a2 ^ s_b[t][2]) +
                        __popcll(a3 ^ s_b[t][3]);
                int j = tile_base + t;
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                    best_b = j;
                } else if (d < d2) {
                    d2 = d;
                }
            }
        }
        __syncthreads();
    }

    if (i < count_a) {
        best_b_out[i] = best_b;
        d1_out[i] = d1;
        d2_out[i] = d2;
    }
}

__global__ void k_tiled_match_ba_v2(const Descriptor256* __restrict__ desc_a, int count_a,
                                    const Descriptor256* __restrict__ desc_b, int count_b,
                                    int* __restrict__ best_a_out) {
    __shared__ unsigned long long s_a[MATCH_TILE][4];

    int tid = threadIdx.x;
    int j = blockIdx.x * MATCH_TILE + tid;

    unsigned long long b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (j < count_b) {
        const unsigned long long* pb = (const unsigned long long*)(desc_b[j].bytes);
        b0 = pb[0]; b1 = pb[1]; b2 = pb[2]; b3 = pb[3];
    }

    int best_a = -1;
    int min_d = 100000;

    for (int tile_base = 0; tile_base < count_a; tile_base += MATCH_TILE) {
        int a_idx = tile_base + tid;
        if (a_idx < count_a) {
            const unsigned long long* pa = (const unsigned long long*)(desc_a[a_idx].bytes);
            s_a[tid][0] = pa[0];
            s_a[tid][1] = pa[1];
            s_a[tid][2] = pa[2];
            s_a[tid][3] = pa[3];
        }
        __syncthreads();

        if (j < count_b) {
            int tile_len = count_a - tile_base;
            if (tile_len > MATCH_TILE) tile_len = MATCH_TILE;
            for (int t = 0; t < tile_len; ++t) {
                int d = __popcll(b0 ^ s_a[t][0]) +
                        __popcll(b1 ^ s_a[t][1]) +
                        __popcll(b2 ^ s_a[t][2]) +
                        __popcll(b3 ^ s_a[t][3]);
                if (d < min_d) {
                    min_d = d;
                    best_a = tile_base + t;
                }
            }
        }
        __syncthreads();
    }

    if (j < count_b) {
        best_a_out[j] = best_a;
    }
}

int v2_stage4_tiled_matching(const GpuImageBranch& ba, int count_a, const GpuImageBranch& bb, int count_b,
                             GpuSharedBuffers& s, cudaStream_t stream) {
    if (count_a == 0 || count_b < 2) return 0;

    k_tiled_match_ab_v2<<<(count_a + MATCH_TILE - 1) / MATCH_TILE, MATCH_TILE, 0, stream>>>(
        ba.d_descriptors, count_a, bb.d_descriptors, count_b, s.d_best_b_for_a, s.d_dist1_for_a, s.d_dist2_for_a
    );
    k_tiled_match_ba_v2<<<(count_b + MATCH_TILE - 1) / MATCH_TILE, MATCH_TILE, 0, stream>>>(
        ba.d_descriptors, count_a, bb.d_descriptors, count_b, s.d_best_a_for_b
    );

    return gpu_compact_and_sort_matches(count_a, s, stream);
}

// ============================================================================
// Stage 5 (V2): 1-Thread-Per-Hypothesis RANSAC Caching Match Points in __shared__
// ============================================================================
__global__ void k_ransac_shmem_v2(const Keypoint* __restrict__ kp_a,
                                  const Keypoint* __restrict__ kp_b,
                                  const Match* __restrict__ matches,
                                  int m, int max_iters, float inlier_thresh,
                                  Homography* __restrict__ hyp_H,
                                  int* __restrict__ hyp_inliers) {
    // 2048 * 8 * 2 = 32 KB shared memory (fits cleanly inside standard 48 KB limit)
    __shared__ float2 s_pts_a[MAX_MATCHES_GPU];
    __shared__ float2 s_pts_b[MAX_MATCHES_GPU];

    int m_cached = (m <= MAX_MATCHES_GPU) ? m : MAX_MATCHES_GPU;
    for (int idx = threadIdx.x; idx < m_cached; idx += blockDim.x) {
        Match mt = matches[idx];
        Keypoint ka = kp_a[mt.idx_a];
        Keypoint kb = kp_b[mt.idx_b];
        s_pts_a[idx] = make_float2(ka.x, ka.y);
        s_pts_b[idx] = make_float2(kb.x, kb.y);
    }
    __syncthreads();

    int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= max_iters) return;

    hyp_inliers[it] = 0;

    int sample[4];
    pick_ransac_sample_4(it, m_cached, sample);

    float s4_b[8], s4_a[8];
    for (int i = 0; i < 4; ++i) {
        float2 pa = s_pts_a[sample[i]];
        float2 pb = s_pts_b[sample[i]];
        s4_a[i * 2 + 0] = pa.x; s4_a[i * 2 + 1] = pa.y;
        s4_b[i * 2 + 0] = pb.x; s4_b[i * 2 + 1] = pb.y;
    }

    if (is_degenerate_4pt_dev(s4_b) || is_degenerate_4pt_dev(s4_a)) return;

    Homography h_cand;
    if (!solve_dlt_4pt_dev(s4_b, s4_a, h_cand)) return;
    hyp_H[it] = h_cand;

    int inliers = 0;
    double thresh = (double)inlier_thresh;
    for (int i = 0; i < m_cached; ++i) {
        double bx = (double)s_pts_b[i].x;
        double by = (double)s_pts_b[i].y;
        double denom = h_cand.m[2][0] * bx + h_cand.m[2][1] * by + h_cand.m[2][2];
        if (denom <= 1e-6) continue;
        double px = (h_cand.m[0][0] * bx + h_cand.m[0][1] * by + h_cand.m[0][2]) / denom;
        double py = (h_cand.m[1][0] * bx + h_cand.m[1][1] * by + h_cand.m[1][2]) / denom;
        double dx = px - (double)s_pts_a[i].x;
        double dy = py - (double)s_pts_a[i].y;
        if (sqrt(dx * dx + dy * dy) < thresh) {
            inliers++;
        }
    }
    hyp_inliers[it] = inliers;
}

void v2_stage5_ransac_shmem(const GpuImageBranch& ba, const GpuImageBranch& bb, int match_count,
                            GpuSharedBuffers& s, Homography* out_H_host, int* out_inliers_host, cudaStream_t stream) {
    if (match_count < 4) {
        *out_inliers_host = 0;
        memset(out_H_host, 0, sizeof(Homography));
        return;
    }

    k_ransac_shmem_v2<<<(RANSAC_ITERS_CFG + 255) / 256, 256, 0, stream>>>(
        ba.d_keypoints, bb.d_keypoints, s.d_matches, match_count,
        RANSAC_ITERS_CFG, RANSAC_THRESH_CFG, s.d_hyp_H, s.d_hyp_inliers
    );
    gpu_reduce_best_ransac(s, out_H_host, out_inliers_host, stream);
}

// ============================================================================
// Stage 6 (V2): Single-Pass Fused Direct Bilinear Inverse Warp & Feathering Blend
// ============================================================================
__global__ void k_fused_warp_blend_v2(const uint8_t* __restrict__ img_a, int wa, int ha,
                                      const uint8_t* __restrict__ img_b, int wb, int hb,
                                      int x_min, int y_min, int out_w, int out_h,
                                      uint8_t* __restrict__ pano) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= out_w || cy >= out_h) return;

    int off_x = -x_min;
    int off_y = -y_min;
    int lax = cx - off_x;
    int lay = cy - off_y;

    float wa_val = 0.0f;
    float r_a = 0.0f, g_a = 0.0f, b_a = 0.0f;
    if (lax >= 0 && lax < wa && lay >= 0 && lay < ha) {
        wa_val = feather_weight_dev(lax, lay, wa, ha);
        size_t a_idx = ((size_t)lay * wa + lax) * 3;
        r_a = (float)img_a[a_idx + 0];
        g_a = (float)img_a[a_idx + 1];
        b_a = (float)img_a[a_idx + 2];
    }

    float world_x = (float)(cx + x_min);
    float world_y = (float)(cy + y_min);
    float denom = c_v2_H_inv[6] * world_x + c_v2_H_inv[7] * world_y + c_v2_H_inv[8];

    float wb_val = 0.0f;
    float r_b = 0.0f, g_b = 0.0f, b_b = 0.0f;
    if (denom > 1e-6f) {
        float inv_d = 1.0f / denom;
        float src_x = (c_v2_H_inv[0] * world_x + c_v2_H_inv[1] * world_y + c_v2_H_inv[2]) * inv_d;
        float src_y = (c_v2_H_inv[3] * world_x + c_v2_H_inv[4] * world_y + c_v2_H_inv[5]) * inv_d;

        if (src_x >= 0.0f && src_x <= (float)(wb - 1) && src_y >= 0.0f && src_y <= (float)(hb - 1)) {
            int x0 = (int)floorf(src_x);
            int y0 = (int)floorf(src_y);
            int x1 = (x0 + 1 < wb) ? (x0 + 1) : x0;
            int y1 = (y0 + 1 < hb) ? (y0 + 1) : y0;

            float alpha = src_x - (float)x0;
            float beta  = src_y - (float)y0;

            float w00 = (1.0f - alpha) * (1.0f - beta);
            float w10 = alpha * (1.0f - beta);
            float w01 = (1.0f - alpha) * beta;
            float w11 = alpha * beta;

            size_t i00 = ((size_t)y0 * wb + x0) * 3;
            size_t i10 = ((size_t)y0 * wb + x1) * 3;
            size_t i01 = ((size_t)y1 * wb + x0) * 3;
            size_t i11 = ((size_t)y1 * wb + x1) * 3;

            r_b = w00 * (float)img_b[i00 + 0] + w10 * (float)img_b[i10 + 0] + w01 * (float)img_b[i01 + 0] + w11 * (float)img_b[i11 + 0];
            g_b = w00 * (float)img_b[i00 + 1] + w10 * (float)img_b[i10 + 1] + w01 * (float)img_b[i01 + 1] + w11 * (float)img_b[i11 + 1];
            b_b = w00 * (float)img_b[i00 + 2] + w10 * (float)img_b[i10 + 2] + w01 * (float)img_b[i01 + 2] + w11 * (float)img_b[i11 + 2];

            wb_val = feather_weight_dev((int)roundf(src_x), (int)roundf(src_y), wb, hb);
        }
    }

    size_t p_idx = ((size_t)cy * out_w + cx) * 3;
    float total_w = wa_val + wb_val;
    if (total_w > 1e-6f) {
        float inv_tw = 1.0f / total_w;
        float fr = (wa_val * r_a + wb_val * r_b) * inv_tw;
        float fg = (wa_val * g_a + wb_val * g_b) * inv_tw;
        float fb = (wa_val * b_a + wb_val * b_b) * inv_tw;
        pano[p_idx + 0] = (uint8_t)fminf(255.0f, fmaxf(0.0f, fr));
        pano[p_idx + 1] = (uint8_t)fminf(255.0f, fmaxf(0.0f, fg));
        pano[p_idx + 2] = (uint8_t)fminf(255.0f, fmaxf(0.0f, fb));
    } else {
        pano[p_idx + 0] = 0;
        pano[p_idx + 1] = 0;
        pano[p_idx + 2] = 0;
    }
}

void v2_stage6_fused_warp_blend(const GpuImageBranch& ba, const GpuImageBranch& bb,
                                const CanvasBounds& cb, const float h_H_inv_f32[9],
                                GpuSharedBuffers& s, cudaStream_t stream) {
    v2_upload_homography_inv(h_H_inv_f32, stream);

    dim3 block(V2_BX, V2_BY);
    dim3 grid((cb.width + V2_BX - 1) / V2_BX, (cb.height + V2_BY - 1) / V2_BY);
    k_fused_warp_blend_v2<<<grid, block, 0, stream>>>(
        ba.d_rgb, ba.width, ba.height, bb.d_rgb, bb.width, bb.height,
        cb.x_min, cb.y_min, cb.width, cb.height, s.d_pano
    );
}
