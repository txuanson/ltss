#include "cuda_common.cuh"

// ============================================================================
// Stage 1 (V1): Basic Global-Memory Grayscale & Separable 1D Gaussian Blur
// ============================================================================
__global__ void k_rgb_to_gray_v1(const uint8_t* __restrict__ rgb, float* __restrict__ gray, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * w + x;
    float r = (float)rgb[idx * 3 + 0];
    float g = (float)rgb[idx * 3 + 1];
    float b = (float)rgb[idx * 3 + 2];
    gray[idx] = 0.299f * r + 0.587f * g + 0.114f * b;
}

__global__ void k_conv_horiz_v1(const float* __restrict__ src, float* __restrict__ dst,
                                const float* __restrict__ kernel, int ksize, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int radius = ksize / 2;
    int row = y * w;
    float sum = 0.0f;
    for (int k = 0; k < ksize; ++k) {
        int sx = x + (k - radius);
        if (sx < 0) sx = 0;
        else if (sx >= w) sx = w - 1;
        sum += kernel[k] * src[row + sx];
    }
    dst[row + x] = sum;
}

__global__ void k_conv_vert_v1(const float* __restrict__ src, float* __restrict__ dst,
                               const float* __restrict__ kernel, int ksize, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int radius = ksize / 2;
    float sum = 0.0f;
    for (int k = 0; k < ksize; ++k) {
        int sy = y + (k - radius);
        if (sy < 0) sy = 0;
        else if (sy >= h) sy = h - 1;
        sum += kernel[k] * src[sy * w + x];
    }
    dst[y * w + x] = sum;
}

void v1_stage1_preprocess(const GpuImageBranch& b, const float* d_gauss_s1, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((b.width + block.x - 1) / block.x, (b.height + block.y - 1) / block.y);
    k_rgb_to_gray_v1<<<grid, block, 0, stream>>>(b.d_rgb, b.d_gray, b.width, b.height);
    k_conv_horiz_v1<<<grid, block, 0, stream>>>(b.d_gray, b.d_temp1, d_gauss_s1, 5, b.width, b.height);
    k_conv_vert_v1<<<grid, block, 0, stream>>>(b.d_temp1, b.d_blur, d_gauss_s1, 5, b.width, b.height);
}

// ============================================================================
// Stage 2 (V1): Sobel, Tensor, Harris, Shared-Memory Max Reduction (stride >>= 1),
//               Global-Memory NMS & Bitonic Top-K Selection
// ============================================================================
__global__ void k_sobel_v1(const float* __restrict__ src, float* __restrict__ ix, float* __restrict__ iy, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int ym1 = y > 0 ? y - 1 : 0;
    int yp1 = y < h - 1 ? y + 1 : h - 1;
    int xm1 = x > 0 ? x - 1 : 0;
    int xp1 = x < w - 1 ? x + 1 : w - 1;

    float p00 = src[ym1 * w + xm1];
    float p01 = src[ym1 * w + x];
    float p02 = src[ym1 * w + xp1];
    float p10 = src[y * w + xm1];
    float p12 = src[y * w + xp1];
    float p20 = src[yp1 * w + xm1];
    float p21 = src[yp1 * w + x];
    float p22 = src[yp1 * w + xp1];

    float gx = (p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20);
    float gy = (p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02);

    ix[y * w + x] = gx * 0.125f;
    iy[y * w + x] = gy * 0.125f;
}

__global__ void k_tensor_mul_v1(const float* __restrict__ ix, const float* __restrict__ iy,
                                float* __restrict__ ixx, float* __restrict__ iyy, float* __restrict__ ixy, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float gx = ix[i];
    float gy = iy[i];
    ixx[i] = gx * gx;
    iyy[i] = gy * gy;
    ixy[i] = gx * gy;
}

__global__ void k_harris_v1(const float* __restrict__ sxx, const float* __restrict__ syy, const float* __restrict__ sxy,
                            float* __restrict__ resp, float k_param, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float xx = sxx[i];
    float yy = syy[i];
    float xy = sxy[i];
    float det = xx * yy - xy * xy;
    float trace = xx + yy;
    resp[i] = det - k_param * (trace * trace);
}

// Textbook Shared-Memory Tree Parallel Max Reduction (stride >>= 1)
__global__ void k_reduce_max_f32(const float* __restrict__ in_data, float* __restrict__ block_max, int n) {
    __shared__ float s_data[REDUCE_BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    float v = (gid < n) ? in_data[gid] : 0.0f;
    s_data[tid] = (v > 0.0f) ? v : 0.0f;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_data[tid + stride] > s_data[tid]) {
                s_data[tid] = s_data[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max[blockIdx.x] = s_data[0];
    }
}

void gpu_reduce_max_f32(const float* d_in, int total, float* d_buf1, float* d_buf2, float* d_out_max, cudaStream_t stream) {
    int blocks1 = (total + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    if (blocks1 == 1) {
        k_reduce_max_f32<<<1, REDUCE_BLOCK_SIZE, 0, stream>>>(d_in, d_out_max, total);
        return;
    }
    k_reduce_max_f32<<<blocks1, REDUCE_BLOCK_SIZE, 0, stream>>>(d_in, d_buf1, total);

    int blocks2 = (blocks1 + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    if (blocks2 == 1) {
        k_reduce_max_f32<<<1, REDUCE_BLOCK_SIZE, 0, stream>>>(d_buf1, d_out_max, blocks1);
        return;
    }
    k_reduce_max_f32<<<blocks2, REDUCE_BLOCK_SIZE, 0, stream>>>(d_buf1, d_buf2, blocks1);
    k_reduce_max_f32<<<1, REDUCE_BLOCK_SIZE, 0, stream>>>(d_buf2, d_out_max, blocks2);
}

__global__ void k_nms_collect_v1(const float* __restrict__ resp, const float* __restrict__ d_max_score,
                                 float threshold_rel, int radius, int border_margin,
                                 Keypoint* __restrict__ candidates, int* __restrict__ d_count,
                                 int max_cands, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < border_margin || x >= w - border_margin || y < border_margin || y >= h - border_margin) return;

    float abs_thresh = (*d_max_score) * threshold_rel;
    float val = resp[y * w + x];
    if (val <= abs_thresh) return;

    for (int dy = -radius; dy <= radius; ++dy) {
        int sy = y + dy;
        for (int dx = -radius; dx <= radius; ++dx) {
            if (resp[sy * w + (x + dx)] > val) {
                return;
            }
        }
    }

    int idx = atomicAdd(d_count, 1);
    if (idx < max_cands) {
        Keypoint kp;
        kp.x = (float)x;
        kp.y = (float)y;
        kp.score = val;
        kp.angle = 0.0f;
        candidates[idx] = kp;
    }
}

__global__ void k_pad_keypoints(Keypoint* data, int valid_n, int padded_n) {
    int i = valid_n + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < padded_n) {
        Keypoint kp;
        kp.x = 1e9f;
        kp.y = 1e9f;
        kp.score = -1e30f;
        kp.angle = 0.0f;
        data[i] = kp;
    }
}

__global__ void k_bitonic_step(Keypoint* data, int j, int k, int padded_n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded_n) return;
    int ixj = i ^ j;
    if (ixj > i) {
        bool ascending_better = ((i & k) == 0);
        Keypoint a = data[i];
        Keypoint b = data[ixj];
        bool a_better = kp_is_better(a, b);
        if (ascending_better != a_better) {
            data[i] = b;
            data[ixj] = a;
        }
    }
}

int gpu_sort_and_select_topk_from_host_count(const GpuImageBranch& b, int h_cand_count, cudaStream_t stream) {
    if (h_cand_count > MAX_CANDIDATES_GPU) h_cand_count = MAX_CANDIDATES_GPU;

    if (h_cand_count > 1) {
        int padded_n = next_pow2_int(h_cand_count);
        if (padded_n > h_cand_count) {
            int diff = padded_n - h_cand_count;
            k_pad_keypoints<<<(diff + 255) / 256, 256, 0, stream>>>(b.d_candidates, h_cand_count, padded_n);
        }
        int sort_grid = (padded_n + 255) / 256;
        for (int k = 2; k <= padded_n; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                k_bitonic_step<<<sort_grid, 256, 0, stream>>>(b.d_candidates, j, k, padded_n);
            }
        }
    }

    int out_count = std::min(h_cand_count, MAX_KEYPOINTS_CFG);
    if (out_count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(b.d_keypoints, b.d_candidates, out_count * sizeof(Keypoint), cudaMemcpyDeviceToDevice, stream));
    }
    return out_count;
}

int gpu_sort_and_select_topk_keypoints(const GpuImageBranch& b, cudaStream_t stream) {
    int h_cand_count = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_cand_count, b.d_cand_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return gpu_sort_and_select_topk_from_host_count(b, h_cand_count, stream);
}

int v1_stage2_keypoints(const GpuImageBranch& b, const float* d_gauss_s2, cudaStream_t stream) {
    int w = b.width, h = b.height;
    int total = w * h;
    dim3 block2d(16, 16);
    dim3 grid2d((w + block2d.x - 1) / block2d.x, (h + block2d.y - 1) / block2d.y);
    int block1d = 256;
    int grid1d = (total + block1d - 1) / block1d;

    k_sobel_v1<<<grid2d, block2d, 0, stream>>>(b.d_blur, b.d_ix, b.d_iy, w, h);
    k_tensor_mul_v1<<<grid1d, block1d, 0, stream>>>(b.d_ix, b.d_iy, b.d_ixx, b.d_iyy, b.d_ixy, total);

    k_conv_horiz_v1<<<grid2d, block2d, 0, stream>>>(b.d_ixx, b.d_temp1, d_gauss_s2, 5, w, h);
    k_conv_vert_v1<<<grid2d, block2d, 0, stream>>>(b.d_temp1, b.d_sxx, d_gauss_s2, 5, w, h);

    k_conv_horiz_v1<<<grid2d, block2d, 0, stream>>>(b.d_iyy, b.d_temp1, d_gauss_s2, 5, w, h);
    k_conv_vert_v1<<<grid2d, block2d, 0, stream>>>(b.d_temp1, b.d_syy, d_gauss_s2, 5, w, h);

    k_conv_horiz_v1<<<grid2d, block2d, 0, stream>>>(b.d_ixy, b.d_temp1, d_gauss_s2, 5, w, h);
    k_conv_vert_v1<<<grid2d, block2d, 0, stream>>>(b.d_temp1, b.d_sxy, d_gauss_s2, 5, w, h);

    k_harris_v1<<<grid1d, block1d, 0, stream>>>(b.d_sxx, b.d_syy, b.d_sxy, b.d_resp, 0.04f, total);

    gpu_reduce_max_f32(b.d_resp, total, b.d_reduce_buf1, b.d_reduce_buf2, b.d_max_score, stream);

    CUDA_CHECK(cudaMemsetAsync(b.d_cand_count, 0, sizeof(int), stream));
    k_nms_collect_v1<<<grid2d, block2d, 0, stream>>>(
        b.d_resp, b.d_max_score, 0.01f, 3, 16, b.d_candidates, b.d_cand_count, MAX_CANDIDATES_GPU, w, h
    );

    return gpu_sort_and_select_topk_keypoints(b, stream);
}

// ============================================================================
// Stage 3 (V1): 1-Thread-Per-Keypoint IC Orientation & Global-Pattern BRIEF
// ============================================================================
__global__ void k_ic_orientation_v1(const float* __restrict__ blur, Keypoint* __restrict__ kps,
                                    int kp_count, int patch_radius, int w, int h) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= kp_count) return;

    int cx = (int)roundf(kps[k].x);
    int cy = (int)roundf(kps[k].y);
    int r2 = patch_radius * patch_radius;

    float m10 = 0.0f;
    float m01 = 0.0f;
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
    kps[k].angle = atan2f(m01, m10);
}

__global__ void k_orb_brief_v1(const float* __restrict__ blur, const Keypoint* __restrict__ kps,
                               const BriefPair* __restrict__ pattern, Descriptor256* __restrict__ desc,
                               int kp_count, int w, int h) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= kp_count) return;

    int cx = (int)roundf(kps[k].x);
    int cy = (int)roundf(kps[k].y);
    float angle = kps[k].angle;
    float cos_t = cosf(angle);
    float sin_t = sinf(angle);

    Descriptor256 out_d;
    for (int i = 0; i < 32; ++i) out_d.bytes[i] = 0;

    for (int b = 0; b < 256; ++b) {
        BriefPair bp = pattern[b];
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

void v1_stage3_descriptors(const GpuImageBranch& b, int kp_count, const BriefPair* d_pattern, cudaStream_t stream) {
    if (kp_count <= 0) return;
    int grid = (kp_count + 255) / 256;
    k_ic_orientation_v1<<<grid, 256, 0, stream>>>(b.d_blur, b.d_keypoints, kp_count, 15, b.width, b.height);
    k_orb_brief_v1<<<grid, 256, 0, stream>>>(b.d_blur, b.d_keypoints, d_pattern, b.d_descriptors, kp_count, b.width, b.height);
}

// ============================================================================
// Stage 4 (V1): Global-Memory Brute-Force Hamming + Ratio Test + Cross-Check
// ============================================================================
__device__ __forceinline__ int hamming_naive_v1(const Descriptor256& a, const Descriptor256& b) {
    int dist = 0;
    for (int i = 0; i < 32; ++i) {
        uint8_t x = a.bytes[i] ^ b.bytes[i];
        dist += __popc((unsigned int)x);
    }
    return dist;
}

__global__ void k_match_ab_v1(const Descriptor256* __restrict__ desc_a, int count_a,
                              const Descriptor256* __restrict__ desc_b, int count_b,
                              int* __restrict__ best_b_out, int* __restrict__ d1_out, int* __restrict__ d2_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count_a) return;
    Descriptor256 da = desc_a[i];
    int best_b = -1;
    int d1 = 100000;
    int d2 = 100000;
    for (int j = 0; j < count_b; ++j) {
        int d = hamming_naive_v1(da, desc_b[j]);
        if (d < d1) {
            d2 = d1;
            d1 = d;
            best_b = j;
        } else if (d < d2) {
            d2 = d;
        }
    }
    best_b_out[i] = best_b;
    d1_out[i] = d1;
    d2_out[i] = d2;
}

__global__ void k_match_ba_v1(const Descriptor256* __restrict__ desc_a, int count_a,
                              const Descriptor256* __restrict__ desc_b, int count_b,
                              int* __restrict__ best_a_out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count_b) return;
    Descriptor256 db = desc_b[j];
    int best_a = -1;
    int min_d = 100000;
    for (int i = 0; i < count_a; ++i) {
        int d = hamming_naive_v1(desc_a[i], db);
        if (d < min_d) {
            min_d = d;
            best_a = i;
        }
    }
    best_a_out[j] = best_a;
}

__global__ void k_filter_matches(const int* __restrict__ best_b_for_a,
                                 const int* __restrict__ d1_for_a,
                                 const int* __restrict__ d2_for_a,
                                 const int* __restrict__ best_a_for_b,
                                 int count_a, float ratio_thresh,
                                 Match* __restrict__ matches, int* __restrict__ d_match_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count_a) return;
    int d1 = d1_for_a[i];
    int d2 = d2_for_a[i];
    int b = best_b_for_a[i];
    if (b >= 0 && d2 > 0 && ((float)d1 / (float)d2) < ratio_thresh) {
        if (best_a_for_b[b] == i) {
            int out_idx = atomicAdd(d_match_count, 1);
            if (out_idx < MAX_MATCHES_GPU) {
                Match m;
                m.idx_a = i;
                m.idx_b = b;
                m.distance = (float)d1;
                matches[out_idx] = m;
            }
        }
    }
}

__global__ void k_pad_matches(Match* data, int valid_n, int padded_n) {
    int i = valid_n + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < padded_n) {
        Match m;
        m.idx_a = 1000000000;
        m.idx_b = -1;
        m.distance = 1e9f;
        data[i] = m;
    }
}

__global__ void k_bitonic_matches_step(Match* data, int j, int k, int padded_n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded_n) return;
    int ixj = i ^ j;
    if (ixj > i) {
        bool ascending = ((i & k) == 0);
        Match a = data[i];
        Match b = data[ixj];
        bool a_first = (a.idx_a < b.idx_a);
        if (ascending != a_first) {
            data[i] = b;
            data[ixj] = a;
        }
    }
}

int gpu_compact_and_sort_matches(int count_a, GpuSharedBuffers& s, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(s.d_match_count, 0, sizeof(int), stream));
    k_filter_matches<<<(count_a + 255) / 256, 256, 0, stream>>>(
        s.d_best_b_for_a, s.d_dist1_for_a, s.d_dist2_for_a, s.d_best_a_for_b,
        count_a, RATIO_THRESH_CFG, s.d_matches, s.d_match_count
    );

    int h_mcount = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_mcount, s.d_match_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_mcount > MAX_MATCHES_GPU) h_mcount = MAX_MATCHES_GPU;

    if (h_mcount > 1) {
        int padded_n = next_pow2_int(h_mcount);
        if (padded_n > h_mcount) {
            int diff = padded_n - h_mcount;
            k_pad_matches<<<(diff + 255) / 256, 256, 0, stream>>>(s.d_matches, h_mcount, padded_n);
        }
        int sort_grid = (padded_n + 255) / 256;
        for (int k = 2; k <= padded_n; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                k_bitonic_matches_step<<<sort_grid, 256, 0, stream>>>(s.d_matches, j, k, padded_n);
            }
        }
    }
    return h_mcount;
}

int v1_stage4_matching(const GpuImageBranch& ba, int count_a, const GpuImageBranch& bb, int count_b,
                       GpuSharedBuffers& s, cudaStream_t stream) {
    if (count_a == 0 || count_b < 2) return 0;

    k_match_ab_v1<<<(count_a + 255) / 256, 256, 0, stream>>>(
        ba.d_descriptors, count_a, bb.d_descriptors, count_b, s.d_best_b_for_a, s.d_dist1_for_a, s.d_dist2_for_a
    );
    k_match_ba_v1<<<(count_b + 255) / 256, 256, 0, stream>>>(
        ba.d_descriptors, count_a, bb.d_descriptors, count_b, s.d_best_a_for_b
    );

    return gpu_compact_and_sort_matches(count_a, s, stream);
}

// ============================================================================
// Stage 5 (V1): 1-Thread-Per-Hypothesis RANSAC + Shared-Memory ArgMax Reduction
// ============================================================================
__global__ void k_ransac_v1(const Keypoint* __restrict__ kp_a,
                            const Keypoint* __restrict__ kp_b,
                            const Match* __restrict__ matches,
                            int m, int max_iters, float inlier_thresh,
                            Homography* __restrict__ hyp_H,
                            int* __restrict__ hyp_inliers) {
    int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= max_iters) return;

    hyp_inliers[it] = 0;

    int sample[4];
    pick_ransac_sample_4(it, m, sample);

    float s_pts_b[8], s_pts_a[8];
    for (int i = 0; i < 4; ++i) {
        Match mt = matches[sample[i]];
        Keypoint ka = kp_a[mt.idx_a];
        Keypoint kb = kp_b[mt.idx_b];
        s_pts_a[i * 2 + 0] = ka.x; s_pts_a[i * 2 + 1] = ka.y;
        s_pts_b[i * 2 + 0] = kb.x; s_pts_b[i * 2 + 1] = kb.y;
    }

    if (is_degenerate_4pt_dev(s_pts_b) || is_degenerate_4pt_dev(s_pts_a)) return;

    Homography h_cand;
    if (!solve_dlt_4pt_dev(s_pts_b, s_pts_a, h_cand)) return;
    hyp_H[it] = h_cand;

    int inliers = 0;
    double thresh = (double)inlier_thresh;
    for (int i = 0; i < m; ++i) {
        Match mt = matches[i];
        double bx = (double)kp_b[mt.idx_b].x;
        double by = (double)kp_b[mt.idx_b].y;
        double denom = h_cand.m[2][0] * bx + h_cand.m[2][1] * by + h_cand.m[2][2];
        if (denom <= 1e-6) continue;
        double px = (h_cand.m[0][0] * bx + h_cand.m[0][1] * by + h_cand.m[0][2]) / denom;
        double py = (h_cand.m[1][0] * bx + h_cand.m[1][1] * by + h_cand.m[1][2]) / denom;
        double dx = px - (double)kp_a[mt.idx_a].x;
        double dy = py - (double)kp_a[mt.idx_a].y;
        if (sqrt(dx * dx + dy * dy) < thresh) {
            inliers++;
        }
    }
    hyp_inliers[it] = inliers;
}

// Textbook Shared-Memory Tree Parallel ArgMax Reduction (stride >>= 1)
__global__ void k_reduce_best_ransac(const Homography* __restrict__ hyp_H,
                                     const int* __restrict__ hyp_inliers,
                                     int max_iters,
                                     Homography* __restrict__ out_H,
                                     int* __restrict__ out_inliers) {
    __shared__ int s_cnt[REDUCE_BLOCK_SIZE];
    __shared__ int s_idx[REDUCE_BLOCK_SIZE];

    int tid = threadIdx.x;
    int best_cnt = 0;
    int best_idx = 0;

    for (int it = tid; it < max_iters; it += blockDim.x) {
        int c = hyp_inliers[it];
        if (c > best_cnt || (c == best_cnt && c > 0 && it < best_idx)) {
            best_cnt = c;
            best_idx = it;
        }
    }

    s_cnt[tid] = best_cnt;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int other_cnt = s_cnt[tid + stride];
            int other_idx = s_idx[tid + stride];
            if (other_cnt > s_cnt[tid] ||
                (other_cnt == s_cnt[tid] && other_cnt > 0 && other_idx < s_idx[tid])) {
                s_cnt[tid] = other_cnt;
                s_idx[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *out_inliers = s_cnt[0];
        if (s_cnt[0] > 0) {
            *out_H = hyp_H[s_idx[0]];
        }
    }
}

__global__ void k_mark_inliers_v1(const Keypoint* __restrict__ kp_a,
                                  const Keypoint* __restrict__ kp_b,
                                  const Match* __restrict__ matches,
                                  int m, Homography H, float inlier_thresh,
                                  bool* __restrict__ mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    Match mt = matches[i];
    double bx = (double)kp_b[mt.idx_b].x;
    double by = (double)kp_b[mt.idx_b].y;
    double denom = H.m[2][0] * bx + H.m[2][1] * by + H.m[2][2];
    if (denom <= 1e-6) {
        mask[i] = false;
        return;
    }
    double px = (H.m[0][0] * bx + H.m[0][1] * by + H.m[0][2]) / denom;
    double py = (H.m[1][0] * bx + H.m[1][1] * by + H.m[1][2]) / denom;
    double dx = px - (double)kp_a[mt.idx_a].x;
    double dy = py - (double)kp_a[mt.idx_a].y;
    mask[i] = (sqrt(dx * dx + dy * dy) < (double)inlier_thresh);
}

void gpu_reduce_best_ransac(const GpuSharedBuffers& s, Homography* out_H_host, int* out_inliers_host, cudaStream_t stream) {
    k_reduce_best_ransac<<<1, REDUCE_BLOCK_SIZE, 0, stream>>>(
        s.d_hyp_H, s.d_hyp_inliers, RANSAC_ITERS_CFG, s.d_best_H, s.d_best_inliers
    );
    CUDA_CHECK(cudaMemcpyAsync(out_H_host, s.d_best_H, sizeof(Homography), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out_inliers_host, s.d_best_inliers, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void v1_stage5_ransac(const GpuImageBranch& ba, const GpuImageBranch& bb, int match_count,
                      GpuSharedBuffers& s, Homography* out_H_host, int* out_inliers_host, cudaStream_t stream) {
    if (match_count < 4) {
        *out_inliers_host = 0;
        memset(out_H_host, 0, sizeof(Homography));
        return;
    }

    k_ransac_v1<<<(RANSAC_ITERS_CFG + 255) / 256, 256, 0, stream>>>(
        ba.d_keypoints, bb.d_keypoints, s.d_matches, match_count,
        RANSAC_ITERS_CFG, RANSAC_THRESH_CFG, s.d_hyp_H, s.d_hyp_inliers
    );
    gpu_reduce_best_ransac(s, out_H_host, out_inliers_host, stream);
}

void v1_compute_inlier_mask(const GpuImageBranch& ba, const GpuImageBranch& bb, int match_count,
                            const Homography& H_host, GpuSharedBuffers& s, cudaStream_t stream) {
    if (match_count <= 0) return;
    k_mark_inliers_v1<<<(match_count + 255) / 256, 256, 0, stream>>>(
        ba.d_keypoints, bb.d_keypoints, s.d_matches, match_count, H_host, RANSAC_THRESH_CFG, s.d_inlier_mask
    );
}

// ============================================================================
// Stage 6 (V1): Multi-Pass Global-Memory Inverse Warping & Feathering Blend
// ============================================================================
__global__ void k_place_weight_a_v1(float* __restrict__ weight_a, int wa, int ha, int off_x, int off_y, int out_w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= wa || y >= ha) return;
    weight_a[(y + off_y) * out_w + (x + off_x)] = feather_weight_dev(x, y, wa, ha);
}

__global__ void k_inverse_warp_b_v1(const uint8_t* __restrict__ img_b, int wb, int hb,
                                    const double* __restrict__ H_inv,
                                    int x_min, int y_min, int out_w, int out_h,
                                    float* __restrict__ rgb_b_accum, float* __restrict__ weight_b) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= out_w || cy >= out_h) return;

    double world_x = (double)(cx + x_min);
    double world_y = (double)(cy + y_min);
    double denom = H_inv[6] * world_x + H_inv[7] * world_y + H_inv[8];
    if (denom <= 1e-6) return;

    double src_x = (H_inv[0] * world_x + H_inv[1] * world_y + H_inv[2]) / denom;
    double src_y = (H_inv[3] * world_x + H_inv[4] * world_y + H_inv[5]) / denom;

    if (src_x >= 0.0 && src_x <= (double)(wb - 1) && src_y >= 0.0 && src_y <= (double)(hb - 1)) {
        int x0 = (int)floor(src_x);
        int y0 = (int)floor(src_y);
        int x1 = (x0 + 1 < wb) ? (x0 + 1) : x0;
        int y1 = (y0 + 1 < hb) ? (y0 + 1) : y0;

        float alpha = (float)(src_x - (double)x0);
        float beta  = (float)(src_y - (double)y0);

        float w00 = (1.0f - alpha) * (1.0f - beta);
        float w10 = alpha * (1.0f - beta);
        float w01 = (1.0f - alpha) * beta;
        float w11 = alpha * beta;

        size_t p_idx = (size_t)cy * out_w + cx;
        for (int c = 0; c < 3; ++c) {
            float v00 = (float)img_b[((size_t)y0 * wb + x0) * 3 + c];
            float v10 = (float)img_b[((size_t)y0 * wb + x1) * 3 + c];
            float v01 = (float)img_b[((size_t)y1 * wb + x0) * 3 + c];
            float v11 = (float)img_b[((size_t)y1 * wb + x1) * 3 + c];
            rgb_b_accum[p_idx * 3 + c] = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
        }
        weight_b[p_idx] = feather_weight_dev((int)round(src_x), (int)round(src_y), wb, hb);
    }
}

__global__ void k_feather_blend_v1(const uint8_t* __restrict__ img_a, int wa, int ha,
                                   int off_x, int off_y, int out_w, int out_h,
                                   const float* __restrict__ weight_a,
                                   const float* __restrict__ weight_b,
                                   const float* __restrict__ rgb_b_accum,
                                   uint8_t* __restrict__ pano) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out_w || y >= out_h) return;

    size_t p_idx = (size_t)y * out_w + x;
    float wa_val = weight_a[p_idx];
    float wb_val = weight_b[p_idx];
    float total_w = wa_val + wb_val;

    if (total_w <= 1e-6f) {
        pano[p_idx * 3 + 0] = 0;
        pano[p_idx * 3 + 1] = 0;
        pano[p_idx * 3 + 2] = 0;
        return;
    }

    float r_a = 0.0f, g_a = 0.0f, b_a = 0.0f;
    int lax = x - off_x;
    int lay = y - off_y;
    if (lax >= 0 && lax < wa && lay >= 0 && lay < ha) {
        size_t a_idx = ((size_t)lay * wa + lax) * 3;
        r_a = (float)img_a[a_idx + 0];
        g_a = (float)img_a[a_idx + 1];
        b_a = (float)img_a[a_idx + 2];
    }

    float r_b = rgb_b_accum[p_idx * 3 + 0];
    float g_b = rgb_b_accum[p_idx * 3 + 1];
    float b_b = rgb_b_accum[p_idx * 3 + 2];

    float aw = wa_val / total_w;
    float bw = wb_val / total_w;

    float fr = fminf(255.0f, fmaxf(0.0f, aw * r_a + bw * r_b));
    float fg = fminf(255.0f, fmaxf(0.0f, aw * g_a + bw * g_b));
    float fb = fminf(255.0f, fmaxf(0.0f, aw * b_a + bw * b_b));

    pano[p_idx * 3 + 0] = (uint8_t)fr;
    pano[p_idx * 3 + 1] = (uint8_t)fg;
    pano[p_idx * 3 + 2] = (uint8_t)fb;
}

void v1_stage6_warp_blend(const GpuImageBranch& ba, const GpuImageBranch& bb, const CanvasBounds& cb,
                          const double h_H_inv[9], GpuSharedBuffers& s, cudaStream_t stream) {
    size_t canvas_px = (size_t)cb.width * (size_t)cb.height;
    int off_x = -cb.x_min;
    int off_y = -cb.y_min;

    CUDA_CHECK(cudaMemcpyAsync(s.d_H_inv_f64, h_H_inv, 9 * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(s.d_weight_a, 0, canvas_px * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(s.d_weight_b, 0, canvas_px * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(s.d_rgb_b_accum, 0, canvas_px * 3 * sizeof(float), stream));

    dim3 block(16, 16);
    dim3 grid_a((ba.width + block.x - 1) / block.x, (ba.height + block.y - 1) / block.y);
    dim3 grid_c((cb.width + block.x - 1) / block.x, (cb.height + block.y - 1) / block.y);

    k_place_weight_a_v1<<<grid_a, block, 0, stream>>>(s.d_weight_a, ba.width, ba.height, off_x, off_y, cb.width);
    k_inverse_warp_b_v1<<<grid_c, block, 0, stream>>>(
        bb.d_rgb, bb.width, bb.height, s.d_H_inv_f64, cb.x_min, cb.y_min, cb.width, cb.height,
        s.d_rgb_b_accum, s.d_weight_b
    );
    k_feather_blend_v1<<<grid_c, block, 0, stream>>>(
        ba.d_rgb, ba.width, ba.height, off_x, off_y, cb.width, cb.height,
        s.d_weight_a, s.d_weight_b, s.d_rgb_b_accum, s.d_pano
    );
}
