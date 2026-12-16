#ifndef CUDA_COMMON_CUH
#define CUDA_COMMON_CUH

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include "cuda_pipeline.h"

extern "C" {
#include "../common.h"
#include "../stages/s1_preprocess.h"
#include "../stages/s2_keypoints.h"
#include "../stages/s3_descriptors.h"
#include "../stages/s4_matching.h"
#include "../stages/s5_homography.h"
#include "../stages/s6_warp_blend.h"
}

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <algorithm>

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA Error at %s:%d in %s: %s\n",                         \
                    __FILE__, __LINE__, #call, cudaGetErrorString(err__));             \
            exit(EXIT_FAILURE);                                                        \
        }                                                                              \
    } while (0)

static constexpr int MAX_KEYPOINTS_CFG   = 1500;
static constexpr int MAX_CANDIDATES_GPU  = 65536; // Power-of-two capacity for Bitonic Sort
static constexpr int MAX_MATCHES_GPU     = 2048;  // Power-of-two >= MAX_KEYPOINTS_CFG
static constexpr int RANSAC_ITERS_CFG    = 2000;
static constexpr float RANSAC_THRESH_CFG = 3.5f;
static constexpr float RATIO_THRESH_CFG  = 0.75f;
static constexpr int REDUCE_BLOCK_SIZE   = 256;

static inline int next_pow2_int(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// Deterministic comparator for Top-K keypoints: descending score, tie-break by (y, x)
__device__ __forceinline__ bool kp_is_better(const Keypoint& a, const Keypoint& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
}

// Simple 1-line Linear Congruential Generator (LCG) for RANSAC 4-point sampling
__device__ __forceinline__ void pick_ransac_sample_4(int iter, int m, int sample[4]) {
    uint32_t seed = 42u + (uint32_t)iter * 1099087573u;
    for (int i = 0; i < 4; ++i) {
        while (true) {
            seed = seed * 1664525u + 1013904223u;
            int r = (int)((seed >> 16) % (uint32_t)m);
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (sample[j] == r) { dup = true; break; }
            }
            if (!dup) {
                sample[i] = r;
                break;
            }
        }
    }
}

__device__ __forceinline__ bool is_degenerate_4pt_dev(const float pts[8]) {
    const int triples[4][3] = {{0,1,2}, {0,1,3}, {0,2,3}, {1,2,3}};
    for (int t = 0; t < 4; ++t) {
        int i = triples[t][0], j = triples[t][1], k = triples[t][2];
        float dx1 = pts[j * 2 + 0] - pts[i * 2 + 0];
        float dy1 = pts[j * 2 + 1] - pts[i * 2 + 1];
        float dx2 = pts[k * 2 + 0] - pts[i * 2 + 0];
        float dy2 = pts[k * 2 + 1] - pts[i * 2 + 1];
        float area2 = fabsf(dx1 * dy2 - dy1 * dx2);
        if (area2 < 1e-2f) return true;
    }
    return false;
}

__device__ __forceinline__ float feather_weight_dev(int x, int y, int w, int h) {
    float wx = 1.0f - fabsf((float)x / (float)(w - 1) * 2.0f - 1.0f);
    float wy = 1.0f - fabsf((float)y / (float)(h - 1) * 2.0f - 1.0f);
    return fmaxf(1e-4f, wx * wy);
}

// Direct 1-to-1 port of V0 sequential Hartley-normalized 4-point DLT solver (1 thread / hypothesis)
static __device__ inline bool solve_dlt_4pt_dev(const float src_pts[8], const float dst_pts[8], Homography& out_h) {
    double cx_s = 0.0, cy_s = 0.0, cx_d = 0.0, cy_d = 0.0;
    for (int i = 0; i < 4; ++i) {
        cx_s += src_pts[i * 2 + 0]; cy_s += src_pts[i * 2 + 1];
        cx_d += dst_pts[i * 2 + 0]; cy_d += dst_pts[i * 2 + 1];
    }
    cx_s *= 0.25; cy_s *= 0.25;
    cx_d *= 0.25; cy_d *= 0.25;

    double md_s = 0.0, md_d = 0.0;
    for (int i = 0; i < 4; ++i) {
        double dxs = src_pts[i * 2 + 0] - cx_s, dys = src_pts[i * 2 + 1] - cy_s;
        double dxd = dst_pts[i * 2 + 0] - cx_d, dyd = dst_pts[i * 2 + 1] - cy_d;
        md_s += sqrt(dxs * dxs + dys * dys);
        md_d += sqrt(dxd * dxd + dyd * dyd);
    }
    md_s *= 0.25; md_d *= 0.25;
    if (md_d < 1e-12) return false;
    double sc_s = md_s > 1e-8 ? (1.4142135623730951 / md_s) : 1.0;
    double sc_d = md_d > 1e-8 ? (1.4142135623730951 / md_d) : 1.0;

    double M[8][9];
    for (int i = 0; i < 4; ++i) {
        double x = (src_pts[i * 2 + 0] - cx_s) * sc_s;
        double y = (src_pts[i * 2 + 1] - cy_s) * sc_s;
        double u = (dst_pts[i * 2 + 0] - cx_d) * sc_d;
        double v = (dst_pts[i * 2 + 1] - cy_d) * sc_d;

        M[2 * i + 0][0] = x;   M[2 * i + 0][1] = y;   M[2 * i + 0][2] = 1.0;
        M[2 * i + 0][3] = 0.0; M[2 * i + 0][4] = 0.0; M[2 * i + 0][5] = 0.0;
        M[2 * i + 0][6] = -u * x; M[2 * i + 0][7] = -u * y; M[2 * i + 0][8] = u;

        M[2 * i + 1][0] = 0.0; M[2 * i + 1][1] = 0.0; M[2 * i + 1][2] = 0.0;
        M[2 * i + 1][3] = x;   M[2 * i + 1][4] = y;   M[2 * i + 1][5] = 1.0;
        M[2 * i + 1][6] = -v * x; M[2 * i + 1][7] = -v * y; M[2 * i + 1][8] = v;
    }

    for (int i = 0; i < 8; ++i) {
        int max_r = i;
        double max_val = fabs(M[i][i]);
        for (int r = i + 1; r < 8; ++r) {
            double v = fabs(M[r][i]);
            if (v > max_val) { max_val = v; max_r = r; }
        }
        if (max_val < 1e-12) return false;
        if (max_r != i) {
            for (int c = 0; c <= 8; ++c) {
                double tmp = M[i][c]; M[i][c] = M[max_r][c]; M[max_r][c] = tmp;
            }
        }
        double pivot = M[i][i];
        for (int c = i; c <= 8; ++c) M[i][c] /= pivot;
        for (int r = 0; r < 8; ++r) {
            if (r == i) continue;
            double factor = M[r][i];
            for (int c = i; c <= 8; ++c) M[r][c] -= factor * M[i][c];
        }
    }

    double Hn[3][3] = {
        {M[0][8], M[1][8], M[2][8]},
        {M[3][8], M[4][8], M[5][8]},
        {M[6][8], M[7][8], 1.0}
    };

    double inv_scd = 1.0 / sc_d;
    double Td_inv[3][3] = {
        {inv_scd, 0.0,     cx_d},
        {0.0,     inv_scd, cy_d},
        {0.0,     0.0,     1.0}
    };
    double Ts[3][3] = {
        {sc_s, 0.0,  -sc_s * cx_s},
        {0.0,  sc_s, -sc_s * cy_s},
        {0.0,  0.0,  1.0}
    };

    double tmp[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tmp[r][c] = Td_inv[r][0] * Hn[0][c] + Td_inv[r][1] * Hn[1][c] + Td_inv[r][2] * Hn[2][c];
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out_h.m[r][c] = tmp[r][0] * Ts[0][c] + tmp[r][1] * Ts[1][c] + tmp[r][2] * Ts[2][c];
        }
    }
    if (fabs(out_h.m[2][2]) > 1e-8) {
        double inv_h22 = 1.0 / out_h.m[2][2];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) out_h.m[r][c] *= inv_h22;
        }
    }
    return true;
}

// Per-image GPU buffer bundle (supports concurrent Stream A / Stream B in V3)
struct GpuImageBranch {
    int width{0};
    int height{0};
    uint8_t*       d_rgb{nullptr};
    float*         d_gray{nullptr};
    float*         d_temp1{nullptr};
    float*         d_blur{nullptr};
    // Stage 2 buffers
    float*         d_ix{nullptr};
    float*         d_iy{nullptr};
    float*         d_ixx{nullptr};
    float*         d_iyy{nullptr};
    float*         d_ixy{nullptr};
    float*         d_sxx{nullptr};
    float*         d_syy{nullptr};
    float*         d_sxy{nullptr};
    float3*        d_tensor3{nullptr};     // V2+ packed (Ixx, Iyy, Ixy)
    float3*        d_tensor3_tmp{nullptr}; // V2+ horizontal blurred tensor
    float*         d_resp{nullptr};
    float*         d_reduce_buf1{nullptr}; // Shared-memory tree reduction pass 1 output
    float*         d_reduce_buf2{nullptr}; // Shared-memory tree reduction pass 2 output
    float*         d_max_score{nullptr};   // Final reduced max Harris response (1 float)
    Keypoint*      d_candidates{nullptr};  // size MAX_CANDIDATES_GPU
    int*           d_cand_count{nullptr};
    Keypoint*      d_keypoints{nullptr};   // size MAX_KEYPOINTS_CFG
    Descriptor256* d_descriptors{nullptr}; // size MAX_KEYPOINTS_CFG
};

// Shared matching/homography/warp GPU buffer bundle
struct GpuSharedBuffers {
    float*      d_gauss_s1{nullptr};      // 5 floats (V1 global)
    float*      d_gauss_s2{nullptr};      // 5 floats (V1 global)
    BriefPair*  d_brief_pattern{nullptr}; // 256 pairs (V1 global)
    int*        d_best_b_for_a{nullptr};
    int*        d_dist1_for_a{nullptr};
    int*        d_dist2_for_a{nullptr};
    int*        d_best_a_for_b{nullptr};
    Match*      d_matches{nullptr};       // size MAX_MATCHES_GPU
    int*        d_match_count{nullptr};
    // Stage 5 RANSAC
    Homography* d_hyp_H{nullptr};         // size RANSAC_ITERS_CFG
    int*        d_hyp_inliers{nullptr};   // size RANSAC_ITERS_CFG (reduced via stride >>= 1)
    Homography* d_best_H{nullptr};
    int*        d_best_inliers{nullptr};
    bool*       d_inlier_mask{nullptr};   // size MAX_MATCHES_GPU
    // Stage 6 Warp & Blend
    double*     d_H_inv_f64{nullptr};     // 9 doubles (V1)
    float*      d_weight_a{nullptr};      // V1 intermediate
    float*      d_weight_b{nullptr};      // V1 intermediate
    float*      d_rgb_b_accum{nullptr};   // V1 intermediate
    uint8_t*    d_pano{nullptr};
    size_t      pano_capacity_bytes{0};
};

void allocate_gpu_branch(GpuImageBranch& b, int w, int h, bool need_v1_buffers, bool need_v2_buffers);
void free_gpu_branch(GpuImageBranch& b);

void allocate_gpu_shared(GpuSharedBuffers& s, size_t max_pano_pixels, bool need_v1_warp_buffers);
void free_gpu_shared(GpuSharedBuffers& s);

// Shared textbook helper routines defined in v1_basic.cu (reused by V2 & V3)
void gpu_reduce_max_f32(const float* d_in, int total, float* d_buf1, float* d_buf2, float* d_out_max, cudaStream_t stream = 0);
int  gpu_sort_and_select_topk_keypoints(const GpuImageBranch& b, cudaStream_t stream = 0);
int  gpu_sort_and_select_topk_from_host_count(const GpuImageBranch& b, int h_cand_count, cudaStream_t stream = 0);
int  gpu_compact_and_sort_matches(int count_a, GpuSharedBuffers& s, cudaStream_t stream = 0);
void gpu_reduce_best_ransac(const GpuSharedBuffers& s, Homography* out_H_host, int* out_inliers_host, cudaStream_t stream = 0);

// --- V1 Basic CUDA ---
void v1_stage1_preprocess(const GpuImageBranch& b, const float* d_gauss_s1, cudaStream_t stream = 0);
int  v1_stage2_keypoints(const GpuImageBranch& b, const float* d_gauss_s2, cudaStream_t stream = 0);
void v1_stage3_descriptors(const GpuImageBranch& b, int kp_count, const BriefPair* d_pattern, cudaStream_t stream = 0);
int  v1_stage4_matching(const GpuImageBranch& ba, int count_a, const GpuImageBranch& bb, int count_b, GpuSharedBuffers& s, cudaStream_t stream = 0);
void v1_stage5_ransac(const GpuImageBranch& ba, const GpuImageBranch& bb, int match_count, GpuSharedBuffers& s,
                      Homography* out_H_host, int* out_inliers_host, cudaStream_t stream = 0);
void v1_stage6_warp_blend(const GpuImageBranch& ba, const GpuImageBranch& bb, const CanvasBounds& cb,
                          const double h_H_inv[9], GpuSharedBuffers& s, cudaStream_t stream = 0);
void v1_compute_inlier_mask(const GpuImageBranch& ba, const GpuImageBranch& bb, int match_count,
                            const Homography& H_host, GpuSharedBuffers& s, cudaStream_t stream = 0);

// --- V2 Memory Hierarchy (__constant__, __shared__ Halo Tiling) & Basic Kernel Fusion ---
void v2_upload_constants(const float h_gauss_s1[5], const float h_gauss_s2[5], const BriefPair h_pattern[256]);
void v2_upload_homography_inv(const float h_H_inv_f32[9], cudaStream_t stream = 0);
void v2_stage1_preprocess(const GpuImageBranch& b, cudaStream_t stream = 0);
void v2_stage2_detect_and_nms(const GpuImageBranch& b, cudaStream_t stream = 0);
int  v2_stage2_keypoints(const GpuImageBranch& b, cudaStream_t stream = 0);
void v2_stage3_descriptors(const GpuImageBranch& b, int kp_count, cudaStream_t stream = 0);
int  v2_stage4_tiled_matching(const GpuImageBranch& ba, int count_a, const GpuImageBranch& bb, int count_b, GpuSharedBuffers& s, cudaStream_t stream = 0);
void v2_stage5_ransac_shmem(const GpuImageBranch& ba, const GpuImageBranch& bb, int match_count, GpuSharedBuffers& s,
                            Homography* out_H_host, int* out_inliers_host, cudaStream_t stream = 0);
void v2_stage6_fused_warp_blend(const GpuImageBranch& ba, const GpuImageBranch& bb,
                                const CanvasBounds& cb, const float h_H_inv_f32[9], GpuSharedBuffers& s, cudaStream_t stream = 0);

// --- V3 Pinned Memory (cudaMallocHost), Reusable Workspace & Dual CUDA Streams ---
bool run_v3_dual_stream_benchmark(
    const ImageRGB* img_a,
    const ImageRGB* img_b,
    const float h_gauss_s1[5],
    const float h_gauss_s2[5],
    const BriefPair* brief_pattern,
    int runs,
    bool extract_debug_artifacts,
    std::vector<PipelineTiming>& out_timings,
    PipelineArtifacts& out_artifacts
);

#endif // CUDA_COMMON_CUH
