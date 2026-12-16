#include "cuda_common.cuh"
#include "cuda_pipeline.h"

std::string query_cuda_device_name() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        return "No CUDA GPU detected";
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return "Unknown CUDA GPU";
    }
    return std::string(prop.name);
}

bool is_cuda_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

void allocate_gpu_branch(GpuImageBranch& b, int w, int h, bool need_v1_buffers, bool need_v2_buffers) {
    b.width = w;
    b.height = h;
    size_t total = (size_t)w * (size_t)h;
    int blocks1 = (int)((total + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE);
    int blocks2 = std::max(1, (blocks1 + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE);

    CUDA_CHECK(cudaMalloc((void**)&b.d_rgb, total * 3 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_temp1, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_blur, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_resp, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_reduce_buf1, (size_t)blocks1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_reduce_buf2, (size_t)blocks2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_max_score, sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_candidates, MAX_CANDIDATES_GPU * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_cand_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_keypoints, MAX_KEYPOINTS_CFG * sizeof(Keypoint)));
    CUDA_CHECK(cudaMalloc((void**)&b.d_descriptors, MAX_KEYPOINTS_CFG * sizeof(Descriptor256)));

    if (need_v1_buffers) {
        CUDA_CHECK(cudaMalloc((void**)&b.d_gray, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_ix, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_iy, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_ixx, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_iyy, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_ixy, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_sxx, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_syy, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_sxy, total * sizeof(float)));
    }
    if (need_v2_buffers) {
        CUDA_CHECK(cudaMalloc((void**)&b.d_tensor3, total * sizeof(float3)));
        CUDA_CHECK(cudaMalloc((void**)&b.d_tensor3_tmp, total * sizeof(float3)));
    }
}

void free_gpu_branch(GpuImageBranch& b) {
    auto safe_free = [](void* p) { if (p) CUDA_CHECK(cudaFree(p)); };
    safe_free(b.d_rgb);
    safe_free(b.d_gray);
    safe_free(b.d_temp1);
    safe_free(b.d_blur);
    safe_free(b.d_ix);
    safe_free(b.d_iy);
    safe_free(b.d_ixx);
    safe_free(b.d_iyy);
    safe_free(b.d_ixy);
    safe_free(b.d_sxx);
    safe_free(b.d_syy);
    safe_free(b.d_sxy);
    safe_free(b.d_tensor3);
    safe_free(b.d_tensor3_tmp);
    safe_free(b.d_resp);
    safe_free(b.d_reduce_buf1);
    safe_free(b.d_reduce_buf2);
    safe_free(b.d_max_score);
    safe_free(b.d_candidates);
    safe_free(b.d_cand_count);
    safe_free(b.d_keypoints);
    safe_free(b.d_descriptors);
    b = GpuImageBranch{};
}

void allocate_gpu_shared(GpuSharedBuffers& s, size_t max_pano_pixels, bool need_v1_warp_buffers) {
    CUDA_CHECK(cudaMalloc((void**)&s.d_gauss_s1, 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_gauss_s2, 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_brief_pattern, 256 * sizeof(BriefPair)));

    CUDA_CHECK(cudaMalloc((void**)&s.d_best_b_for_a, MAX_KEYPOINTS_CFG * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_dist1_for_a, MAX_KEYPOINTS_CFG * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_dist2_for_a, MAX_KEYPOINTS_CFG * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_best_a_for_b, MAX_KEYPOINTS_CFG * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_matches, MAX_MATCHES_GPU * sizeof(Match)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_match_count, sizeof(int)));

    CUDA_CHECK(cudaMalloc((void**)&s.d_hyp_H, RANSAC_ITERS_CFG * sizeof(Homography)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_hyp_inliers, RANSAC_ITERS_CFG * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_best_H, sizeof(Homography)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_best_inliers, sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&s.d_inlier_mask, MAX_MATCHES_GPU * sizeof(bool)));

    if (need_v1_warp_buffers) {
        CUDA_CHECK(cudaMalloc((void**)&s.d_H_inv_f64, 9 * sizeof(double)));
        CUDA_CHECK(cudaMalloc((void**)&s.d_weight_a, max_pano_pixels * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&s.d_weight_b, max_pano_pixels * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&s.d_rgb_b_accum, max_pano_pixels * 3ULL * sizeof(float)));
    }

    s.pano_capacity_bytes = max_pano_pixels * 3ULL;
    CUDA_CHECK(cudaMalloc((void**)&s.d_pano, s.pano_capacity_bytes));
}

void free_gpu_shared(GpuSharedBuffers& s) {
    auto safe_free = [](void* p) { if (p) CUDA_CHECK(cudaFree(p)); };
    safe_free(s.d_gauss_s1);
    safe_free(s.d_gauss_s2);
    safe_free(s.d_brief_pattern);
    safe_free(s.d_best_b_for_a);
    safe_free(s.d_dist1_for_a);
    safe_free(s.d_dist2_for_a);
    safe_free(s.d_best_a_for_b);
    safe_free(s.d_matches);
    safe_free(s.d_match_count);
    safe_free(s.d_hyp_H);
    safe_free(s.d_hyp_inliers);
    safe_free(s.d_best_H);
    safe_free(s.d_best_inliers);
    safe_free(s.d_inlier_mask);
    safe_free(s.d_H_inv_f64);
    safe_free(s.d_weight_a);
    safe_free(s.d_weight_b);
    safe_free(s.d_rgb_b_accum);
    safe_free(s.d_pano);
    s = GpuSharedBuffers{};
}

static void invert_homography_both(const Homography& H, double H_inv_f64[9], float H_inv_f32[9]) {
    const double (*A)[3] = H.m;
    double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                 A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                 A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    double invdet = (fabs(det) > 1e-15) ? (1.0 / det) : 0.0;

    H_inv_f64[0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) * invdet;
    H_inv_f64[1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * invdet;
    H_inv_f64[2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * invdet;

    H_inv_f64[3] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) * invdet;
    H_inv_f64[4] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * invdet;
    H_inv_f64[5] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * invdet;

    H_inv_f64[6] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) * invdet;
    H_inv_f64[7] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * invdet;
    H_inv_f64[8] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * invdet;

    for (int i = 0; i < 9; ++i) H_inv_f32[i] = (float)H_inv_f64[i];
}

bool run_cuda_pipeline_benchmark(
    int version,
    const ImageRGB* img_a,
    const ImageRGB* img_b,
    const BriefPair* brief_pattern,
    int runs,
    bool extract_debug_artifacts,
    std::vector<PipelineTiming>& out_timings,
    PipelineArtifacts& out_artifacts
) {
    CUDA_CHECK(cudaFree(0)); // Initialize CUDA context outside benchmark

    float* k_s1 = make_gaussian_kernel_1d(5, 1.4f);
    float* k_s2 = make_gaussian_kernel_1d(5, 1.5f);

    if (version == 3) {
        bool ok = run_v3_dual_stream_benchmark(
            img_a, img_b, k_s1, k_s2, brief_pattern, runs, extract_debug_artifacts, out_timings, out_artifacts
        );
        free(k_s1);
        free(k_s2);
        return ok;
    }

    // V1 (Basic CUDA) & V2 (Memory Hierarchy + Basic Kernel Fusion) on default stream with pageable host memory
    bool is_v1 = (version == 1);
    size_t bytes_a = (size_t)img_a->width * img_a->height * 3ULL;
    size_t bytes_b = (size_t)img_b->width * img_b->height * 3ULL;
    size_t max_in_px = std::max((size_t)img_a->width * img_a->height, (size_t)img_b->width * img_b->height);
    size_t init_pano_px = max_in_px * 4ULL;

    GpuImageBranch ba{}, bb{};
    GpuSharedBuffers sh{};
    allocate_gpu_branch(ba, img_a->width, img_a->height, is_v1, !is_v1);
    allocate_gpu_branch(bb, img_b->width, img_b->height, is_v1, !is_v1);
    allocate_gpu_shared(sh, init_pano_px, is_v1);

    if (is_v1) {
        CUDA_CHECK(cudaMemcpy(sh.d_gauss_s1, k_s1, 5 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(sh.d_gauss_s2, k_s2, 5 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(sh.d_brief_pattern, brief_pattern, 256 * sizeof(BriefPair), cudaMemcpyHostToDevice));
    } else {
        v2_upload_constants(k_s1, k_s2, brief_pattern);
    }

    // Pageable host buffer for D2H panorama transfer in V1 & V2
    size_t host_pano_cap = init_pano_px * 3ULL;
    uint8_t* h_pageable_pano = (uint8_t*)malloc(host_pano_cap);

    cudaEvent_t ev_start, ev_h2d, ev_s1, ev_s2, ev_s3, ev_s4, ev_s5, ev_s6, ev_d2h;
    cudaEvent_t* evs[] = {&ev_start, &ev_h2d, &ev_s1, &ev_s2, &ev_s3, &ev_s4, &ev_s5, &ev_s6, &ev_d2h};
    for (auto* p : evs) CUDA_CHECK(cudaEventCreate(p));

    int last_kp_a = 0, last_kp_b = 0, last_mcount = 0, last_inliers = 0;
    Homography last_H{};
    bool last_h_ok = false;
    CanvasBounds last_cb{};

    auto execute_single_stream_iter = [&](bool record_timing, PipelineTiming* out_rt) {
        CUDA_CHECK(cudaEventRecord(ev_start, 0));

        // H2D (pageable host memory)
        CUDA_CHECK(cudaMemcpyAsync(ba.d_rgb, img_a->data, bytes_a, cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(bb.d_rgb, img_b->data, bytes_b, cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaEventRecord(ev_h2d, 0));

        // Stage 1: Preprocessing
        if (is_v1) {
            v1_stage1_preprocess(ba, sh.d_gauss_s1, 0);
            v1_stage1_preprocess(bb, sh.d_gauss_s1, 0);
        } else {
            v2_stage1_preprocess(ba, 0);
            v2_stage1_preprocess(bb, 0);
        }
        CUDA_CHECK(cudaEventRecord(ev_s1, 0));

        // Stage 2: Keypoint Detection
        int kp_a = 0, kp_b = 0;
        if (is_v1) {
            kp_a = v1_stage2_keypoints(ba, sh.d_gauss_s2, 0);
            kp_b = v1_stage2_keypoints(bb, sh.d_gauss_s2, 0);
        } else {
            kp_a = v2_stage2_keypoints(ba, 0);
            kp_b = v2_stage2_keypoints(bb, 0);
        }
        CUDA_CHECK(cudaEventRecord(ev_s2, 0));

        // Stage 3: Description (ORB)
        if (is_v1) {
            v1_stage3_descriptors(ba, kp_a, sh.d_brief_pattern, 0);
            v1_stage3_descriptors(bb, kp_b, sh.d_brief_pattern, 0);
        } else {
            v2_stage3_descriptors(ba, kp_a, 0);
            v2_stage3_descriptors(bb, kp_b, 0);
        }
        CUDA_CHECK(cudaEventRecord(ev_s3, 0));

        // Stage 4: Matching
        int mcount = is_v1
            ? v1_stage4_matching(ba, kp_a, bb, kp_b, sh, 0)
            : v2_stage4_tiled_matching(ba, kp_a, bb, kp_b, sh, 0);
        CUDA_CHECK(cudaEventRecord(ev_s4, 0));

        // Stage 5: Homography (RANSAC)
        Homography H_cur{};
        int inliers_cur = 0;
        if (is_v1) {
            v1_stage5_ransac(ba, bb, mcount, sh, &H_cur, &inliers_cur, 0);
        } else {
            v2_stage5_ransac_shmem(ba, bb, mcount, sh, &H_cur, &inliers_cur, 0);
        }
        CUDA_CHECK(cudaEventRecord(ev_s5, 0));

        // Stage 6: Warping & Blending
        bool h_ok = (inliers_cur >= 4);
        CanvasBounds cb{};
        if (h_ok) {
            cb = compute_canvas_bounds(img_a, img_b, &H_cur);
        } else {
            cb.valid = false;
        }

        if (h_ok && cb.valid) {
            size_t canvas_px = (size_t)cb.width * (size_t)cb.height;
            size_t pano_bytes = canvas_px * 3ULL;
            if (pano_bytes > sh.pano_capacity_bytes) {
                CUDA_CHECK(cudaFree(sh.d_pano));
                sh.pano_capacity_bytes = pano_bytes;
                CUDA_CHECK(cudaMalloc((void**)&sh.d_pano, pano_bytes));
                if (is_v1) {
                    CUDA_CHECK(cudaFree(sh.d_weight_a));
                    CUDA_CHECK(cudaFree(sh.d_weight_b));
                    CUDA_CHECK(cudaFree(sh.d_rgb_b_accum));
                    CUDA_CHECK(cudaMalloc((void**)&sh.d_weight_a, canvas_px * sizeof(float)));
                    CUDA_CHECK(cudaMalloc((void**)&sh.d_weight_b, canvas_px * sizeof(float)));
                    CUDA_CHECK(cudaMalloc((void**)&sh.d_rgb_b_accum, canvas_px * 3ULL * sizeof(float)));
                }
            }
            if (pano_bytes > host_pano_cap) {
                free(h_pageable_pano);
                host_pano_cap = pano_bytes;
                h_pageable_pano = (uint8_t*)malloc(host_pano_cap);
            }

            double h_H_inv_f64[9];
            float  h_H_inv_f32[9];
            invert_homography_both(H_cur, h_H_inv_f64, h_H_inv_f32);

            if (is_v1) {
                v1_stage6_warp_blend(ba, bb, cb, h_H_inv_f64, sh, 0);
            } else {
                v2_stage6_fused_warp_blend(ba, bb, cb, h_H_inv_f32, sh, 0);
            }
            CUDA_CHECK(cudaEventRecord(ev_s6, 0));

            CUDA_CHECK(cudaMemcpyAsync(h_pageable_pano, sh.d_pano, pano_bytes, cudaMemcpyDeviceToHost, 0));
            CUDA_CHECK(cudaEventRecord(ev_d2h, 0));
        } else {
            CUDA_CHECK(cudaEventRecord(ev_s6, 0));
            CUDA_CHECK(cudaEventRecord(ev_d2h, 0));
        }

        CUDA_CHECK(cudaEventSynchronize(ev_d2h));

        last_kp_a = kp_a;
        last_kp_b = kp_b;
        last_mcount = mcount;
        last_inliers = inliers_cur;
        last_H = H_cur;
        last_h_ok = h_ok;
        last_cb = cb;

        if (record_timing && out_rt) {
            float ms_h2d = 0, ms_s1 = 0, ms_s2 = 0, ms_s3 = 0, ms_s4 = 0, ms_s5 = 0, ms_s6 = 0, ms_d2h = 0, ms_e2e = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms_h2d, ev_start, ev_h2d));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s1,  ev_h2d,   ev_s1));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s2,  ev_s1,    ev_s2));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s3,  ev_s2,    ev_s3));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s4,  ev_s3,    ev_s4));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s5,  ev_s4,    ev_s5));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s6,  ev_s5,    ev_s6));
            CUDA_CHECK(cudaEventElapsedTime(&ms_d2h, ev_s6,    ev_d2h));
            CUDA_CHECK(cudaEventElapsedTime(&ms_e2e, ev_start, ev_d2h));

            PipelineTiming rt{};
            rt.t_h2d_ms    = (double)ms_h2d;
            rt.t_stage1_ms = (double)ms_s1;
            rt.t_stage2_ms = (double)ms_s2;
            rt.t_stage3_ms = (double)ms_s3;
            rt.t_stage4_ms = (double)ms_s4;
            rt.t_stage5_ms = (double)ms_s5;
            rt.t_stage6_ms = (double)ms_s6;
            rt.t_d2h_ms    = (double)ms_d2h;
            rt.t_transfer_ms = rt.t_h2d_ms + rt.t_d2h_ms;
            rt.t_kernel_total_ms = rt.t_stage1_ms + rt.t_stage2_ms + rt.t_stage3_ms +
                                   rt.t_stage4_ms + rt.t_stage5_ms + rt.t_stage6_ms;
            rt.t_e2e_ms    = (double)ms_e2e;
            *out_rt = rt;
        }
    };

    // 1 Untimed Warm-up Run
    execute_single_stream_iter(false, nullptr);

    // N Timed Runs
    out_timings.clear();
    out_timings.reserve(runs);
    for (int r = 0; r < runs; ++r) {
        PipelineTiming rt{};
        execute_single_stream_iter(true, &rt);
        out_timings.push_back(rt);
    }

    // Extract artifacts outside timed loop
    free_pipeline_artifacts(&out_artifacts);
    out_artifacts.inliers = last_inliers;
    out_artifacts.H = last_H;
    out_artifacts.homography_ok = last_h_ok;
    out_artifacts.cb = last_cb;

    if (last_h_ok && last_cb.valid) {
        out_artifacts.panorama = create_image_rgb(last_cb.width, last_cb.height, 3);
        memcpy(out_artifacts.panorama.data, h_pageable_pano, (size_t)last_cb.width * last_cb.height * 3ULL);
    } else {
        out_artifacts.panorama = create_side_by_side_fallback(img_a, img_b);
    }

    out_artifacts.kp_a = create_keypoint_list(std::max(1, last_kp_a));
    out_artifacts.kp_a.count = last_kp_a;
    if (last_kp_a > 0) {
        CUDA_CHECK(cudaMemcpy(out_artifacts.kp_a.points, ba.d_keypoints, last_kp_a * sizeof(Keypoint), cudaMemcpyDeviceToHost));
    }

    out_artifacts.kp_b = create_keypoint_list(std::max(1, last_kp_b));
    out_artifacts.kp_b.count = last_kp_b;
    if (last_kp_b > 0) {
        CUDA_CHECK(cudaMemcpy(out_artifacts.kp_b.points, bb.d_keypoints, last_kp_b * sizeof(Keypoint), cudaMemcpyDeviceToHost));
    }

    out_artifacts.matches = create_match_list(std::max(1, last_mcount));
    out_artifacts.matches.count = last_mcount;
    if (last_mcount > 0) {
        CUDA_CHECK(cudaMemcpy(out_artifacts.matches.matches, sh.d_matches, last_mcount * sizeof(Match), cudaMemcpyDeviceToHost));
    }

    if (extract_debug_artifacts) {
        out_artifacts.blur_a = create_image_gray(ba.width, ba.height);
        out_artifacts.blur_b = create_image_gray(bb.width, bb.height);
        out_artifacts.resp_a = create_image_gray(ba.width, ba.height);
        out_artifacts.resp_b = create_image_gray(bb.width, bb.height);
        CUDA_CHECK(cudaMemcpy(out_artifacts.blur_a.data, ba.d_blur, (size_t)ba.width * ba.height * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_artifacts.blur_b.data, bb.d_blur, (size_t)bb.width * bb.height * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_artifacts.resp_a.data, ba.d_resp, (size_t)ba.width * ba.height * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_artifacts.resp_b.data, bb.d_resp, (size_t)bb.width * bb.height * sizeof(float), cudaMemcpyDeviceToHost));

        if (last_mcount > 0) {
            out_artifacts.inlier_mask = (bool*)calloc(last_mcount, sizeof(bool));
            if (last_h_ok) {
                v1_compute_inlier_mask(ba, bb, last_mcount, last_H, sh, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(out_artifacts.inlier_mask, sh.d_inlier_mask, last_mcount * sizeof(bool), cudaMemcpyDeviceToHost));
            }
        }
    }

    for (auto* p : evs) CUDA_CHECK(cudaEventDestroy(*p));
    free(h_pageable_pano);
    free_gpu_branch(ba);
    free_gpu_branch(bb);
    free_gpu_shared(sh);
    free(k_s1);
    free(k_s2);
    return true;
}
