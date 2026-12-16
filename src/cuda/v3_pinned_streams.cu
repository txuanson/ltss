#include "cuda_common.cuh"
#include "cuda_pipeline.h"

static void invert_homography_to_f32_v3(const Homography& H, float H_inv_f32[9]) {
    const double (*A)[3] = H.m;
    double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                 A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                 A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    double invdet = (fabs(det) > 1e-15) ? (1.0 / det) : 0.0;

    H_inv_f32[0] = (float)((A[1][1] * A[2][2] - A[1][2] * A[2][1]) * invdet);
    H_inv_f32[1] = (float)((A[0][2] * A[2][1] - A[0][1] * A[2][2]) * invdet);
    H_inv_f32[2] = (float)((A[0][1] * A[1][2] - A[0][2] * A[1][1]) * invdet);

    H_inv_f32[3] = (float)((A[1][2] * A[2][0] - A[1][0] * A[2][2]) * invdet);
    H_inv_f32[4] = (float)((A[0][0] * A[2][2] - A[0][2] * A[2][0]) * invdet);
    H_inv_f32[5] = (float)((A[0][2] * A[1][0] - A[0][0] * A[1][2]) * invdet);

    H_inv_f32[6] = (float)((A[1][0] * A[2][1] - A[1][1] * A[2][0]) * invdet);
    H_inv_f32[7] = (float)((A[0][1] * A[2][0] - A[0][0] * A[2][1]) * invdet);
    H_inv_f32[8] = (float)((A[0][0] * A[1][1] - A[0][1] * A[1][0]) * invdet);
}

static inline double interval_union_ms(float a0, float a1, float b0, float b1) {
    float da = std::max(0.0f, a1 - a0);
    float db = std::max(0.0f, b1 - b0);
    float ov = std::max(0.0f, std::min(a1, b1) - std::max(a0, b0));
    return (double)(da + db - ov);
}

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
) {
    size_t bytes_a = (size_t)img_a->width * img_a->height * 3;
    size_t bytes_b = (size_t)img_b->width * img_b->height * 3;
    size_t max_in_px = std::max((size_t)img_a->width * img_a->height, (size_t)img_b->width * img_b->height);
    size_t init_pano_px = max_in_px * 4ULL;

    // 1. Pre-allocate Pinned Host Memory (cudaMallocHost) outside timed runs
    uint8_t* h_pin_a = nullptr;
    uint8_t* h_pin_b = nullptr;
    uint8_t* h_pin_pano = nullptr;
    size_t   pin_pano_cap = init_pano_px * 3ULL;
    int*     h_pin_cand_a = nullptr;
    int*     h_pin_cand_b = nullptr;
    Homography* h_pin_H = nullptr;
    int*     h_pin_inliers = nullptr;

    CUDA_CHECK(cudaMallocHost((void**)&h_pin_a, bytes_a));
    CUDA_CHECK(cudaMallocHost((void**)&h_pin_b, bytes_b));
    CUDA_CHECK(cudaMallocHost((void**)&h_pin_pano, pin_pano_cap));
    CUDA_CHECK(cudaMallocHost((void**)&h_pin_cand_a, sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void**)&h_pin_cand_b, sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void**)&h_pin_H, sizeof(Homography)));
    CUDA_CHECK(cudaMallocHost((void**)&h_pin_inliers, sizeof(int)));

    memcpy(h_pin_a, img_a->data, bytes_a);
    memcpy(h_pin_b, img_b->data, bytes_b);

    // 2. Pre-allocate Reusable GPU Workspace & Upload Constants
    v2_upload_constants(h_gauss_s1, h_gauss_s2, brief_pattern);

    GpuImageBranch ba{}, bb{};
    GpuSharedBuffers sh{};
    allocate_gpu_branch(ba, img_a->width, img_a->height, false, true);
    allocate_gpu_branch(bb, img_b->width, img_b->height, false, true);
    allocate_gpu_shared(sh, init_pano_px, false);

    // 3. Create Dual CUDA Streams & CUDA Events
    cudaStream_t stream_a, stream_b;
    CUDA_CHECK(cudaStreamCreate(&stream_a));
    CUDA_CHECK(cudaStreamCreate(&stream_b));

    cudaEvent_t ev_e2e_start, ev_e2e_end;
    cudaEvent_t ev_a_h2d_end, ev_a_s1_end, ev_a_s2_end, ev_a_s3_end;
    cudaEvent_t ev_b_h2d_start, ev_b_h2d_end, ev_b_s1_end, ev_b_s2_end, ev_b_s3_end;
    cudaEvent_t ev_s4_start, ev_s4_end, ev_s5_end, ev_s6_end, ev_d2h_start;

    cudaEvent_t* all_evs[] = {
        &ev_e2e_start, &ev_e2e_end,
        &ev_a_h2d_end, &ev_a_s1_end, &ev_a_s2_end, &ev_a_s3_end,
        &ev_b_h2d_start, &ev_b_h2d_end, &ev_b_s1_end, &ev_b_s2_end, &ev_b_s3_end,
        &ev_s4_start, &ev_s4_end, &ev_s5_end, &ev_s6_end, &ev_d2h_start
    };
    for (auto* pev : all_evs) {
        CUDA_CHECK(cudaEventCreate(pev));
    }

    int last_kp_a = 0, last_kp_b = 0, last_mcount = 0, last_inliers = 0;
    Homography last_H{};
    bool last_h_ok = false;
    CanvasBounds last_cb{};

    auto execute_v3_iteration = [&](bool record_timing, PipelineTiming* out_rt) {
        CUDA_CHECK(cudaEventRecord(ev_e2e_start, stream_a));
        CUDA_CHECK(cudaStreamWaitEvent(stream_b, ev_e2e_start, 0));

        // Breadth-first enqueue across Stream A & Stream B so H2D(B) overlaps Compute(A)
        // and Stages 1-3 execute concurrently on both images
        CUDA_CHECK(cudaMemcpyAsync(ba.d_rgb, h_pin_a, bytes_a, cudaMemcpyHostToDevice, stream_a));
        CUDA_CHECK(cudaEventRecord(ev_a_h2d_end, stream_a));

        CUDA_CHECK(cudaEventRecord(ev_b_h2d_start, stream_b));
        CUDA_CHECK(cudaMemcpyAsync(bb.d_rgb, h_pin_b, bytes_b, cudaMemcpyHostToDevice, stream_b));
        CUDA_CHECK(cudaEventRecord(ev_b_h2d_end, stream_b));

        v2_stage1_preprocess(ba, stream_a);
        CUDA_CHECK(cudaEventRecord(ev_a_s1_end, stream_a));

        v2_stage1_preprocess(bb, stream_b);
        CUDA_CHECK(cudaEventRecord(ev_b_s1_end, stream_b));

        v2_stage2_detect_and_nms(ba, stream_a);
        CUDA_CHECK(cudaMemcpyAsync(h_pin_cand_a, ba.d_cand_count, sizeof(int), cudaMemcpyDeviceToHost, stream_a));

        v2_stage2_detect_and_nms(bb, stream_b);
        CUDA_CHECK(cudaMemcpyAsync(h_pin_cand_b, bb.d_cand_count, sizeof(int), cudaMemcpyDeviceToHost, stream_b));

        // Complete Top-K sort + Stage 3 ORB on Stream A
        CUDA_CHECK(cudaStreamSynchronize(stream_a));
        int kp_a = gpu_sort_and_select_topk_from_host_count(ba, *h_pin_cand_a, stream_a);
        CUDA_CHECK(cudaEventRecord(ev_a_s2_end, stream_a));
        v2_stage3_descriptors(ba, kp_a, stream_a);
        CUDA_CHECK(cudaEventRecord(ev_a_s3_end, stream_a));

        // Complete Top-K sort + Stage 3 ORB on Stream B
        CUDA_CHECK(cudaStreamSynchronize(stream_b));
        int kp_b = gpu_sort_and_select_topk_from_host_count(bb, *h_pin_cand_b, stream_b);
        CUDA_CHECK(cudaEventRecord(ev_b_s2_end, stream_b));
        v2_stage3_descriptors(bb, kp_b, stream_b);
        CUDA_CHECK(cudaEventRecord(ev_b_s3_end, stream_b));

        // Join Stream B into Stream A before Stage 4
        CUDA_CHECK(cudaStreamWaitEvent(stream_a, ev_b_s3_end, 0));
        CUDA_CHECK(cudaEventRecord(ev_s4_start, stream_a));

        int mcount = v2_stage4_tiled_matching(ba, kp_a, bb, kp_b, sh, stream_a);
        CUDA_CHECK(cudaEventRecord(ev_s4_end, stream_a));

        v2_stage5_ransac_shmem(ba, bb, mcount, sh, h_pin_H, h_pin_inliers, stream_a);
        CUDA_CHECK(cudaEventRecord(ev_s5_end, stream_a));

        bool h_ok = (*h_pin_inliers >= 4);
        CanvasBounds cb{};
        if (h_ok) {
            cb = compute_canvas_bounds(img_a, img_b, h_pin_H);
        } else {
            cb.valid = false;
        }

        if (h_ok && cb.valid) {
            size_t pano_bytes = (size_t)cb.width * (size_t)cb.height * 3ULL;
            if (pano_bytes > sh.pano_capacity_bytes) {
                CUDA_CHECK(cudaFree(sh.d_pano));
                sh.pano_capacity_bytes = pano_bytes;
                CUDA_CHECK(cudaMalloc((void**)&sh.d_pano, sh.pano_capacity_bytes));
            }
            if (pano_bytes > pin_pano_cap) {
                CUDA_CHECK(cudaFreeHost(h_pin_pano));
                pin_pano_cap = pano_bytes;
                CUDA_CHECK(cudaMallocHost((void**)&h_pin_pano, pin_pano_cap));
            }

            float h_H_inv_f32[9];
            invert_homography_to_f32_v3(*h_pin_H, h_H_inv_f32);
            v2_stage6_fused_warp_blend(ba, bb, cb, h_H_inv_f32, sh, stream_a);
            CUDA_CHECK(cudaEventRecord(ev_s6_end, stream_a));

            CUDA_CHECK(cudaEventRecord(ev_d2h_start, stream_a));
            CUDA_CHECK(cudaMemcpyAsync(h_pin_pano, sh.d_pano, pano_bytes, cudaMemcpyDeviceToHost, stream_a));
            CUDA_CHECK(cudaEventRecord(ev_e2e_end, stream_a));
        } else {
            CUDA_CHECK(cudaEventRecord(ev_s6_end, stream_a));
            CUDA_CHECK(cudaEventRecord(ev_d2h_start, stream_a));
            CUDA_CHECK(cudaEventRecord(ev_e2e_end, stream_a));
        }

        CUDA_CHECK(cudaEventSynchronize(ev_e2e_end));

        last_kp_a = kp_a;
        last_kp_b = kp_b;
        last_mcount = mcount;
        last_inliers = *h_pin_inliers;
        last_H = *h_pin_H;
        last_h_ok = h_ok;
        last_cb = cb;

        if (record_timing && out_rt) {
            auto ts = [&](cudaEvent_t ev) -> float {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev_e2e_start, ev));
                return ms;
            };

            float t_a_h2d_1 = ts(ev_a_h2d_end);
            float t_b_h2d_0 = ts(ev_b_h2d_start);
            float t_b_h2d_1 = ts(ev_b_h2d_end);

            float t_a_s1_1  = ts(ev_a_s1_end);
            float t_b_s1_1  = ts(ev_b_s1_end);

            float t_a_s2_1  = ts(ev_a_s2_end);
            float t_b_s2_1  = ts(ev_b_s2_end);

            float t_a_s3_1  = ts(ev_a_s3_end);
            float t_b_s3_1  = ts(ev_b_s3_end);

            float ms_s4 = 0.0f, ms_s5 = 0.0f, ms_s6 = 0.0f, ms_d2h = 0.0f, ms_e2e = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_s4, ev_s4_start, ev_s4_end));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s5, ev_s4_end, ev_s5_end));
            CUDA_CHECK(cudaEventElapsedTime(&ms_s6, ev_s5_end, ev_s6_end));
            CUDA_CHECK(cudaEventElapsedTime(&ms_d2h, ev_d2h_start, ev_e2e_end));
            CUDA_CHECK(cudaEventElapsedTime(&ms_e2e, ev_e2e_start, ev_e2e_end));

            PipelineTiming rt{};
            rt.t_h2d_ms    = interval_union_ms(0.0f, t_a_h2d_1, t_b_h2d_0, t_b_h2d_1);
            rt.t_stage1_ms = interval_union_ms(t_a_h2d_1, t_a_s1_1, t_b_h2d_1, t_b_s1_1);
            rt.t_stage2_ms = interval_union_ms(t_a_s1_1, t_a_s2_1, t_b_s1_1, t_b_s2_1);
            rt.t_stage3_ms = interval_union_ms(t_a_s2_1, t_a_s3_1, t_b_s2_1, t_b_s3_1);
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

    // 4. Untimed Warm-up Run (Section 4.2)
    execute_v3_iteration(false, nullptr);

    // 5. N Timed Runs
    out_timings.clear();
    out_timings.reserve(runs);
    for (int r = 0; r < runs; ++r) {
        PipelineTiming rt{};
        execute_v3_iteration(true, &rt);
        out_timings.push_back(rt);
    }

    // 6. Populate artifacts outside timed region
    free_pipeline_artifacts(&out_artifacts);
    out_artifacts.inliers = last_inliers;
    out_artifacts.H = last_H;
    out_artifacts.homography_ok = last_h_ok;
    out_artifacts.cb = last_cb;

    if (last_h_ok && last_cb.valid) {
        out_artifacts.panorama = create_image_rgb(last_cb.width, last_cb.height, 3);
        size_t pano_bytes = (size_t)last_cb.width * (size_t)last_cb.height * 3ULL;
        memcpy(out_artifacts.panorama.data, h_pin_pano, pano_bytes);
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
                v1_compute_inlier_mask(ba, bb, last_mcount, last_H, sh, stream_a);
                CUDA_CHECK(cudaStreamSynchronize(stream_a));
                CUDA_CHECK(cudaMemcpy(out_artifacts.inlier_mask, sh.d_inlier_mask, last_mcount * sizeof(bool), cudaMemcpyDeviceToHost));
            }
        }
    }

    // 7. Cleanup
    for (auto* pev : all_evs) {
        CUDA_CHECK(cudaEventDestroy(*pev));
    }
    CUDA_CHECK(cudaStreamDestroy(stream_a));
    CUDA_CHECK(cudaStreamDestroy(stream_b));

    free_gpu_branch(ba);
    free_gpu_branch(bb);
    free_gpu_shared(sh);

    CUDA_CHECK(cudaFreeHost(h_pin_a));
    CUDA_CHECK(cudaFreeHost(h_pin_b));
    CUDA_CHECK(cudaFreeHost(h_pin_pano));
    CUDA_CHECK(cudaFreeHost(h_pin_cand_a));
    CUDA_CHECK(cudaFreeHost(h_pin_cand_b));
    CUDA_CHECK(cudaFreeHost(h_pin_H));
    CUDA_CHECK(cudaFreeHost(h_pin_inliers));

    return true;
}
