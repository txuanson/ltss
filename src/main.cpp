#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb_image.h"
#include "third_party/stb_image_write.h"

extern "C" {
#include "common.h"
#include "stages/s1_preprocess.h"
#include "stages/s2_keypoints.h"
#include "stages/s3_descriptors.h"
#include "stages/s4_matching.h"
#include "stages/s5_homography.h"
#include "stages/s6_warp_blend.h"
}

#include "cuda/cuda_pipeline.h"

#include <chrono>
#include <vector>
#include <string>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <sys/stat.h>

#if defined(_WIN32)
#include <direct.h>
#define MKDIR(d) _mkdir(d)
#else
#define MKDIR(d) mkdir(d, 0755)
#endif

static void ensure_dir(const char* dir) {
    MKDIR(dir);
}

void free_pipeline_artifacts(PipelineArtifacts* art) {
    if (!art) return;
    free_image_rgb(&art->panorama);
    free_keypoint_list(&art->kp_a);
    free_keypoint_list(&art->kp_b);
    free_match_list(&art->matches);
    if (art->inlier_mask) {
        free(art->inlier_mask);
        art->inlier_mask = nullptr;
    }
    free_image_gray(&art->blur_a);
    free_image_gray(&art->blur_b);
    free_image_gray(&art->resp_a);
    free_image_gray(&art->resp_b);
}

#ifdef CPU_ONLY
std::string query_cuda_device_name() {
    return "CPU_ONLY Build (No CUDA Toolkit linked)";
}
bool is_cuda_available() {
    return false;
}
bool run_cuda_pipeline_benchmark(
    int version,
    const ImageRGB*,
    const ImageRGB*,
    const BriefPair*,
    int,
    bool,
    std::vector<PipelineTiming>&,
    PipelineArtifacts&
) {
    std::cerr << "Error: Binary was compiled with -DCPU_ONLY; CUDA version V" << version
              << " requires compiling with nvcc (run `make` on a CUDA-enabled machine / Google Colab).\n";
    return false;
}
#endif

static ImageRGB load_image(const char* filepath) {
    int w, h, channels;
    uint8_t* data = stbi_load(filepath, &w, &h, &channels, 3);
    if (!data) {
        std::cerr << "Error: Could not load image from " << filepath << std::endl;
        exit(1);
    }
    ImageRGB img;
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.data = data;
    return img;
}

static std::string version_title(int v) {
    switch (v) {
        case 0: return "V0 Sequential (Single-Thread C/C++ Reference)";
        case 1: return "V1 Basic CUDA (Global-Memory 6-Stage GPU Baseline)";
        case 2: return "V2 Optimized CUDA (Constant/Shared Memory Tiling & Kernel Fusion)";
        case 3: return "V3 Optimized CUDA (Pinned Host Memory & Dual CUDA Streams)";
        default: return "Unknown Version";
    }
}

// Execute V0 Sequential once; disk I/O is completely excluded from timing.
static void execute_v0_once(
    const ImageRGB* img_a,
    const ImageRGB* img_b,
    const BriefPair* pattern,
    const char* blur_method,
    const char* detector,
    const char* interp,
    const char* blend,
    bool keep_artifacts,
    bool keep_debug_images,
    PipelineTiming* out_timing,
    PipelineArtifacts* out_art
) {
    PipelineTiming rt{};
    auto t_e2e_start = std::chrono::high_resolution_clock::now();

    // Stage 1: Preprocessing
    auto t1_start = std::chrono::high_resolution_clock::now();
    ImageGray blur_a = run_stage1_preprocess(img_a, blur_method, 5, 1.4f);
    ImageGray blur_b = run_stage1_preprocess(img_b, blur_method, 5, 1.4f);
    auto t1_end = std::chrono::high_resolution_clock::now();
    rt.t_stage1_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();

    // Stage 2: Keypoint Detection
    auto t2_start = std::chrono::high_resolution_clock::now();
    ImageGray resp_a = {0, 0, nullptr}, resp_b = {0, 0, nullptr};
    KeypointList kp_a = run_stage2_keypoints(&blur_a, detector, 1500, (keep_artifacts && keep_debug_images) ? &resp_a : nullptr);
    KeypointList kp_b = run_stage2_keypoints(&blur_b, detector, 1500, (keep_artifacts && keep_debug_images) ? &resp_b : nullptr);
    auto t2_end = std::chrono::high_resolution_clock::now();
    rt.t_stage2_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();

    // Stage 3: Description (ORB)
    auto t3_start = std::chrono::high_resolution_clock::now();
    compute_ic_orientations(&blur_a, &kp_a, 15);
    compute_ic_orientations(&blur_b, &kp_b, 15);
    Descriptor256* desc_a = extract_binary_descriptors(&blur_a, &kp_a, pattern, 256, true);
    Descriptor256* desc_b = extract_binary_descriptors(&blur_b, &kp_b, pattern, 256, true);
    auto t3_end = std::chrono::high_resolution_clock::now();
    rt.t_stage3_ms = std::chrono::duration<double, std::milli>(t3_end - t3_start).count();

    // Stage 4: Matching
    auto t4_start = std::chrono::high_resolution_clock::now();
    MatchList matches = match_descriptors_hamming(desc_a, kp_a.count, desc_b, kp_b.count, 0.75f, true);
    auto t4_end = std::chrono::high_resolution_clock::now();
    rt.t_stage4_ms = std::chrono::duration<double, std::milli>(t4_end - t4_start).count();

    // Stage 5: Homography (RANSAC)
    auto t5_start = std::chrono::high_resolution_clock::now();
    Homography H{};
    bool* inlier_mask = matches.count > 0 ? (bool*)calloc(matches.count, sizeof(bool)) : nullptr;
    int inlier_cnt = 0;
    bool h_ok = estimate_homography_ransac(&kp_a, &kp_b, &matches, 2000, 3.5f, &H, inlier_mask, &inlier_cnt);
    auto t5_end = std::chrono::high_resolution_clock::now();
    rt.t_stage5_ms = std::chrono::duration<double, std::milli>(t5_end - t5_start).count();

    // Stage 6: Warping & Blending
    auto t6_start = std::chrono::high_resolution_clock::now();
    CanvasBounds cb{};
    ImageRGB pano{0, 0, 0, nullptr};
    if (h_ok) {
        cb = compute_canvas_bounds(img_a, img_b, &H);
        pano = run_stage6_warp_blend(img_a, img_b, &H, interp, blend);
    } else {
        cb.valid = false;
        pano = create_side_by_side_fallback(img_a, img_b);
    }
    auto t6_end = std::chrono::high_resolution_clock::now();
    rt.t_stage6_ms = std::chrono::duration<double, std::milli>(t6_end - t6_start).count();

    auto t_e2e_end = std::chrono::high_resolution_clock::now();
    rt.t_h2d_ms = 0.0;
    rt.t_d2h_ms = 0.0;
    rt.t_transfer_ms = 0.0;
    rt.t_kernel_total_ms = rt.t_stage1_ms + rt.t_stage2_ms + rt.t_stage3_ms +
                           rt.t_stage4_ms + rt.t_stage5_ms + rt.t_stage6_ms;
    rt.t_e2e_ms = std::chrono::duration<double, std::milli>(t_e2e_end - t_e2e_start).count();

    free(desc_a);
    free(desc_b);

    if (out_timing) {
        *out_timing = rt;
    }

    if (keep_artifacts && out_art) {
        free_pipeline_artifacts(out_art);
        out_art->panorama = pano;
        out_art->kp_a = kp_a;
        out_art->kp_b = kp_b;
        out_art->matches = matches;
        out_art->inlier_mask = inlier_mask;
        out_art->inliers = inlier_cnt;
        out_art->H = H;
        out_art->homography_ok = h_ok;
        out_art->cb = cb;
        if (keep_debug_images) {
            out_art->blur_a = blur_a;
            out_art->blur_b = blur_b;
            out_art->resp_a = resp_a;
            out_art->resp_b = resp_b;
        } else {
            free_image_gray(&blur_a);
            free_image_gray(&blur_b);
        }
    } else {
        free_image_rgb(&pano);
        free_keypoint_list(&kp_a);
        free_keypoint_list(&kp_b);
        free_match_list(&matches);
        if (inlier_mask) free(inlier_mask);
        free_image_gray(&blur_a);
        free_image_gray(&blur_b);
        free_image_gray(&resp_a);
        free_image_gray(&resp_b);
    }
}

static double count_kp_spatial_matches(const KeypointList* test_kps, const KeypointList* ref_kps, float tol_px) {
    if (test_kps->count == 0 || ref_kps->count == 0) return 0.0;
    const float tol2 = tol_px * tol_px;
    int hit = 0;
    for (int i = 0; i < test_kps->count; ++i) {
        float tx = test_kps->points[i].x;
        float ty = test_kps->points[i].y;
        for (int j = 0; j < ref_kps->count; ++j) {
            float dx = tx - ref_kps->points[j].x;
            float dy = ty - ref_kps->points[j].y;
            if (dx * dx + dy * dy <= tol2) {
                hit++;
                break;
            }
        }
    }
    return (double)hit;
}

static VerificationMetrics evaluate_verification_against_v0(
    const ImageRGB* img_b,
    const PipelineArtifacts& ref,
    const PipelineArtifacts& cur
) {
    VerificationMetrics vm{};
    vm.verified = true;
    vm.ref_kps_a = ref.kp_a.count;
    vm.ref_kps_b = ref.kp_b.count;
    vm.ref_matches = ref.matches.count;
    vm.ref_inliers = ref.inliers;

    int denom_kps = std::max(1, ref.kp_a.count + ref.kp_b.count);
    double hits = count_kp_spatial_matches(&cur.kp_a, &ref.kp_a, 1.5f) +
                  count_kp_spatial_matches(&cur.kp_b, &ref.kp_b, 1.5f);
    vm.kp_overlap_pct = (hits / (double)denom_kps) * 100.0;

    // 4-corner projection error of Image B
    if (ref.homography_ok && cur.homography_ok) {
        double wb = (double)img_b->width;
        double hb = (double)img_b->height;
        double corners[4][2] = {{0.0, 0.0}, {wb - 1.0, 0.0}, {wb - 1.0, hb - 1.0}, {0.0, hb - 1.0}};
        double err_sum = 0.0;
        for (int c = 0; c < 4; ++c) {
            double bx = corners[c][0], by = corners[c][1];
            double dr = ref.H.m[2][0] * bx + ref.H.m[2][1] * by + ref.H.m[2][2];
            double dc = cur.H.m[2][0] * bx + cur.H.m[2][1] * by + cur.H.m[2][2];
            if (std::fabs(dr) > 1e-8 && std::fabs(dc) > 1e-8) {
                double rx = (ref.H.m[0][0] * bx + ref.H.m[0][1] * by + ref.H.m[0][2]) / dr;
                double ry = (ref.H.m[1][0] * bx + ref.H.m[1][1] * by + ref.H.m[1][2]) / dr;
                double cx = (cur.H.m[0][0] * bx + cur.H.m[0][1] * by + cur.H.m[0][2]) / dc;
                double cy = (cur.H.m[1][0] * bx + cur.H.m[1][1] * by + cur.H.m[1][2]) / dc;
                err_sum += std::hypot(rx - cx, ry - cy);
            }
        }
        vm.corner_reproj_err_px = err_sum / 4.0;
    } else {
        vm.corner_reproj_err_px = (ref.homography_ok == cur.homography_ok) ? 0.0 : 9999.0;
    }

    // World-aligned panorama MAE and PSNR
    double abs_sum = 0.0;
    double sq_sum = 0.0;
    long long n_vals = 0;

    if (ref.cb.valid && cur.cb.valid && ref.panorama.data && cur.panorama.data) {
        int wx0 = std::max(ref.cb.x_min, cur.cb.x_min);
        int wy0 = std::max(ref.cb.y_min, cur.cb.y_min);
        int wx1 = std::min(ref.cb.x_max, cur.cb.x_max);
        int wy1 = std::min(ref.cb.y_max, cur.cb.y_max);

        for (int wy = wy0; wy <= wy1; ++wy) {
            int ry = wy - ref.cb.y_min;
            int cy = wy - cur.cb.y_min;
            if (ry < 0 || ry >= ref.panorama.height || cy < 0 || cy >= cur.panorama.height) continue;
            for (int wx = wx0; wx <= wx1; ++wx) {
                int rx = wx - ref.cb.x_min;
                int cx = wx - cur.cb.x_min;
                if (rx < 0 || rx >= ref.panorama.width || cx < 0 || cx >= cur.panorama.width) continue;
                size_t r_idx = ((size_t)ry * ref.panorama.width + rx) * 3;
                size_t c_idx = ((size_t)cy * cur.panorama.width + cx) * 3;
                for (int ch = 0; ch < 3; ++ch) {
                    double diff = (double)ref.panorama.data[r_idx + ch] - (double)cur.panorama.data[c_idx + ch];
                    abs_sum += std::fabs(diff);
                    sq_sum += diff * diff;
                    n_vals++;
                }
            }
        }
    } else if (ref.panorama.data && cur.panorama.data) {
        int mw = std::min(ref.panorama.width, cur.panorama.width);
        int mh = std::min(ref.panorama.height, cur.panorama.height);
        for (int y = 0; y < mh; ++y) {
            for (int x = 0; x < mw; ++x) {
                size_t r_idx = ((size_t)y * ref.panorama.width + x) * 3;
                size_t c_idx = ((size_t)y * cur.panorama.width + x) * 3;
                for (int ch = 0; ch < 3; ++ch) {
                    double diff = (double)ref.panorama.data[r_idx + ch] - (double)cur.panorama.data[c_idx + ch];
                    abs_sum += std::fabs(diff);
                    sq_sum += diff * diff;
                    n_vals++;
                }
            }
        }
    }

    if (n_vals > 0) {
        vm.pano_mae = abs_sum / (double)n_vals;
        double mse = sq_sum / (double)n_vals;
        vm.pano_psnr_db = (mse < 1e-9) ? 99.99 : (10.0 * std::log10((255.0 * 255.0) / mse));
    }
    return vm;
}

static void save_debug_artifacts(
    const std::string& out_dir,
    const ImageRGB* img_a,
    const ImageRGB* img_b,
    const PipelineArtifacts& art
) {
    ensure_dir("data");
    ensure_dir("data/output");
    ensure_dir(out_dir.c_str());

    std::string sub_s1 = out_dir + "/stage1_preprocess";
    std::string sub_s2 = out_dir + "/stage2_keypoints";
    std::string sub_s3 = out_dir + "/stage3_descriptors";
    std::string sub_s4 = out_dir + "/stage4_matching";
    std::string sub_s5 = out_dir + "/stage5_homography";
    std::string sub_s6 = out_dir + "/stage6_warp_blend";

    ensure_dir(sub_s1.c_str());
    ensure_dir(sub_s2.c_str());
    ensure_dir(sub_s3.c_str());
    ensure_dir(sub_s4.c_str());
    ensure_dir(sub_s5.c_str());
    ensure_dir(sub_s6.c_str());

    if (art.blur_a.data) save_gray_png(&art.blur_a, (sub_s1 + "/blur_A.png").c_str());
    if (art.blur_b.data) save_gray_png(&art.blur_b, (sub_s1 + "/blur_B.png").c_str());
    if (art.resp_a.data) save_heatmap_png(&art.resp_a, (sub_s2 + "/response_heatmap_A.png").c_str());
    if (art.resp_b.data) save_heatmap_png(&art.resp_b, (sub_s2 + "/response_heatmap_B.png").c_str());
    if (art.kp_a.points) draw_keypoints_png(img_a, &art.kp_a, (sub_s2 + "/keypoints_A.png").c_str());
    if (art.kp_b.points) draw_keypoints_png(img_b, &art.kp_b, (sub_s2 + "/keypoints_B.png").c_str());
    if (art.matches.matches) {
        draw_matches_png(img_a, &art.kp_a, img_b, &art.kp_b, &art.matches, nullptr, (sub_s4 + "/filtered_matches.png").c_str());
        draw_matches_png(img_a, &art.kp_a, img_b, &art.kp_b, &art.matches, art.inlier_mask, (sub_s5 + "/inlier_matches.png").c_str());
    }

    FILE* f_h = fopen((sub_s5 + "/homography.json").c_str(), "w");
    if (f_h) {
        fprintf(f_h, "{\n  \"H\": [\n");
        for (int row = 0; row < 3; ++row) {
            fprintf(f_h, "    [%.8f, %.8f, %.8f]%s\n",
                    art.H.m[row][0], art.H.m[row][1], art.H.m[row][2], row < 2 ? "," : "");
        }
        fprintf(f_h, "  ],\n  \"homography_ok\": %s,\n  \"canvas_valid\": %s,\n  \"num_inliers\": %d,\n  \"total_matches\": %d\n}\n",
                art.homography_ok ? "true" : "false",
                art.cb.valid ? "true" : "false",
                art.inliers, art.matches.count);
        fclose(f_h);
    }

    if (art.panorama.data) {
        stbi_write_png((sub_s6 + "/panorama.png").c_str(),
                       art.panorama.width, art.panorama.height, 3,
                       art.panorama.data, art.panorama.width * 3);
    }
}

int main(int argc, char** argv) {
    std::string left_path = "data/input_resized/provided/small/left.jpg";
    std::string right_path = "data/input_resized/provided/small/right.jpg";
    std::string out_path = "data/output/panorama.png";
    std::string out_dir = "data/output/run";
    int version = 0;
    int runs = 5; // Default 5 runs per Section 4.1 & 4.2
    std::string blur_method = "gaussian_sep";
    std::string detector = "harris";
    std::string interp = "bilinear";
    std::string blend = "feathering";
    bool save_intermediate = true;
    bool verify_v0 = false;
    std::string timing_json_path = "";

    int pos_idx = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--version" && i + 1 < argc) {
            version = std::stoi(argv[++i]);
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--output-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--detector" && i + 1 < argc) {
            detector = argv[++i];
        } else if (arg == "--blend" && i + 1 < argc) {
            blend = argv[++i];
        } else if (arg == "--no-intermediate") {
            save_intermediate = false;
        } else if (arg == "--verify-v0") {
            verify_v0 = true;
        } else if (arg == "--timing-json" && i + 1 < argc) {
            timing_json_path = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: " << argv[0]
                      << " <left_image> <right_image> <output_image> --version <0|1|2|3> [--runs N] [--verify-v0] [--no-intermediate] [--timing-json <file>]\n";
            return 0;
        } else if (arg[0] != '-') {
            if (pos_idx == 0) left_path = arg;
            else if (pos_idx == 1) right_path = arg;
            else if (pos_idx == 2) out_path = arg;
            pos_idx++;
        }
    }

    if (version < 0 || version > 3) {
        std::cerr << "Error: Unsupported --version " << version << " (expected 0, 1, 2, or 3).\n";
        return 1;
    }

    std::string gpu_name = query_cuda_device_name();

    std::cout << "========================================================================\n";
    std::cout << "CSC14120 Parallel Panorama Image Stitching\n";
    std::cout << "  Selected Version : " << version_title(version) << "\n";
    std::cout << "  Detected GPU     : " << gpu_name << "\n";
    std::cout << "  Left Image (A)   : " << left_path << "\n";
    std::cout << "  Right Image (B)  : " << right_path << "\n";
    std::cout << "  Output Panorama  : " << out_path << "\n";
    std::cout << "  Timed Runs (N)   : " << runs << " (after 1 untimed warm-up run)\n";
    std::cout << "========================================================================\n";

    // 1. Image loading from disk (EXCLUDED from timing per Section 4.2)
    ImageRGB img_a = load_image(left_path.c_str());
    ImageRGB img_b = load_image(right_path.c_str());
    std::cout << "Loaded Image A: " << img_a.width << "x" << img_a.height
              << " | Image B: " << img_b.width << "x" << img_b.height << std::endl;

    ensure_dir("data");
    ensure_dir("data/output");

    BriefPair* pattern = generate_brief_pattern(256, 31, 42);

    std::vector<PipelineTiming> all_timings;
    PipelineArtifacts final_art{};

    if (version == 0) {
        std::cout << "Executing 1 untimed warm-up run (V0 CPU)..." << std::endl;
        execute_v0_once(&img_a, &img_b, pattern, blur_method.c_str(), detector.c_str(),
                        interp.c_str(), blend.c_str(), false, false, nullptr, nullptr);

        all_timings.reserve(runs);
        for (int r = 0; r < runs; ++r) {
            bool is_last = (r == runs - 1);
            PipelineTiming rt{};
            execute_v0_once(&img_a, &img_b, pattern, blur_method.c_str(), detector.c_str(),
                            interp.c_str(), blend.c_str(), is_last, is_last && save_intermediate,
                            &rt, &final_art);
            all_timings.push_back(rt);
        }
    } else {
        if (!is_cuda_available()) {
            std::cerr << "Error: No CUDA-capable GPU available for version V" << version
                      << " (" << gpu_name << ").\n";
            free(pattern);
            free_image_rgb(&img_a);
            free_image_rgb(&img_b);
            return 1;
        }
        std::cout << "Executing 1 untimed warm-up run + " << runs << " CUDA Event timed runs (V" << version << ")..." << std::endl;
        bool ok = run_cuda_pipeline_benchmark(
            version, &img_a, &img_b, pattern, runs, save_intermediate, all_timings, final_art
        );
        if (!ok) {
            free(pattern);
            free_image_rgb(&img_a);
            free_image_rgb(&img_b);
            return 1;
        }
    }

    // Save panorama and optional intermediate debug PNGs outside timed region
    if (final_art.panorama.data) {
        // Ensure parent directory of out_path exists if simple subpath
        size_t slash_pos = out_path.find_last_of("/\\");
        if (slash_pos != std::string::npos) {
            std::string parent_dir = out_path.substr(0, slash_pos);
            ensure_dir(parent_dir.c_str());
        }
        stbi_write_png(out_path.c_str(), final_art.panorama.width, final_art.panorama.height,
                       3, final_art.panorama.data, final_art.panorama.width * 3);
    }

    if (save_intermediate) {
        save_debug_artifacts(out_dir, &img_a, &img_b, final_art);
    }

    // Optional quantitative verification against V0 Sequential
    VerificationMetrics vm{};
    if (verify_v0) {
        if (version == 0) {
            vm.verified = true;
            vm.ref_kps_a = final_art.kp_a.count;
            vm.ref_kps_b = final_art.kp_b.count;
            vm.ref_matches = final_art.matches.count;
            vm.ref_inliers = final_art.inliers;
            vm.kp_overlap_pct = 100.0;
            vm.corner_reproj_err_px = 0.0;
            vm.pano_mae = 0.0;
            vm.pano_psnr_db = 99.99;
        } else {
            PipelineArtifacts ref_art{};
            execute_v0_once(&img_a, &img_b, pattern, blur_method.c_str(), detector.c_str(),
                            interp.c_str(), blend.c_str(), true, false, nullptr, &ref_art);
            vm = evaluate_verification_against_v0(&img_b, ref_art, final_art);
            free_pipeline_artifacts(&ref_art);
        }
    }

    // Aggregate Mean and Min timings across N runs
    PipelineTiming mean_t{}, min_t{};
    min_t.t_h2d_ms = min_t.t_stage1_ms = min_t.t_stage2_ms = min_t.t_stage3_ms =
    min_t.t_stage4_ms = min_t.t_stage5_ms = min_t.t_stage6_ms = min_t.t_d2h_ms =
    min_t.t_transfer_ms = min_t.t_kernel_total_ms = min_t.t_e2e_ms = 1e12;

    for (const auto& t : all_timings) {
        mean_t.t_h2d_ms          += t.t_h2d_ms;
        mean_t.t_stage1_ms       += t.t_stage1_ms;
        mean_t.t_stage2_ms       += t.t_stage2_ms;
        mean_t.t_stage3_ms       += t.t_stage3_ms;
        mean_t.t_stage4_ms       += t.t_stage4_ms;
        mean_t.t_stage5_ms       += t.t_stage5_ms;
        mean_t.t_stage6_ms       += t.t_stage6_ms;
        mean_t.t_d2h_ms          += t.t_d2h_ms;
        mean_t.t_transfer_ms     += t.t_transfer_ms;
        mean_t.t_kernel_total_ms += t.t_kernel_total_ms;
        mean_t.t_e2e_ms          += t.t_e2e_ms;

        min_t.t_h2d_ms          = std::min(min_t.t_h2d_ms, t.t_h2d_ms);
        min_t.t_stage1_ms       = std::min(min_t.t_stage1_ms, t.t_stage1_ms);
        min_t.t_stage2_ms       = std::min(min_t.t_stage2_ms, t.t_stage2_ms);
        min_t.t_stage3_ms       = std::min(min_t.t_stage3_ms, t.t_stage3_ms);
        min_t.t_stage4_ms       = std::min(min_t.t_stage4_ms, t.t_stage4_ms);
        min_t.t_stage5_ms       = std::min(min_t.t_stage5_ms, t.t_stage5_ms);
        min_t.t_stage6_ms       = std::min(min_t.t_stage6_ms, t.t_stage6_ms);
        min_t.t_d2h_ms          = std::min(min_t.t_d2h_ms, t.t_d2h_ms);
        min_t.t_transfer_ms     = std::min(min_t.t_transfer_ms, t.t_transfer_ms);
        min_t.t_kernel_total_ms = std::min(min_t.t_kernel_total_ms, t.t_kernel_total_ms);
        min_t.t_e2e_ms          = std::min(min_t.t_e2e_ms, t.t_e2e_ms);
    }

    int n_eff = std::max(1, (int)all_timings.size());
    mean_t.t_h2d_ms          /= n_eff;
    mean_t.t_stage1_ms       /= n_eff;
    mean_t.t_stage2_ms       /= n_eff;
    mean_t.t_stage3_ms       /= n_eff;
    mean_t.t_stage4_ms       /= n_eff;
    mean_t.t_stage5_ms       /= n_eff;
    mean_t.t_stage6_ms       /= n_eff;
    mean_t.t_d2h_ms          /= n_eff;
    mean_t.t_transfer_ms     /= n_eff;
    mean_t.t_kernel_total_ms /= n_eff;
    mean_t.t_e2e_ms          /= n_eff;

    std::cout << "\n" << std::string(72, '-') << "\n";
    std::cout << "PERFORMANCE REPORT (Section 4.2 Specification Requirements)\n";
    std::cout << "  Version              : " << version_title(version) << "\n";
    std::cout << "  GPU Device           : " << gpu_name << "\n";
    std::cout << "  Timing Mechanism     : " << (version == 0 ? "std::chrono::high_resolution_clock" : "CUDA Events (cudaEventRecord / cudaEventElapsedTime)") << "\n";
    std::cout << "  Timed Runs Averaged  : " << n_eff << " (1 warm-up excluded; disk I/O excluded)\n";
    std::cout << std::string(72, '-') << "\n";
    std::cout << std::left << std::setw(32) << "Stage / Transfer"
              << " | " << std::right << std::setw(11) << "Mean (ms)"
              << " | " << std::right << std::setw(11) << "Min (ms)"
              << " | " << std::right << std::setw(9) << "E2E Share" << "\n";
    std::cout << std::string(72, '-') << "\n";

    auto print_row = [&](const std::string& name, double mean_val, double min_val) {
        double share = mean_t.t_e2e_ms > 0.0 ? (mean_val / mean_t.t_e2e_ms * 100.0) : 0.0;
        std::cout << std::left << std::setw(32) << name
                  << " | " << std::right << std::setw(11) << std::fixed << std::setprecision(3) << mean_val
                  << " | " << std::right << std::setw(11) << std::fixed << std::setprecision(3) << min_val
                  << " | " << std::right << std::setw(8) << std::fixed << std::setprecision(1) << share << "%\n";
    };

    print_row("Host -> Device Transfer (H2D)", mean_t.t_h2d_ms, min_t.t_h2d_ms);
    print_row("Stage 1: Preprocessing", mean_t.t_stage1_ms, min_t.t_stage1_ms);
    print_row("Stage 2: Keypoint Detection", mean_t.t_stage2_ms, min_t.t_stage2_ms);
    print_row("Stage 3: Description (ORB)", mean_t.t_stage3_ms, min_t.t_stage3_ms);
    print_row("Stage 4: Matching (Hamming)", mean_t.t_stage4_ms, min_t.t_stage4_ms);
    print_row("Stage 5: Homography (RANSAC)", mean_t.t_stage5_ms, min_t.t_stage5_ms);
    print_row("Stage 6: Warping & Blending", mean_t.t_stage6_ms, min_t.t_stage6_ms);
    print_row("Device -> Host Transfer (D2H)", mean_t.t_d2h_ms, min_t.t_d2h_ms);
    std::cout << std::string(72, '-') << "\n";
    print_row("TOTAL HOST-DEVICE TRANSFER", mean_t.t_transfer_ms, min_t.t_transfer_ms);
    print_row("TOTAL KERNEL / STAGES TIME", mean_t.t_kernel_total_ms, min_t.t_kernel_total_ms);
    print_row("END-TO-END PIPELINE TIME", mean_t.t_e2e_ms, min_t.t_e2e_ms);
    std::cout << std::string(72, '-') << "\n";
    std::cout << "Keypoints Detected (A / B) : " << final_art.kp_a.count << " / " << final_art.kp_b.count << "\n";
    std::cout << "Matches (Ratio + CrossCheck): " << final_art.matches.count << "\n";
    std::cout << "RANSAC Inliers             : " << final_art.inliers << " / " << final_art.matches.count
              << " (" << std::fixed << std::setprecision(1)
              << (final_art.matches.count > 0 ? (double)final_art.inliers / final_art.matches.count * 100.0 : 0.0) << "%)\n";
    std::cout << "Homography / Canvas Status : " << (final_art.homography_ok ? "OK" : "FAILED")
              << " / " << (final_art.cb.valid ? "VALID" : "FALLBACK") << "\n";
    std::cout << "Stitched Panorama Size     : " << final_art.panorama.width << "x" << final_art.panorama.height
              << " saved to " << out_path << "\n";

    if (vm.verified) {
        std::cout << std::string(72, '-') << "\n";
        std::cout << "VERIFICATION AGAINST V0 SEQUENTIAL REFERENCE:\n";
        std::cout << "  V0 Keypoints (A / B)     : " << vm.ref_kps_a << " / " << vm.ref_kps_b
                  << " | Spatial Overlap (<=1.5px): " << std::fixed << std::setprecision(2) << vm.kp_overlap_pct << "%\n";
        std::cout << "  V0 Matches / Inliers     : " << vm.ref_matches << " / " << vm.ref_inliers
                  << " (V" << version << ": " << final_art.matches.count << " / " << final_art.inliers << ")\n";
        std::cout << "  4-Corner Reproj Drift    : " << std::fixed << std::setprecision(3) << vm.corner_reproj_err_px << " px\n";
        std::cout << "  Panorama MAE / PSNR      : MAE = " << std::fixed << std::setprecision(3) << vm.pano_mae
                  << " / 255 | PSNR = " << std::fixed << std::setprecision(2) << vm.pano_psnr_db << " dB\n";
    }
    std::cout << std::string(72, '=') << std::endl;

    if (!timing_json_path.empty()) {
        size_t slash_pos = timing_json_path.find_last_of("/\\");
        if (slash_pos != std::string::npos) {
            std::string parent_dir = timing_json_path.substr(0, slash_pos);
            ensure_dir(parent_dir.c_str());
        }
        FILE* fj = fopen(timing_json_path.c_str(), "w");
        if (fj) {
            fprintf(fj, "{\n");
            fprintf(fj, "  \"version\": %d,\n", version);
            fprintf(fj, "  \"version_name\": \"%s\",\n", version_title(version).c_str());
            fprintf(fj, "  \"gpu_name\": \"%s\",\n", gpu_name.c_str());
            fprintf(fj, "  \"runs\": %d,\n", n_eff);
            fprintf(fj, "  \"img_a_width\": %d,\n", img_a.width);
            fprintf(fj, "  \"img_a_height\": %d,\n", img_a.height);
            fprintf(fj, "  \"kps_a\": %d,\n", final_art.kp_a.count);
            fprintf(fj, "  \"kps_b\": %d,\n", final_art.kp_b.count);
            fprintf(fj, "  \"matches\": %d,\n", final_art.matches.count);
            fprintf(fj, "  \"inliers\": %d,\n", final_art.inliers);
            fprintf(fj, "  \"homography_ok\": %s,\n", final_art.homography_ok ? "true" : "false");
            fprintf(fj, "  \"canvas_valid\": %s,\n", final_art.cb.valid ? "true" : "false");
            fprintf(fj, "  \"pano_width\": %d,\n", final_art.panorama.width);
            fprintf(fj, "  \"pano_height\": %d,\n", final_art.panorama.height);
            fprintf(fj, "  \"stages\": {\n");
            fprintf(fj, "    \"stage1_preprocess\": {\"mean_ms\": %.4f, \"min_ms\": %.4f},\n", mean_t.t_stage1_ms, min_t.t_stage1_ms);
            fprintf(fj, "    \"stage2_keypoints\": {\"mean_ms\": %.4f, \"min_ms\": %.4f},\n", mean_t.t_stage2_ms, min_t.t_stage2_ms);
            fprintf(fj, "    \"stage3_descriptors\": {\"mean_ms\": %.4f, \"min_ms\": %.4f},\n", mean_t.t_stage3_ms, min_t.t_stage3_ms);
            fprintf(fj, "    \"stage4_matching\": {\"mean_ms\": %.4f, \"min_ms\": %.4f},\n", mean_t.t_stage4_ms, min_t.t_stage4_ms);
            fprintf(fj, "    \"stage5_homography\": {\"mean_ms\": %.4f, \"min_ms\": %.4f},\n", mean_t.t_stage5_ms, min_t.t_stage5_ms);
            fprintf(fj, "    \"stage6_warp_blend\": {\"mean_ms\": %.4f, \"min_ms\": %.4f}\n", mean_t.t_stage6_ms, min_t.t_stage6_ms);
            fprintf(fj, "  },\n");
            fprintf(fj, "  \"h2d_mean_ms\": %.4f,\n", mean_t.t_h2d_ms);
            fprintf(fj, "  \"h2d_min_ms\": %.4f,\n", min_t.t_h2d_ms);
            fprintf(fj, "  \"d2h_mean_ms\": %.4f,\n", mean_t.t_d2h_ms);
            fprintf(fj, "  \"d2h_min_ms\": %.4f,\n", min_t.t_d2h_ms);
            fprintf(fj, "  \"transfer_mean_ms\": %.4f,\n", mean_t.t_transfer_ms);
            fprintf(fj, "  \"transfer_min_ms\": %.4f,\n", min_t.t_transfer_ms);
            fprintf(fj, "  \"total_kernel_mean_ms\": %.4f,\n", mean_t.t_kernel_total_ms);
            fprintf(fj, "  \"total_kernel_min_ms\": %.4f,\n", min_t.t_kernel_total_ms);
            fprintf(fj, "  \"e2e_mean_ms\": %.4f,\n", mean_t.t_e2e_ms);
            fprintf(fj, "  \"e2e_min_ms\": %.4f,\n", min_t.t_e2e_ms);
            fprintf(fj, "  \"verification\": {\n");
            fprintf(fj, "    \"enabled\": %s,\n", vm.verified ? "true" : "false");
            fprintf(fj, "    \"ref_kps_a\": %d,\n", vm.ref_kps_a);
            fprintf(fj, "    \"ref_kps_b\": %d,\n", vm.ref_kps_b);
            fprintf(fj, "    \"ref_matches\": %d,\n", vm.ref_matches);
            fprintf(fj, "    \"ref_inliers\": %d,\n", vm.ref_inliers);
            fprintf(fj, "    \"kp_overlap_pct\": %.3f,\n", vm.kp_overlap_pct);
            fprintf(fj, "    \"corner_reproj_err_px\": %.4f,\n", vm.corner_reproj_err_px);
            fprintf(fj, "    \"pano_mae\": %.4f,\n", vm.pano_mae);
            fprintf(fj, "    \"pano_psnr_db\": %.3f\n", vm.pano_psnr_db);
            fprintf(fj, "  }\n");
            fprintf(fj, "}\n");
            fclose(fj);
        }
    }

    free(pattern);
    free_image_rgb(&img_a);
    free_image_rgb(&img_b);
    free_pipeline_artifacts(&final_art);
    return 0;
}
