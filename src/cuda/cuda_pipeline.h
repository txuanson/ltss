#ifndef CUDA_PIPELINE_H
#define CUDA_PIPELINE_H

extern "C" {
#include "../common.h"
#include "../stages/s3_descriptors.h"
#include "../stages/s6_warp_blend.h"
}

#include <string>
#include <vector>

struct PipelineArtifacts {
    ImageRGB panorama{0, 0, 0, nullptr};
    KeypointList kp_a{0, 0, nullptr};
    KeypointList kp_b{0, 0, nullptr};
    MatchList matches{0, 0, nullptr};
    bool* inlier_mask{nullptr};
    int inliers{0};
    Homography H{};
    bool homography_ok{false};
    CanvasBounds cb{};
    ImageGray blur_a{0, 0, nullptr};
    ImageGray blur_b{0, 0, nullptr};
    ImageGray resp_a{0, 0, nullptr};
    ImageGray resp_b{0, 0, nullptr};
};

void free_pipeline_artifacts(PipelineArtifacts* art);

// Query active CUDA GPU name (returns "None (CPU_ONLY build)" or "No CUDA GPU detected" if unavailable)
std::string query_cuda_device_name();

// Check if CUDA execution is available at runtime
bool is_cuda_available();

// Run CUDA pipeline benchmark (version 1, 2, or 3):
// Performs 1 untimed warm-up run followed by `runs` timed runs using CUDA Events.
// Populates `out_timings` (size = runs) and `out_artifacts` (from final run / untimed debug extraction).
bool run_cuda_pipeline_benchmark(
    int version,
    const ImageRGB* img_a,
    const ImageRGB* img_b,
    const BriefPair* brief_pattern,
    int runs,
    bool extract_debug_artifacts,
    std::vector<PipelineTiming>& out_timings,
    PipelineArtifacts& out_artifacts
);

#endif // CUDA_PIPELINE_H
