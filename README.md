# CSC14120 — Parallel Panorama Image Stitching (CUDA C/C++)

**Student**: Trần Xuân Sơn  
**Student ID**: 19127321  
**Course**: CSC14120 – Parallel Programming (VNUHCM – University of Science)  
**Presentation Video (YouTube Unlisted)**: *[Insert Unlisted YouTube Link Here Before Submission]*

An end-to-end 6-stage Panorama Image Stitching system implemented from scratch in C/C++ and CUDA (`V0` through `V3`) with zero computer-vision library dependencies (only single-header `stb_image.h` / `stb_image_write.h` for disk I/O).

---

## 1. Pipeline & Version Overview

All 4 versions execute the **exact same 6-stage computer vision pipeline and hyperparameters** inside a single unified binary (`stitch`):

1. **Stage 1 — Preprocessing**: RGB-to-Grayscale conversion + Separable 1D Gaussian blur (`k = 5`, `sigma = 1.4`).
2. **Stage 2 — Keypoint Detection**: Sobel gradients (`Ix, Iy`), Structure Tensor (`Ixx, Iyy, Ixy`), Gaussian smoothing (`k = 5`, `sigma = 1.5`), Harris corner response (`k = 0.04`), `7x7` Non-Maximum Suppression (`threshold_rel = 0.01`, `border = 16`), and Top-`1500` keypoint selection.
3. **Stage 3 — Feature Description**: ORB (Intensity Centroid orientation `r = 15` + 256-bit steered BRIEF descriptor, `seed = 42`).
4. **Stage 4 — Feature Matching**: All-pairs 256-bit Hamming distance, Lowe's ratio test (`0.75`), and mutual cross-check (`A <-> B`).
5. **Stage 5 — Homography Estimation**: 2000-iteration RANSAC (`inlier_thresh = 3.5 px`) with Hartley isotropic coordinate normalization and 4-point Direct Linear Transform (8×8 Gaussian elimination with partial pivoting).
6. **Stage 6 — Warping & Blending**: Panorama bounding-box projection, inverse homography mapping (`H^-1`) with bilinear interpolation, and distance-based feathering blend.

| Flag | Version | Key Design & Optimizations |
| :---: | :--- | :--- |
| `--version 0` | **V0 Sequential** | Single-thread C/C++ CPU reference baseline (`std::chrono::high_resolution_clock`). |
| `--version 1` | **V1 Basic CUDA** | All 6 stages on GPU with straightforward Global-Memory kernels (`1 thread` per pixel/keypoint/match/RANSAC hypothesis), textbook `__shared__` tree reduction (`stride >>= 1`), `atomicAdd`, and Bitonic Sort. |
| `--version 2` | **V2 Memory Hierarchy & Kernel Fusion** | `__constant__` memory for filters/BRIEF pattern/`H^-1`; `__shared__` memory 2D halo tiling + `__syncthreads()` & basic kernel fusion in Stages 1–2; `__shared__` tiled 64-bit `__popcll` Hamming matching in Stage 4; `__shared__` match-point caching in Stage 5 RANSAC; single-pass fused direct bilinear warp & feathering kernel in Stage 6. |
| `--version 3` | **V3 Pinned Memory & Dual CUDA Streams** | Inherits all V2 kernels + `cudaMallocHost` Pinned DMA host buffers + reusable pre-allocated GPU workspace + 2 asynchronous CUDA Streams (`stream_a`, `stream_b`) overlapping `H2D` transfers and executing Stages 1–3 concurrently on Image A and Image B. |

---

## 2. Project Structure

```text
ltss/
├── src/
│   ├── common.h / common.c              # Core structs, timing & verification types, debug PNG helpers
│   ├── main.cpp                         # Unified CLI harness (V0-V3), Section 4.2 timing & V0 verifier
│   ├── stages/                          # Sequential C reference implementation (V0)
│   │   ├── s1_preprocess.h / .c
│   │   ├── s2_keypoints.h / .c
│   │   ├── s3_descriptors.h / .c
│   │   ├── s4_matching.h / .c
│   │   ├── s5_homography.h / .c
│   │   └── s6_warp_blend.h / .c
│   ├── cuda/                            # Parallel CUDA implementation (V1, V2, V3)
│   │   ├── cuda_pipeline.h / .cu        # Device query, memory manager & V1-V3 benchmark runner
│   │   ├── cuda_common.cuh              # Shared helpers, LCG PRNG & 4-pt DLT device routine
│   │   ├── v1_basic.cu                  # V1: Global-memory 6-stage GPU baseline
│   │   ├── v2_memory_fusion.cu          # V2: Constant/Shared memory tiling, __popcll & kernel fusion
│   │   └── v3_pinned_streams.cu         # V3: Pinned memory (cudaMallocHost) & Dual CUDA Streams
│   └── third_party/
│       ├── stb_image.h
│       └── stb_image_write.h
├── scripts/
│   └── prepare_dataset.py               # 16:9 center-crop & Small/Medium/Large batch dataset builder
├── slides/
│   ├── presentation_slides.md           # Slide deck in Markdown/Marp format
│   ├── generate_slides.py               # Automated PowerPoint (.pptx) generator
│   └── video_script_20_30_min.md        # Structured 20-30 minute presentation script
├── data/
│   ├── input/                           # Raw pairs (provided, site1_outdoor, site2_indoor, site3_choice, challenging)
│   ├── input_resized/                   # 16:9 benchmark sets (1280x720, 1920x1080, 3840x2160)
│   └── output/                          # Panoramas, intermediate visualizations & JSON timing logs
├── Makefile                             # Dual CUDA (nvcc) / CPU-only fallback build file
└── report.ipynb                         # Executable 10-section Google Colab Final Report Notebook
```

---

## 3. Setup Instructions & Hardware Requirements

### 3.1 Software Dependencies
- **CUDA Toolkit**: CUDA `11.8+` or `12.x` (`nvcc` compiler, NVIDIA driver, optional `nsys` / `ncu` CLI profilers; pre-installed on Google Colab GPU runtimes).
- **Host C/C++ Compiler**: `g++` (GCC `9+`) or `clang++` supporting `C++17` and `C11`.
- **Python 3.9+** *(for dataset preparation, `report.ipynb`, and `.pptx` generation)*:
  ```bash
  pip install pillow numpy pandas matplotlib python-pptx
  ```

### 3.2 Hardware Requirements
- **GPU**: Any CUDA-capable NVIDIA GPU with Compute Capability `>= 6.0` (e.g., **Google Colab NVIDIA Tesla T4 — 15 GB VRAM**, L4, P100, V100, A100, or RTX 20/30/40 series).
- **Memory**:
  - Host RAM: `>= 4 GB`.
  - GPU VRAM: `~150 MB` for Small (`1280x720`), `~300 MB` for Medium (`1920x1080`), and `< 1.2 GB` for Large 4K (`3840x2160`) including V1 intermediate buffers.

---

## 4. Dataset Preparation & Compilation

### 4.1 Prepare 16:9 Multi-Resolution Benchmark Dataset
Place your self-captured image pairs (`left.jpg` and `right.jpg`, 30–50% overlap, camera rotated in place) inside `data/input/site1_outdoor/`, `data/input/site2_indoor/`, `data/input/site3_choice/`, and `data/input/challenging/`, then run:

```bash
python3 scripts/prepare_dataset.py --prepare-all
```

This crops every available pair to `16:9` and generates **Small** (`1280x720`), **Medium** (`1920x1080`), and **Large** (`3840x2160`) benchmark sets alongside `data/input_resized/manifest.json`.

### 4.2 Compilation Commands

```bash
# Recommended: Auto-detect nvcc and active GPU architecture (sm_75 / sm_80 / sm_89)
make clean && make

# Direct nvcc compilation command (e.g., for Colab Tesla T4 sm_75):
nvcc -O3 -I. -Isrc -std=c++17 -lineinfo -arch=sm_75 \
  src/common.c src/stages/*.c src/main.cpp \
  src/cuda/v1_basic.cu src/cuda/v2_memory_fusion.cu \
  src/cuda/v3_pinned_streams.cu src/cuda/cuda_pipeline.cu \
  -o stitch -lm

# CPU-only fallback (when developing on a machine without CUDA / nvcc; supports --version 0):
make cpu
```

---

## 5. Execution Instructions & Expected Outputs

### 5.1 Command-Line Specification (Section 4.1)
```bash
./stitch <left_image> <right_image> <output_image> --version <0|1|2|3> [--runs N] [--verify-v0] [--no-intermediate] [--timing-json <path>]
```

### 5.2 Example Commands
```bash
# 1. Run V0 Sequential baseline (1 warm-up + 5 timed runs) on Medium 1080p:
./stitch data/input_resized/provided/medium/left.jpg \
         data/input_resized/provided/medium/right.jpg \
         data/output/pano_v0_medium.png --version 0 --runs 5 \
         --timing-json data/output/timing_v0_medium.json

# 2. Run V1 Basic CUDA with automated correctness verification against V0:
./stitch data/input_resized/provided/medium/left.jpg \
         data/input_resized/provided/medium/right.jpg \
         data/output/pano_v1_medium.png --version 1 --runs 5 --verify-v0 \
         --no-intermediate --timing-json data/output/timing_v1_medium.json

# 3. Run V2 (Memory Hierarchy & Kernel Fusion) and V3 (Pinned Memory & Dual Streams) on Large 4K:
./stitch data/input_resized/provided/large/left.jpg \
         data/input_resized/provided/large/right.jpg \
         data/output/pano_v2_large.png --version 2 --runs 5 --verify-v0 --no-intermediate

./stitch data/input_resized/provided/large/left.jpg \
         data/input_resized/provided/large/right.jpg \
         data/output/pano_v3_large.png --version 3 --runs 5 --verify-v0 --no-intermediate

# 4. Profile kernel & memory transfer bottlenecks with Nsight Systems:
nsys profile --stats=true -o data/output/prof_v2 ./stitch \
  data/input_resized/provided/large/left.jpg \
  data/input_resized/provided/large/right.jpg \
  data/output/pano_prof.png --version 2 --runs 3 --no-intermediate
```

### 5.3 Expected Outputs
- **Stitched Panorama Image** (`<output_image>`): Seamless wide-angle RGB PNG blended with distance feathering.
- **Console Performance & Verification Table**:
  - Prints the active **GPU Device Name**, timing method (`std::chrono` for V0, `cudaEventRecord`/`cudaEventElapsedTime` for V1–V3), per-stage Mean/Min times (`ms`), `H2D` and `D2H` transfer times, total kernel time, and end-to-end pipeline time (disk I/O excluded).
  - With `--verify-v0`: reports keypoint spatial overlap (`<= 1.5 px`), match/inlier counts, 4-corner homography projection drift (`px`), and output panorama `MAE` & `PSNR (dB)` relative to V0.
- **Intermediate Stage Visualizations** (saved under `--output-dir`, default `data/output/run/` unless `--no-intermediate` is passed):
  - `stage1_preprocess/blur_A.png`, `blur_B.png`
  - `stage2_keypoints/response_heatmap_A.png`, `keypoints_A.png`, `keypoints_B.png`
  - `stage4_matching/filtered_matches.png`
  - `stage5_homography/inlier_matches.png`, `homography.json`
  - `stage6_warp_blend/panorama.png`
- **Structured Timing Report** (`--timing-json`): Machine-readable JSON consumed directly by `report.ipynb` and `slides/generate_slides.py`.
