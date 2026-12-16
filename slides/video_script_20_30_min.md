# Kịch Bản & Hướng Dẫn Điều Hướng Video Thuyết Trình (20–30 Phút)
**Đồ án Cuối kỳ CSC14120 — Lập Trình Song Song**  
**Đề tài**: Ghép Ảnh Panorama Song Song Trên GPU Với CUDA (`V0` → `V1` → `V2` → `V3`)  
**Sinh viên**: Trần Xuân Sơn (`19127321`)  
**Yêu cầu nộp**: Quay video `20–30 phút`, upload lên **YouTube (Unlisted)**, gắn link vào `report.ipynb` và `README.md`.

---

## Chuẩn Bị Trước Khi Bấm Quay
1. Mở sẵn 3 cửa sổ/tab:
   - **Tab 1**: Google Slides (bài trình chiếu).
   - **Tab 2**: Google Colab đã chạy xong `report.ipynb` (chọn GPU Tesla T4, hiển thị sẵn các bảng số liệu, biểu đồ và ảnh kết quả).
   - **Tab 3**: VS Code / trình xem mã nguồn mở sẵn 4 file: `src/main.cpp`, `src/cuda/v1_basic.cu`, `src/cuda/v2_memory_fusion.cu`, `src/cuda/v3_pinned_streams.cu`.
2. Kiểm tra mic rõ, chữ trên Colab/VS Code phóng to vừa đủ đọc (`Ctrl + =`).

---

## Phân Bổ Thời Lượng Chuẩn Theo Mục 5.1.4

### Phần 1: Tổng Quan Bài Toán & Phương Pháp Tiếp Cận (4–6 phút)
- **Mở đầu (00:00 – 01:00)** | *Màn hình: Slide 1–2*
  - Giới thiệu bản thân, tên đề tài và mục tiêu bài toán: ghép 2 ảnh chồng lấn `30%–50%` (xoay máy tại chỗ) thành ảnh panorama liền mạch, so sánh 4 phiên bản `V0` → `V3` cùng thuật toán và tham số.
- **Tập dữ liệu 16:9 & 6 Stages (01:00 – 03:30)** | *Màn hình: Slide 3–4*
  - Giải thích tập dữ liệu Mục 1.2 (bộ chuẩn `provided`, 3 cặp tự chụp `site1_outdoor`, `site2_indoor`, `site3_choice`, và 1 cặp `challenging` phân tích lỗi) được cắt 16:9 ở 3 kích thước `720p`, `1080p`, `4K`.
  - Đi qua sơ đồ 6 stage: nhấn mạnh **Stages 1–3 độc lập trên từng ảnh** (tiền xử lý, Harris+NMS+Top-1500, ORB 256-bit) và **Stages 4–6 kết hợp hai ảnh** (Hamming+Ratio+Cross-check, RANSAC Hartley 4-pt DLT, Inverse Warp Bilinear + Feathering).
- **Lý do chọn thuật toán (03:30 – 05:30)** | *Màn hình: Slide 5*
  - Giải thích ngắn gọn vì sao chọn Separable Gaussian (`2k` thay vì `k²`), Harris + Bitonic Sort, ORB 256-bit (`32 bytes`, dùng được `__popcll`), và Distance Feathering trên góc độ cả chất lượng ảnh lẫn song song hóa GPU.

---

### Phần 2: Demo Chạy Code Trực Tiếp Trên Google Colab (6–9 phút)
- **Kiểm tra môi trường & Biên dịch (05:30 – 07:30)** | *Màn hình: Tab Colab (`Mục 2.3`)*
  - Cho xem GPU Colab (`nvidia-smi` Tesla T4), lệnh `python3 scripts/prepare_dataset.py --prepare-all` tạo ảnh 16:9, và lệnh `make` biên dịch file thực thi duy nhất `stitch` bằng `nvcc`.
- **Chạy thực tế CLI theo chuẩn Mục 4.1 & 4.2 (07:30 – 10:30)** | *Màn hình: Tab Colab (`Mục 4`, `Mục 5`, `Mục 6`)*
  - Chạy minh họa trực tiếp lệnh `./stitch ... --version 0 --runs 5` và `./stitch ... --version 3 --runs 5 --verify-v0`.
  - Chỉ vào log terminal để chứng minh: có **1 lượt warm-up không tính giờ**, đo bằng **CUDA Events**, tách riêng `H2D`, `6 Stages`, `D2H`, `End-to-End`, in tên GPU và kiểm chứng `PSNR` / độ trùng keypoint với `V0`.
- **Xem nhanh kết quả trung gian & Gallery (10:30 – 13:30)** | *Màn hình: Tab Colab (`Mục 4` & `Mục 8`)*
  - Lướt qua heatmap Harris, ảnh keypoints, ảnh inlier matches màu xanh lá sau RANSAC, các ảnh panorama tự chụp trong Results Gallery và dừng lại ngắn ở cặp `challenging` để chỉ rõ cơ chế bảo vệ khung bao không bị crash.

---

### Phần 3: Phân Tích Kết Quả Hiệu Năng & Profiling (6–9 phút)
- **Từ V0 đến V1 Basic CUDA (13:30 – 15:30)** | *Màn hình: Slide + Tab Colab (`Mục 4`, `Mục 5`)*
  - Chỉ ra trên CPU (`V0`), Stage 2 và Stage 6 chiếm ~75% thời gian; giải thích ánh xạ luồng của `V1` (`1 thread / pixel`, cây rút gọn `stride >>= 1`, Bitonic Sort, 1 thread / giả thuyết RANSAC).
  - Đọc số liệu `V1` từ bảng output Colab và chỉ vào log `nsys`: lúc này Stage 2 và Stage 6 trên `V1` vẫn nghẽn nặng băng thông Global DRAM.
- **Từ V1 lên V2 Memory Hierarchy & Kernel Fusion (15:30 – 18:30)** | *Màn hình: VS Code `v2_memory_fusion.cu` + Tab Colab (`Mục 6.1`)*
  - Mở nhanh `v2_memory_fusion.cu` chỉ vào 3 chỗ: `__constant__`, `__shared__` tile có viền halo + `__syncthreads()` (Stages 1–2), khối `TILE=128` + `__popcll` (Stage 4), và kernel gộp Stage 6 tính bilinear trực tiếp bỏ 3 mảng trung gian.
  - Đối chiếu bảng speedup `V1 -> V2` trên Colab: thời gian Kernel giảm mạnh, nhưng lúc này truyền `H2D + D2H` lại chiếm tỷ trọng lớn trong End-to-End (Định luật Amdahl).
- **Từ V2 lên V3 Pinned Memory & Dual CUDA Streams (18:30 – 21:00)** | *Màn hình: VS Code `v3_pinned_streams.cu` + Tab Colab (`Mục 6.2`, `Mục 7`)*
  - Mở `v3_pinned_streams.cu` chỉ vào `cudaMallocHost` và cách đẩy lệnh xen kẽ trên `stream_a`, `stream_b` rồi đồng bộ bằng `cudaStreamWaitEvent`.
  - Đọc bảng tổng hợp Mục 7 và biểu đồ 3 khung (Log time, đường cong Speedup theo `720p -> 1080p -> 4K`, cơ cấu thời gian của `V3`).

---

### Phần 4: Tổng Kết Tối Ưu Hóa & Bài Học Rút Ra (4–6 phút)
- **Đúc kết kỹ thuật cốt lõi (21:00 – 23:30)** | *Màn hình: Slide Tổng kết*
  - Tóm tắt hành trình tối ưu có bằng chứng: *Compute-bound CPU (`V0`) → Global-Memory-bound (`V1`) → On-chip Memory & Fusion (`V2`) → PCIe Transfer & Stream Overlap (`V3`)*.
  - Nhấn mạnh toàn bộ kỹ thuật đều bám sát kiến thức chuẩn trên lớp, dễ hiểu và kiểm chứng được định lượng qua `--verify-v0`.
- **Giới hạn & Hướng phát triển (23:30 – 25:30)** | *Màn hình: Slide Kết luận / Tab Colab (`Mục 9–10`)*
  - Nêu 2 giới hạn thực tế (single-scale ORB chưa bất biến zoom, distance feathering chưa xử lý chênh lệch phơi sáng lớn) và hướng mở rộng (Gaussian Pyramid đa tỉ lệ, Multi-band Laplacian blending, Prefix-Sum compaction).
  - Cảm ơn giảng viên và kết thúc video.
