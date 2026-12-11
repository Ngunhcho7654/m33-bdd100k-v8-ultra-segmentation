# M33 · BDD100K Semantic Segmentation — `v8 Ultra` (`70,26%` mIoU · Local Zero-Setup)

![mIoU 19-Class](https://img.shields.io/badge/BDD100K%20998%20Val%20mIoU-70.26%25-10b981?style=flat-square)
![mIoU 18-Class](https://img.shields.io/badge/mIoU%2018--Class-73.47%25-059669?style=flat-square)
![Gain vs Old Phase2](https://img.shields.io/badge/vs%20Group%20Phase2%20(67.79%25)-%2B2.47%20pp-2563eb?style=flat-square)
![Local Hardware](https://img.shields.io/badge/Local%20Zero--Setup-NVIDIA%20CUDA%20%7C%20AMD%20ROCm%20%7C%20CPU-f59e0b?style=flat-square)
![Unit Tests](https://img.shields.io/badge/Unit%20Tests-32%2F32%20PASS-10b981?style=flat-square)

> **Bản nâng cấp độc lập mới nhất của đề tài M33 (Semantic Segmentation 19 lớp trên BDD100K 10K)** — cải tiến toàn diện từ mốc chốt nhóm cũ [`AI20K-Build-Phase-Cohort-5/A-012 · phase2`](https://github.com/AI20K-Build-Phase-Cohort-5/A-012/tree/main/phase2) (**`67,79%` → `70,26%` mIoU** trên **chính xác cùng 998 ảnh BDD100K 10K Val khoá**, SHA-256 `c8adcbe0...`, `0%` sao chép GT train, `0%` rò rỉ Val).
>
> Dù các mô hình `v8 Ultra` được huấn luyện trên AMD ROCm, toàn bộ mã nguồn trong repo này đã được **chuẩn hoá để chạy Local trực tiếp trên máy cá nhân (NVIDIA CUDA / CPU / AMD ROCm / macOS) chỉ với 1 click, không cần cấu hình môi trường thủ công**.

![So sánh bản cũ nhóm Phase 2 vs bản mới v8 Ultra](reports/comparison/v3_vs_v8_ultra_comparison.png)

---

## 1. Chạy Local ngay không cần setup (NVIDIA GPU & CPU)

### Cách 1 — Windows 1-Click (Khuyên dùng cho NVIDIA RTX/GTX & máy chạy CPU)
```powershell
git clone https://github.com/Ngunhcho7654/m33-bdd100k-v8-ultra-segmentation.git
cd m33-bdd100k-v8-ultra-segmentation
```
- **Bước 1:** Nhấp đúp **`RUN_M33_STUDIO.bat`** (hoặc chạy trong PowerShell):
  - Tự tạo môi trường ảo `.venv` nội bộ.
  - Tự phát hiện card **NVIDIA** (`nvidia-smi`) → tự cài **PyTorch CUDA 12.4** (tự chọn `bfloat16` trên RTX 30xx/40xx hoặc `float16` trên RTX 20xx/GTX 16xx); nếu máy không có GPU rời → tự cài **PyTorch CPU** chạy mượt bình thường.
  - Tự cài đủ `requirements.txt` (`transformers>=5.0.0`) và mở ngay giao diện **M33 v8 Ultra · SegVision Studio** kèm sẵn **8 ảnh BDD100K Val thật + GT thật** (`assets/demo_samples/`) để thử ngay không cần tải 800 MB dataset.
- **Bước 2:** Tải trọng số bản xịn nhất từ **GitHub Releases** (tự động giải nén đúng thư mục `checkpoints/`):
  ```powershell
  # Gói Flagship nhanh (~1,5 GB): EoMT-Large 1024 (69,18% 1 model) + SegFormer-B5 (nhanh cho Video/CPU/ONNX)
  .\.venv\Scripts\python.exe scripts\download_weights.py --preset flagship

  # Gói Đỉnh cao đầy đủ (~9 GB): Trọn 9 thành viên v8 Ultra 5-Family Ensemble (70,26% mIoU · 6,32 GB VRAM)
  .\.venv\Scripts\python.exe scripts\download_weights.py --preset ultra
  ```

### Cách 2 — Linux / macOS 1-Click (NVIDIA CUDA / Apple Silicon MPS / CPU)
```bash
git clone https://github.com/Ngunhcho7654/m33-bdd100k-v8-ultra-segmentation.git
cd m33-bdd100k-v8-ultra-segmentation
bash run_m33.sh
```

> **Lưu ý phần cứng Local:**
> - **NVIDIA GPU 8–12 GB+ (vd: RTX 3060 12GB, RTX 4060/4070):** Chạy mượt trọn bộ **`v8 Ultra` 9 model (`70,26%`)** với đỉnh VRAM thực tế chỉ **`6,32 GB`**.
> - **Máy chỉ có CPU (không GPU rời):** Chạy mượt ngay **`Baseline SegFormer-B0`** (tự tải 15 MB) và **`SegFormer-B5 v8-HD`** (`64,52%`, dùng gói `--preset flagship` hoặc `--models v8_segformer_b5`), xem toàn bộ báo cáo, biểu đồ, Kéo rèm `A | B` và xuất ONNX.

---

## 2. Đối chiếu trực tiếp với bản cũ của nhóm (`A-012 / phase2`)

> Xem phân tích đầy đủ từng hạng mục, bảng đủ **19 lớp** và **9 điều kiện thời tiết** tại: **[COMPARISON_VS_GROUP_PHASE2.md](COMPARISON_VS_GROUP_PHASE2.md)** · Tổng hợp kỹ thuật chi tiết: **[TONG_HOP_M33_V8_ULTRA.md](TONG_HOP_M33_V8_ULTRA.md)**.

| Mốc so sánh (Cùng tập khoá 998 Val · `0%` GT train · `0%` Val leak) | Dữ liệu train | Kiến trúc | **mIoU 19 lớp** | **mIoU 18 lớp** | **FW-IoU** | **PixAcc** | **Ban đêm** *(n=33)* | **Đường ướt** *(n=103)* |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline M33 (`SegFormer-B0` 0-shot) | — | MiT-B0 (`3,8M`) | `45,14%` | `47,65%` | `80,61%` | `88,48%` | `30,57%` | `39,11%` |
| **Nhóm cũ · Tuần 1** (`bao-cao-tuan-2026-11-30`) | 6.996 ảnh `512×512` | SegFormer-B2 (`1M`) | `49,27%` | `52,01%` | — | `91,81%` | — | — |
| **Nhóm cũ `phase2`** (`v3` Tri-Arch 658M · Single) | `v6` (`1.245` ảnh, `62,57%` mask) | 3 họ (`3` model) | `66,93%` | `70,53%` | `89,79%` | `94,35%` | `53,15%` | `59,11%` |
| **Nhóm cũ `phase2`** (`v3` Tri-Arch 658M · MS-TTA) | `v6` (`1.245` ảnh, `62,57%` mask) | 3 họ (`3` model) | `67,79%` | `71,15%` | `89,96%` | `94,46%` | `53,06%` | `59,31%` |
| **Mới `v8` · `EoMT-Large 1024` (CVPR 2025 · 1 model!)** | **`v8` (`2.301` ảnh thật, `71,14%` mask)** | Query ViT-L (`319M`) | **`69,18%`** | **`72,92%`** | **`90,27%`** | **`94,61%`** | **`56,32%`** | **`63,89%`** |
| **🏆 Mới `v8 Ultra` · 5-Family (9M · Single-Pass)** | **`v8` (`2.301` ảnh thật, `71,14%` mask)** | **5 họ (`9` model)** | **`70,01%`** | **`73,21%`** | **`90,52%`** | **`94,76%`** | **`56,88%`** | **`65,04%`** |
| **🏆 Mới `v8 Ultra` · 5-Family (9M · 2-Scale TTA)** | **`v8` (`2.301` ảnh thật, `71,14%` mask)** | **5 họ (`9` model)** | **`70,26%`** | **`73,47%`** | **`90,59%`** | **`94,81%`** | **`57,27%`** | **`65,42%`** |
| **Δ Cải thiện vs bản chốt cũ của nhóm (`67,79%`)** | **+8,57 đpt chất lượng mask · 0 ảnh giả** | **+2 họ 2025 · Specialist Routing** | **`+2,47 đpt`** | **`+2,32 đpt`** | **`+0,63 đpt`** | **`+0,35 đpt`** | **`+4,21 đpt`** | **`+6,11 đpt`** |

### Tóm tắt 4 cải thiện cốt lõi so với bản nhóm cũ
1. **Dữ liệu (`v6` → `v8`, Data-Centric AI):** Tăng từ `1.245` ảnh (có `150` ảnh ghép giả `aug_cp`) lên **`2.301` ảnh thật 100%**; chất lượng mask học viên vs GT chính thức nhảy từ **`62,57%` → `71,14%` (+8,57 đpt, trung vị khớp `96,96%`)**; Visual QA xoá `331.513` px `train` báo động giả & `6.083` đốm nhiễu.
2. **Kiến trúc (`3 họ` → `5 họ / 9 model`):** Bổ sung **CVPR 2025 `EoMT-Large 1024`** (`69,18%` đơn lẻ) và **Meta 2025 `EoMT-DINOv3-Large`** (`66,22%`, `0%` Cityscapes), thay trọng số chung bằng **Per-Class Specialist Routing** (`92,06%` dev), chia sẻ stem 3 nhánh `DINOv2` giữ đỉnh VRAM chỉ **`6,32 GB`** (chạy mượt trên cả RTX 3060 12GB).
3. **Thắng `16 / 19` lớp & `9 / 9` điều kiện thời tiết:** Bứt phá mạnh ở các lớp khó (`motorcycle +10,54`, `fence +7,23`, `bicycle +5,70`, `rider +5,64`, `train +5,27` đpt) và điều kiện khắc nghiệt (`wet +6,11`, `dusk +4,65`, `night +4,21`, `snowy +4,21` đpt).
4. **Đại tu `SegVision Studio` & Chạy Local Zero-Setup:** Giảm `362 → 35` canvas (-90%), mở lại từ Taskbar `404 ms → 67,5 ms` (Win32 DWM 0 chớp trắng), chuyển tab `40–65 ms`, thêm **`Kéo rèm A | B` (`202 FPS`)**, **`Click-to-Spotlight 1 lớp`**, prefetch ảnh `9,3 ms`, tự nhận **NVIDIA CUDA / CPU / AMD ROCm / MPS**.

---

## 3. Lệnh CLI & Kiểm thử Local

```powershell
# Chạy toàn bộ 32 Unit Tests (chạy tốt trên CPU ngay cả khi chưa tải weights nặng)
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests -p "test_*.py" -v

# Mở giao diện Desktop M33 v8 Ultra SegVision Studio
.\.venv\Scripts\python.exe -X utf8 -B scripts\launch_demo.py

# Suy luận CLI trên ảnh mẫu có sẵn (tự nhận NVIDIA GPU / CPU, mặc định khử mui xe Auto)
.\.venv\Scripts\python.exe -X utf8 -B scripts\predict.py --input assets\demo_samples\images\7d06fefd-f7be05a6.jpg --model v8_eomt_large_1024 --compare-baseline --output outputs\demo

# Suy luận bản đỉnh cao nhất v8 Ultra 5-Family Ensemble (70,26% mIoU)
.\.venv\Scripts\python.exe -X utf8 -B scripts\predict.py --input assets\demo_samples\images\7d06fefd-f7be05a6.jpg --model v8_ultra_5fam --tta ms --compare-baseline --output outputs\demo_ultra
```

## 4. Tài liệu chuyên sâu trong repo
- **[COMPARISON_VS_GROUP_PHASE2.md](COMPARISON_VS_GROUP_PHASE2.md)** — Phân tích đối chiếu đầy đủ từ bản cũ nhóm `A-012/phase2` lên `v8 Ultra`.
- **[TONG_HOP_M33_V8_ULTRA.md](TONG_HOP_M33_V8_ULTRA.md)** — Báo cáo tổng hợp đầy đủ dữ liệu, 9 mô hình, 19 lớp, tối ưu UI/UX & hướng dẫn triển khai.
- **[reports/data_audit_v8/DATA_REPORT_V8.md](reports/data_audit_v8/DATA_REPORT_V8.md)** — Kiểm toán chi tiết bộ nhãn học viên `v8` (`2.301` ảnh thật).
- **[reports/studies/student-v8-ultra-ensemble-hd/V8_ULTRA_FINAL_REPORT.md](reports/studies/student-v8-ultra-ensemble-hd/V8_ULTRA_FINAL_REPORT.md)** — Báo cáo nghiên cứu `v8 Ultra` trên 998 Val khoá.
