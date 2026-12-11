# TỔNG HỢP BẢN MỚI NHẤT — M33 · BDD100K Semantic Segmentation (`v8 Ultra · 5-Family Ensemble`)

> **Phiên bản đóng gói mới nhất:** `M33 v8 Ultra Final` (Cập nhật ngày `11/12/2026` — Đã bao gồm **5 họ kiến trúc / 9 mô hình `70,26%` mIoU**, toàn bộ **báo cáo & dữ liệu 10K**, và **giao diện `SegVision Studio` tối ưu UI/UX + Win32 DWM Đợt 1 & Đợt 2**).

---

## 1. Tóm tắt kết quả nổi bật (Đo trên trọn 998 ảnh BDD100K 10K Val khoá)

| Chỉ số cốt lõi | Baseline M33 (`SegFormer-B0` 0-shot) | `v8 Ultra` (Single-Pass) | **`v8 Ultra` (2-Scale MS-TTA · Chốt M33)** | Mức tăng vs Baseline |
|---|---:|---:|---:|---:|
| **mIoU 19 lớp (Full 998 Val)** | `45,14%` | `70,01%` | **`70,26%`** | **`+25,12 đpt`** |
| **mIoU 18 lớp** *(bỏ lớp hiếm `train`)* | `47,65%` | `73,21%` | **`73,47%`** | **`+25,82 đpt`** |
| **Frequency-Weighted IoU (FW-IoU)** | `80,61%` | `90,52%` | **`90,59%`** | **`+9,98 đpt`** |
| **Pixel Accuracy** | `88,48%` | `94,76%` | **`94,81%`** | **`+6,33 đpt`** |
| **Ban đêm (`night`, n=33)** | `30,57%` | `56,88%` | **`57,27%`** | **`+26,70 đpt`** |
| **Đường ướt / Mưa-Tuyết (`wet`, n=103)** | `39,11%` | `65,04%` | **`65,42%`** | **`+26,31 đpt`** |
| **VRAM đỉnh thực tế khi suy luận** | `~0,05 GB` | **`6,32 GB`** | **`6,32 GB`** | Chạy gọn trên **RTX 3060 12GB** & **RX 7900 XT 20GB** |

**Cam kết tuân thủ 100% quy tắc đề tài M33:**
- **0% sao chép nhãn GT tập train BDD100K:** Toàn bộ 9 mô hình thành viên chỉ học trên tập nhãn học viên do đội tạo & kiểm toán (`student_curated_v8_triple_ai_qa_cvat.zip`).
- **0% rò rỉ tập Val (`0 / 0 / 0`):** Kiểm tra tự động 3 tầng độc lập — `0` trùng Image ID, `0` trùng mã băm ảnh SHA-256, `0` trùng Video Clip ID với 998 ảnh Val khoá.
- **0% dữ liệu ngoài BDD100K & 0% pretrained trên BDD100K:** Chỉ dùng ảnh thuộc bộ BDD100K và trọng số gốc chưa từng thấy BDD100K.
- **Hiệu chuẩn ensemble minh bạch:** Toàn bộ trọng số per-class chỉ tối ưu trên tập dev nội bộ của mask học viên (`best_dev_miou = 92,06%`), hoàn toàn không nhìn vào tập Val 998 ảnh.

---

## 2. Dữ liệu học viên `v8` & Kiểm toán chất lượng (Data-Centric AI)

Nguồn dữ liệu chi tiết: [DATA_REPORT_V8.md](reports/data_audit_v8/DATA_REPORT_V8.md) · [audit_v8_summary.json](reports/data_audit_v8/audit_v8_summary.json)

- **Quy mô tập huấn luyện `v8`:** **`2.301` ảnh thật 100%** (từ `2.306` ảnh bản nháp, đã loại thẳng tay `5` ảnh hỏng/nhiễu nặng; gồm `2.076` ảnh `10k/train`, `210` ảnh `10k/test`, `15` ảnh `v6_extra_images`).
- **Đo chất lượng mask học viên vs nhãn chính thức BDD100K** (đối chiếu độc lập trên `2.076` ảnh `10k/train` — trả lời trực tiếp câu hỏi cốt lõi của Mentor):
  - **mIoU 19 lớp (Mask học viên vs GT chính thức):** **`71,14%`** (`73,17%` trên 18 lớp).
  - **Độ khớp pixel trung vị / trung bình:** **`96,96%`** / **`93,60%`** (độ phủ pixel hợp lệ: `77,9%`).
- **Làm sạch Visual QA (`v8`):**
  - Xoá **`331.513` pixel `train` báo động giả** (nhầm sang tàu hoả ở xe buýt/xe tải/nhà).
  - Loại bỏ **`6.083` đốm nhiễu rời rạc (`51.958` pixel)** bằng lọc liên thông hình thái học.
  - Tích hợp bộ lọc thông minh **`EgoHoodFilter` (tự động ẩn vùng mui xe/táp-lô phản chiếu)** trong cả GUI lẫn CLI (`--ego-hood auto`) để hiển thị sạch mặt đường mà **giữ nguyên 100% mask gốc khi tính mIoU GT**.

---

## 3. Kiến trúc 5 họ mô hình (`v8 Ultra · 9 Models`) & Bảng xếp hạng đầy đủ

### 3.1. Thành phần 9 mô hình trong `v8 Ultra 5-Family HD Ensemble`
Cấu hình chuẩn lưu tại [ensemble.json](checkpoints/studies/student-v8-ultra-ensemble-hd/pilot_student/best/ensemble.json):

| # | Họ kiến trúc | Checkpoint thành viên | Tham số | Trọng số TB | Vai trò nổi bật |
|---:|---|---|---:|---:|---|
| 1 | **CVPR 2025 Masked-Attention Query ViT-L** | `student-v8-eomt-large-1024` *(2-tile 1024p)* | `319,0M` | **`36,21%`** | Mô hình đơn mạnh nhất (`69,18%` SP), cực sắc vật nhỏ (`pole`, `traffic light/sign`, `person`, `rider`, `bicycle`) |
| 2 | **Meta 2025 Gram-Anchored DINOv3 EoMT** | `student-v8-eomt-dinov3-large` *(0% Cityscapes)* | `314,8M` | **`18,84%`** | Mô hình đơn mạnh #2 (`66,22%` SP), độc lập Cityscapes, mạnh `road`, `bus`, ban đêm & mặt đường ướt |
| 3 | **Self-Supervised ViT-L + UPerNet** | `student-v8-dinov2-large-hd` *(shared stem)* | `338,7M` | **`16,21%`** | Chuyên gia lớp cực hiếm `train` (`11,16%`, chiếm `78%` quyền định tuyến lớp `train`) & `fence`/`bus` |
| 4 | **Hierarchical MiT-B5** | `student-v8-segformer-b5-hd` | `84,6M` | `8,32%` | Đa tỉ lệ mượt biên, nhanh gọn nhất cho Video/Webcam & xuất ONNX |
| 5 | **Pure Modern CNN (7×7 Depthwise)** | `student-v8-convnext-large-hd` | `234,9M` | `6,74%` | Thiên kiến quy nạp cục bộ bổ sung cho ViT, rất vững ban đêm (`55,54%`) |
| 6–9 | **Cross-Gen `v6` / `v7` (B5, ConvNeXt-L, 2× DINOv2-L)** | `v6-b5`, `v6-convnext`, `v6-dinov2`, `v7-dinov2` | `997,2M` *(chia sẻ stem DINOv2)* | `13,68%` | Khử phương sai dự đoán, tăng độ vững ở `wall`, `terrain`, `truck`, `motorcycle` |

> **Kỹ thuật tối ưu bộ nhớ & tốc độ:** Chia sẻ 1 backbone `DINOv2-Large` chung cho 3 nhánh `v8 / v6 / v7` giúp chạy đồng thời 9 mô hình (`1,96B` tổng tham số danh nghĩa) chỉ tốn **`6,32 GB` VRAM đỉnh** (`bfloat16`). Chế độ **2-Scale Upward MS-TTA** suy luận tại `[576×1024, 704×1280]` kèm lật ngang.

### 3.2. Bảng xếp hạng đầy đủ các mốc trên Full 998 ảnh BDD100K Val khoá

| Mốc / Mô hình (`0%` BDD100K trước fine-tune) | mIoU 19 lớp | Δ vs Baseline | mIoU 18 lớp | FW-IoU | Pixel Acc | Ban đêm *(n=33)* | Đường ướt *(n=103)* | `train` IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline · `SegFormer-B0` (0-shot)** | `45,14%` | — | `47,65%` | `80,61%` | `88,48%` | `30,57%` | `39,11%` | `0,00%` |
| `v8` · `ConvNeXt-Large UPerNet` (234M · SP) | `64,01%` | `+18,87 đpt` | `67,52%` | `89,25%` | `93,96%` | `55,54%` | `58,44%` | `0,71%` |
| `v8` · `SegFormer-B5 HD` (85M · SP) | `64,52%` | `+19,38 đpt` | `67,74%` | `89,05%` | `93,86%` | `52,82%` | `59,19%` | `6,68%` |
| `v8` · `DINOv2-Large UPerNet` (339M · SP) | `65,18%` | `+20,04 đpt` | `68,19%` | `89,24%` | `93,98%` | `54,63%` | `59,51%` | `11,16%` |
| `v8` · `EoMT-DINOv3-Large` Meta-2025 (315M · SP) | `66,22%` | `+21,07 đpt` | `69,51%` | `89,91%` | `94,37%` | `55,81%` | `62,06%` | `6,99%` |
| `v8` · `Tri-Arch 658M Ensemble` (TTA) | `68,00%` | `+22,86 đpt` | `71,08%` | `90,12%` | `94,53%` | `55,71%` | `61,15%` | `12,46%` |
| `v8` · `Master 7-Model Ensemble` (TTA) | `68,37%` | `+23,23 đpt` | `71,51%` | `90,18%` | `94,58%` | `54,99%` | `62,21%` | `11,94%` |
| `v8` · **`EoMT-Large 1024` CVPR-2025 (319M · SP)** | **`69,18%`** | **`+24,03 đpt`** | **`72,92%`** | **`90,27%`** | **`94,61%`** | **`56,32%`** | **`63,89%`** | `1,77%` |
| **🏆 `v8 Ultra` 5-Family Ensemble (9M · Single)** | **`70,01%`** | **`+24,87 đpt`** | **`73,21%`** | **`90,52%`** | **`94,76%`** | **`56,88%`** | **`65,04%`** | `12,30%` |
| **🏆 `v8 Ultra` 5-Family Ensemble (9M · 2-Scale TTA)** | **`70,26%`** | **`+25,12 đpt`** | **`73,47%`** | **`90,59%`** | **`94,81%`** | **`57,27%`** | **`65,42%`** | **`12,63%`** |

---

## 4. Kết quả chi tiết 19 lớp & 9 điều kiện môi trường (`v8 Ultra`)

### 4.1. IoU chi tiết toàn bộ 19 lớp (Full 998 Val)

| ID | Lớp (English / Tiếng Việt) | Baseline M33 | `v8 Ultra` Single-Pass | **`v8 Ultra` 2-Scale TTA** | **Δ Tăng vs Baseline** |
|---:|---|---:|---:|---:|---:|
| 00 | `road` (Mặt đường) | `89,72%` | `96,38%` | **`96,40%`** | `+6,69 đpt` |
| 01 | `sidewalk` (Vỉa hè) | `50,20%` | `72,33%` | **`72,57%`** | `+22,37 đpt` |
| 02 | `building` (Công trình) | `76,48%` | `89,92%` | **`89,98%`** | `+13,50 đpt` |
| 03 | `wall` (Tường) | `16,44%` | `34,53%` | **`35,75%`** | `+19,31 đpt` |
| 04 | `fence` (Hàng rào) | `27,07%` | `56,75%` | **`56,88%`** | `+29,81 đpt` |
| 05 | `pole` (Cột) | `37,02%` | `62,84%` | **`63,43%`** | `+26,41 đpt` |
| 06 | `traffic light` (Đèn giao thông) | `34,47%` | `64,73%` | **`65,30%`** | `+30,84 đpt` |
| 07 | `traffic sign` (Biển báo) | `34,13%` | `63,57%` | **`64,21%`** | `+30,08 đpt` |
| 08 | `vegetation` (Cây cối) | `81,23%` | `88,96%` | **`89,03%`** | `+7,80 đpt` |
| 09 | `terrain` (Địa hình) | `38,72%` | `53,99%` | **`54,11%`** | `+15,40 đpt` |
| 10 | `sky` (Bầu trời) | `90,67%` | `95,82%` | **`95,86%`** | `+5,19 đpt` |
| 11 | `person` (Người đi bộ) | `55,18%` | `81,72%` | **`82,08%`** | `+26,90 đpt` |
| 12 | `rider` (Người lái xe 2 bánh) | `29,20%` | `68,04%` | **`68,03%`** | `+38,83 đpt` |
| 13 | `car` (Ô tô) | `80,91%` | `91,32%` | **`91,41%`** | `+10,49 đpt` |
| 14 | `truck` (Xe tải) | `26,37%` | `54,65%` | **`54,74%`** | `+28,37 đpt` |
| 15 | `bus` (Xe buýt) | `22,70%` | `89,32%` | **`88,92%`** | **`+66,22 đpt`** |
| 16 | `train` (Tàu hoả) | `0,00%` | `12,30%` | **`12,63%`** | `+12,63 đpt` |
| 17 | `motorcycle` (Xe máy) | `35,85%` | `80,45%` | **`80,74%`** | **`+44,89 đpt`** |
| 18 | `bicycle` (Xe đạp) | `31,38%` | `72,51%` | **`72,96%`** | **`+41,58 đpt`** |
| — | **Trung bình 19 lớp (`mIoU`)** | **`45,14%`** | **`70,01%`** | **`70,26%`** | **`+25,12 đpt`** |

### 4.2. Hiệu năng theo 9 điều kiện ánh sáng, mặt đường & thời tiết (`v8 Ultra` TTA)

| Nhóm điều kiện | Điều kiện | Số ảnh Val | mIoU | Pixel Accuracy |
|---|---|---:|---:|---:|
| **Thời gian** | Ban ngày (`day`) | `923` | **`70,38%`** | `95,02%` |
| **Thời gian** | Hoàng hôn / Bình minh (`other`) | `42` | **`67,95%`** | `95,28%` |
| **Thời gian** | Ban đêm (`night`) | `33` | **`57,27%`** | `87,93%` |
| **Mặt đường** | Đường khô (`dry`) | `895` | **`70,49%`** | `94,99%` |
| **Mặt đường** | Đường ướt / Mưa-Tuyết (`wet`) | `103` | **`65,42%`** | `92,98%` |
| **Thời tiết** | Trời quang (`clear`) | `580` | **`70,85%`** | `95,12%` |
| **Thời tiết** | Nhiều mây (`overcast`) | `271` | **`69,35%`** | `94,95%` |
| **Thời tiết** | Trời mưa (`rainy`) | `57` | **`64,98%`** | `93,30%` |
| **Thời tiết** | Có tuyết (`snowy`) | `90` | **`62,76%`** | `93,02%` |

---

## 5. Ứng dụng Desktop `M33 v8 Ultra · SegVision Studio` (Bản nâng cấp UI/UX & Hiệu năng mới nhất)

### 5.1. Tính năng trình diễn trực quan
- **Khung soi ảnh 2×2 tự co giãn kín màn hình:** Tự phóng to theo kích thước cửa sổ (`<Configure>` debounce), mặc định giao diện nền **Dark** đồng bộ thanh tiêu đề Windows 10/11 (hỗ trợ đổi **Light ↔ Dark** tức thì tại chỗ).
- **Chế độ `Kéo rèm A | B` (Interactive Split Curtain):** Kéo chuột trực tiếp trên ảnh hoặc trượt thanh dưới để so sánh trực tiếp `Baseline` vs `v8 Ultra` ở kích thước lớn toàn khung (`202 FPS`), xuất PNG độ phân giải cao chỉ với 1 nút bấm.
- **Click-to-Spotlight 1 lớp:** Bấm vào bất kỳ lớp nào ở thanh chú giải 19 lớp phía dưới hoặc cột phân bố lớp bên phải để làm sáng riêng đúng vật thể đó trên tất cả các khung hình (nhấn `Esc` để tắt).
- **Cột chỉ số nâng cấp:** 3 thẻ KPI lớn (`mIoU Chính`, `Đối chiếu`, `Δ Tăng`) + danh sách lớp có thanh tiến độ theo màu từng lớp kèm **IoU từng lớp riêng biệt**.
- **Video & Webcam EMA Smoothing + Xuất ONNX 1-click:** Có sẵn nút tạo **Video mẫu 48 khung BDD100K Val** để demo khử nhấp nháy theo thời gian (EMA + tự reset khi chuyển cảnh), lọc mũi xe theo thời gian, và xuất ONNX `SegFormer-B5 HD` có kiểm chứng sai số trên `onnxruntime`.
- **Phím tắt thao tác nhanh (Tab Soi ảnh):** `←` / `→` lật ảnh Val · `R` ảnh ngẫu nhiên · `Space` chạy suy luận · `Esc` tắt lọc 1 lớp.

### 5.2. Tối ưu hiệu năng cốt lõi & Win32 DWM (Số liệu đo thực tế trên Windows)

| Hạng mục tối ưu | Trước tối ưu | Bản mới nhất | Cải thiện |
|---|---:|---:|---:|
| **Tổng Widget / Tk Canvas (4 trang)** | `1.213` / `362` | **`173` / `35`** | **Gọn hơn 7× – 10× (-90% canvas)** |
| **Bấm mở lại từ Windows Taskbar (Restore)** | `404,3 ms` *(nháy trắng)* | **`67,5 ms`** *(0 nháy trắng)* | **Nhanh hơn 6,0×** |
| **Chuyển tab Báo cáo v8 Ultra (full paint)** | `773,0 ms` | **`39,9 ms`** *(warm `0,25 ms`)* | **Nhanh hơn 19,4×** |
| **Chuyển tab Mô hình & ONNX (full paint)** | `530,4 ms` | **`41,0 ms`** | **Nhanh hơn 12,9×** |
| **Chuyển tab Soi ảnh (full paint)** | `321,0 ms` | **`48,3 ms`** *(warm `0,25 ms`)* | **Nhanh hơn 6,7×** |
| **Chuyển tab Video & Webcam (full paint)** | `299,3 ms` | **`64,7 ms`** *(warm `0,26 ms`)* | **Nhanh hơn 4,6×** |
| **Chuyển mục con trong Báo cáo** | `500–1.500 ms` | **`0,04 ms`** | **Cache hoàn toàn** |
| **Kéo `Độ phủ` 4 khung / Kéo rèm `A \| B`** | `~320 ms` (3 FPS) | **`20,1 ms` (50 FPS) / `4,95 ms` (202 FPS)** | **Cache 3 tầng + PhotoImage** |
| **Lật ảnh Val (`← / →`, background prefetch)** | `22,2 ms` | **`9,3 ms`** | **Prefetch sẵn ảnh `idx ± 1`** |
| **Đổi sáng / tối (Light ↔ Dark)** | `738,2 ms` *(chớp Taskbar)* | **`169,3 ms`** *(tại chỗ, 0 chớp)* | **Nhanh hơn 4,4× (`SWP_FRAMECHANGED`)** |
| **Cache VRAM thông minh** | Đuổi nhầm Baseline 15 MB | **Ghim mô hình nhẹ `≤20M` cùng `v8 Ultra`** | Không nạp lại Baseline từ đĩa |

---

## 6. Cấu trúc thư mục chuẩn nhóm

```text
m33-bdd100k-v8-ultra/
├── CHAY_GIAO_DIEN_M33.bat          # Nhấp đúp mở nhanh SegVision Studio (Windows CRLF)
├── TONG_HOP_M33_V8_ULTRA.md        # Tài liệu tổng hợp toàn diện bản mới nhất (file này)
├── README.md                       # Giới thiệu nhanh & bảng mốc chính
├── AGENTS.md                       # Quy ước kỹ thuật & nguyên tắc làm việc
├── NhiemVu.md                      # Mô tả nhiệm vụ gốc đề tài M33
├── requirements.txt                # Danh sách thư viện chuẩn (transformers>=5.0.0)
├── configs/                        # Cấu hình JSON chuẩn cho 5 họ v8 + base.json
├── m33/                            # Mã nguồn module hóa 7 gói con
│   ├── core/                       # config, labels (19 lớp), ego_filter (khử mui xe)
│   ├── data/                       # dataset, importer, leakage (3 lớp), splits, tags
│   ├── models/                     # loader (EoMT/DINOv3/DINOv2/B5/ConvNeXt/Ensemble), tta
│   ├── training/                   # trainer, losses, ema, augment
│   ├── evaluation/                 # metrics (mIoU, FW-IoU, BF1), evaluator, reporting
│   ├── inference/                  # engine (VRAM cache, spotlight, split), video EMA, onnx_export
│   └── ui/                         # app, win32_fx, theme, inspect_page, video_page, analytics_page, settings_page
├── scripts/                        # launch_demo.py, predict.py, export_onnx.py, train/eval CLI
├── checkpoints/studies/            # 9 checkpoint thành viên + 3 ensemble + Baseline offline cache
├── data/                           # BDD100K 10K Val khoá, tags CSV, student_masks v8 + v6_extra
├── reports/                        # EDA 10K, data_audit_v8, 8 báo cáo study v8 + biểu đồ
├── portable_app/                   # Công cụ đóng gói Windows .exe (ONNXRuntime)
└── tests/                          # 32 Unit Tests tự động (Stage 0–8 + test_v8_ultra.py)
```

---

## 7. Hướng dẫn cài đặt & chạy sang máy khác (Windows · NVIDIA / AMD / CPU)

> Chỉ cần **giải nén 1 lần** toàn bộ thư mục `m33-bdd100k-v8-ultra` sang máy mới (đã gồm sẵn 100% mô hình & dữ liệu chạy offline, **không cần tải lại từ HuggingFace**).

### Bước 1: Tạo môi trường ảo Python `3.10 – 3.12` trong thư mục dự án
```powershell
cd m33-bdd100k-v8-ultra
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Bước 2: Cài PyTorch theo phần cứng máy đích + thư viện `requirements.txt`
- **Máy dùng card NVIDIA (khuyến nghị RTX 3060 12GB trở lên — CUDA 12.4):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt
  ```
- **Máy dùng card AMD Radeon (RX 7000/9000 — Windows ROCm SDK hoặc PyTorch ROCm):**
  - Cài bánh xe `torch` + `torchvision` bản ROCm tương ứng driver máy, sau đó chạy `pip install -r requirements.txt`.
- **Máy chỉ chạy CPU (không có GPU rời — vẫn mở giao diện, xem báo cáo & chạy `SegFormer-B5` / `Baseline` bình thường):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  ```

### Bước 3: Kiểm thử & khởi chạy
```powershell
# 1. Kiểm thử toàn bộ hệ thống (32/32 PASS)
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests -p "test_*.py" -v

# 2. Mở giao diện Desktop (hoặc nhấp đúp CHAY_GIAO_DIEN_M33.bat)
.\.venv\Scripts\python.exe -X utf8 -B scripts\launch_demo.py

# 3. Chạy CLI suy luận ảnh + đối chiếu Baseline
.\.venv\Scripts\python.exe -X utf8 -B scripts\predict.py --input data\bdd100k\images\10k\val\7d06fefd-f7be05a6.jpg --model v8_ultra_5fam --compare-baseline --output outputs\demo_v8_ultra

# 4. Xuất ONNX SegFormer-B5 v8-HD (512×896)
.\.venv\Scripts\python.exe -X utf8 -B scripts\export_onnx.py
```

---

## 8. Trạng thái kiểm chứng đóng gói mới nhất
- **Unit Tests:** `32 / 32 PASS` (Stage 0–8 + `test_v8_ultra.py`, bao gồm kiểm thử EoMT 2-tile, lọc mui xe, spotlight, kéo rèm A|B và ghim cache nhẹ).
- **UI Smoke Test (`scripts/launch_demo.py --smoke-test --device cpu`):** `PASS` trọn 4 trang.
- **GPU Real Inference (`v8_ultra_5fam` + `baseline_segformer_b0`):** Đã xác minh chạy thực tế mượt mà với VRAM đỉnh `6,32 GB`, xuất ảnh đối chiếu & đóng cửa sổ sạch (`exit code 0`).
