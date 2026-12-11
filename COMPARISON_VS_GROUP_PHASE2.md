# Đối chiếu chi tiết: Bản cũ nhóm (`A-012 / phase2`) vs Bản nâng cấp `M33 v8 Ultra`

> **Tài liệu đối chiếu độc lập (Apples-to-Apples):**
> - **Mốc đối chứng cũ (tham khảo so sánh):** [`AI20K-Build-Phase-Cohort-5/A-012 · phase2`](https://github.com/AI20K-Build-Phase-Cohort-5/A-012/tree/main/phase2) (gồm mốc tuần 1 `bao-cao-tuan-2026-11-30.md` và mốc chốt Vòng 2 `m33-bdd100k-v3 · Tri-Arch 658M`).
> - **Bản nâng cấp độc lập mới nhất:** **`M33 v8 Ultra · 5-Family HD Ensemble`** (chỉ giữ bản tốt nhất `70,26%` mIoU, tái kiến trúc chạy đa nền tảng **Zero-Setup** trên NVIDIA CUDA / AMD ROCm / Apple MPS / CPU / Google Colab).
> - **Công bằng đánh giá tuyệt đối:** Cả hai bản đều chấm trên **CHÍNH XÁC CÙNG 998 ảnh BDD100K 10K Val khoá** với cùng mã kiểm chứng SHA-256 `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf` (`0%` copy nhãn GT train, `0%` rò rỉ Val 3 lớp).

![So sánh bản cũ nhóm Phase 2 vs bản mới v8 Ultra](reports/comparison/v3_vs_v8_ultra_comparison.png)

---

## 1. Bảng đối chiếu tổng thể qua từng thế hệ (Full 998 ảnh BDD100K 10K Val khoá)

| Thế hệ / Mô hình | Tập dữ liệu huấn luyện | Họ kiến trúc | mIoU 19 lớp | mIoU 18 lớp *(bỏ train)* | FW-IoU | Pixel Acc | Ban đêm *(n=33)* | Đường ướt *(n=103)* |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline M33 · `SegFormer-B0`** (0-shot) | Chưa fine-tune | MiT-B0 (`3,8M`) | `45,14%` | `47,65%` | `80,61%` | `88,48%` | `30,57%` | `39,11%` |
| **Nhóm cũ · Tuần 1 (`bao-cao-tuan-2026-11-30`)** | 6.996 ảnh Colab 512×512 | SegFormer-B2 (1M) | `49,27%` | `52,01%` | — | `91,81%` | — | — |
| **Nhóm cũ `phase2` · V1 `SegFormer-B5 HD`** (TTA) | Mask học viên `v6` (`1.245` ảnh) | MiT-B5 (`84,6M`) | `65,66%` | `68,99%` | `89,08%` | `93,92%` | `52,91%` | `59,71%` |
| **Nhóm cũ `phase2` · V2 `Tri-Arch 658M`** (Single) | Mask học viên `v6` (`1.245` ảnh) | 3 họ (`3` model) | `66,93%` | `70,53%` | `89,79%` | `94,35%` | `53,15%` | `59,11%` |
| **Nhóm cũ `phase2` · V2 `Tri-Arch 658M`** (MS-TTA) | Mask học viên `v6` (`1.245` ảnh) | 3 họ (`3` model) | **`67,79%`** | **`71,15%`** | **`89,96%`** | **`94,46%`** | **`53,06%`** | **`59,31%`** |
| **Mới `v8` · `EoMT-Large 1024` (CVPR 2025 · 1 model đơn!)** | Mask học viên `v8` (`2.301` ảnh thật) | Query ViT-L (`319M`) | **`69,18%`** | **`72,92%`** | **`90,27%`** | **`94,61%`** | **`56,32%`** | **`63,89%`** |
| **🏆 Mới `v8 Ultra` · 5-Family Ensemble (Single-Pass)** | Mask học viên `v8` (`2.301` ảnh thật) | **5 họ (`9` model)** | **`70,01%`** | **`73,21%`** | **`90,52%`** | **`94,76%`** | **`56,88%`** | **`65,04%`** |
| **🏆 Mới `v8 Ultra` · 5-Family Ensemble (2-Scale TTA)** | Mask học viên `v8` (`2.301` ảnh thật) | **5 họ (`9` model)** | **`70,26%`** | **`73,47%`** | **`90,59%`** | **`94,81%`** | **`57,27%`** | **`65,42%`** |
| **Δ Cải thiện (`v8 Ultra` TTA vs Nhóm cũ `phase2` TTA)** | **+1.056 ảnh thật · +8,57 đpt chất lượng mask** | **+2 họ 2025 · Per-class routing** | **`+2,47 đpt`** | **`+2,32 đpt`** | **`+0,63 đpt`** | **`+0,35 đpt`** | **`+4,21 đpt`** | **`+6,11 đpt`** |

> **Điểm nhấn ấn tượng:** Chỉ riêng **1 mô hình đơn lẻ** thế hệ mới **`EoMT-Large 1024` (Single-Pass `69,18%`)** đã vượt qua **toàn bộ tổ hợp 3 họ + MS-TTA** của bản nhóm cũ **`67,79%`** tới **`+1,39 đpt`** — và bản **`v8 Ultra` Single-Pass (`70,01%`)** vượt bản cũ Single-Pass (`66,93%`) tới **`+3,08 đpt`**, chính thức cán mốc lịch sử **`> 70%` mIoU** ngay cả ở chế độ 1 lượt chạy!

---

## 2. Năm trụ cột cải thiện làm nên bước nhảy `67,79%` → `70,26%`

### Trụ cột 1: Data-Centric AI — Nâng chất lượng & quy mô bộ nhãn học viên (`v6` → `v8`)
| Tiêu chí kiểm toán dữ liệu | Bản cũ nhóm (`v6 · student_curated_v6_1250`) | Bản mới (`v8 · student_curated_v8_triple_ai_qa`) | Cải thiện thực tế |
|---|---:|---:|---|
| Tổng ảnh huấn luyện | `1.245` ảnh *(gồm `150` ảnh ghép giả `aug_cp`)* | **`2.301` ảnh thật 100%** *(0 ảnh ghép giả)* | Gấp **2,1×** số ảnh thật (`1.095 → 2.301`) |
| Ảnh đối chiếu được trên `10k/train` | `869` ảnh | **`2.076` ảnh** | Phủ dày hơn nhiều lớp hiếm & cảnh đêm/mưa |
| **Chất lượng Mask học viên vs GT chính thức** | `62,57%` mIoU *(Pixel Acc `92,32%`, trung vị `94,8%`)* | **`71,14%` mIoU** *(18 lớp `73,17%`, trung vị **`96,96%`**)* | **`+8,57 đpt` chất lượng nhãn học viên!** |
| Làm sạch Visual QA | Chưa lọc sâu FP lớp `train` và đốm rời | **Xoá `331.513` px `train` FP**, **`6.083` đốm nhiễu** (`51.958` px) & loại **5 ảnh lỗi** | Giảm mạnh dự đoán sai tàu hoả/đốm rác |
| Rò rỉ tập Val (ID / SHA-256 / Video Clip) | `0 / 0 / 0` | **`0 / 0 / 0`** | Giữ nguyên tuyệt đối chuẩn Zero-Leakage |

### Trụ cột 2: Đột phá Kiến trúc 2025 & Per-Class Specialist Routing (`3 họ` → `5 họ`)
- **Bản cũ (`phase2`)**: Kết hợp 3 họ (`SegFormer-B5` + `DINOv2-Large` + `ConvNeXt-Large`) với **3 trọng số vô hướng cố định** `(0,40 / 0,50 / 0,10)` áp chung cho cả 19 lớp → lớp yếu vẫn bị kéo tụt bởi mô hình yếu ở lớp đó (ví dụ `DINOv2` mạnh `train` nhưng chỉ có 1 trọng số chung; chưa có kiến trúc mask-classification độ phân giải 1024p).
- **Bản mới (`v8 Ultra`)**:
  1. Bổ sung **CVPR 2025 `EoMT-Large 1024` (319M, 2-tile aspect-preserving 1024p)**: phá vỡ trần phân đoạn vật thể mảnh/nhỏ và đạt **`69,18%` mIoU chỉ với 1 mô hình đơn**.
  2. Bổ sung **Meta 2025 `EoMT-DINOv3-Large` (315M, 0% Cityscapes)**: bổ sung biểu diễn Gram-Anchored DINOv3 hoàn toàn độc lập, cực khoẻ ở `road`, `bus`, ban đêm và đường ướt (`66,22%` Single-Pass).
  3. **Per-Class Specialist Routing** hiệu chuẩn hoàn toàn trên tập dev nội bộ (`92,06%` dev mIoU): mỗi lớp giao quyền quyết định đúng cho chuyên gia giỏi nhất (ví dụ lớp cực hiếm `train` định tuyến `0,78 v8_dinov2 + 0,12 v8_dinov3 + 0,10 v8_b5`, đẩy `train` từ `7,36% → 12,63%`!).
  4. **3-Way Shared DINOv2 Stem + High-Res Fusion Grid**: chia sẻ 1 backbone `DINOv2-Large` chung cho 3 nhánh giúp chạy đồng thời **9 mô hình (`1,96B` tổng tham số)** mà **đỉnh VRAM chỉ `6,32 GB`** (gọn hơn cả RTX 3060 12GB!).

### Trụ cột 3: Đối chiếu chi tiết 19 lớp (`v8 Ultra` thắng `16 / 19` lớp)

| ID | Lớp BDD100K | Tuần 1 (Colab B2) | Nhóm cũ `phase2` (`v3` 658M TTA) | **Mới `v8 Ultra` (9M TTA)** | **Δ (`v8 Ultra` vs Nhóm cũ)** |
|---:|---|---:|---:|---:|---:|
| 17 | `motorcycle` (Xe máy) | `4,68%` | `70,20%` | **`80,74%`** | **`+10,54 đpt`** |
| 04 | `fence` (Hàng rào) | `46,92%` | `49,65%` | **`56,88%`** | **`+7,23 đpt`** |
| 18 | `bicycle` (Xe đạp) | `5,25%` | `67,26%` | **`72,96%`** | **`+5,70 đpt`** |
| 12 | `rider` (Người lái xe 2 bánh) | `0,00%` | `62,39%` | **`68,03%`** | **`+5,64 đpt`** |
| 16 | `train` (Tàu hoả) | `0,00%` | `7,36%` | **`12,63%`** | **`+5,27 đpt`** |
| 11 | `person` (Người đi bộ) | `61,47%` | `79,20%` | **`82,08%`** | **`+2,88 đpt`** |
| 15 | `bus` (Xe buýt) | `68,38%` | `86,04%` | **`88,92%`** | **`+2,88 đpt`** |
| 03 | `wall` (Tường) | `34,76%` | `33,52%` | **`35,75%`** | **`+2,23 đpt`** |
| 05 | `pole` (Cột) | `41,06%` | `61,31%` | **`63,43%`** | **`+2,12 đpt`** |
| 09 | `terrain` (Địa hình) | `44,41%` | `52,26%` | **`54,11%`** | **`+1,85 đpt`** |
| 01 | `sidewalk` (Vỉa hè) | `54,34%` | `71,19%` | **`72,57%`** | **`+1,38 đpt`** |
| 02 | `building` (Công trình) | `83,08%` | `88,97%` | **`89,98%`** | **`+1,01 đpt`** |
| 08 | `vegetation` (Cây cối) | `84,95%` | `88,18%` | **`89,03%`** | **`+0,85 đpt`** |
| 10 | `sky` (Bầu trời) | `94,22%` | `95,53%` | **`95,86%`** | **`+0,33 đpt`** |
| 13 | `car` (Ô tô) | `86,79%` | `91,15%` | **`91,41%`** | **`+0,26 đpt`** |
| 00 | `road` (Mặt đường) | `92,65%` | `96,27%` | **`96,40%`** | **`+0,13 đpt`** |
| 14 | `truck` (Xe tải) | `42,57%` | `55,59%` | `54,74%` | `-0,85 đpt` |
| 06 | `traffic light` (Đèn GT) | `45,65%` | `66,26%` | `65,30%` | `-0,96 đpt` |
| 07 | `traffic sign` (Biển báo) | `44,93%` | `65,75%` | `64,21%` | `-1,54 đpt` |
| — | **mIoU 19 lớp** | **`49,27%`** | **`67,79%`** | **`70,26%`** | **`+2,47 đpt`** |

### Trụ cột 4: Đối chiếu 9/9 điều kiện ánh sáng & thời tiết (`v8 Ultra` thắng trọn `9 / 9`)

| Điều kiện môi trường | Số ảnh Val | Nhóm cũ `phase2` (`v3` 658M TTA) | **Mới `v8 Ultra` (9M TTA)** | **Δ Tăng** |
|---|---:|---:|---:|---:|
| **Đường ướt / Mưa-Tuyết (`wet`)** | `103` | `59,31%` | **`65,42%`** | **`+6,11 đpt`** |
| **Hoàng hôn / Bình minh (`other`)** | `42` | `63,30%` | **`67,95%`** | **`+4,65 đpt`** |
| **Ban đêm (`night`)** | `33` | `53,06%` | **`57,27%`** | **`+4,21 đpt`** |
| **Có tuyết (`snowy`)** | `90` | `58,55%` | **`62,76%`** | **`+4,21 đpt`** |
| **Âm u / Nhiều mây (`overcast`)** | `271` | `65,48%` | **`69,35%`** | **`+3,87 đpt`** |
| **Trời mưa (`rainy`)** | `57` | `61,42%` | **`64,98%`** | **`+3,56 đpt`** |
| **Ban ngày (`day`)** | `923` | `68,05%` | **`70,38%`** | **`+2,33 đpt`** |
| **Quang đãng (`clear`)** | `580` | `68,69%` | **`70,85%`** | **`+2,16 đpt`** |
| **Đường khô (`dry`)** | `895` | `68,37%` | **`70,49%`** | **`+2,12 đpt`** |

### Trụ cột 5: Đại tu Giao diện `SegVision Studio` & Chuyển sang Zero-Setup Đa Nền Tảng
Bản cũ `phase2` gặp 5 rào cản lớn khi người khác tải về dùng lại:
1. README hardcode đường dẫn máy cá nhân (`D:\VisualCode\.venv\Scripts\python.exe`), `m33-inference` bị tách rời không chạy độc lập được, và báo lỗi thiếu thư viện trên Python mới.
2. Quá trình huấn luyện `v8 Ultra` ban đầu chạy trên card **AMD Radeon RX 7900 XT (ROCm)** — nếu giữ nguyên script/env sẽ khó chạy trên máy dùng **NVIDIA CUDA / Apple Silicon / CPU / Google Colab**.
3. Giao diện CustomTkinter cũ có **`1.213` widget / `362` Canvas**, gây khựng **`404 ms`** + chớp trắng mỗi lần thu/mở trên Windows Taskbar, chuyển tab mất `300–773 ms`, kéo độ phủ giật ở `~3 FPS` và khung ảnh bị cố định nhỏ `435×245`.

**Giải pháp toàn diện trong bản GitHub mới này:**
- **Zero-Setup 1-Click cho mọi hệ máy**:
  - Windows: nhấp đúp [`RUN_M33_STUDIO.bat`](RUN_M33_STUDIO.bat) (tự tạo `.venv`, tự dò **NVIDIA GPU → cài PyTorch CUDA 12.4** / giữ **AMD ROCm** / fallback **CPU**, cài đủ `requirements.txt` và mở ngay Studio).
  - Linux / macOS: chạy `bash run_m33.sh` (hỗ trợ **NVIDIA CUDA / AMD ROCm / Apple Silicon MPS / CPU**).
  - Trình duyệt (không cần cài gì trên máy): mở [`notebooks/M33_v8_Ultra_ZeroSetup_Colab.ipynb`](notebooks/M33_v8_Ultra_ZeroSetup_Colab.ipynb) bằng 1 click trên **Google Colab** (tự fallback `bfloat16 → float16` cho GPU Tesla T4 miễn phí!).
  - Tích hợp sẵn **`assets/demo_samples/` (8 ảnh BDD100K Val thật + 8 GT thật đủ Ngày/Đêm/Mưa/Tuyết/Hoàng hôn)** + tự tải Baseline 15 MB và script [`scripts/download_weights.py`](scripts/download_weights.py) tải thẳng bản xịn nhất từ **GitHub Releases**.
- **Tối ưu hiệu năng UI đo thực tế trên Windows**:
  - Widget / Canvas: `1.213 / 362` → **`173 / 35` (-90% canvas)**.
  - Mở lại từ Windows Taskbar: `404,3 ms` → **`67,5 ms`** (**6,0× nhanh hơn**, đồng bộ Win32 DWM titlebar + brush nền không nháy trắng, không chớp mất icon Taskbar).
  - Chuyển 4 tab: `300–773 ms` → **`40–65 ms`** (`0,25 ms` warm), chuyển mục con Báo cáo **`0,04 ms`**.
  - Nâng cấp trình diễn: khung 2×2 tự co giãn kín màn hình, chế độ **`Kéo rèm A | B` (`202 FPS`)**, **`Click-to-Spotlight 1 lớp`**, 3 thẻ KPI + thanh tiến độ IoU từng lớp, Val prefetch `9,3 ms`, phím tắt `←/→/R/Space/Esc`.
