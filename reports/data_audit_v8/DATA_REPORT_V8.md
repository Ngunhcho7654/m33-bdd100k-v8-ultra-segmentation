# Báo Cáo Kiểm Toán & Vòng Lặp Dữ Liệu M33 (`v7 → v8 Triple-AI Native-HD + Visual QA`)

- **Tệp dữ liệu mới (giữ nguyên `v6` & `v7`)**: `data/student_masks/student_curated_v8_triple_ai_qa_cvat.zip`
- **Quy mô**: **2,301 ảnh 100% video thật** (`+1,207` ảnh mới chọn lọc từ `10k/train`, tăng **2.1×** so với `v7` `1,093` ảnh; `0` ảnh Copy-Paste tổng hợp).
- **Nguyên tắc M33 tuyệt đối**: **0% sao chép pixel từ nhãn GT `10k/train`**; **0% rò rỉ 998 Val** (`ID = 0`, `Video = 0`, `SHA-256 = 0`).
- **Quy trình sinh mask nháp AI + QA**: Bộ 3 AI Teacher kiến trúc Swin-Large chạy Native-HD `736×1280` Flip-TTA (`0.20 Mask2Former-Cityscapes + 0.30 OneFormer-Cityscapes + 0.50 Mask2Former-Mapillary-Vistas`, tách kênh `Ego/CarMount/Bridge/Tunnel -> 255 IGNORE`) kết hợp **Visual QA 100%** trên toàn bộ 46 ca `train` và 16 ca độ phủ thấp nhất.

## 1. Kết quả kiểm toán hậu kỳ độc lập (`v7` vs `v8`, đọc độc lập trên ảnh khớp `10k/train`)

- Số ảnh `v8` khớp `10k/train` để kiểm toán độc lập: **2,076 ảnh** (so với `868` ảnh của `v7`).
- Độ phủ pixel gán nhãn: **77.90%** | Trung vị khớp pixel vs UC Berkeley GT: **96.96%**.
- **Mask mIoU 19 lớp (vùng đã gán)**: **`71.14%`** (so với `v7`: `66.56%`, **`+4.58 đpt`**!).
- **Mask mIoU 18 lớp (bỏ `train`)**: **`73.17%`** (so với `v7`: `66.36%`, **`+6.81 đpt`**!).
- Đã làm sạch phẫu thuật **331,513 px** dương tính giả `train` (trụ cầu SFO, tường cao tốc, xe buýt Lyft, cọc rào chắn cam) và **6,083** đốm nhiễu `<25 px`.

## 2. Chi tiết 19 lớp trong bộ dữ liệu `v8`

| Lớp BDD100K | Số ảnh có lớp | Tổng pixel train | Mask IoU vs GT | Lệch biên chính |
|---|---:|---:|---:|---|
| `road` | 2,290 | 453,140,528 | **94.03%** | clean |
| `sidewalk` | 1,899 | 43,793,406 | **74.24%** | -> road (10.7%) |
| `building` | 2,109 | 297,574,583 | **88.54%** | -> vegetation (3.3%) |
| `wall` | 588 | 13,701,585 | **59.20%** | -> building (16.2%) |
| `fence` | 1,029 | 26,401,522 | **72.31%** | -> wall (6.5%) |
| `pole` | 2,186 | 16,178,942 | **56.91%** | -> building (12.4%) |
| `traffic light` | 1,156 | 2,651,350 | **50.47%** | -> building (26.8%) |
| `traffic sign` | 1,710 | 6,405,025 | **74.30%** | -> building (7.6%) |
| `vegetation` | 2,133 | 258,239,654 | **86.79%** | clean |
| `terrain` | 671 | 15,134,361 | **54.79%** | -> vegetation (16.3%) |
| `sky` | 2,175 | 294,606,751 | **93.94%** | clean |
| `person` | 1,001 | 6,274,489 | **73.12%** | -> building (6.3%) |
| `rider` | 282 | 1,037,157 | **67.20%** | -> car (11.1%) |
| `car` | 2,233 | 159,152,652 | **89.30%** | clean |
| `truck` | 631 | 34,621,991 | **77.84%** | -> car (15.0%) |
| `bus` | 277 | 19,036,760 | **85.91%** | -> car (4.4%) |
| `train` | 36 | 1,018,283 | **34.65%** | -> truck (29.0%) |
| `motorcycle` | 204 | 1,435,285 | **77.24%** | -> car (7.4%) |
| `bicycle` | 395 | 1,525,835 | **40.94%** | -> building (21.1%) |
