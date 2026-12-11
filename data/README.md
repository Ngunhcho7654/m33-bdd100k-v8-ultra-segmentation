# Dữ liệu & Kiểm toán Mask Học Viên (`v8 Clean Real · 2.301 ảnh`)

## 1. Cấu trúc thư mục dữ liệu
- `bdd100k/images/10k/` & `bdd100k/labels/sem_seg/`: Bộ BDD100K 10K chính thức (`train` / `val` / `test`).
- `splits/bdd100k_val_locked.json`: Tập **998 ảnh Val khoá cứng** (`SHA-256: c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`, loại 2 ảnh lỗi `80a9e37d-e4548ac1` & `9342e334-33d167eb`).
- `metadata/val10k_tags.csv`: Nhãn điều kiện thời gian (`day / other / night`), mặt đường (`dry / wet`) và thời tiết (`clear / overcast / rainy / snowy`).
- `student_masks/student_curated_v8_triple_ai_qa_cvat.zip`: Bộ mask học viên `v8` gồm **2.301 ảnh BDD100K thật 100%** (kèm 15 ảnh bổ sung `v6_extra_images/` thuộc BDD100K 100K).

## 2. Nguồn ảnh & Kiểm toán chống rò rỉ (0% Val, 0% Dữ liệu ngoài)
| Hạng mục | Số liệu thực tế (`v8`) |
|---|---:|
| Tổng số ảnh thật (0 ảnh Copy-Paste giả) | **2.301** |
| Từ `BDD100K 10k/train` (khớp GT để kiểm toán độc lập) | **2.076** (90,2%) |
| Từ `BDD100K 10k/test` + `100k` (kế thừa từ `v6`, không có GT công khai) | **225** (`210 + 15`) |
| Trùng `BDD100K 10k/val` theo **ID / Video Clip / SHA-256** | **0 / 0 / 0** |
| Ảnh từ bộ dữ liệu ngoài BDD100K | **0** |

## 3. Quy trình tạo & làm sạch mask `v8` (Data-Centric Loop)
1. **Triple Swin-Large Teacher (Native-HD `736×1280` + Flip-TTA, 0% BDD100K):** kết hợp `0.20 Mask2Former-CS + 0.30 OneFormer-CS + 0.50 Mask2Former-MV`; pixel bất đồng đẩy về `IGNORE (255)` (giữ `77,9%` vùng sạch nhất).
2. **Visual QA hậu kiểm:** xoá sạch `331.513 px` gán nhầm `train` (cầu, tường chống ồn...), lọc `6.083` đốm nhiễu `<25 px` (`51.958 px`), loại `5` ảnh hỏng → giữ `36` ảnh tàu thật sạch (`1,02M px`).
3. **Kiểm toán độc lập sau đóng băng** ([DATA_REPORT_V8.md](../reports/data_audit_v8/DATA_REPORT_V8.md)) trên `2.076` ảnh khớp `10k/train`:
   - **Mask vs GT mIoU 19 lớp:** `66,56% (v7) → 71,14% (v8)` (**+4,58 đpt**)
   - **Mask vs GT mIoU 18 lớp:** `73,17%` | **Độ khớp pixel trung vị:** **`96,96%`**
