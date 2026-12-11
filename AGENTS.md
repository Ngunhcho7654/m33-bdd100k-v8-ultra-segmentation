# AGENTS.md · M33 BDD100K Semantic Segmentation (`v8 Ultra`)

## Nguyên tắc bất biến
1. **Không sửa thư mục gốc cũ** `d:\m33-bdd100k-data-centric-segmentation` hay `m33-bdd100k-v3`.
2. **Không push lên GitHub** khi chưa có yêu cầu rõ ràng.
3. **Chống rò rỉ dữ liệu 3 lớp (`verify_zero_leakage`)**: luôn kiểm tra không trùng `Image ID`, `image_sha256` và `clip_id` (`id.split('-')[0]`) giữa `train`, `dev` và `eval` (998 Val khoá SHA-256 `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`).
4. **0% sao chép GT train & 0% BDD100K pretrained**: toàn bộ mask train đều từ quy trình AI pre-label + Visual QA (`student_curated_v8_triple_ai_qa_cvat.zip`); toàn bộ 5 họ student xuất phát từ trọng số công khai ngoài BDD100K.
5. **Không gian nhãn chuẩn**: `0..18` theo Cityscapes/BDD100K (`m33/core/labels.py`) và `255 = IGNORE`. Luôn dùng `normalize_image_id()` cho mask `_train_id.png`.
6. **Tương thích phần cứng kép**:
   - **AMD RX 7900 XT 20 GB (ROCm 7.2.1)** & **NVIDIA RTX 3060 12 GB+ (CUDA 12.x)**.
   - Yêu cầu **`transformers>=5.0.0`** để nạp `EomtForUniversalSegmentation` (`EoMT-Large 1024`) và `EomtDinov3ForUniversalSegmentation` (`EoMT-DINOv3-Large`). Không gọi `cv2.imshow()`.
7. **Không can thiệp phép chấm mIoU Val**: bộ lọc khử mui xe (`m33/core/ego_filter.py`) chỉ áp dụng ở bước hiển thị trực quan (GUI / CLI overlay / ảnh báo cáo).
