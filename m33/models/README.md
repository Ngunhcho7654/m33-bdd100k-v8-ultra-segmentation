# Kiến trúc 5 Họ Mô Hình M33 (`v8 Ultra · 70,26% mIoU`)

Toàn bộ 5 họ mô hình đều **0% pretrained trên BDD100K** và **khác kiến trúc hoàn toàn với 3 teacher Swin-Large** dùng sinh mask nháp `v8`:

| Họ | Mô hình | Pretrain nguồn (`0% BDD100K`) | Tham số | Độ phân giải | Điểm 998 Val đơn lẻ (SP) | Vai trò chuyên biệt trong `v8 Ultra` |
|---|---|---|---:|---|---:|---|
| **Họ 1** | `ConvNeXt-Large UPerNet` | ImageNet / ADE20K | `234,9M` | `576×1024` | `64,01%` | CNN thuần `stride-4`, khoẻ ở `sky`, ban đêm (`55,54%`) & `bicycle` |
| **Họ 2** | `SegFormer-B5` (MiT-B5) | Cityscapes | `84,6M` | `576×1024` | `64,52%` | Gọn nhẹ cho Video/ONNX, mạnh ở vật nhỏ `pole / sign / person / rider` |
| **Họ 3** | `DINOv2-Large UPerNet` | Meta LVD-142M (SSL) | `338,7M` | `560×1008` | `65,18%` | Ngữ cảnh toàn cục, chuyên gia số 1 cho **`train (11,16%)`**, `fence`, `bus` |
| **Họ 4** | **`EoMT-DINOv3-Large 512`** | **Meta 2025 DINOv3 (1.7B) + ADE20K (`0% Cityscapes`)** | `314,8M` | `576×1024` (2-tile `512p`) | **`66,22%`** (`18c: 69,51%`) | Đại diện nền tảng 2025 độc lập, cực mạnh `road (96,22%)`, `bus (87,45%)`, `night` |
| **Họ 5** | **`EoMT-Large 1024` (CVPR 2025)** | Cityscapes (`0% BDD100K`) | `319,0M` | `704×1280` (2-tile `1024p`) | **`69,18%`** (`18c: 72,92%`) | 100 Masked-Attention Queries + Ultra-HD `1024×1862`: đột phá `person (82,23%)`, `motorcycle (78,76%)`, `bicycle (71,73%)`, `rider (67,68%)`, `pole/sign/light`, `night (56,32%)` |

## Cách ghép `student-v8-ultra-ensemble-hd` (`70,01%` SP / `70,26%` TTA)
- Kết hợp 5 mô hình `v8` (đủ 5 họ) + 4 chuyên gia `v6/v7` độ phủ nhãn cao `89,3%` (tổng 9 checkpoint trong `bfloat16`, chỉ tốn `~7–8 GB VRAM` khi suy luận tuần tự → chạy mượt trên cả **RTX 3060 12GB** lẫn **RX 7900 XT 20GB**).
- **Hiệu chỉnh 0% rò rỉ Val:** định tuyến trọng số chuyên gia theo từng lớp (`class_weights [9×19]`) trên tập Dev ẩn `dev_127` / `dev_230` (đạt `92,06%` trên `dev_127`), đặc biệt tách riêng lớp `train` về nhánh `v8 DINOv2 (0.78) + v8 DINOv3 (0.12) + v8 B5 (0.10)` → đưa `train` lên **`12,63%`**.
- **Tối ưu tốc độ & độ nét trong `m33/models/loader.py`:** chia sẻ 14 tầng đầu đóng băng cho 3 bản `DINOv2-Large` (`0.00000000` sai số) và giữ nguyên lưới hợp nhất `(256×455)` tương ứng độ phân giải `1024p` của `EoMT-1024`.
