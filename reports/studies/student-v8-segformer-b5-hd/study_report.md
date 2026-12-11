# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-v8-segformer-b5-hd`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `None`)
- **Cấu hình cố định**: `576 × 1024`, `seed = 33`, `epochs <= 10`, `LR = 3.5e-05` (`head × 3.5`), `CE + Dice (0.3)`, `EMA (0.985)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 2071` ảnh | `dev = 230` ảnh | `eval (10K Val khóa) = 998` ảnh (`19/19` lớp có GT, chế độ `full10k`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **45.14%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (77.9% phủ pixel) | 2071 | 6 | **64.52%** | **+19.38 đpt** | — |

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 19 | 46.03% | **64.80%** | +18.77 đpt |
| Hoàng hôn / Bình minh (other) | 42 | 19 | 39.25% | **57.38%** | +18.14 đpt |
| Ban đêm (night) | 33 | 15 | 30.57% | **52.82%** | +22.25 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Đường khô (dry) | 895 | 19 | 45.68% | **64.81%** | +19.13 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | 39.11% | **59.19%** | +20.08 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 580 | 19 | 45.67% | **65.39%** | +19.72 đpt |
| Âm u / Nhiều mây (overcast) | 271 | 19 | 43.66% | **61.00%** | +17.35 đpt |
| Trời mưa (rainy) | 57 | 19 | 35.95% | **55.14%** | +19.19 đpt |
| Có tuyết (snowy) | 90 | 18 | 44.12% | **59.55%** | +15.43 đpt |

![Biểu đồ 3 chiều 19 lớp và điều kiện](per_class_comparison.png)

![Đường cong huấn luyện Loss & Dev mIoU](training_curves.png)

## 3. Kiểm toán trực tiếp chất lượng mask học viên

- Tổng ảnh học viên: **2301** (khớp BDD100K 10K chính thức: **2076** ảnh).
- Độ phủ pixel đã gán (`!= 255`): **77.90%** | Số lớp có mặt: **19/19**.
- Độ khớp trực tiếp **Mask học viên vs Mask chính thức (toàn ảnh)**: mIoU = **60.18%**.
- Độ khớp **chỉ trên vùng học viên đã gán**: mIoU = **71.14%**.

| Nhãn chuẩn BDD100K | Học viên gán thành | Số pixel lệch | Tỷ lệ trên lớp chuẩn |
|---|---|---:|---:|
| `truck` | `car` | 5,435,069 | 15.0% |
| `sidewalk` | `road` | 3,849,923 | 10.7% |
| `terrain` | `vegetation` | 3,435,269 | 16.3% |
| `terrain` | `road` | 2,529,833 | 12.0% |
| `wall` | `building` | 2,188,352 | 16.2% |
| `pole` | `building` | 1,791,111 | 12.4% |
| `pole` | `vegetation` | 1,167,626 | 8.1% |
| `traffic light` | `building` | 837,087 | 26.8% |

## 4. Bảng IoU chi tiết đủ 19 lớp trên BDD100K 10K Val

| Lớp BDD100K | Pixel GT (Val) | Pixel train HV | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| `road` | 198,206,875 | 453,140,528 | 89.72% | **95.66%** | +5.94 đpt |
| `sidewalk` | 18,870,661 | 43,793,406 | 50.20% | **68.08%** | +17.88 đpt |
| `building` | 137,033,711 | 297,574,583 | 76.48% | **87.70%** | +11.23 đpt |
| `wall` | 3,282,730 | 13,701,585 | 16.44% | **32.82%** | +16.38 đpt |
| `fence` | 7,419,645 | 26,401,522 | 27.07% | **50.32%** | +23.24 đpt |
| `pole` | 8,917,697 | 16,178,942 | 37.02% | **56.60%** | +19.58 đpt |
| `traffic light` | 1,247,325 | 2,651,350 | 34.47% | **58.03%** | +23.56 đpt |
| `traffic sign` | 2,124,253 | 6,405,025 | 34.13% | **54.21%** | +20.08 đpt |
| `vegetation` | 142,140,543 | 258,239,654 | 81.23% | **87.61%** | +6.38 đpt |
| `terrain` | 8,394,806 | 15,134,361 | 38.72% | **48.35%** | +9.64 đpt |
| `sky` | 165,069,223 | 294,606,751 | 90.67% | **95.30%** | +4.63 đpt |
| `person` | 2,279,864 | 6,274,489 | 55.18% | **75.23%** | +20.05 đpt |
| `rider` | 91,022 | 1,037,157 | 29.20% | **55.49%** | +26.29 đpt |
| `car` | 83,391,630 | 159,152,652 | 80.91% | **90.32%** | +9.41 đpt |
| `truck` | 9,351,817 | 34,621,991 | 26.37% | **50.87%** | +24.50 đpt |
| `bus` | 5,795,084 | 19,036,760 | 22.70% | **82.71%** | +60.01 đpt |
| `train` | 109,005 | 1,018,283 | 0.00% | **6.68%** | +6.68 đpt |
| `motorcycle` | 218,461 | 1,435,285 | 35.85% | **68.91%** | +33.06 đpt |
| `bicycle` | 145,602 | 1,525,835 | 31.38% | **61.01%** | +29.64 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
