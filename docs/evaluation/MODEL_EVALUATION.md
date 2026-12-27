# Đánh giá phân loại Stream7

**Ứng viên E5 α=0** đạt Macro-F1 validation trung bình 0,8455 qua ba seed. Checkpoint seed 2026, epoch 10 đạt Macro-F1 test 0,7230 so với 0,5240 của baseline. Webcam vẫn dùng baseline. [Báo cáo E5–E7](../research/STREAM7_E5_E7.md)

[Replay validation](../evaluation/STREAM7_E5_SEQUENCE.md) trên 175 lượt cho F1 sự kiện 65,48% với baseline và 70,42% với E5 sau khi bổ sung nhận diện chuỗi. E5 đúng 100 lượt, gồm 13/28 lượt vuốt trái và 4/6 cặp Zoom đúng thứ tự. Có 7 lần nhầm nền so với 13 của baseline. Giữ baseline làm mặc định trong khi chờ thử webcam độc lập.

## Mô hình mặc định

| Checkpoint seed 42, epoch 19 | Validation | Test |
|---|---:|---:|
| Số người | 7 | 13 |
| Cửa sổ đủ điều kiện | 1.756/4.171 (42,10%) | 4.571/7.873 (58,06%) |
| Dự đoán đúng | 1.622/1.756 | 4.153/4.571 |
| Accuracy | 92,37% | 90,86% |
| Macro-precision | 0,5402 | 0,4130 |
| Macro-recall | 0,9462 | 0,8370 |
| Macro-F1 | 0,6666 | **0,5240** |

## Kết quả test

Kiểm tra manifest xác nhận ba nhóm 30/7/13 người không giao nhau. Checkpoint chọn trên validation được giữ nguyên khi chấm test. Tập test IPN từng được xem trong các nghiên cứu trước. Kết quả mô tả hiệu năng trên tập này, chưa đo khả năng phát lệnh trên webcam.

Trong 7.873 cửa sổ ứng viên, 3.229 thiếu điểm mốc hoặc ngữ cảnh và 73 bị loại do hướng khác. Chỉ số phân loại tính trên 4.571 cửa sổ còn lại.

| ID | Nhãn | Số mẫu | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|
| 0 | BACKGROUND | 4351 | 0,9952 | 0,9145 | 0,9532 |
| 1 | SWIPE_LEFT | 30 | 0,2320 | 0,9667 | 0,3742 |
| 2 | SWIPE_RIGHT | 24 | 0,3810 | 1,0000 | 0,5517 |
| 3 | SWIPE_UP | 39 | 0,2963 | 0,8205 | 0,4354 |
| 4 | SWIPE_DOWN | 36 | 0,3500 | 0,7778 | 0,4828 |
| 5 | ZOOM_IN | 51 | 0,2455 | 0,5294 | 0,3354 |
| 6 | ZOOM_OUT | 40 | 0,3908 | 0,8500 | 0,5354 |

### Ma trận nhầm lẫn trên test

Hàng là nhãn thật, cột là nhãn dự đoán. ID theo bảng trên.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3979 | 96 | 31 | 76 | 50 | 83 | 36 |
| 1 | 1 | 29 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 3 | 2 | 0 | 3 | 32 | 2 | 0 | 0 |
| 4 | 8 | 0 | 0 | 0 | 28 | 0 | 0 |
| 5 | 2 | 0 | 5 | 0 | 0 | 27 | 17 |
| 6 | 6 | 0 | 0 | 0 | 0 | 0 | 34 |

### Phân tích lỗi

- Nền chiếm 4.351/4.571 cửa sổ (95,19%). Nếu luôn chọn nền, accuracy sẽ đạt 95,19% nhưng bỏ sót toàn bộ cử chỉ. Vì vậy cần xem Macro-F1 cùng với accuracy.
- Mô hình nhận đúng nhãn của 174/220 cửa sổ cử chỉ. Trong 418 lỗi có 372 lần nhận nền thành cử chỉ, 19 lần nhận cử chỉ thành nền và 27 lần nhầm giữa các cử chỉ. Đây là dự đoán trước bộ xác nhận lệnh.
- ZOOM_IN có F1 thấp nhất (0,3354). Trong 51 cửa sổ mở ngón, 17 bị nhận thành chụm ngón. SWIPE_LEFT có recall 0,9667 nhưng precision chỉ 0,2320 vì 96 cửa sổ nền bị nhận là vuốt trái.

### Tái lập

```powershell
.\run.bat --config configs/ipn_hands_stream7.json dataset-check --split test
.\run.bat --config configs/ipn_hands_stream7.json evaluate --split test
```

Báo cáo cục bộ nằm tại `experiments/local-artifacts/ipn-hands-stream7/candidate/evaluation.json`. Đã kiểm tra SHA-256 checkpoint trùng bản validation và SHA-256 manifest trùng hồ sơ huấn luyện.

## Kết quả validation


Checkpoint seed 42, epoch 19 dự đoán đúng **1.622/1.756 cửa sổ** (92,37%). **Macro-F1 đạt 0,6666**. Lớp nền chiếm 1.651 cửa sổ. Vì vậy cần đọc F1 từng lớp cùng với độ chính xác chung.

Trong 4.171 cửa sổ ứng viên, 1.756 đủ điều kiện chấm (42,10%). Có 2.331 cửa sổ thiếu dấu tay hoặc thiếu ngữ cảnh và 84 cửa sổ bị loại do hướng khác. Các tỷ lệ dưới đây chỉ áp dụng cho phần được chấm.

| ID | Nhãn | Số mẫu | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|
| 0 | BACKGROUND | 1651 | 1,0000 | 0,9237 | 0,9603 |
| 1 | SWIPE_LEFT | 13 | 0,4333 | 1,0000 | 0,6047 |
| 2 | SWIPE_RIGHT | 17 | 0,6296 | 1,0000 | 0,7727 |
| 3 | SWIPE_UP | 15 | 0,3750 | 1,0000 | 0,5455 |
| 4 | SWIPE_DOWN | 14 | 0,5833 | 1,0000 | 0,7368 |
| 5 | ZOOM_IN | 29 | 0,2895 | 0,7586 | 0,4190 |
| 6 | ZOOM_OUT | 17 | 0,4706 | 0,9412 | 0,6275 |

### Ma trận nhầm lẫn trên validation

Hàng là nhãn thật, cột là nhãn dự đoán. ID theo bảng trên.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1525 | 17 | 10 | 25 | 10 | 53 | 11 |
| 1 | 0 | 13 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 17 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 15 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 14 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 22 | 7 |
| 6 | 0 | 0 | 0 | 0 | 0 | 1 | 16 |

Nguồn cục bộ là `experiments/local-artifacts/ipn-hands-stream7/candidate/validation.json`. SHA-256 của checkpoint đã đối chiếu với báo cáo là `b9d61f2705e12490cc2a0042d9a90cd6e7846ad238189312524393555f8366a8`.

[Chọn checkpoint](../research/TRAINING_RESULTS.md) · [Thử webcam](REALTIME_EVALUATION.md)
