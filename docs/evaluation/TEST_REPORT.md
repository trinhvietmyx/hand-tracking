# Kiểm thử Stream7

| Phép kiểm tra | Kết quả đã xác minh | Phạm vi |
|---|---|---|
| `.\run.bat check` | ready, đủ 7 nhãn, Control OFF | Cấu hình 20 × 44 ở 20 Hz, có checkpoint và Hand Landmarker |
| `.\run.bat test` | 209/209 đạt | Kiểm thử tự động trên máy dự án |
| Đối chiếu SHA-256 | Trùng khớp | `candidate/model.pt` và [báo cáo xác thực](MODEL_EVALUATION.md) |

## Đánh giá tập test

`dataset-check --split test` trả về `valid` với kích thước 4.571 × 20 × 44. Lệnh `evaluate --split test` ghi nhận 4.153 dự đoán đúng, accuracy 90,86% và Macro-F1 0,5240. Đã đối chiếu số mẫu, đường chéo và Macro-F1 từ [ma trận nhầm lẫn](MODEL_EVALUATION.md).

## Thí nghiệm E5–E7

Đã kiểm tra lại 21 ma trận validation sau khi nạp checkpoint. Bốn kiểm thử mới bao phủ tay tĩnh, đạo hàm cổ tay, mở/chụm ngón và biến đổi đặc trưng không dùng mẫu tương lai. [Báo cáo ứng viên](../research/STREAM7_E5_E7.md).

## Replay xác nhận cử chỉ

[Replay validation](../evaluation/STREAM7_E5_SEQUENCE.md) trên 175 lượt cho F1 sự kiện 65,48% với baseline và 70,42% với E5 sau khi bổ sung nhận diện chuỗi. E5 đúng 100 lượt, gồm 13/28 lượt vuốt trái và 4/6 cặp Zoom đúng thứ tự. Có 7 lần nhầm nền so với 13 của baseline. Giữ baseline làm mặc định trong khi chờ thử webcam độc lập.

Sáu kiểm thử mới kiểm tra chu trình Zoom, dao động ngắn, mất tay, hướng và độ dịch cổ tay, xóa trạng thái khi chuyển Control, giới hạn đổi chiều và phục hồi sau khi tay trở lại. [Mã kiểm thử](../../tests/test_sequence_motion.py).

## Bằng chứng webcam

Phiên `experiments/ipn_hands/webcam-ipn7/throw_lr_20261219_154403_226892-report.json` chỉ thử trái và phải với Control OFF. Trong 16 lượt có 2 đúng, 13 bỏ sót, 1 sai nhãn và 0 lặp. Đây là phiên chẩn đoán hai hướng tại thời điểm ghi log. Không suy rộng sang sáu cử chỉ hoặc phiên bản bộ điều khiển khác.

Cần [thử đủ sáu cử chỉ](IPN7_WEBCAM_PILOT.md), [nghiệm thu độc lập](REALTIME_EVALUATION.md) và xác minh lệnh thật.
