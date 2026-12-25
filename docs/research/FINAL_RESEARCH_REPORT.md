# Tổng kết nghiên cứu IPN HandS Stream7

**Ứng viên E5 α=0** đạt Macro-F1 validation trung bình 0,8455 qua ba seed. Checkpoint seed 2026, epoch 10 đạt Macro-F1 test 0,7230 so với 0,5240 của baseline. Webcam vẫn dùng baseline. [Báo cáo E5–E7](../research/STREAM7_E5_E7.md)

[Replay validation](../evaluation/STREAM7_E5_SEQUENCE.md) trên 175 lượt cho F1 sự kiện 65,48% với baseline và 70,42% với E5 sau khi bổ sung nhận diện chuỗi. E5 đúng 100 lượt, gồm 13/28 lượt vuốt trái và 4/6 cặp Zoom đúng thứ tự. Có 7 lần nhầm nền so với 13 của baseline. Giữ baseline làm mặc định trong khi chờ thử webcam độc lập.

## Mô hình mặc định

Hệ thống nhận diện bốn hướng vuốt, mở ngón, chụm ngón và nền. LSTM một tầng 32 đơn vị xử lý chuỗi 20 × 44. Bộ điều khiển kết hợp dự đoán với chuyển động cổ tay và độ mở ngón. Luồng ngón tay có thể trực tiếp xác nhận tăng hoặc giảm âm lượng.

## Kết quả và giới hạn

- [Huấn luyện](TRAINING_RESULTS.md) trên MPHands với 30 người, xác thực trên 7 người và dành 13 người cho kiểm thử. Macro-F1 xác thực trung bình ba seed đạt 0,6376. Seed 42 tại epoch 19 đạt 0,6666.
- [Đánh giá cửa sổ](../evaluation/MODEL_EVALUATION.md) trên validation cho thấy accuracy 92,37% trên 1.756 cửa sổ đủ điều kiện. Nền chiếm 1.651 cửa sổ. ZOOM_IN có F1 thấp nhất (0,4190), với precision 0,2895 và recall 0,7586.
- **Test trên 13 người** đạt accuracy 90,86% và Macro-F1 0,5240, giảm 0,1426 so với Macro-F1 validation của cùng checkpoint. Chấm được 4.571/7.873 cửa sổ (58,06%). Nền chiếm 95,19% số mẫu được chấm. Có 372/418 lỗi do nhận nền thành cử chỉ. ZOOM_IN có F1 thấp nhất (0,3354). Tập test IPN từng được xem ở các giai đoạn nghiên cứu trước.
- [Phát lại](CHECKPOINTS.md) ghi nhận các phiên bản bộ lọc khác nhau. Cần ghi cả phiên bản mã và cấu hình vì cùng checkpoint có thể tạo chuỗi lệnh khác nhau.
- [Kiểm thử](../evaluation/TEST_REPORT.md) xác nhận cấu hình và phần mềm. Vẫn cần [nghiệm thu webcam độc lập](../evaluation/REALTIME_EVALUATION.md) để kết luận đạt mục tiêu triển khai.
