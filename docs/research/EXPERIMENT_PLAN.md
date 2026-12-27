# Giao thức thực nghiệm Stream7

1. Chuẩn bị [MPHands và sáu cử chỉ](../data/DATA_PREPROCESSING.md) với phân chia 30/7/13 người. Giữ chung tập xác thực cho ba seed 42, 123, 2026.
2. So sánh Macro-F1 trên validation. Lưu epoch, loss, ma trận nhầm lẫn và độ bao phủ cửa sổ. [Kết quả huấn luyện](TRAINING_RESULTS.md).
3. Phát lại với cấu hình được ghi kèm báo cáo. Đếm lượt đúng, bỏ sót, sai nhãn, lặp và kích hoạt nhầm theo phút nền. Phân biệt các phiên bản quy tắc xác nhận trong [lịch sử checkpoint](CHECKPOINTS.md).
4. Khóa cấu hình trước khi đánh giá test. Ghi rõ tập test IPN từng được xem ở giai đoạn nghiên cứu trước. Không dùng kết quả đó để chọn checkpoint Stream7.
5. Chạy [thử sơ bộ](../evaluation/IPN7_WEBCAM_PILOT.md) rồi [đánh giá độc lập](../evaluation/REALTIME_EVALUATION.md). Tách kết quả xác nhận và phát lệnh thực.




## [E5–E7](STREAM7_E5_E7.md)

Chọn cấu hình bằng Macro-F1 validation trung bình ba seed, sau đó chọn seed tốt nhất trong cấu hình đó và chỉ chấm test ứng viên đã khóa.
