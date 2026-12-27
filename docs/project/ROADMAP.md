# Lộ trình Stream7

Đã tích hợp LSTM 1 × 32, đầu vào 20 × 44, sáu cử chỉ và nền. [Tiến độ](IMPLEMENTATION_PROGRESS.md).

1. Đã [so sánh replay](../evaluation/STREAM7_E5_SEQUENCE.md). Thử riêng baseline và E5 mới trên webcam với cùng điều kiện. Ưu tiên chụm rồi mở, vuốt trái, chuyển hướng và thu tay tự nhiên. Khóa cấu hình và phiên bản bộ điều khiển cho đợt đo. Đối chiếu checkpoint và manifest, lưu mã phiên.
2. Kiểm tra nhận nhầm nền thành mở ngón và bỏ sót vuốt ngang. So sánh trên cùng dữ liệu xác thực trước khi thay đổi cấu hình.
3. Chạy [60 lượt sơ bộ](../evaluation/IPN7_WEBCAM_PILOT.md), sau đó [nghiệm thu nhiều người](../evaluation/REALTIME_EVALUATION.md). Báo cáo riêng từng cử chỉ, độ trễ, kích hoạt sai và lệnh lặp.
4. Giữ [kết quả test](../evaluation/MODEL_EVALUATION.md) làm mốc của checkpoint đã chọn. Dùng validation khi điều chỉnh mô hình và thu phiên độc lập để đánh giá thay đổi.
