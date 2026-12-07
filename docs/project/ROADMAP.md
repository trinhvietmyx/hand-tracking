# Tiến độ nghiên cứu

Dữ liệu chính cho thí nghiệm mới là IPN HandS từ nguồn tác giả. Pipeline tự thu được lưu làm đối chiếu và hỗ trợ demo cũ.

- Đã triển khai tải nguồn, kiểm tra checksum, chuẩn bị 30×44 ở 20 Hz và chia theo 30/7/13 người.
- Đã huấn luyện baseline và biến thể chuẩn hóa chuyển động, giữ LSTM một tầng 64 nút.
- Đã xuất chỉ số test, báo cáo theo người, ma trận nhầm lẫn và kiểm tra chuyển miền.
- Còn cần làm rõ checksum annotation, cải thiện và xác nhận chuyển miền để thay checkpoint webcam.
- Nghiệm thu IPN với ít nhất 5 người ngoài tập huấn luyện. Mỗi người thực hiện 10 lượt mỗi hướng, ghi ít nhất 5 phút nền và thử các điều kiện camera trong [protocol webcam](../evaluation/REALTIME_EVALUATION.md).

Các số đo cũ được giữ trong archive và notebook legacy. [Báo cáo và checklist](../research/IPN_HANDS_MIGRATION.md)
