# Kết quả thực nghiệm

Các đường dẫn bên dưới bắt đầu từ thư mục `experiments/` ở gốc dự án.

- `ipn_hands/baseline/` và `ipn_hands/motion/` chứa lịch sử huấn luyện, audit, đánh giá và hình đã lưu của hai lượt GT.
- `ipn_hands/runs/` chứa các lượt E1, E2, E3H, E3T, E3TP, E4 và báo cáo chọn mô hình hoặc causal replay. Mỗi lượt giữ cùng nhau cấu hình, log, checkpoint và checksum của artifacts.
- `ipn_hands/candidate/` chứa kết quả đánh giá mô tả đã khóa. Launcher ghi log webcam mới vào `ipn_hands/realtime/` khi chọn chế độ nghiệm thu.
- `legacy/evaluation.json` và `legacy/notebook/` lưu kết quả demo, trình bày và so sánh ngưỡng trên dữ liệu tự thu.

Khi mở thí nghiệm mới, đặt `output_dir` riêng để giữ các lượt cũ. [Báo cáo chuyển đổi](IPN_HANDS_MIGRATION.md) · [Cấu trúc dự án](../PROJECT_STRUCTURE.md)
