# Hồ sơ thực nghiệm Stream7

Từ thư mục gốc dự án, mở `experiments/local-artifacts/ipn-hands-stream7/`.

| Đường dẫn tương đối | Nội dung |
|---|---|
| `processed/manifest.json` | Nguồn dữ liệu, phân chia và thông tin tạo cửa sổ |
| `candidate/model.pt` | Trọng số đã chọn |
| `candidate/selection.json` | So sánh ba seed và trạng thái tại thời điểm chọn mô hình |
| `candidate/evaluation.json` | Kết quả test 13 người sau khi chọn checkpoint, gồm chỉ số từng lớp, từng người và ma trận nhầm lẫn |
| `candidate/training_history.json` | Diễn biến huấn luyện |
| `candidate/validation.json` | Chỉ số từng lớp, ma trận nhầm lẫn và độ bao phủ |

Log và bảng đánh dấu webcam nằm dưới `experiments/ipn_hands/realtime/` hoặc `experiments/ipn_hands/webcam-ipn7/`. Đối chiếu mã phiên, SHA-256 checkpoint, phiên bản bộ điều khiển và trạng thái Control trước khi ghép kết quả.

Các tệp lớn được giữ cục bộ. [Checkpoint](CHECKPOINTS.md)


## [E5–E7](STREAM7_E5_E7.md)

Trong thư mục Stream7, `e5-e7-v1/selection.json` lưu xếp hạng validation. `e5-e7-v1/winner_test.json` lưu kết quả test của đúng một ứng viên. Các trọng số thí nghiệm ở thư mục con theo seed, tách biệt với `candidate/`.
