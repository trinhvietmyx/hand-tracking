# Checkpoint

- `models/checkpoints/legacy/gesture_lstm.pt` phục vụ bản demo mặc định. `models/checkpoints/legacy/notebook/gesture_lstm.pt` dùng trong notebook legacy.
- `models/checkpoints/ipn_hands/baseline/gesture_lstm.pt` lưu baseline GT. `models/checkpoints/ipn_hands/motion/gesture_lstm.pt` lưu biến thể cổ tay tương đối và phản chiếu train.
- Checkpoint của mỗi lượt E1–E4 nằm cạnh lịch sử và metadata lượt đó trong `experiments/ipn_hands/runs/`. Cấu hình ứng viên trỏ trực tiếp đến checkpoint E4 đã khóa.

Mỗi checkpoint chứa cấu hình mô hình và hợp đồng đặc trưng. Checkpoint IPN còn chứa fingerprint manifest. Mỗi cấu hình trong `configs/` chỉ định checkpoint cho một luồng demo hoặc nghiên cứu. [Cấu trúc dự án](../PROJECT_STRUCTURE.md)
