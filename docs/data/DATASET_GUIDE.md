# Dữ liệu dự án

Các đường dẫn dữ liệu bên dưới bắt đầu từ thư mục `data/` ở gốc dự án.

## IPN HandS

- `raw/ipn_hands/annotations/` giữ ZIP nhãn thời gian, danh mục lớp, danh sách split do tác giả công bố và thông tin số frame.
- `raw/ipn_hands/landmarks/ground_truth/` giữ ZIP landmark đã hiệu chỉnh. `raw/ipn_hands/landmarks/mediapipe_hands/` giữ ZIP dự đoán MediaPipe Hands do tác giả phát hành.
- `raw/ipn_hands/sources.json` và các tệp provenance cạnh ZIP ghi nguồn và checksum. Giữ bản annotation đã ghim dù checksum công bố khác checksum tệp thực nhận.
- `processed/ipn_hands/<nguồn>/len<N>/` giữ `manifest.json`, `train.npz`, `validation.npz` và `test.npz` của một biến thể. Hiện có GT 30 bước và MediaPipe Hands 20, 30, 40 bước.

Mỗi cấu hình chỉ định nguồn, độ dài chuỗi và thư mục split tương ứng. Các manifest lịch sử giữ nguyên để đối chiếu fingerprint checkpoint. Xem [phân tích nguồn](DATASET_ANALYSIS.md), [hợp đồng tiền xử lý](DATA_PREPROCESSING.md) và [sơ đồ cấu trúc](../PROJECT_STRUCTURE.md).

## Dữ liệu tự thu trước đây

`legacy/` chứa 250 clip đang hoạt động, AVI trong `raw/`, NPZ trong `processed/`, siêu dữ liệu phiên trong `sessions/` và chỉ mục `manifest.csv`. `removed/` giữ dữ liệu và chỉ mục cần để khôi phục các mẫu đã bỏ. Bộ đọc ánh xạ đường dẫn trong các chỉ mục cũ vào vị trí hiện tại. Dùng `configs/collection.json` cho quy trình thu cục bộ. [Hướng dẫn thu và khôi phục clip](COLLECTION.md)

Tệp dữ liệu được giữ cục bộ. Git theo dõi các tệp `.gitkeep` trong split legacy.
