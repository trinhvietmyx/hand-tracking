# Dữ liệu dự án

Stream7 đọc nguồn từ `data/raw/ipn_hands/`. Các tệp `manifest.json`, `train.npz`, `validation.npz` và `test.npz` hiện nằm trong `experiments/local-artifacts/ipn-hands-stream7/processed/`. Giữ manifest đi cùng checkpoint. [Chuẩn bị dữ liệu và huấn luyện](../../README.md#nhận-diện-và-điều-khiển).

Các đường dẫn tương đối bên dưới tính từ `data/`.

## IPN HandS

- `raw/ipn_hands/annotations/` giữ ZIP nhãn thời gian, danh mục lớp, danh sách split do tác giả công bố và thông tin số frame.
- `raw/ipn_hands/landmarks/ground_truth/` giữ ZIP landmark đã hiệu chỉnh. `raw/ipn_hands/landmarks/mediapipe_hands/` giữ ZIP dự đoán MediaPipe Hands do tác giả phát hành.
- `raw/ipn_hands/sources.json` và các tệp provenance cạnh ZIP ghi nguồn và checksum. Giữ bản annotation đã ghim dù checksum công bố khác checksum tệp thực nhận.

Xem [phân tích nguồn](DATASET_ANALYSIS.md), [hợp đồng tiền xử lý](DATA_PREPROCESSING.md) và [sơ đồ cấu trúc](../PROJECT_STRUCTURE.md).

## Thu clip cục bộ

Dùng [cấu hình thu clip](../../configs/collection.json) và [hướng dẫn thu](COLLECTION.md) cho bảy nhãn. Các phiên thu nằm riêng trong `data/collection7/` và không tham gia đánh giá IPN HandS.
