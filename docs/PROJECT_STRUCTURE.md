# Cấu trúc dự án Stream7

| Vị trí từ gốc kho mã | Vai trò |
|---|---|
| [run.bat](../run.bat) và [CLI](../src/hand_tracking/cli.py) | Menu và lệnh chạy |
| [Cấu hình Stream7](../configs/ipn_hands_stream7.json) | Mặc định cho webcam, huấn luyện và kiểm tra |
| [Mã nguồn](../src/hand_tracking/) | Đọc IPN, trích đặc trưng, LSTM, nhận diện qua webcam và gửi lệnh |
| [Scripts](../scripts/) | Huấn luyện, phát lại và chấm lượt webcam |
| [Tests](../tests/) | Kiểm thử tự động |
| `data/raw/ipn_hands/` và `data/models/hand_landmarker/` | Nguồn IPN và mô hình MediaPipe |
| `experiments/local-artifacts/ipn-hands-stream7/` | Dữ liệu đã xử lý và [checkpoint](research/EXPERIMENT_ARTIFACTS.md) |
| `experiments/ipn_hands/webcam-ipn7/` | Nhật ký và bảng đánh dấu phiên thử |
| [Notebooks](../notebooks/) | Phân tích theo giai đoạn |

Dùng [mục lục](README.md) để tra cứu. Dữ liệu, trọng số và log cục bộ giữ nguyên vị trí để bảo toàn khả năng đối chiếu.
