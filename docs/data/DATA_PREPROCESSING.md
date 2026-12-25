# Tiền xử lý IPN HandS cho Stream7

Dùng [cấu hình mặc định](../../configs/ipn_hands_stream7.json) và [bộ đọc IPN](../../src/hand_tracking/ipn_hands.py). Tách 30 người huấn luyện, 7 người xác thực và 13 người kiểm thử trước khi tạo cửa sổ. Không trộn các cửa sổ của cùng một người giữa các tập.

## Ánh xạ trong chế độ phản chiếu

| ID | Mã nguồn | Đầu ra | Lệnh |
|---:|---|---|---|
| 0 | NOG và các mã còn lại | BACKGROUND | Không phát lệnh |
| 1 | TLT | SWIPE_LEFT | Slide trước |
| 2 | TRT | SWIPE_RIGHT | Slide tiếp |
| 3 | TUP | SWIPE_UP | Cuộn lên |
| 4 | TDN | SWIPE_DOWN | Cuộn xuống |
| 5 | ZIN | ZOOM_IN | Tăng âm lượng |
| 6 | ZOT | ZOOM_OUT | Giảm âm lượng |

Khi tắt phản chiếu, bộ đọc đảo ánh xạ hai hướng ngang. Kiểm tra thứ tự [nhãn](../../src/hand_tracking/labels.py) khi nạp trọng số.

## Đặc trưng và cửa sổ

Nguồn MPHands cung cấp 21 điểm mốc. Trừ vị trí cổ tay khỏi từng điểm x/y, chia cho trung vị khoảng cách từ cổ tay tới bốn khớp gốc ngón. Ghép 42 giá trị này với x/y cổ tay chuẩn hóa theo cạnh dài của ảnh. Cấu hình giữ tọa độ cổ tay toàn ảnh và bật phản chiếu khi huấn luyện.

Lấy mẫu ở 20 Hz. Cửa sổ chuẩn 20 × 44 bao phủ 0,95 giây từ mẫu đầu tới mẫu cuối. Khi huấn luyện theo luồng, bổ sung cửa sổ ở nửa cuối động tác. Khi chạy trực tiếp, nhánh khởi động sớm có thể dùng từ 14 mẫu với ngưỡng 0,996.

Ghi lại các cửa sổ thiếu điểm mốc hoặc ngữ cảnh. Tỷ lệ cửa sổ chấm được khác với tỷ lệ khung hình có điểm mốc. [Phân tích dữ liệu](DATASET_ANALYSIS.md) · [Kết quả xác thực](../evaluation/MODEL_EVALUATION.md)
