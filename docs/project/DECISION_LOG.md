# Quyết định kỹ thuật Stream7

| Quyết định hiện hành | Lý do và hệ quả |
|---|---|
| Dùng MPHands và chia tập theo người | Nguồn điểm mốc gần với luồng camera. Mỗi người chỉ thuộc một tập. |
| Giữ LSTM một tầng 32 đơn vị và 20 mẫu × 44 đặc trưng | Kế thừa kiến trúc đã khảo sát. Đầu ra mới có 7 nhãn và cần trọng số tương ứng. |
| Dùng ZIN/ZOT cho âm lượng | Mở ngón tăng và chụm ngón giảm. [Luồng ngón tay](../research/CHECKPOINTS.md#theo-dõi-trực-tiếp-động-tác-điều-chỉnh-âm-lượng) có thể xác nhận trực tiếp. |
| Khởi động Control OFF | Có thể quan sát xác nhận trước khi gửi lệnh. F8 chuyển trạng thái, F9 thoát. |
| Tách chỉ số phân loại, phát lại và webcam | Mỗi phép đo sử dụng đơn vị khác nhau. Chỉ phiên Control ON cho biết thao tác thực tế đã gửi. |

[Cấu hình tham chiếu](../../configs/ipn_hands_stream7.json)
