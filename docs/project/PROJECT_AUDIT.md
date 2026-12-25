# Đối chiếu triển khai Stream7

- [Cấu hình](../../configs/ipn_hands_stream7.json) và [CLI mặc định](../../src/hand_tracking/config.py) cùng chọn Stream7. [Kiểm tra tài nguyên](../evaluation/TEST_REPORT.md) trả đủ 7 nhãn.
- [Ánh xạ IPN](../../src/hand_tracking/ipn_hands.py) và [lệnh hệ điều hành](../../src/hand_tracking/control.py) thống nhất với [bảng nhãn](../data/DATA_PREPROCESSING.md).
- Mã SHA-256 checkpoint trùng với hồ sơ xác thực. Manifest test trùng manifest huấn luyện. Ba nhóm người không giao nhau. Tập xác thực lệch về nền, chỉ 105 cửa sổ thuộc sáu cử chỉ. Cần theo dõi precision của ZOOM_IN và SWIPE_UP.
- Chưa đủ bằng chứng kết luận đạt mục tiêu webcam nhiều người. Khi so sánh các phiên, kiểm tra cả nguồn xác nhận và phiên bản bộ điều khiển.
