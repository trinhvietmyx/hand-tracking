# Chuyển sang Stream7

[Menu và CLI](../../README.md) dùng `configs/ipn_hands_stream7.json`. ZOOM_IN (5) và ZOOM_OUT (6) điều khiển âm lượng hệ thống theo [bảng ánh xạ](../data/DATA_PREPROCESSING.md).

Khi tái lập, chọn thư mục xử lý và đầu ra mới, tạo lại manifest với MPHands và huấn luyện bằng `scripts/train_ipn_zoom.py`. Kiểm tra số nhãn, thứ tự, hình dạng đầu vào và fingerprint manifest trước khi chạy.

Dùng [quy trình 60 lượt](../evaluation/IPN7_WEBCAM_PILOT.md) cho phiên sơ bộ. [Nghiệm thu độc lập](../evaluation/REALTIME_EVALUATION.md) bao gồm cả hai thao tác âm lượng.
