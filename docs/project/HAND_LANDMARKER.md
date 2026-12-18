# Mô hình trích landmark

Vị trí theo cấu hình mặc định là `data/models/hand_landmarker/hand_landmarker.task`. Tệp đã được kiểm tra trên máy ngày 30/10/2026.

- [Nguồn model chính thức, float16 phiên bản 1](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task).
- Kích thước: 7.819.105 byte.
- SHA-256: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
- Adapter dùng MediaPipe 0.10.35, VIDEO mode đồng bộ, tối đa hai tay để phát hiện trường hợp nhiều tay.

Khi thiết lập trên máy mới, tải tệp từ nguồn trên và đặt vào vị trí trong cấu hình. Tệp model được giữ cục bộ. [Tài liệu Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python).

Ứng dụng dùng model MediaPipe để trích landmark và checkpoint LSTM của đồ án để nhận diện cử chỉ. [Vị trí checkpoint LSTM](../research/CHECKPOINTS.md)
