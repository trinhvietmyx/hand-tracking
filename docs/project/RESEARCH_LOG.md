# Nhật ký nghiên cứu Stream7

1. **Mở rộng nhãn.** Tách ZIN và ZOT khỏi nền để điều khiển âm lượng. [Chuyển đổi dữ liệu](../research/IPN_HANDS_MIGRATION.md).
2. **Huấn luyện.** Bổ sung cửa sổ ở nửa sau cử chỉ và so sánh ba seed. [Kết quả](../research/TRAINING_RESULTS.md).
3. **Xác nhận trực tiếp.** Thử các quy tắc chuyển hướng, giữ bộ đệm và theo dõi độ mở ngón. [Diễn biến và số liệu từng phiên bản](../research/CHECKPOINTS.md).
4. **Đánh giá.** [Tập test](../evaluation/MODEL_EVALUATION.md) có 13 người, đạt Macro-F1 0,5240 với checkpoint seed 42, epoch 19. Tách báo cáo theo cửa sổ và kết quả theo lượt. [Kiểm thử](../evaluation/TEST_REPORT.md) · [Việc còn lại](ROADMAP.md).

5. **Thử nghiệm E5–E7.** **Ứng viên E5 α=0** đạt Macro-F1 validation trung bình 0,8455 qua ba seed. Checkpoint seed 2026, epoch 10 đạt Macro-F1 test 0,7230 so với 0,5240 của baseline. Webcam vẫn dùng baseline. [Phân tích](../research/STREAM7_E5_E7.md)

6. **GestureGate cho E5.** [811 cấu hình trên validation](../evaluation/STREAM7_E5_GATE.md). F1 sự kiện tăng từ 61,48% lên 64,47%, số sai nhãn giảm từ 4 xuống 2.

7. **Chuỗi động tác E5.** [Replay theo từng người](../evaluation/STREAM7_E5_SEQUENCE.md) ghi nhận 100/175 lượt đúng và 4/6 cặp đúng thứ tự. Các cặp đều thuộc hai nhãn Zoom.
