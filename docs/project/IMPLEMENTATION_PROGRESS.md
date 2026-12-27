# Tiến độ triển khai Stream7

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Dữ liệu MPHands | Đã chuẩn bị theo người 30/7/13 | [Dữ liệu](../data/DATASET_ANALYSIS.md) |
| LSTM 7 lớp | Đã chọn seed 42, epoch 19 | [Ba seed](../research/TRAINING_RESULTS.md) |
| Đánh giá cửa sổ | Macro-F1 validation 0,6666 và test 0,5240 | [Ma trận 7 × 7](../evaluation/MODEL_EVALUATION.md) |
| E5–E7 | 21 lượt, E5 α=0 đứng đầu validation. Chưa thay baseline. | [So sánh](../research/STREAM7_E5_E7.md) |
| Replay validation | Baseline 92/175, E5 từ 88 lên 100/175, đúng 4/6 cặp Zoom. Chưa nghiệm thu webcam. | [So sánh](../evaluation/STREAM7_E5_SEQUENCE.md) |
| Chạy ứng dụng | Cấu hình sẵn sàng, kiểm thử tự động đạt | [Kiểm thử](../evaluation/TEST_REPORT.md) |
| Nghiệm thu webcam | Chưa đủ phiên độc lập | [Quy trình](../evaluation/REALTIME_EVALUATION.md) |

[Lộ trình tiếp theo](ROADMAP.md)
