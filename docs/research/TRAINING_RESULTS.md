# Huấn luyện IPN HandS Stream7

**Ứng viên E5 α=0** đạt Macro-F1 validation trung bình 0,8455 qua ba seed. Checkpoint seed 2026, epoch 10 đạt Macro-F1 test 0,7230 so với 0,5240 của baseline. Webcam vẫn dùng baseline. [Báo cáo E5–E7](../research/STREAM7_E5_E7.md)

## Mô hình mặc định

Mạng LSTM một tầng, 32 đơn vị ẩn, 10.215 tham số có thể huấn luyện. Mỗi cửa sổ có 20 mẫu × 44 đặc trưng. Tập huấn luyện gồm 11.218 cửa sổ sau khi lấy thêm các mốc cách nhau 100 ms trong nửa sau cử chỉ. Tập xác thực có 1.756 cửa sổ.

| Seed | Epoch tốt nhất | Loss xác thực | Macro-F1 xác thực |
|---:|---:|---:|---:|
| 42 | 19 | 0,2086 | 0,6666 |
| 123 | 14 | 0,2490 | 0,6142 |
| 2026 | 14 | 0,2188 | 0,6320 |

Macro-F1 trung bình ba seed đạt **0,6376**. Bản được chọn là seed 42, epoch 19. Cờ `test_evaluated=false` trong `candidate/selection.json` mô tả thời điểm chọn mô hình. Lần chấm sau đó lưu riêng trong `candidate/evaluation.json` với Macro-F1 test 0,5240. [Hồ sơ](EXPERIMENT_ARTIFACTS.md) · [Kết quả từng lớp](../evaluation/MODEL_EVALUATION.md)
