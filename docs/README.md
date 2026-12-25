# Tài liệu Hand Tracking · IPN HandS Stream7

**7 lớp** gồm nền, bốn hướng vuốt và hai cử chỉ âm lượng. [Cấu hình chính](../configs/ipn_hands_stream7.json) · [Kết quả validation và test](evaluation/MODEL_EVALUATION.md)

Tài liệu Markdown mới của dự án được lưu trong `docs/`, theo nhóm bên dưới. Sau khi thêm hoặc di chuyển một tài liệu, cập nhật mục lục và các liên kết liên quan. `README.md` ở gốc là trang giới thiệu và mô tả gói Python.

## Dự án

- [Cấu trúc dự án](PROJECT_STRUCTURE.md)
- [Lộ trình](project/ROADMAP.md) · [Kế hoạch chuyển đổi IPN HandS](project/MIGRATION_PLAN.md) · [Tiến độ triển khai](project/IMPLEMENTATION_PROGRESS.md)
- [Kiểm kê dự án](project/PROJECT_AUDIT.md) · [Nhật ký nghiên cứu](project/RESEARCH_LOG.md) · [Nhật ký quyết định](project/DECISION_LOG.md)
- [Thiết lập MediaPipe Hand Landmarker](project/HAND_LANDMARKER.md)

## Dữ liệu

- [Vị trí dữ liệu và cách tra cứu](data/DATASET_GUIDE.md) · [Phân tích IPN HandS](data/DATASET_ANALYSIS.md)
- [Hợp đồng tiền xử lý](data/DATA_PREPROCESSING.md) · [Thu và khôi phục clip cục bộ](data/COLLECTION.md)

## Nghiên cứu

- [E5–E7 · Trọng số lớp, mẫu nền khó và đặc trưng chuyển động](research/STREAM7_E5_E7.md)

- [Báo cáo chuyển đổi IPN HandS](research/IPN_HANDS_MIGRATION.md) · [Kế hoạch thực nghiệm](research/EXPERIMENT_PLAN.md)
- [Kết quả huấn luyện](research/TRAINING_RESULTS.md) · [Báo cáo nghiên cứu cuối kỳ](research/FINAL_RESEARCH_REPORT.md)
- [Vị trí checkpoint](research/CHECKPOINTS.md) · [Hồ sơ thực nghiệm](research/EXPERIMENT_ARTIFACTS.md)

## Đánh giá

- [Stream7-E5 · Vuốt trái, chuyển chiều Zoom và cử chỉ nối tiếp](evaluation/STREAM7_E5_SEQUENCE.md)

- [GestureGate theo từng cử chỉ · So sánh baseline, E5 chung và E5 tối ưu](evaluation/STREAM7_E5_GATE.md)

- [So sánh replay Stream7 và E5 · hiệu chỉnh 30 ngưỡng](evaluation/STREAM7_E5_REPLAY.md)

- [Đánh giá mô hình](evaluation/MODEL_EVALUATION.md) · [Nghiệm thu webcam](evaluation/REALTIME_EVALUATION.md) · [Mẫu ghi lượt thử](evaluation/realtime_trial_log_template.csv)
- [Thử webcam 7 lớp với 60 lượt và 5 phút nền](evaluation/IPN7_WEBCAM_PILOT.md)
- [Báo cáo kiểm thử IPN](evaluation/TEST_REPORT.md)

## Notebook

1. [Phân tích dữ liệu IPN HandS](../notebooks/04_ipn_dataset_analysis.ipynb) đối chiếu GT và MPHands theo 15 mã nguồn.
2. [Đánh giá Stream7](../notebooks/03_ipn_hands.ipynb) kiểm tra cách chia người và đọc kết quả theo bảy lớp.

[Tư liệu minh họa](media/README.md) · [Kế hoạch triển khai](superpowers/plans/)
