# Tài liệu Hand-Tracking

Tài liệu Markdown mới của dự án được lưu trong `docs/`, theo nhóm bên dưới. Sau khi thêm hoặc di chuyển một tài liệu, cập nhật mục lục và các liên kết liên quan. `README.md` ở gốc là trang giới thiệu và mô tả gói Python.

## Dự án

- [Cấu trúc dự án](PROJECT_STRUCTURE.md)
- [Lộ trình](project/ROADMAP.md) · [Kế hoạch chuyển đổi IPN HandS](project/MIGRATION_PLAN.md) · [Tiến độ triển khai](project/IMPLEMENTATION_PROGRESS.md)
- [Kiểm kê dự án](project/PROJECT_AUDIT.md) · [Nhật ký nghiên cứu](project/RESEARCH_LOG.md) · [Nhật ký quyết định](project/DECISION_LOG.md)
- [Thiết lập MediaPipe Hand Landmarker](project/HAND_LANDMARKER.md)

## Dữ liệu

- [Vị trí dữ liệu và cách tra cứu](data/DATASET_GUIDE.md) · [Phân tích IPN HandS](data/DATASET_ANALYSIS.md)
- [Hợp đồng tiền xử lý](data/DATA_PREPROCESSING.md) · [Thu và khôi phục clip legacy](data/COLLECTION.md)

## Nghiên cứu

- [Báo cáo chuyển đổi IPN HandS](research/IPN_HANDS_MIGRATION.md) · [Kế hoạch thực nghiệm](research/EXPERIMENT_PLAN.md)
- [Kết quả huấn luyện](research/TRAINING_RESULTS.md) · [Báo cáo nghiên cứu cuối kỳ](research/FINAL_RESEARCH_REPORT.md)
- [Vị trí checkpoint](research/CHECKPOINTS.md) · [Hồ sơ thực nghiệm](research/EXPERIMENT_ARTIFACTS.md)

## Đánh giá

- [Đánh giá mô hình](evaluation/MODEL_EVALUATION.md) · [Nghiệm thu webcam](evaluation/REALTIME_EVALUATION.md) · [Mẫu ghi lượt thử](evaluation/realtime_trial_log_template.csv)
- [Thử webcam IPN 5 lớp trong 40 lượt](evaluation/IPN5_WEBCAM_PILOT.md) · [CSV ghi kết quả](evaluation/ipn5_webcam_pilot_trials.csv)
- [Báo cáo kiểm thử IPN](evaluation/TEST_REPORT.md) · [Xác minh camera và landmark ngày 30/10/2026](evaluation/VERIFICATION-2026-10-30.md)

## Notebook

1. [Tổng quan Hand-Tracking](../notebooks/hand_tracking.ipynb) trình bày luồng trích đặc trưng, LSTM và `GestureGate` qua dữ liệu tự thu.
2. [Phân tích dữ liệu IPN HandS](../notebooks/04_ipn_dataset_analysis.ipynb) đối chiếu landmark GT và MPHands, phân tích nhãn và chất lượng dữ liệu.
3. [Kết quả thực nghiệm IPN HandS](../notebooks/03_ipn_hands.ipynb) đọc manifest, các tập dữ liệu và kết quả đánh giá đã lưu.
4. [Thực nghiệm ngưỡng trên dữ liệu tự thu](../notebooks/02_thi_nghiem_nguong.ipynb) minh họa ảnh hưởng của confidence threshold trên tập validation legacy.

## Tư liệu và kế hoạch đã lưu

- [Tài liệu notebook legacy](legacy_notebooks/) · [Tư liệu minh họa](media/README.md) · [Kế hoạch triển khai theo đợt](superpowers/plans/)
