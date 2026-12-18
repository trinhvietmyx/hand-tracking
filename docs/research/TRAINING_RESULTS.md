# Training Results — IPN HandS

## Phạm vi

Tất cả thí nghiệm mới dùng IPN HandS, split theo người và chỉ dùng validation để chọn cấu hình. Không dùng dữ liệu tự thu cũ để huấn luyện. Các run nằm trong `experiments/ipn_hands/runs/` (thư mục output cục bộ, được loại khỏi Git); mỗi run có config, history, log, checkpoint và report hash riêng.

Môi trường và hợp đồng tiền xử lý được mô tả tại [DATA_PREPROCESSING.md](../data/DATA_PREPROCESSING.md); câu hỏi, seed, early stopping và quy tắc chọn được đăng ký trong [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md). Split có 30/7/13 người train/validation/test. E1 dùng paired 5.855 train và 1.064 validation endpoints; E3 sequence-length correction dùng 2.294/419 endpoints chung.

Thiết lập cố định: LSTM phân loại 5 lớp ứng dụng, Adam, learning rate 0,001, batch 64, tối đa 30 epoch, early stopping patience 5 theo validation weighted cross-entropy. Macro-F1 validation là metric chọn chính. Không dùng test trong E1–E4.

## E1 — Nguồn landmark × biểu diễn

12 run (2 nguồn × 2 biểu diễn × 3 seed). Điểm dưới đây là Macro-F1 trung bình qua seed khi đánh giá trên validation MPHands ghép cặp.

| Nguồn train | Biểu diễn | Mean Macro-F1 | SD giữa seed | Mean p95 model-only (ms) |
|---|---|---:|---:|---:|
| Ground truth | Absolute | 0,6800 | 0,0695 | 0,929 |
| Ground truth | Motion-relative | 0,7437 | 0,0553 | 0,623 |
| MediaPipe Hands | Absolute | **0,7882** | 0,0280 | 0,479 |
| MediaPipe Hands | Motion-relative | 0,7587 | 0,1156 | 0,866 |

One-SE threshold là 0,7684; chỉ MPHands/absolute nằm trong vùng chọn theo quy tắc đã đăng ký. Scored-window coverage trung bình của endpoints ghép cặp là 0,3526. F1 có điều kiện trên cửa sổ đủ landmark, nên cần đọc cùng coverage.

## E2 — Độ sâu LSTM

MPHands/absolute, hidden 64, sequence 30, seed 42. Macro-F1 validation theo 1–5 tầng lần lượt là **0,7554 / 0,7288 / 0,7066 / 0,7613 / 0,7905**. Với threshold subject-level one-SE 0,6857, cả năm cấu hình đủ điều kiện; chọn một tầng theo tính gọn. Đây là screening một seed, không chứng minh một tầng có điểm cao nhất.

## E3 — Hidden size và độ dài chuỗi

| Sweep | Cấu hình và Macro-F1 validation | Quy tắc chọn |
|---|---|---|
| Hidden size | 32/64/128: 0,7940 / 0,7554 / 0,7429 (1 tầng, 30 frame, seed 42) | Cả ba trong subject-level one-SE; chọn hidden 32 |
| Sequence length, paired revalidation | 20/30/40 frame: 0,8610 / 0,9140 / 0,8692 trên cùng 419 endpoints thuộc 7 người | Threshold 0,7746 bao gồm cả ba; chọn 20 frame theo tính gọn |

Các report E3T ban đầu dùng số cửa sổ khác nhau giữa độ dài, nên được giữ nguyên để audit nhưng loại khỏi selection. Ba checkpoint đã được chấm lại trên common endpoints ở stage E3TP, không huấn luyện lại và không đọc test. Chi tiết invalidation ở `experiments/ipn_hands/runs/selection_sequence_length_revalidation_note.json`.

## E4 — Xác nhận seed candidate và baseline

Sáu run so sánh cùng MPHands/absolute, sequence 20, ba seed. Candidate là LSTM 1×32; baseline là LSTM 1×64. Cùng split và endpoints validation (1.817 mẫu có landmark hợp lệ, 7 người; 4.210 cửa sổ ứng viên; coverage 0,4316).

| Model | Macro-F1 seed 42 / 123 / 2026 | Mean | SD giữa seed | SE | Tham số | Mean p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| Candidate 1×32 | 0,676013 / 0,760274 / 0,643644 | **0,693310** | 0,049160 | 0,034761 | **10.149** | **0,6087** |
| Baseline 1×64 | 0,590173 / 0,579461 / 0,612584 | 0,594073 | 0,013801 | 0,009758 | 28.485 | 0,6311 |

One-SE threshold là 0,658549; chỉ candidate đủ điều kiện. Candidate được chọn theo validation và có ít tham số hơn. p95 đo model forward trên CPU với warmup 20 và 200 lần lặp; không bao gồm webcam, MediaPipe, tiền xử lý hay phát lệnh. Checkpoint seed 42 đạt epoch tốt nhất 28; seed 123 và 2026 đạt epoch 11. Baseline đạt epoch 9/4/13.

![Learning curves E4 qua ba seed](../media/ipn_hands/e4_learning_curves.png)

## Hồ sơ ứng viên E4 đã khóa

- Đợt E4 từng dùng preset `configs/ipn_hands_candidate.json` với Control OFF. Xem [checkpoint hiện hành](CHECKPOINTS.md) để chạy webcam.
- Checkpoint: `experiments/ipn_hands/runs/E4/E4_mediapipe_hands_absolute_l1_h32_t20_s42_a1/model.pt`.
- SHA-256: `8cb03b866b2f1405d6a09e225a2243b404fb9ef3245334c1ea04635bd474fb40`.
- `experiments/ipn_hands/candidate/final_test_started.json` khóa đánh giá test mô tả chạy một lần; xem [MODEL_EVALUATION.md](../evaluation/MODEL_EVALUATION.md) để biết giới hạn.
