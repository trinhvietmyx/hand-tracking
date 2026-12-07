# Tiến độ triển khai IPN HandS

Cập nhật: 2026-11-27  
Chuẩn đánh số: các Phase trong Master Prompt người dùng cung cấp. `MIGRATION_PLAN.md` có các giai đoạn 0–8 riêng, chi tiết hơn ở phần nguồn dữ liệu, ablation, ngưỡng và webcam; không đồng nhất máy móc hai bảng đánh số.

**Quy ước:** PASS = tiêu chí phase đã được xác minh; FAIL = phase gate chưa đạt hoặc deliverable còn thiếu; BLOCKED = thiếu điều kiện bên ngoài nên không thể tiếp tục. FAIL không đồng nghĩa phần mềm bị crash.

| Phase | Trạng thái | Tiến độ đã xác minh / việc còn lại |
|---|---|---|
| 0 — Project Context & Audit | **PASS** | Đã kiểm tra cấu trúc, cấu hình, mã nguồn chính, test, data, models, outputs và archive legacy; đã chạy unit test và kiểm tra ba split. Xem [PROJECT_AUDIT.md](PROJECT_AUDIT.md). |
| 1 — Dataset Analysis | **PASS** | Phân tích 200 video/801.476 frame/7.763 đoạn, kiểm tra timeline/schema/hash/CRC và split; đo coverage/error với mẫu số minh bạch; có bốn hình và notebook đã chạy lưu output; 90/90 unit test đạt. Xem [DATASET_ANALYSIS.md](../data/DATASET_ANALYSIS.md). |
| 2 — Data Engineering & Preprocessing | **PASS** | Đã đặc tả contract, audit nguồn/label/mirror/window/missing-data/leakage; ba split qua `dataset-check`, 90/90 test đạt. Xem [DATA_PREPROCESSING.md](../data/DATA_PREPROCESSING.md). |
| 3 — Research & Experiment Design | **PASS** | Đã khóa RQ/hypothesis, source × representation, depth 1–5, hidden size, sequence length, metric, seed, early stopping/checkpoint và validation-only selection. Xem [EXPERIMENT_PLAN.md](../research/EXPERIMENT_PLAN.md). |
| 4 — Model Training | **PASS** | E1/E2/E3/E4 đủ run; E4 xác nhận ba seed candidate và baseline; learning curve và checkpoint riêng được lưu. Xem [TRAINING_RESULTS.md](../research/TRAINING_RESULTS.md). |
| 5 — Model Evaluation & Optimization | **PASS — offline, candidate chưa đạt mục tiêu event** | Có baseline always-BACKGROUND, validation per-class/per-subject/coverage, causal replay và threshold sweep; threshold 0,98 khóa theo validation. Test mô tả không dùng để chọn. Candidate causal event recall 18,75%, false activation 0,232/phút; không đạt mục tiêu triển khai. Xem [MODEL_EVALUATION.md](../evaluation/MODEL_EVALUATION.md). |
| 6 — Real-time Integration | **PASS — code/config/telemetry** | Candidate chạy qua app với chế độ dry-run khi Control OFF. JSONL ghi trạng thái tracking, dự đoán, gate, lệnh và thời điểm adapter hoàn thành. Log chỉ ghi số liệu và dùng tên file mới cho mỗi phiên. Candidate/model load thành công. Chưa khẳng định webcam E2E. |
| 7 — Testing & Validation | **BLOCKED — webcam độc lập** | Regression `run.bat test` đạt 117/117; config/model candidate load được. Offline gate replay đã cho thấy candidate chưa đạt mục tiêu nhưng chưa thay thế kiểm tra thực địa. Còn thiếu camera, ít nhất 5 người mới, điều kiện ánh sáng/góc/khoảng cách/tốc độ, FPS, latency thật và OS command errors. Xem [REALTIME_EVALUATION.md](../evaluation/REALTIME_EVALUATION.md), [TEST_REPORT.md](../evaluation/TEST_REPORT.md). |
| 8 — Research Documentation & Finalization | **IN PROGRESS — báo cáo offline hoàn thiện** | Đã tạo reports training/evaluation/realtime/test/final. Bản tổng kết nêu rõ Phase 7 đang chờ đánh giá bên ngoài; chỉ hoàn tất nghiệm thu cuối sau khi có số liệu webcam. |

## Kết quả lượt Phase 0

- `run.bat test`: 84 test đạt.
- `dataset-check`: train 9,338; validation 2,020; test 4,390 mẫu, tất cả `valid`, input `[N,30,44]`.
- Hai ZIP nguồn vượt kiểm tra CRC; GT khớp checksum công bố; annotation giữ hash thực nhận khác hash công bố.
- Archive legacy 663 entry: CRC đạt, toàn bộ SHA-256 khớp manifest.
- Không chạy train/evaluate để tránh ghi đè artifacts.
- Working tree đã có thay đổi trước audit; không sửa/xóa chúng và không commit trong Phase 0.

## Gate để chuyển tiếp

Phase 0–6 đã PASS theo phạm vi đã nêu trong bảng: Phase 5 chỉ khẳng định kết quả offline, Phase 6 chỉ khẳng định tích hợp và nạp model. Phase 7 chờ webcam độc lập và người tham gia mới theo ngưỡng `MIGRATION_PLAN.md`; không suy diễn từ IPN test offline sang real-time.

## Kế hoạch và tiêu chí nghiệm thu Phase 1

1. Dùng annotation ZIP đã pin, GT ZIP và MPHands ZIP chính thức; ghi provenance/checksum của cả ba. Không thay archive annotation khác phiên bản.
2. Kiểm tra schema, 200 video/frame keys, timeline 1-based inclusive, taxonomy, lớp, số người và split; thống kê segment/duration/frame, missing/duplicate/out-of-range hand landmarks theo lớp.
3. So sánh GT và MPHands theo cùng frame key và tay hoạt động theo ID video; báo detection coverage, trường hợp thiếu/nhãn tay mơ hồ và sai số landmark với công thức được ghi rõ. Không coi kết quả này là benchmark ứng dụng webcam.
4. Tạo biểu đồ class/duration/coverage/error và minh họa chuỗi landmark/wrist trajectory; tạo notebook có thể chạy lại trên ba ZIP.
5. Viết DATASET_ANALYSIS.md gồm nguồn, phương pháp, kết quả, giới hạn checksum, cách ánh xạ nhãn và giới hạn ngữ nghĩa Throw–Swipe.

**Acceptance:** hash/CRC nguồn được ghi; timeline và schema được kiểm tra; thống kê bao phủ toàn bộ dữ liệu; so sánh GT–MP được tính trên cùng frame/hand với missing coverage không bị bỏ khỏi mẫu số; biểu đồ và notebook chứa kết quả thật; không có model training/tuning trong Phase 1. Sai khác checksum annotation phải được nêu rõ, không che giấu hoặc tự suy đoán nguyên nhân.

## Kết quả Phase 1

- [x] Ghi hash/CRC của annotation, GT và MPHands; phát hiện sai khác hash annotation so với README.
- [x] Xác minh toàn bộ 200 timeline, schema, frame key và split theo người; không có giao người giữa train/validation/test.
- [x] Tính class counts/duration cùng thống kê tay thiếu/mơ hồ trên toàn bộ archive.
- [x] Đo GT–MPHands trên frame key ghép; coverage dùng mẫu số GT hợp lệ và giữ missing MPHands.
- [x] Tạo bốn hình và notebook lưu kết quả thực thi; chạy full suite: 90/90 test đạt.
- [x] Không huấn luyện hoặc chọn checkpoint trong phase phân tích.

## Phase 2 — kế hoạch và tiêu chí nghiệm thu

1. Đối chiếu nguồn/timeline/nhãn theo Phase 1 với loader và manifest hiện có.
2. Rà mapping nhãn, active hand, mirror, coordinate normalization, sampling, gap/interpolation, sliding-window endpoints, class balance và augmentation train-only.
3. Đối chiếu các hợp đồng feature/runtime/checkpoint và kiểm tra ba NPZ hiện hành.
4. Viết `DATA_PREPROCESSING.md`; không sửa protocol đã gắn với checkpoint nếu audit không phát hiện lỗi dữ liệu.

**Acceptance:** chia người trước windowing; không leakage; đúng mapping screen direction; 44 chiều/30 frame/20 Hz khớp model và webcam; mất tay/gap dài fail closed; augmentation/class weight chỉ tác động train; cả ba split đọc được và manifest/hash hợp lệ; có tài liệu tái lập.

## Kết quả Phase 2

- Audit xác nhận `extract_features()` dùng chung offline/runtime; giữ 21 landmark, cùng hệ tỷ lệ, cùng 44 chiều và lưới 20 Hz. Offline event windows kết thúc ở boundary; runtime dùng rolling causal windows, nên phase/context quanh onset-offset khác nhau và được ghi rõ là giới hạn cần nghiệm thu.
- Chọn R/L theo video, loại thiếu/mơ hồ, nội suy chỉ trong gap tối đa 100 ms; split subject trước khi tạo windows; manifest ràng buộc class/source label, split, NPZ shape và SHA-256.
- Kiểm tra thực tế ví dụ TLT của video `1CM42_30_R_#146`: wrist x tăng trong frame nguồn và sau mirror chuyển sang hướng trái, phù hợp mapping ứng dụng đang mã hóa. Đây là smoke check hướng, không thay thế kiểm tra webcam.
- `dataset-check`: train 9.338, validation 2.020, test 4.390 mẫu; cả ba valid với shape `[N,30,44]`. Full suite đạt 90/90.
- Tạo `DATA_PREPROCESSING.md`; không cần thay code hoặc regenerate NPZ/checkpoint trong Phase 2. MPHands có chênh lệch coverage so với GT, nên được đưa vào thí nghiệm nguồn landmark của Phase 3/4.

## Phase 3 — kế hoạch và tiêu chí nghiệm thu

1. Đăng ký câu hỏi/giả thuyết, cấu hình baseline, biến độc lập và biến phải giữ cố định trước train mới.
2. Thiết kế matched comparison GT vs MediaPipe Hands và absolute vs motion-relative.
3. Khóa depth sweep 1–5, hidden size, sequence length, optimizer, epoch budget/early stopping, class weighting, augmentation, CPU latency/profiling.
4. Khóa metric, 3 seed cho cấu hình cốt lõi, validation-only model selection và quy tắc khóa test đã từng được xem.
5. Viết `EXPERIMENT_PLAN.md` và xác minh mọi output/checkpoint được cách ly khỏi legacy/current runs.

**Acceptance:** từng giả thuyết có metric và phép so sánh kiểm soát; sequence/source/feature factors có cách xử lý missingness rõ; không dùng IPN test đã xem để chọn cấu hình; seed và tiêu chí chọn được ghi trước train.

## Kết quả Phase 3

- [x] Viết [EXPERIMENT_PLAN.md](../research/EXPERIMENT_PLAN.md) trước khi chạy train mới.
- [x] Đăng ký source GT/MPHands × absolute/motion-relative và cross-source evaluation; cùng endpoint IDs/coverage cần thiết để so sánh công bằng.
- [x] Khóa depth LSTM 1–5 tại hidden 64; hidden sweep 32/64/128; sequence 20/30/40 tại 20 Hz.
- [x] Khóa optimizer, batch, seed list `[42,123,2026]`, patience, checkpoint rule, metric và latency/provenance outputs.
- [x] Chỉ dùng validation cho mọi quyết định. Test IPN được xem trước đây; báo cáo cuối chỉ mô tả sau khi khóa model và không dùng để điều chỉnh.
- [x] Chưa chạy model mới; runner, source preparation và tests là điều kiện đầu vào Phase 4.

## Phase 4 — kế hoạch và tiêu chí nghiệm thu

1. Implement source-selectable preparation cho GT/MPHands và manifest/checkpoint provenance tách biệt; tạo endpoint alignment an toàn.
2. Thêm early stopping patience 5 trên validation weighted CE và Macro-F1/loss logging mỗi epoch; giữ best checkpoint atomic.
3. Tạo sweep runner cho cấu hình/source/seed, lưu mỗi run vào thư mục riêng cùng config, checkpoint, history, report và log.
4. Viết test trước cho source selection/alignment, early stopping/metrics, no-overwrite và run artifact integrity.
5. Chạy regression tests rồi mới train theo E1–E4; không xem test trong lựa chọn.

**Acceptance:** source/data fingerprints đúng; paired comparison khớp sample IDs; best checkpoint và early-stop đúng; mọi run tái lập được/tách output; train/validation metrics và seeds lưu đủ; depth/hidden/sequence sweeps đã chạy; ít nhất các cấu hình cốt lõi có ba seed; không dùng test để lựa chọn.

## Phase 4 — kết quả runner và sweep

- `configs/ipn_hands.json` và `configs/ipn_hands_mphands.json` trỏ tới hai thư mục processed/checkpoint/output tách biệt; source và manifest fingerprint được ghi trong artifact.
- Cả hai manifest có cùng split theo người (30/7/13). Sau khi ghép clip IDs có đặc trưng hợp lệ ở cả source, còn 5.855 mẫu train và 1.064 validation. Test không được dùng trong selection.
- `scripts/run_ipn_experiments.py --stage prepare` xác nhận tái sử dụng hai manifest, không tái tạo hoặc ghi đè.
- Runner yêu cầu đủ factorial cell/seed, từ chối artifact sai hash hoặc khác parameter, dùng thư mục tạm và rename hoàn tất, đồng thời lưu config, checkpoint, history, report và log theo run.
- TDD đã bắt lỗi biến `val_accuracy` chưa gán trong log epoch; bổ sung kiểm thử một epoch xác nhận log Macro-F1 và best checkpoint.
- Đăng ký rõ one-SE: E1/E4 theo seed; E2/E3 theo người validation. Ưu tiên cấu hình nhỏ hơn trong ngưỡng; tie source/repr ưu tiên MPHands, latency thấp, rồi absolute.
- `run.bat test`: **104/104 đạt** ngày 2026-11-26.
- E1 chạy đủ 12/12 cell. Mean Macro-F1 MPHands validation lần lượt: GT/absolute 0,680; GT/motion-relative 0,744; MPHands/absolute 0,788; MPHands/motion-relative 0,759. Threshold one-SE là 0,768; chỉ MPHands/absolute đủ điều kiện. Mean `scored_window_coverage` của paired endpoints là 0,353; F1 là metric conditional và cần đọc cùng coverage.
- Đã xác minh mỗi cell dùng 5.855 train IDs, 1.064 validation IDs, 7 người validation, best-checkpoint và mọi artifact SHA-256; report ghi `split=validation`. E1 không tạo report test.
- E2 chạy đủ depth 1–5, hidden 64, seed 42 trên source MPHands/absolute. Macro-F1 MPHands validation lần lượt 0,755 / 0,729 / 0,707 / 0,761 / 0,790. Ngưỡng one-SE subject-level 0,686 nên cả năm depth đủ điều kiện; chọn 1 tầng theo parsimony.
- E2 gồm bảy người validation, giữ per-class/per-subject, coverage, model size và p95 latency. E1/E2 không truy cập split test.
- E3H chọn hidden 32; cả ba kích thước đủ điều kiện one-SE (threshold 0,683), nên dùng kích thước nhỏ nhất.
- E3T ban đầu tạo report trên số cửa sổ khả dụng khác nhau theo length (1.817/1.070/742). Đã loại report này khỏi selection, giữ nguyên hash và ghi invalidation tại `selection_sequence_length_revalidation_note.json`; đánh giá lại checkpoint trên cùng 419 endpoint validation, cùng 7 người.
- Macro-F1 paired theo length 20/30/40 là 0,8610 / 0,9140 / 0,8692. Threshold one-SE là 0,7746; cả ba đủ điều kiện, chọn length 20. Paired data có 2.294 train IDs và 419 validation IDs.
- E3 gate đạt sau common-endpoint correction. Bước tiếp theo E4 xác nhận candidate 1×32/20 frame và baseline 1×64/20 frame với seed 42/123/2026.

## Phase 4–8 — kết quả sau E4 và nghiệm thu ngoại vi

- E4 hoàn tất 6/6 run: candidate LSTM 1×32/20 và baseline 1×64/20, cùng MPHands/absolute và seed 42/123/2026. Mean validation Macro-F1 lần lượt 0,6933 (SD 0,0492; SE 0,0348) và 0,5941 (SD 0,0138; SE 0,0098). One-SE threshold 0,6585 chỉ giữ candidate. Candidate có 10.149 tham số, baseline 28.485; p95 suy luận CPU model-only trung bình 0,609/0,631 ms.
- Đã khóa cấu hình ứng viên trong `configs/ipn_hands_candidate.json`, Control OFF, không thay cấu hình mặc định hoặc artifacts legacy. Candidate seed 42 có SHA-256 `8cb03b866b2f1405d6a09e225a2243b404fb9ef3245334c1ea04635bd474fb40`.
- Đánh giá test mô tả chạy đúng một lần sau khi khóa candidate: 4.669/7.963 cửa sổ có landmark hợp lệ, coverage 0,5863, accuracy 0,9323, Macro-F1 0,5846. Có 311 background windows bị argmax thành hướng; đây không phải số lệnh OS phát ra. Test đã được xem trong các lượt phát triển trước, không dùng cho lựa chọn.
- Causal replay validation-only trên 28 video/7 subject tạo 22.911 chuỗi hợp lệ; baseline luôn BACKGROUND trên cùng 1.817 window đạt accuracy 0,9675 nhưng Macro-F1 0,1967. Với one-SE, threshold 0,98 cho event recall 21/112 (18,75%), 14 false activations/60,43 phút background (0,232/phút), p95 delay 300 ms trên event được detect. Không threshold nào đạt mục tiêu recall/false-activation roadmap. Report pinned tại `experiments/ipn_hands/runs/runtime_validation_20261126_v2.json`; không nạp test NPZ hoặc dùng test labels.
- `run.bat test`: 117/117 đạt. Candidate config/model load thành công, threshold validation được pin ở 0,98, Control OFF. Đây chưa phải E2E webcam.
- Phase 4 PASS; Phase 5 PASS về đánh giá/calibration offline nhưng candidate không đạt mục tiêu event; Phase 6 PASS về tích hợp/telemetry. Phase 7 BLOCKED chờ camera và tối thiểu 5 người chưa xuất hiện trong train. Phase 8 có các báo cáo offline; trạng thái finalization tổng thể còn IN PROGRESS đến khi Phase 7 được nghiệm thu.
- Báo cáo mới: `TRAINING_RESULTS.md`, `MODEL_EVALUATION.md`, `REALTIME_EVALUATION.md`, `TEST_REPORT.md`, `FINAL_RESEARCH_REPORT.md`. Chưa đổi default model; giữ nguyên dữ liệu/checkpoint/output legacy.
