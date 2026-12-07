# Nhật ký nghiên cứu

## 2026-11-26 — Phase 0: kiểm kê và xác minh hiện trạng

- Kiểm tra nguồn bằng `verify_sources()` (không tải lại): GT SHA-256 khớp công bố; annotation ZIP có hash thực nhận riêng, khác hash trong README tác giả. Cả hai ZIP vượt `testzip()`.
- Dữ liệu đã chuẩn bị: protocol `ipn_hands_actions_causal_v1`, 200 video, 801,476 frame; split theo người 30/7/13. `dataset-check` đạt trên train/validation/test với 9,338 / 2,020 / 4,390 mẫu kích thước 30×44.
- Cảnh báo nguồn: báo cáo migration ghi 7,763 đoạn và 801,476 frame trong archive annotation thực nhận, trong khi số công bố là 7,770 đoạn và 801,456 frame. Chưa xác định nguyên nhân; chưa thay thế tệp hoặc giả định checksum nào là đúng phiên bản tác giả.
- Bảo toàn legacy: archive ZIP có 663 entry; CRC và SHA-256 từng entry đều khớp `sha256.json`.
- Kiểm thử phần mềm: `run.bat test` đạt 84/84. Test hiện tại không thay thế webcam/E2E.
- Không thực hiện thí nghiệm mô hình mới trong Phase 0; các kết quả có sẵn là hai lượt seed 42 đã được ghi trong `docs/research/IPN_HANDS_MIGRATION.md`.

## Giới hạn tại mốc kết thúc Phase 0

Ở thời điểm kết thúc Phase 0, bài báo và README nguồn tác giả chưa được đọc trực tiếp; chưa có báo cáo/biểu đồ phân tích riêng hoặc so sánh GT với MediaPipe Hands. Các việc này được thực hiện trong Phase 1 bên dưới. Hash và manifest của archive annotation được giữ nguyên trong toàn bộ phân tích.

## 2026-11-26 — Phase 1: nguồn chính thức và kế hoạch phân tích

- Đọc README_HandS của tác giả và bài IPN HandS. README công bố annotation, GT, MP Hands (375 MB) và MP Holistic (1.1 GB); cả ba landmark variants dùng frame key/timeline/schema tương ứng. README ghi frame 1-based, inclusive, x/y normalized theo kích thước ảnh; nhãn tay có thể bị bỏ sót, swap hoặc duplicate.
- Đọc các phần dataset statistics, automatic annotation quality, và experimental setup của bài báo. Bài báo dùng 14 lớp, bỏ NOG, 37/13 người, 64 frame + stride 32 và LSTM 3×256; không dùng các con số này làm kết quả trực tiếp cho bài toán ứng dụng 5 lớp của dự án.
- Tải ZIP MPHands chính thức vào `data/external/ipn_hands/downloads/`; kích thước 375,332,617 byte, 200 member, SHA-256 `e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598` khớp checksum README, CRC đạt. Ghi provenance cục bộ cạnh ZIP.
- Phân tích toàn bộ 200 video hoàn tất: 801.476 frame, 7.763 đoạn; split 30/7/13 người không giao nhau; timeline, schema, member và frame key GT/MPHands khớp, CRC ba ZIP đạt.
- Trong 636.184 frame có GT active-hand hợp lệ, ghép được 558.453 frame MPHands (87,7817%). Sai số trung bình trên frame ghép là 5,7147 px; median 3,2559 px; p95 18,9771 px. Mẫu số coverage giữ cả frame thiếu/mơ hồ ở MPHands khi GT hợp lệ.
- Tạo DATASET_ANALYSIS.md, notebook tái lập có lưu output chạy thật và bốn biểu đồ trong docs/media/ipn_hands/. Notebook thực thi toàn bộ phân tích bằng Python 3.11 của project; không có cell lỗi.
- Sai khác annotation checksum/số lượng và mapping Throw → Swipe được nêu rõ; chưa huấn luyện hoặc lựa chọn checkpoint trong Phase 1.
- Xác minh hồi quy toàn dự án sau phần phân tích: 90/90 unit test đạt.

## 2026-11-26 — Phase 2: audit tiền xử lý và data contract

- Audit mã xác nhận `extract_features()` là hàm dùng chung cho offline IPN và webcam, 44 feature float32, 30 frame/20 Hz, mirror thực hiện một lần trên tọa độ x. Runtime sequence buffer reset khi mất tay/gap dài; offline sampling chỉ nội suy nếu gap landmark ≤100 ms.
- Split theo người xảy ra trước windowing. `read_manifest()` và `load_ipn_split()` xác minh feature contract, nhãn source→app, subject split, shape/dtype, thứ tự row, hash NPZ và giá trị hữu hạn.
- Kiểm tra riêng: train 9.338, validation 2.020, test 4.390 cửa sổ; cả ba status `valid`, input `[N,30,44]`.
- Kiểm tra dấu hướng trên TLT thật trong video `1CM42_30_R_#146`, frame 824–861: wrist x 0,317→0,464 trong nguồn; sau mirror dấu chuyển sang trái, khớp mapping app. Đây chỉ là kiểm tra mã hướng một ví dụ.
- Offline cắt cửa sổ hướng tại ranh giới label; webcam tạo cửa sổ trượt causal không biết boundary. Feature/sampling contract khớp, nhưng phase và context quanh onset/offset khác nhau. Ghi hạn chế trong DATA_PREPROCESSING.md.
- Không cần sửa code/regen dataset trong Phase 2. Đánh dấu PASS; bắt đầu thiết kế thí nghiệm có kiểm soát trước train mới.

## 2026-11-26 — Phase 3: thiết kế thực nghiệm khóa trước huấn luyện

- Khóa câu hỏi về source GT/MPHands, absolute/motion-relative, depth 1–5, hidden size 32/64/128, sequence length 20/30/40, augmentation và chi phí suy luận trong EXPERIMENT_PLAN.md.
- Khóa optimizer Adam 0,001, batch 64, tối đa 30 epoch, early-stop patience 5 trên validation weighted CE, seed xác nhận 42/123/2026. Validation macro-F1 là metric chính để so mô hình; latency/kích thước là tie-break trong one-standard-error rule.
- Mọi lựa chọn mới chỉ dựa trên validation. Test IPN đã xem trong hai lượt phát triển cũ; sẽ không dùng để chọn mô hình/threshold, chỉ báo cáo một lần mô tả sau khi khóa ứng viên.
- Phase 3 PASS. Phase 4 bắt đầu với source-selectable prep, early-stopping/logging và runner; chưa train mới.

## 2026-11-26 — Phase 4: source pipeline và experiment runner trước E1

- Xác nhận `ground_truth` và `mediapipe_hands` dùng hai processed directory/config riêng, vẫn cùng split người 30/7/13; source được ghi trong manifest/checkpoint.
- Tạo paired clip-ID sets trước train: train 5.855 mẫu, validation 1.064 mẫu chung. Mọi cross-source validation dùng endpoint chung; test không được đưa vào lựa chọn.
- `--stage prepare` chỉ xác minh và dùng lại manifest GT/MPHands. Chưa chạy training run nào trong E1–E4.
- Thêm patience/min_delta early stopping theo validation weighted CE, log accuracy/Macro-F1, giữ atomic best checkpoint, per-class/per-subject/coverage/latency/parameter reports và hash artifact.
- TDD phát hiện và sửa lỗi log `val_accuracy` chưa gán; test một epoch nhỏ xác minh history, log và checkpoint.
- Hoàn thiện run isolation/resume: mỗi run có config/history/log/checkpoint/report riêng; hash mismatch, parameter mismatch, stale/incomplete grid bị từ chối; run publish bằng thư mục tạm rồi rename.
- Chốt one-SE implementation trước train: E1/E4 dùng standard error qua seed; E2/E3 screen một seed dùng macro-F1 theo bảy người validation. Trong ngưỡng chọn kiến trúc nhỏ hơn; E1 ưu tiên nguồn MPHands phù hợp runtime, rồi p95 và absolute representation.
- Regression suite `run.bat test`: 104/104 đạt. Tiếp theo chạy E1 (2 sources × 2 representations × 3 seeds), kiểm tra paired report/selection, rồi mới mở E2.

## 2026-11-26 — Phase 4: E1 source × representation (validation only)

- Chạy đủ 12 cell: GT/MPHands × absolute/motion-relative × seed 42/123/2026. Early stopping dừng theo weighted validation CE; best epoch thay đổi giữa seed.
- Tập paired cố định có 5.855 train clips và 1.064 validation clips ở mỗi source. Mỗi report cross-source chấm 1.064 endpoint validation trên cùng 7 người.
- Mean validation Macro-F1 trên đầu vào MPHands: GT/absolute 0,6800 (SD seed 0,0695); GT/motion-relative 0,7437 (0,0553); MPHands/absolute 0,7882 (0,0280); MPHands/motion-relative 0,7587 (0,1156).
- Mean validation Macro-F1 khi đánh giá trên GT lần lượt là 0,7213; 0,7844; 0,8155; 0,7855 theo cùng thứ tự cell.
- E1 one-SE chọn duy nhất MPHands/absolute (ngưỡng F1 0,7684). Scored window coverage trên paired MPHands validation trung bình 0,3526; F1 là metric conditional trên cửa sổ ghép hợp lệ, không đại diện tỷ lệ phát hiện mọi candidate gesture.
- Mean p95 model-only latency trên source train là 0,929 / 0,623 / 0,479 / 0,866 ms theo thứ tự bốn cell; đây không phải webcam end-to-end latency.
- Kiểm tra 12 run: checkpoint và report khớp SHA-256 trong run record; đủ ba seed; mỗi validation report có 7 subject và 1.064 mẫu. Chưa đọc IPN test.
- Gate E1 đạt; mở E2 depth screening trên source MPHands, representation absolute, seed 42.

## 2026-11-26 — Phase 4: E2 depth screening (validation only)

- Chạy LSTM 1–5 tầng, hidden 64, sequence 30, source MPHands, absolute, seed 42. Checkpoint mỗi run được chọn theo validation weighted CE, không theo test.
- Macro-F1 MPHands validation theo depth 1→5: 0,7554 / 0,7288 / 0,7066 / 0,7613 / 0,7905.
- Với 7 subject validation, one-SE threshold dựa trên cell tốt nhất là 0,6857; cả năm depth nằm trong ngưỡng. Chọn depth 1 theo quy tắc parsimony đã khóa. Kết quả screening một seed, không phải bằng chứng ba-seed rằng depth 1 có metric cao nhất.
- Gate E2 đạt; mở E3 hidden-size 32/64/128 tại depth 1 và tiếp theo sequence length 20/30/40.


## 2026-11-26 — Phase 4: E3 hidden size và sequence length (validation only)

- Hidden screening depth 1, length 30, seed 42: Macro-F1 MPHands validation 32/64/128 lần lượt 0,7940 / 0,7554 / 0,7429. Subject-level one-SE threshold 0,6829 khiến cả ba đủ điều kiện; chọn hidden 32 theo parsimony.
- Tạo bộ feature MPHands 20/40 frame riêng trong `data/ipn_hands_experiments/`; length 30 tái dùng manifest MPHands gốc. Paired train/validation IDs chung qua cả ba length là 2.294/419.
- Lỗi implementation được phát hiện sau screening: E3T post-run report ban đầu chấm từng length trên toàn bộ window khả dụng riêng (1.817/1.070/742), không cùng tập validation. Các report ban đầu được giữ nguyên để audit nhưng loại khỏi selection.
- Không huấn luyện lại: tái đánh giá ba checkpoint E3T đã fit trên common training IDs bằng cùng 419 validation IDs, bao phủ 7 người. Kết quả lưu tại stage `E3TP`, gắn SHA-256 checkpoint nguồn và ghi invalidation; E4 đọc summary paired.
- Macro-F1 paired ở 20/30/40 frame: 0,8610 / 0,9140 / 0,8692. Best là 30, nhưng threshold one-SE subject-level 0,7746 bao gồm cả ba; chọn 20 frame theo parsimony đã đăng ký trước. Đây là screening seed 42, không kết luận 20 frame có điểm cao nhất.
- Không đọc test. E3 gate đạt sau correction; mở E4 với candidate 1×32/20-frame và baseline 1×64/20-frame.

## 2026-11-26 — Phase 4: E4 candidate confirmation

- Chạy đủ 6 run: candidate LSTM 1×32 và baseline 1×64, MPHands/absolute, sequence 20, seed 42/123/2026. Mỗi validation report dùng chung 1.817 cửa sổ hợp lệ trong 4.210 candidate windows, cùng 7 subject.
- Mean validation Macro-F1 candidate 0,693310 (SD 0,049160; SE 0,034761); baseline 0,594073 (SD 0,013801; SE 0,009758). One-SE threshold 0,658549 chỉ chọn candidate. Candidate có 10.149 tham số; p95 model-only CPU trung bình 0,6087 ms, không tính MediaPipe/camera.
- Learning curves đã xuất tại `docs/media/ipn_hands/e4_learning_curves.png`. Mọi artifact E4 đã xác minh SHA theo run record.
- Tạo `configs/ipn_hands_candidate.json` trỏ riêng vào candidate seed42, sequence20, Control OFF. Không đổi default/legacy.

## 2026-11-26 — Phase 5: khóa offline candidate và report test mô tả

- Candidate seed42 được nạp thành công và chấm test đúng một lần sau khi khóa cấu hình. Report gắn `descriptive_only=true`, `test_already_viewed_in_prior_project_runs=true`; SHA-256 report `d1975a13ac7f1cc38fe27e729bd76b62a4462c6a2efa70527c0238748ba36952`.
- Trên 4.669/7.963 windows có landmark hợp lệ, accuracy 0,932320, Macro-F1 0,584574, coverage 0,586337. Có 311 background windows thành hướng; đây không phải event-level command count. Không thay checkpoint/config/threshold dựa trên test.
- Hoàn thiện `TRAINING_RESULTS.md` và `MODEL_EVALUATION.md`; report test mô tả đầy đủ ma trận nhầm lẫn, per-class, provenance, coverage, latency và giới hạn.

## 2026-11-26 — Phase 6–8: tích hợp và trạng thái nghiệm thu

- Candidate config/model load được qua lệnh check. Regression `run.bat test`: 105/105 đạt. Đây không phải webcam E2E.
- Viết `REALTIME_EVALUATION.md`, `TEST_REPORT.md`, `FINAL_RESEARCH_REPORT.md`; cập nhật README, implementation progress và quyết định.
- Phase 6 PASS ở phạm vi config/code. Phase 7 BLOCKED do thiếu camera/ít nhất 5 người chưa xuất hiện trong train để chạy protocol. Phase 8 đã ghi báo cáo offline, nhưng finalization tổng thể IN PROGRESS cho đến khi webcam evaluation hoàn tất.

## 2026-11-26 — Validation-only causal gate replay và threshold calibration

- Rà `MIGRATION_PLAN.md` phát hiện cần baseline luôn BACKGROUND và event-level gate metrics; window-only evaluation chưa đủ. Thêm scorer causal cùng CLI replay chỉ lấy 7 validation subject/28 video MPHands.
- Replay dùng cùng `frame_features`, `SequenceBuffer` 20 Hz, candidate checkpoint và `GestureGate`; 111.692 frame, 22.911 causal windows, 112 direction events, 60,43 phút annotation background. Metric test arrays/labels không được đọc; manifest loader chỉ validate metadata của mọi split.
- Sweep threshold `[0.80,0.85,0.90,0.95,0.98]`; stable/min-prediction/cooldown/background giữ nguyên. Quy tắc one-SE theo subject rồi giảm background false activation chọn 0,98. Candidate chỉ detect 21/112 events (18,75%); 14 false activations/60,43 phút =0,232/phút; p95 timeline delay 300 ms trên events detected. Không threshold nào đạt mục tiêu event recall≥90% và false≤0,1/phút.
- Pin candidate config threshold=0,98 cho thử nghiệm có giám sát; Control OFF. Không đổi checkpoint/default/legacy. Bằng chứng tại `outputs/ipn_hands/experiments/runtime_validation_20261126_v2.json`.
- Baseline luôn-BACKGROUND trên cùng 1.817 validation windows: accuracy 0,9675, balanced accuracy 0,2000, Macro-F1 0,1967. Đã bổ sung vào model report để ghi rõ mất cân bằng.
- Thêm opt-in CLI `run --evaluation-log PATH`; JSONL không chứa ảnh/landmark, không ghi đè log cũ, log dry-run confirmation khi Control OFF và phân tách gate confirmation khỏi action dispatch.
- Ngày 2026-11-27, `run.bat test` đạt 117/117. Test adapter giả lập xác minh log ghi đúng mốc đầu vào và mốc hoàn thành gửi lệnh. Đã ghi kết quả tại [TEST_REPORT.md](../evaluation/TEST_REPORT.md) và [IMPLEMENTATION_PROGRESS.md](IMPLEMENTATION_PROGRESS.md).
