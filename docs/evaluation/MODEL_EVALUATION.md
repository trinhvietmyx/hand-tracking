# Model Evaluation — IPN HandS

Các số liệu bên dưới thuộc đợt thử ứng viên IPN HandS 5 lớp. Phiên webcam hiện hành dùng cấu hình 7 lớp. [Hướng dẫn thử webcam](IPN7_WEBCAM_PILOT.md)

## Giao thức chọn

Candidate được chọn bằng validation, theo quy tắc one-standard-error đã ghi trong [EXPERIMENT_PLAN.md](../research/EXPERIMENT_PLAN.md). E4 so sánh LSTM một tầng hidden 32 với baseline hidden 64, cùng nguồn huấn luyện/đánh giá MediaPipe Hands, biểu diễn absolute, 20 frame và ba seed. Split theo người gồm 30 train, 7 validation và 13 test. Test không tham gia lựa chọn.

## Validation: E4

Mỗi seed có 1.817 cửa sổ chấm được trên cùng 7 người; đây là 43,16% trong 4.210 cửa sổ ứng viên do landmark thiếu hoặc ngữ cảnh quá ngắn. Các điểm Macro-F1 theo seed:

| Model | Seed 42 | Seed 123 | Seed 2026 | Mean ± SD | SE | One-SE |
|---|---:|---:|---:|---:|---:|---|
| Candidate 1×32 | 0,6760 | 0,7603 | 0,6436 | **0,6933 ± 0,0492** | 0,0348 | Đạt |
| Baseline 1×64 | 0,5902 | 0,5795 | 0,6126 | 0,5941 ± 0,0138 | 0,0098 | Không đạt |

Ngưỡng one-SE là 0,6585, nên candidate là cấu hình duy nhất đủ điều kiện. Candidate có 10.149 tham số (44.869 byte checkpoint); baseline có 28.485 tham số (118.213 byte). Model-only CPU p50/p95 trung bình là 0,249/0,609 ms cho candidate và 0,299/0,631 ms cho baseline. Đây không phải độ trễ toàn pipeline.

### Candidate: trung bình chỉ số từng lớp qua ba seed validation

| Lớp | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKGROUND | 0,9996 | 0,9471 | 0,9726 |
| SWIPE_LEFT | 0,6011 | 1,0000 | 0,7505 |
| SWIPE_RIGHT | 0,6550 | 1,0000 | 0,7862 |
| SWIPE_UP | 0,2453 | 0,9556 | 0,3840 |
| SWIPE_DOWN | 0,4157 | 1,0000 | 0,5732 |

Kết quả giữa người không đồng đều. Macro-F1 trung bình theo seed cho từng người validation: 1CM42_18 0,7915; 1CM42_32 0,8416; 1CM42_7 0,3129; 1CV12_6 0,7442; 1CV12_8 0,8911; 4CM11_14 0,4080; 4CM11_15 0,6347. Mỗi người có số mẫu khác nhau (63–418); xem run reports để phân tích cùng support và lớp.

### Diễn biến train và validation ở E4

Trong cả sáu run E4, từ epoch có validation loss thấp nhất đến epoch cuối, train loss giảm trong khi validation loss tăng. Với seed 123 của candidate, train loss giảm từ 0,1350 xuống 0,1052, validation loss tăng từ 0,0572 lên 0,0689 và Macro-F1 giảm từ 0,7603 xuống 0,7017. Đây là dấu hiệu overfitting muộn theo loss. Macro-F1 biến động theo seed. Chẳng hạn, với seed 42 của candidate, Macro-F1 tăng từ 0,6760 ở epoch 28 lên 0,7982 ở epoch 30 dù validation loss tăng từ 0,0582 lên 0,0689. Các checkpoint vẫn theo quy tắc chọn bằng validation loss đã đăng ký.

Validation loss thấp nhất của từng run đều cải thiện so với epoch đầu, và baseline 1×64 có Macro-F1 validation thấp hơn candidate 1×32. Kết quả hiện tại chưa đủ để quy lỗi bỏ sót sự kiện cho underfitting hoặc dung lượng LSTM. Coverage cửa sổ, cách chọn cửa sổ lúc huấn luyện và các điều kiện xác nhận liên tiếp đều ảnh hưởng đến phép đo sự kiện. [Learning curves E4 và giao thức](../research/TRAINING_RESULTS.md)

### Baseline luôn BACKGROUND

Trên cùng 1.817 cửa sổ validation có landmark hợp lệ (support BG/action lần lượt 1.758/59), classifier luôn dự đoán BACKGROUND đạt accuracy **0,9675**, nhưng balanced accuracy **0,2000** và Macro-F1 **0,1967**. Vì vậy accuracy cao có thể xuất hiện mà không phát hiện được gesture. LSTM baseline E4 1×64 đạt Macro-F1 validation trung bình 0,5941; candidate 1×32 đạt 0,6933.

### Causal gate replay trên clip validation

Để kiểm tra lớp điều khiển offline, 28 video của 7 validation subject được phát lại theo timeline MPHands 30 FPS qua cùng `frame_features`, `SequenceBuffer` 20 Hz, candidate checkpoint và `GestureGate`. Replay tạo 22.911 chuỗi causal hợp lệ trên 111.692 frame nguồn; chỉ annotation/timeline validation được dùng cho metric. Đây là phát lại clip công bố, không chạy detector MediaPipe trực tiếp, webcam, OS command hay điều kiện người dùng mới. Một gesture được ghép với confirmation đúng hướng từ onset đến tối đa 500 ms sau end; công thức và từng người nằm trong report JSON cục bộ.

| Threshold | Event recall | False activation / background minute | p95 end-to-end theo timeline, các event đã detect (ms) |
|---:|---:|---:|---:|
| 0,80 | 21,43% (24/112) | 0,629 | 385 |
| 0,85 | 21,43% (24/112) | 0,513 | 385 |
| 0,90 | 19,64% (22/112) | 0,447 | 298 |
| 0,95 | 19,64% (22/112) | 0,314 | 298 |
| **0,98** | **18,75% (21/112)** | **0,232** | **300** |

One-SE subject-level chọn threshold **0,98** trong vùng recall cho phép vì có ít background activation nhất. Tuy vậy, không threshold nào đạt mục tiêu roadmap ≤0,1 false activation/phút (≤1/10 phút) hoặc event recall đề xuất ≥90%. Ở 0,98, recall LEFT/RIGHT/UP/DOWN lần lượt 17,86% / 14,29% / 32,14% / 10,71%; 91/112 gesture bị bỏ sót. p95 chỉ tính 21 event đã phát hiện trên timeline clip, không phải latency webcam.

Đợt thử có giám sát đã dùng threshold 0,98 trong preset cũ `configs/ipn_hands_candidate.json` với Control OFF. Ứng viên 5 lớp chưa đạt tiêu chí triển khai ở ngưỡng đã chọn.

## Test: báo cáo mô tả một lần, không độc lập

Sau khi khóa candidate và cấu hình, seed 42 được chấm một lần trên test. Báo cáo đánh dấu `descriptive_only=true`, `test_already_viewed_in_prior_project_runs=true`; test IPN đã được xem trong các lượt phát triển trước. Kết quả sau không dùng để đổi checkpoint, threshold hay cấu hình và không được coi là xác nhận độc lập.

| Metric | Kết quả |
|---|---:|
| Cửa sổ ứng viên | 7.963 |
| Cửa sổ có landmark hợp lệ/chấm được | 4.669 (58,63%) |
| Accuracy | 0,9323 |
| Macro precision | 0,4741 |
| Macro recall / balanced accuracy | 0,9583 |
| Macro-F1 | **0,5846** |

### Theo lớp trên test

| Lớp | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| BACKGROUND | 4.540 | 0,9991 | 0,9315 | 0,9641 |
| SWIPE_LEFT | 30 | 0,2843 | 0,9667 | 0,4394 |
| SWIPE_RIGHT | 24 | 0,3380 | 1,0000 | 0,5053 |
| SWIPE_UP | 39 | 0,1823 | 0,9487 | 0,3058 |
| SWIPE_DOWN | 36 | 0,5667 | 0,9444 | 0,7083 |

Ma trận nhầm lẫn (hàng là nhãn thật, cột là dự đoán; thứ tự lớp BACKGROUND, LEFT, RIGHT, UP, DOWN):

| | BG | LEFT | RIGHT | UP | DOWN |
|---|---:|---:|---:|---:|---:|
| BG | 4.229 | 73 | 46 | 166 | 26 |
| LEFT | 1 | 29 | 0 | 0 | 0 |
| RIGHT | 0 | 0 | 24 | 0 | 0 |
| UP | 1 | 0 | 1 | 37 | 0 |
| DOWN | 2 | 0 | 0 | 0 | 34 |

Có **311 cửa sổ thật là BACKGROUND** bị dự đoán thành một hướng. Đây là false-positive ở cấp cửa sổ offline, không phải 311 lệnh máy tính: bộ lọc ổn định/cooldown và timeline sự kiện không được mô phỏng trong metric này. Precision thấp của các hướng, đặc biệt UP, cần được xử lý bằng validation và đánh giá event-level trước khi bật điều khiển.

## Diễn giải và giới hạn

- Accuracy cao do BACKGROUND chiếm 97,2% cửa sổ được chấm; Macro-F1/precision và coverage cho thấy bức tranh khác. Không dùng accuracy riêng lẻ.
- Coverage phụ thuộc cách tạo candidate windows và source landmark; coverage test 58,63% không so trực tiếp với validation 43,16% vì tập candidate khác nhau.
- IPN HandS là benchmark clip có nhãn/rìa đoạn. Webcam tạo chuỗi causal trượt và chịu mất tracking, ánh sáng, góc, khoảng cách và khác biệt người dùng.
- Cử chỉ nguồn được ánh xạ sang lớp ứng dụng không đồng nghĩa chuyển động đó giống hệt gesture điều khiển. Không có kết quả real-time độc lập ở thời điểm báo cáo.
- Kết quả test chỉ dùng để mô tả mô hình ở ngưỡng đã khóa trên validation.

Artifacts đầy đủ, theo từng seed và hash, nằm cục bộ trong `experiments/ipn_hands/runs/E4/`. Report test đã khóa tại `experiments/ipn_hands/candidate/final_test_report.json`; SHA-256 `d1975a13ac7f1cc38fe27e729bd76b62a4462c6a2efa70527c0238748ba36952`.

Report causal replay validation-only, bao gồm threshold sweep, subject metrics và hash nguồn/checkpoint/manifest, nằm tại `experiments/ipn_hands/runs/runtime_validation_20261126_v2.json`. Report xác nhận không nạp test arrays, không dùng test labels cho metric/selection; manifest reader vẫn xác minh metadata của mọi split.
