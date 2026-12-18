# Nhật ký quyết định

## D-001 — Giữ checkpoint legacy làm mặc định trong lúc nghiệm thu

- **Trạng thái:** Quyết định của giai đoạn thử IPN 5 lớp. Menu hiện dùng [cấu hình IPN 7 lớp](../../configs/ipn_hands_stream7.json).
- **Căn cứ:** `docs/research/IPN_HANDS_MIGRATION.md:111-119` ghi nhận phép chuyển miền trên 50 clip legacy chỉ đúng 10/50 và các mẫu đúng đều là BACKGROUND; chưa có webcam evaluation với model IPN.
- **Hệ quả tại thời điểm đó:** `configs/default.json` giữ checkpoint legacy. Bản IPN nghiên cứu chạy qua `configs/ipn_hands.json` với Control OFF lúc khởi động.

## D-002 — Giữ nguyên annotation ZIP thực nhận và ghi cả hai checksum

- **Trạng thái:** Đang áp dụng, nguyên nhân sai khác còn mở.
- **Căn cứ:** URL tải chính thức trả cùng tệp ở hai lần tải; checksum thực nhận không trùng checksum README; ZIP CRC hợp lệ. Pipeline từ chối hash khác phiên bản đã pin.
- **Hệ quả:** Không ghi đè dữ liệu/kết quả; báo cáo rõ phiên bản thực nhận, hash và khác biệt số đếm. Chỉ tạo dataset version mới nếu có bản được xác nhận.

## D-003 — Dùng các Phase của Master Prompt làm chuẩn tiến độ

- **Trạng thái:** Đang áp dụng.
- **Căn cứ:** `MIGRATION_PLAN.md` có roadmap 0–8 riêng, với một số giai đoạn chia khác với Master Prompt. Dùng nhãn Phase và deliverable của Master Prompt trong `IMPLEMENTATION_PROGRESS.md`; liên kết nội dung roadmap hiện có thay vì làm lại công việc đã xác minh.

## D-004 — Tiếp tục từ Phase 1, không huấn luyện thêm trước phân tích dữ liệu

- **Trạng thái:** Đã chọn sau audit Phase 0.
- **Căn cứ:** Dữ liệu và split đã nạp được, nhưng thiếu `DATASET_ANALYSIS.md`, trực quan hóa/quality summary, đối chiếu GT–MediaPipe và đọc nguồn gốc trực tiếp. Annotation checksum cũng còn vấn đề provenance.
- **Hệ quả:** Bước tiếp theo là phân tích bản đã pin và xác minh schema/coverage; không chạy lại prepare/train hoặc thay kiến trúc trong Phase 1.

## D-005 — Dùng bản MediaPipe Hands chính thức của IPN HandS cho so sánh landmark

- **Trạng thái:** Đang áp dụng cho Phase 1.
- **Căn cứ:** README tác giả phát hành MediaPipe Hands predictions cho cùng 200 video, với schema/frame keys tương ứng GT, cùng checksum công bố. Bản tải về khớp SHA-256 và vượt CRC.
- **Hệ quả:** So sánh theo cùng frame key và tay hoạt động, đồng thời báo missing/ambiguous predictions. Không chạy lại MediaPipe trên video khác hoặc tạo dữ liệu tự thu để thay thế nguồn chuẩn.

## D-006 — Giữ data protocol hiện tại; tách kiểm tra nguồn MediaPipe khỏi artifacts GT

- **Trạng thái:** Đang áp dụng.
- **Căn cứ:** Checksum manifest của checkpoint gắn với tập GT hiện tại; MPHands có missing/ambiguous coverage 12,2% trên các frame GT-active hợp lệ. Việc thay đầu vào nguồn sẽ thay đổi số mẫu khả dụng và có thể đổi checkpoint.
- **Hệ quả:** Không ghi đè `data/ipn_hands/`, checkpoint hay output hiện có. Phase 3 phải xác định so sánh GT/MPHands trên cùng split và cách kiểm soát sample IDs; Phase 4 dùng config, manifest, checkpoint và output riêng cho từng nguồn.

## D-007 — Khóa chọn mô hình mới trên validation, coi test IPN hiện tại là test đã xem

- **Trạng thái:** Đang áp dụng.
- **Căn cứ:** Checkpoint absolute và motion-relative trước đây đều đã được đánh giá trên 13 người test IPN; motion-relative còn được phát triển sau quan sát kết quả trước đó.
- **Hệ quả:** Mọi sweep, early stopping và model selection mới chỉ dùng validation. Test không được chạy lặp để chọn cấu hình; một báo cáo mô tả cuối sẽ ghi rõ lịch sử test đã xem. Xác nhận độc lập cần dựa thêm vào webcam/người chưa tham gia train.

## D-008 — Áp dụng quy tắc one-standard-error bằng đơn vị phù hợp từng phase

- **Trạng thái:** Đã đăng ký trước E1.
- **Căn cứ:** E1/E4 có ba seed để ước lượng biến thiên theo seed; E2/E3 chỉ screening một seed nên dùng bảy người validation làm đơn vị ước lượng. Kế hoạch ban đầu nêu one-SE nhưng chưa chỉ rõ đơn vị hoặc tie-break thực thi.
- **Hệ quả:** E1 dùng one-SE qua seed; trong các cell đủ gần nhau ưu tiên MPHands source vì gần detector triển khai, rồi p95 thấp hơn và absolute representation. Depth/hidden/sequence screen chọn giá trị nhỏ nhất trong một subject-level SE. E4 dùng one-SE qua seed; trong vùng đó ưu tiên ít tham số rồi p95 thấp hơn. Không đọc test để phá hòa.

## D-009 — Chỉ dùng common-endpoint report cho sequence-length selection

- **Trạng thái:** Đang áp dụng.
- **Căn cứ:** E3T post-run reports ban đầu chấm 20/30/40 frame trên 1.817/1.070/742 validation windows tương ứng, do mapping eval IDs ghi đè common IDs khi train source là MPHands.
- **Hệ quả:** Giữ nguyên report ban đầu để audit nhưng loại khỏi selection; tái đánh giá checkpoint đã có trên cùng 419 validation IDs của 7 người. E4 dùng summary paired mới; test không bị đọc.

## D-010 — Chọn E4 candidate bằng validation one-SE

- **Trạng thái:** Đã áp dụng cho candidate nghiên cứu.
- **Căn cứ:** E4 so sánh LSTM 1×32 và 1×64 trên cùng MPHands/absolute validation endpoints qua ba seed. Mean Macro-F1 là 0,693310 và 0,594073; one-SE threshold 0,658549 chỉ bao gồm 1×32. Candidate có 10.149 tham số.
- **Hệ quả:** Pin seed42 trong `configs/ipn_hands_candidate.json` cho demo/đánh giá có giám sát. Kết quả test một lần chỉ mô tả, không tham gia lựa chọn.

## D-011 — Chưa thay checkpoint mặc định trước khi qua webcam độc lập

- **Trạng thái:** Quyết định triển khai ở giai đoạn IPN 5 lớp. Xem riêng [giao thức nghiệm thu webcam hiện hành](../evaluation/REALTIME_EVALUATION.md).
- **Căn cứ:** Candidate validation/test là window-level offline; precision gesture còn thấp, coverage hữu hạn, test từng được xem và chưa có thử nghiệm webcam với người ngoài train.
- **Hệ quả:** Giữ legacy làm mặc định và candidate IPN riêng ở Control OFF. Chỉ cân nhắc thay mặc định sau khi đạt tiêu chí webcam trong `MIGRATION_PLAN.md`.

## D-012 — Khóa threshold 0,98 từ validation causal replay; không xem đây là tiêu chí đạt

- **Trạng thái:** Đã pin trong preset cũ `configs/ipn_hands_candidate.json` cho đợt thử có giám sát bản 5 lớp.
- **Căn cứ:** Causal replay trên 7 subject/28 MPHands validation videos quét 0,80–0,98. Subject-level one-SE giữ tất cả ngưỡng; 0,98 giảm false activations nhất trong vùng nhưng chỉ detect 21/112 gesture và còn 0,232 false activation/phút. Không threshold nào đạt event recall ≥90% và ≤0,1 false activation/phút.
- **Hệ quả:** Dùng 0,98 làm ngưỡng conservative cho candidate Control OFF; không đổi checkpoint hay default. Kết quả validation là phát triển, không phải webcam acceptance; legacy tiếp tục làm mặc định.
