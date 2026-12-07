# Kế hoạch thí nghiệm IPN HandS

Ngày khóa kế hoạch: 26/11/2026. Đây là kế hoạch cho các lượt huấn luyện mới; hai kết quả LSTM seed 42 đã có được xem là exploratory vì đã xem test IPN. Không chọn cấu hình từ các metric test cũ.

## 1. Câu hỏi nghiên cứu

Nghiên cứu ứng dụng gộp taxonomy nguồn IPN HandS thành bốn hướng điều khiển và BACKGROUND. Các thử nghiệm này không tái lập benchmark 14 lớp của bài báo và không coi Throw tương đương hoàn toàn với Swipe mở bàn tay.

| ID | Câu hỏi | Giả thuyết có thể bị bác bỏ |
|---|---|---|
| RQ1 | Huấn luyện trên MediaPipe Hands có giảm khoảng cách khi triển khai với MediaPipe webcam so với GT đã hiệu chỉnh không? | MPHands→MPHands và GT→MPHands có suy giảm thấp hơn khi đầu vào kiểm thử là MPHands so với mô hình chỉ fit GT; chênh lệch phải báo cùng coverage. |
| RQ2 | Wrist motion-relative có cải thiện khả năng phân biệt cử chỉ với vị trí tay khác nhau không? | Motion-relative tăng mean validation macro-F1 so với absolute khi mọi biến khác giữ nguyên. |
| RQ3 | Độ sâu LSTM 1–5 tầng có tạo lợi ích ngoài biến thiên seed không? | Tăng depth không cải thiện ổn định nếu validation macro-F1 không tăng tương ứng với độ trễ/kích thước. |
| RQ4 | Hidden size 32/64/128 ảnh hưởng thế nào tới macro-F1 và chi phí? | Hidden size lớn hơn có thể tăng metric nhưng tăng số tham số/thời gian; mức tăng phải vượt biến thiên giữa seed mới được coi là có ích. |
| RQ5 | Chuỗi 20/30/40 frame ở 20 Hz tạo đánh đổi nào giữa context, coverage, recall và latency? | Chuỗi dài hơn chỉ được chọn nếu macro-F1 trên validation tăng đủ để bù latency/thiếu context và sample retention. |

## 2. Trạng thái baseline và các yếu tố phải cô lập

Mô hình đang dùng làm baseline nghiên cứu là LSTM một tầng, hidden size 64, 30×44, 20 Hz. Kết quả cũ có một thí nghiệm absolute không mirror augmentation và một thí nghiệm motion-relative có mirror augmentation. Chúng không phải ablation sạch để kết luận riêng tác động của relative wrist; lượt mới sẽ khóa augmentation giống nhau khi so sánh representation.

| Yếu tố | Mức so sánh | Giữ cố định trong từng sweep |
|---|---|---|
| Nguồn landmark huấn luyện | IPN HandS GT, MPHands | Cùng timeline/nhãn/split/candidate endpoint |
| Representation | Absolute 44-D, motion-relative cổ tay | Cùng kiến trúc, seed, augmentation |
| Số tầng LSTM | 1, 2, 3, 4, 5 | Hidden 64, source/representation đã chọn |
| Hidden size | 32, 64, 128 | Depth/source/representation đã chọn |
| Sequence length | 20, 30, 40 frame | 20 Hz, feature 44-D, source/model đã chọn |
| Mirror augmentation | Tắt/bật trên train | So sánh riêng; không đổi validation/test |
| Seed xác nhận | 42, 123, 2026 | Lặp toàn bộ train với cùng giao thức |

Biến thể 1×256 trong bài báo không được sao chép chỉ vì là cấu hình bài báo; sweep 1–5 tầng dùng hidden size 64 để cô lập depth và giữ chi phí hợp lý. Hidden size được khảo sát ở sweep riêng. 20/30/40 frame tương ứng 0,95/1,45/1,95 giây giữa hai đầu mút tại 20 Hz.

## 3. Dữ liệu và công bằng so sánh nguồn landmark

Annotation temporal và mapping nhãn giữ nguyên; chỉ skeleton source thay đổi giữa GT và MPHands. Mọi source dùng split theo cùng người 30/7/13. Bản chuẩn bị source MediaPipe phải dùng thư mục/config/checkpoint/output riêng, được nhận diện trong manifest và model provenance.

Vì detector có frame thiếu, pipeline phải lưu toàn bộ candidate endpoint và tình trạng reject theo lý do. Đối với so sánh classifier thuần GT-vs-MPHands, dùng tập clip_id chung mà mọi nguồn cần cho cặp train/validation; báo riêng số ứng viên bị loại và coverage nguồn trên từng split. Không âm thầm loại frame thiếu khỏi mẫu số. Cross-source train/eval (GT→MPHands và MPHands→GT) dùng cùng các endpoint ghép được ở split validation. Phần score có điều kiện trên input hợp lệ được báo cùng window coverage/missingness; không coi score có điều kiện là tỷ lệ phát hiện sự kiện.

Không tạo cửa sổ chồng lấn xuyên split. Mọi augmentation, downsample, class weight và statistic được fit trên train. Validation và test giữ nhãn/tần suất gốc.

## 4. Ma trận thí nghiệm và thứ tự chạy

### E1 — Nguồn × representation

Thiết kế factorial 2×2: source train GT/MPHands × representation absolute/motion-relative. Cấu hình cố định LSTM 1×64, 30 frame, 20 Hz, batch 64, Adam LR 0,001, mirror augmentation bật cho cả bốn cell, tối đa 30 epoch, patience 5. Chạy đủ seed 42, 123, 2026.

Đánh giá validation theo điều kiện in-source (GT→GT, MPHands→MPHands); thêm transfer evaluation GT→MPHands và MPHands→GT trên endpoint chung. Nhãn/chia nhóm giống nhau. Khi so representation, mọi thứ ngoài cờ relative wrist giống hệt.

E1 chọn theo mean macro-F1 trên đầu vào validation MPHands qua ba seed. Dùng ngưỡng một standard error theo seed; nếu nhiều cell còn nằm trong ngưỡng, ưu tiên nguồn train MPHands để khớp detector webcam, sau đó p95 inference thấp hơn và representation absolute.

### E2 — Depth screening

Chọn source/representation từ E1 chỉ bằng validation. So LSTM 1, 2, 3, 4, 5 tầng, hidden size 64, sequence 30, 20 Hz. Dùng seed 42 để screening; ghi rõ đây là sàng lọc một seed. Chỉ tái dùng run E1 nếu training sample IDs khớp chính xác; E1 dùng common-source IDs còn E2 dùng toàn bộ mẫu MPHands hợp lệ nên phải chạy run E2 riêng.

### E3 — Hidden size và sequence length

Trên source/representation/depth ứng viên tốt nhất:

- Hidden sweep: 32, 64, 128 nút, sequence 30.
- Sequence sweep: 20, 30, 40 frame tại 20 Hz, hidden/depth cố định. Candidate endpoint chung của cả ba length được dùng cho so sánh score; đồng thời báo coverage theo từng length.
- Mỗi cell screening dùng seed 42. Từ macro-F1 theo bảy người validation, tính standard error giữa người; trong mỗi sweep chọn giá trị nhỏ nhất nằm trong một standard error của cell tốt nhất. Quy tắc parsimony áp dụng riêng cho depth, hidden và sequence; không cần train thêm tổ hợp. Không dùng test để phá hòa.

### E4 — Seed confirmation

Ít nhất cấu hình ứng viên cuối và baseline LSTM 1×64 được chạy với seed 42, 123, 2026, cùng source, representation, augmentation, sequence length và epoch policy. Báo mean ± population standard deviation theo seed cho validation macro-F1, balanced accuracy và per-class recall. Nếu cấu hình E1 đã đủ ba seed và khớp chính xác thì dùng lại, không chạy trùng.

Nếu architecture winner từ E2/E3 khác baseline, nó phải đủ ba seed trước khi được đề xuất. Chỉ chọn một ứng viên sau khi kiểm tra metric validation, biến thiên seed và latency.

## 5. Huấn luyện và chọn checkpoint

| Hạng mục | Quy tắc cố định |
|---|---|
| Runtime | CPU, 2 Torch threads, deterministic algorithms; lưu package/version và Git working-tree state |
| Optimizer | Adam, learning rate 0,001 |
| Batch | 64 |
| Loss | Weighted cross entropy; weights tính từ training split của từng nguồn |
| Epoch | Tối đa 30 |
| Early stopping | Patience 5 epoch liên tục không cải thiện validation weighted CE tối thiểu 1e-4 |
| Checkpoint trong một run | Giữ epoch có validation weighted CE thấp nhất |
| Augmentation | Chỉ train; phản chiếu x, wrist x và LEFT/RIGHT theo hợp đồng đã ghi |
| Logs | Training loss, validation loss, validation macro-F1, accuracy, epoch, seed, thời gian |
| Artifact | Per-run config, checkpoint, JSON history, log và hash manifest |
| Chọn mô hình | Mean validation macro-F1; E1/E4 dùng standard error qua seed, screening E2/E3 dùng standard error theo người validation. Trong ngưỡng chọn depth/hidden/sequence nhỏ hơn; ở E4 ưu tiên ít tham số rồi p95 thấp hơn. Kiểm tra recall từng lớp và coverage |

Validation macro-F1 là tiêu chí so sánh model chính; loss được dùng để chọn epoch/checkpoint trong một run và dừng sớm. Accuracy không dùng đơn độc vì BACKGROUND áp đảo.

## 6. Metrics bắt buộc

Offline validation cho từng run:

- Accuracy, macro-precision, macro-recall (balanced accuracy), macro-F1.
- Precision/recall/F1, support và confusion matrix theo 5 lớp.
- Bảng theo subject, mean/std qua subject và seed.
- Số candidate/window hợp lệ, coverage, mẫu thiếu/mơ hồ và lý do reject theo split.
- Số tham số học, checkpoint size, p50/p95 model forward latency và batch throughput trên CPU.

Khi score conditional trên các window có landmark, luôn đặt cạnh coverage. Kết quả cross-source phải ghi rõ nguồn train → nguồn eval. Thời gian model-only không phải end-to-end webcam latency; phép đo webcam sẽ là phase validation riêng.

## 7. Quy tắc sử dụng validation và test

- Các quyết định E1–E4, early stopping và chọn checkpoint chỉ dùng validation.
- Tập IPN test đã được xem trong hai lượt trước. Dù vẫn là 13 người không có trong train/validation, đây không còn là test mù tuyệt đối.
- Không chạy lại test để chọn depth/hidden size/length/threshold. Sau khi khóa ứng viên, chạy một báo cáo test cuối đúng một lần cho metric descriptive và ghi rõ test đã được xem trước đây.
- Webcam với người chưa train là nguồn xác nhận độc lập quan trọng hơn điểm test IPN cũ. Kết quả đó cần ghi điều kiện thực địa và không dùng lại để huấn luyện trước báo cáo cuối.

## 8. Các bước triển khai cần có trước E1

1. Mở rộng data preparation để chọn landmark source GT hoặc MPHands mà không sửa artifact hiện hành.
2. Ghi source/manifest hash và split trong checkpoint/log.
3. Thêm early stopping và log Macro-F1 mỗi epoch; giữ atomic best-checkpoint behavior.
4. Tạo sweep runner để mỗi cell/seed có thư mục riêng, tránh ghi đè và hỗ trợ tái chạy.
5. Thêm kiểm tra common clip_id/endpoint cho paired-source score và các sequence-length sweep.
6. Rà output report bằng tests trước khi train.
7. Chỉ sau khi các test trên đạt mới chạy E1.

## 9. Nghiệm thu Phase 3

- [x] Câu hỏi và giả thuyết viết trước thí nghiệm.
- [x] Có baseline, ablation source × representation, LSTM depth 1–5, hidden size, sequence length và augmentation.
- [x] Metric gồm macro metrics, balanced accuracy, confusion/per-class/person, coverage, latency, parameter count/size.
- [x] Seeds, optimizer, batch, max epochs, early stopping, checkpoint rule được khóa.
- [x] Chỉ validation dùng để chọn; test cũ ghi rõ đã xem và chỉ được đánh giá cuối một lần.
- [x] Làm rõ quy tắc one-standard-error cho E1, screening một seed theo người validation và E4.
- [ ] Runner/preparation bổ sung và regression tests hoàn tất trước khi train (Phase 4 prerequisite).

