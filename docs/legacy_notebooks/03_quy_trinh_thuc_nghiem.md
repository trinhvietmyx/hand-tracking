# Giai đoạn 3 — Quy trình thực nghiệm Hand-Tracking

**Ngày:** 23/11/2026  
**Trạng thái:** Đã xác nhận Giai đoạn 3 ngày 23/11/2026

Thí nghiệm đầu tiên khảo sát tác động của ngưỡng confidence ở cấp clip. Hai ngưỡng được áp dụng lên cùng một bộ dự đoán validation từ checkpoint LSTM đã có. Mục tiêu là tìm xem có giảm được số dự đoán sai đi qua bộ lọc mà vẫn giữ đủ clip để nhận diện. Kết quả phục vụ việc trao đổi với giảng viên và chọn ứng viên để kiểm tra tiếp. [Kiến trúc Giai đoạn 2](02_thiet_ke_kien_truc.md)

## 1. Dữ liệu và điều kiện so sánh

- **Train:** 150 clip, 30 mỗi lớp, từ hai phiên `pilot_01` và `train_02`. Dùng khi thực hiện thí nghiệm huấn luyện mới.
- **Validation:** dùng đủ **50 clip của `val_01`**, 10 mỗi lớp. Giữ thứ tự từ manifest, đọc bằng `load_split(config, "validation")`. Dropdown chọn clip chỉ đổi phần minh họa. Các chỉ số so sánh vẫn lấy toàn bộ batch.
- **Test:** 50 clip của `test_01`. Báo cáo đã lưu ghi 40/50 clip đúng theo `argmax`. Con số này thuộc lượt đánh giá trước. Khi thiết kế ngưỡng, chỉ tải validation. Nếu cải tiến theo các lỗi đã xem trên test, cần một tập kiểm tra độc lập để báo cáo cuối.
- **Checkpoint:** `D:/DataApp/DevCache/hand-tracking/local-collection/model.pt` sau khi huấn luyện lại, tải bằng `load_gesture_model()` trên CPU. Kiểm tra đầu vào **`[50, 30, 44]`**, 50 `clip_id` khác nhau và nhãn theo thứ tự `CLASS_NAMES`. Chụp lại dấu vết batch và SHA-256 của checkpoint để so sánh có thể kiểm tra lại.

Kiểm tra đầu vào đã xác nhận AVI và NPZ được manifest tham chiếu đều có mặt, các phiên tách biệt giữa ba split, batch validation có đúng shape và checkpoint tải thành công ở epoch 23. Số liệu so sánh ngưỡng sẽ được tạo ở bước chạy thực nghiệm. [Bộ đọc dữ liệu](../../src/hand_tracking/dataset.py) · [Bộ tải checkpoint](../../src/hand_tracking/model.py) · [Thông tin dữ liệu](../data/DATASET_GUIDE.md)

## 2. Kịch bản thử ngưỡng trên validation

1. **Chuẩn bị.** Nạp cấu hình chuẩn, checkpoint và validation. Kiểm tra số clip, số lớp và hợp đồng đặc trưng. Nếu thiếu hoặc lỗi dữ liệu, dừng lượt so sánh để tránh âm thầm dùng một tập nhỏ khác dự kiến. Khi bộ dữ liệu thay đổi có chủ đích, tạo hồ sơ mới và ghi lại số mẫu thực tế.
2. **Suy luận một lần.** Đặt mô hình ở chế độ `eval`, dùng `torch.inference_mode()` và chuyển logits `[50, 5]` qua softmax. Mỗi clip có nhãn thật, năm điểm xác suất, nhãn dự đoán `argmax` và confidence là điểm lớn nhất. Kiểm tra xác suất hữu hạn, đúng thứ tự lớp và tổng theo hàng gần 1.
3. **Xem một clip.** Hiển thị khung hình và landmark từ cùng chỉ số frame, đường đi cổ tay theo timestamp, kích thước chuỗi và cột xác suất năm lớp. Đối chiếu nhãn thật với dự đoán. Dùng giá trị confidence đầy đủ để lọc, làm tròn khi hiển thị.
4. **Chạy mốc A.** Dùng ngưỡng **0,80** từ cấu hình hiện tại. Clip được chấp nhận khi `confidence >= ngưỡng`. Clip bằng đúng ngưỡng vẫn được chấp nhận.
5. **Chạy B và đối chiếu.** Ban đầu để B bằng A nhằm kiểm tra hai cột phải giống nhau. Khi trình diễn có thể thử **0,90** để xem mức siết ngưỡng này thay đổi kết quả ra sao. Cả hai cột dùng cùng nhãn `argmax` và confidence đã tính. Sau khi đổi slider, bấm **So sánh** để kết quả khớp với tham số đang hiện.
6. **Giải thích và lưu.** Chỉ ra clip nào bị loại, nhất là các sai lệch giữa hai hướng vuốt dọc. Khi bấm **Lưu kết quả**, ghi cả hai ngưỡng và các số đo vào cùng một hồ sơ. Nếu kết quả A và B giống nhau, kiểm tra khoảng điểm confidence giữa hai ngưỡng trước khi nhận xét.

Lọc theo confidence thuộc bài toán phân loại có quyền từ chối. Tăng ngưỡng làm tập mẫu được chấp nhận giữ nguyên hoặc nhỏ hơn. Tỷ lệ đúng trong tập được chấp nhận có thể tăng, giảm hoặc giữ nguyên, tùy các mẫu bị loại. Thí nghiệm đo trực tiếp hiệu ứng trên validation của đồ án. [Geifman và El-Yaniv, *Selective Classification for Deep Neural Networks*, NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)

## 3. Chỉ số và biểu đồ

Với mỗi ngưỡng, dùng `N` là tổng số clip, `K` là số clip được chấp nhận, `C` là số dự đoán đúng trong nhóm chấp nhận và `E` là số dự đoán sai trong nhóm đó. `K = C + E` và số bị từ chối là `N − K`.

- **Độ bao phủ** `K / N` cho biết bộ lọc giữ lại bao nhiêu phần của tập đánh giá.
- **Tỷ lệ đúng trong nhóm chấp nhận** `C / K` và **tỷ lệ sai trong nhóm chấp nhận** `E / K` mô tả chất lượng của các dự đoán đi qua ngưỡng. Khi `K = 0`, cả hai hiển thị `—`, ghi `null` trong JSON và vẫn hiện số đếm.
- **Theo nhãn thật,** ghi đúng được chấp nhận, sai được chấp nhận, bị từ chối. Tỷ lệ đúng được chấp nhận của mỗi lớp lấy số đúng đi qua ngưỡng chia cho số clip thật của lớp đó. Cách xem này phát hiện lớp bị từ chối gần hết hoặc tiếp tục bị nhận sai dù confidence cao.
- **Accuracy và Macro-F1 của `argmax`** tính trên đủ 50 clip validation, trước khi lọc. Cùng checkpoint và batch thì hai số này giống nhau ở mọi ngưỡng. Nếu xem ma trận nhầm lẫn sau lọc, dùng năm hàng nhãn thật và thêm cột `TỪ CHỐI` sau năm cột nhãn dự đoán. Tổng vẫn là 50. `BACKGROUND` tiếp tục là một nhãn dự đoán.

Bảng A/B hiện số đếm và tỷ lệ bên cạnh chênh lệch B trừ A. Chênh lệch giữa hai tỷ lệ được ghi bằng **điểm phần trăm**. Biểu đồ cột chồng theo lớp cho thấy số đúng được chấp nhận, sai được chấp nhận và bị từ chối. Nếu khảo sát nhiều ngưỡng, có thể vẽ thêm độ bao phủ và tỷ lệ sai trong nhóm chấp nhận theo ngưỡng. Ghi số đếm cạnh tỷ lệ vì một clip tương đương 2 điểm phần trăm của toàn bộ validation, hoặc 10 điểm phần trăm trên lớp có 10 clip.

## 4. Quy tắc đề xuất chọn ngưỡng để kiểm tra tiếp

Buổi demo có thể dùng bất kỳ ngưỡng B nào để giải thích cơ chế. Khi muốn **đề xuất một ngưỡng mới**, áp dụng quy tắc dưới đây trước khi xem kết quả, rồi ghi lại quy tắc cùng báo cáo. Đây là tiêu chí thử nghiệm đề xuất cho 50 clip validation của đồ án.

1. Khảo sát các ngưỡng từ **0,80 đến 1,00**, bước 0,01, trên cùng dự đoán. Phạm vi này phù hợp với mục tiêu giảm số dự đoán sai lọt qua so với mốc 0,80. Nếu muốn ưu tiên chấp nhận nhiều clip hơn, đó là một mục tiêu khác và cần tiêu chí riêng.
2. Một ngưỡng là ứng viên khi **giảm ít nhất một dự đoán sai được chấp nhận**, mất **tối đa năm clip được chấp nhận** so với mốc và còn chấp nhận **ít nhất 5/10 clip ở mỗi nhãn thật**. Hai giới hạn sau nhằm tránh chọn ngưỡng làm độ bao phủ giảm mạnh hoặc gần như chặn toàn bộ một lớp. Vẫn xem số đúng được chấp nhận theo lớp để phát hiện lỗi vuốt lên/xuống.
3. Trong các ứng viên đạt, ưu tiên **độ bao phủ cao nhất**, sau đó **ít dự đoán sai được chấp nhận nhất**. Nếu vẫn bằng nhau, chọn **ngưỡng thấp nhất** để quy tắc có một kết quả xác định.
4. Nếu không có ứng viên đạt, giữ **0,80 làm mốc so sánh** và báo rằng validation chưa cho bằng chứng để đề xuất thay ngưỡng theo tiêu chí này. Nếu có ứng viên, ghi rõ các đánh đổi theo lớp. Đề xuất vẫn cần kiểm tra trên dữ liệu độc lập trước khi dùng để kết luận tổng quát hoặc quyết định ngưỡng điều khiển.

Ví dụ về cách diễn giải sau khi chạy: ghi rõ “B loại thêm bao nhiêu mẫu sai, đồng thời loại thêm bao nhiêu mẫu đúng”, rồi đọc phần biến động của `SWIPE_UP` và `SWIPE_DOWN`. Nếu cả hai ngưỡng giữ nguyên lỗi có confidence cao, bước sau là xem quỹ đạo và nhãn clip để đặt giả thuyết. Các nhận xét ở đây chỉ điền khi số đo đã có.

## 5. Hồ sơ và kiểm tra tính tái lập

- Một thư mục `experiments/legacy/notebook/runs/<run_id>/` chứa `run.json`, `predictions.csv`, `comparison.json` và `comparison.png`. Dùng đúng batch và checkpoint đã nạp khi lưu. Tài nguyên so sánh nằm ở máy, bảng tổng hợp có thể đưa vào báo cáo. [Cấu trúc hồ sơ](02_thiet_ke_kien_truc.md)
- `run.json` ghi cấu hình thực dùng, split, số mẫu theo lớp, phiên bản môi trường/thiết bị, định danh batch, checkpoint, thời điểm và thời gian suy luận. Nếu làm sweep để đề xuất ngưỡng, ghi phạm vi, bước, tiêu chí và danh sách kết quả theo ngưỡng trong phần so sánh.
- `predictions.csv` giữ mỗi clip một dòng theo đúng thứ tự suy luận. `comparison.json` có số đếm, tỷ lệ và kết quả theo lớp. Đối chiếu từng tổng bằng số đếm trước khi báo cáo tỷ lệ.
- Khi chạy lại cùng bản dự đoán, `A = B` về ngưỡng phải cho hai cột giống nhau. Khi nâng B, số được chấp nhận và số sai được chấp nhận không thể tăng. Luôn kiểm tra `chấp nhận + từ chối = N`. Ghi thời gian suy luận theo đơn vị ms cho batch CPU. Nếu so thời gian về sau, giữ cùng thiết bị, kích thước batch và điều kiện khởi động. [Ghi chú về tái lập của PyTorch](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

## 6. Quy trình cho các thí nghiệm tiếp theo

- **Thay đổi đặc trưng hoặc kiến trúc:** đặt trước giả thuyết, ví dụ giữ hoặc bỏ hai tọa độ cổ tay để kiểm tra ảnh hưởng đến phân biệt hướng. Dựng lại đặc trưng và huấn luyện checkpoint tương thích cho mỗi cấu hình. Giữ split, ngân sách huấn luyện và điều kiện còn lại giống nhau. Lưu loss train/validation và accuracy validation theo epoch, lựa checkpoint theo validation loss, rồi so các chỉ số theo lớp. Báo kết quả theo từng seed nếu chạy nhiều lượt. [Huấn luyện hiện có](../../src/hand_tracking/training.py)
- **Kiểm tra Gate:** bắt đầu với chuỗi dự đoán mô phỏng có timestamp để kiểm tra các mốc xác nhận, cooldown và mở khóa. Sau đó, dùng video liên tục có các khoảng nền, nhiều lần vuốt và mốc bắt đầu/kết thúc đã gán nhãn. Cố định cách ghép một sự kiện chuẩn với tối đa một sự kiện dự đoán cùng nhãn và khoảng thời gian cho phép trước khi tính đúng, sai, bỏ sót và lặp. [GestureGate](../../src/hand_tracking/control.py)
- **Đo thực tế:** giữ cùng camera, độ phân giải, thiết bị và chế độ hiển thị khi so sánh. Đo FPS xử lý bằng frame đã xử lý trên giây, độ trễ xác nhận tính từ mốc cử chỉ đã chọn đến sự kiện của Gate. Báo số sự kiện đo cùng p50/p95 khi có đủ mẫu, và lệnh nhầm mỗi phút trên đoạn nền đủ dài. Muốn đo phản hồi trên slide/trang, cần mốc quan sát riêng ở ứng dụng đích. [Vòng lặp webcam](../../src/hand_tracking/app.py)

## 7. Checklist nghiệm thu Giai đoạn 3

- [x] Kiểm tra đủ 50 clip validation, năm nhãn, phiên tách biệt và checkpoint tương thích.
- [x] Chốt cho bản đề xuất cách cố định dữ liệu, mô hình và dự đoán giữa A/B.
- [x] Định nghĩa chỉ số, cách trình bày trước/sau, ý nghĩa cột từ chối và trường hợp 0 clip chấp nhận.
- [x] Đề xuất quy tắc chọn ngưỡng và xử lý trường hợp không có ứng viên đạt.
- [x] Xác định đầu ra lưu theo từng lượt và quy trình mở rộng cho huấn luyện, Gate và webcam.
- [x] Người thực hiện đề tài xác nhận quy trình trước khi sang **Giai đoạn 4 — Thiết kế notebook mẫu**. [Thiết kế notebook mẫu](04_thiet_ke_notebook_mau.md)
