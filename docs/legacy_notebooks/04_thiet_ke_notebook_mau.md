# Giai đoạn 4 — Thiết kế notebook mẫu Hand-Tracking

**Ngày:** 23/11/2026  
**Trạng thái:** Đã xác nhận Giai đoạn 4 ngày 23/11/2026  
**Notebook dự kiến:** `02_thi_nghiem_nguong.ipynb`

Notebook mẫu phục vụ một thí nghiệm có thể trình bày trực tiếp. Sinh viên cho thầy xem một clip và đường đi của dữ liệu qua mô hình, sau đó cùng đổi ngưỡng confidence từ **0,80** sang giá trị khác để quan sát số clip được chấp nhận và số dự đoán sai còn lại. Cả hai ngưỡng dùng cùng checkpoint và đủ 50 clip validation. Notebook hiện có tiếp tục là tài liệu về bài báo, mã nguồn và thí nghiệm huấn luyện. [Quy trình đã duyệt](03_quy_trinh_thuc_nghiem.md) · [Kiến trúc](02_thiet_ke_kien_truc.md) · [Notebook hiện tại](../../notebooks/hand_tracking.ipynb)

## 1. Thứ tự các ô

1. **Markdown 01 · Câu hỏi thực nghiệm.** Nêu nhiệm vụ phân loại năm nhãn, mục tiêu giảm dự đoán sai được chấp nhận và đánh đổi với độ bao phủ. Ghi rõ dữ liệu đang khảo sát là validation, gồm 50 clip của `val_01`. Dẫn qua notebook hiện tại nếu thầy muốn xem phần bài báo IPN HandS trước.
2. **Code 02 · Chuẩn bị kernel.** Tìm gốc project từ thư mục đang mở, import module `hand_tracking`, đọc `configs/collection.json` và cấu hình dành cho notebook. Hiện tên kernel, thiết bị CPU và thông tin tài nguyên cần có. Kiểm tra thư viện widget tại phần giao diện để các ô tính toán vẫn chạy được khi thiếu widget.
3. **Markdown 03 · Dữ liệu vào LSTM.** Giải thích `21 điểm xy → 44 đặc trưng mỗi bước → 30 bước → 5 điểm số đầu ra`. Hai tọa độ cổ tay toàn cục giữ thông tin vị trí theo thời gian; 42 tọa độ còn lại mô tả hình dạng tương đối. Chỉ rõ nhịp lấy mẫu 20 Hz, timestamp của khung hình và timestamp của chuỗi đặc trưng.
4. **Code 04 · Nạp đầu vào và suy luận.** Dùng bộ đọc validation và checkpoint hiện có. Hiện số mẫu theo lớp, shape `[50, 30, 44]`, epoch checkpoint, thời gian suy luận batch và shape `[50, 5]`. Kiểm tra thứ tự mẫu, thứ tự lớp và xác suất hữu hạn trước khi tạo bản dự đoán dùng chung.
5. **Code 05 · Xem một clip.** Chọn clip theo `clip_id`, đọc khung hình AVI và landmark cùng chỉ số frame, vẽ quỹ đạo cổ tay và biểu đồ năm xác suất. Dùng frame giữa mặc định. Cho phép trích một đoạn nhỏ của ma trận `30 × 44` và đối chiếu với chuỗi dựng từ landmark. Ô này cũng nhận `clip_id` và `frame_index` nhập tay. [Bộ đọc dữ liệu](../../src/hand_tracking/dataset.py) · [Trích đặc trưng](../../src/hand_tracking/features.py)
6. **Markdown 06 · Ý nghĩa của ngưỡng.** Viết rõ điều kiện `confidence >= ngưỡng`, phân biệt nhãn `BACKGROUND` với trạng thái từ chối. Tóm tắt độ bao phủ, tỷ lệ đúng trong nhóm chấp nhận và số sai còn đi qua bộ lọc. Khi cùng bộ dự đoán, ngưỡng chỉ thay đổi clip nào được giữ.
7. **Code 07 · So sánh A/B bằng code.** Lấy A từ cấu hình, đặt B bằng A lần đầu. Gọi hàm so sánh chung và hiển thị bảng/biểu đồ. Khi thiếu widget, sửa `threshold_b` trong ô này và chạy lại. Ô này là đường chạy tối thiểu để kiểm tra logic trước khi mở giao diện.
8. **Code 08 · Điều khiển tương tác.** Tạo dropdown, thanh chọn frame, slider ngưỡng B, nút **So sánh** và **Lưu kết quả**. Dùng cùng bản dự đoán từ ô 04 và cùng các hàm xem clip, so sánh ở ô 05/07. Tách vùng xem clip với vùng so sánh để khi đổi clip, bảng A/B vẫn nhìn được.
9. **Markdown 09 · Đọc các thay đổi.** Hướng dẫn đọc từ số đếm đến tỷ lệ, kiểm tra riêng hai hướng vuốt dọc và phân biệt nhận xét trên dữ liệu với giả thuyết về nguyên nhân. Dùng mẫu điền kết quả ở mục 5 của tài liệu này.
10. **Code 10 · Khảo sát nhiều ngưỡng, tùy chọn.** Đặt cờ khảo sát bằng `False` khi mở notebook. Nếu bật, áp dụng quy tắc đã duyệt cho lưới 0,80–1,00 bước 0,01 và hiển thị ứng viên đạt tiêu chí, hoặc trạng thái chưa có ứng viên. Dùng cùng bản dự đoán của ô 04. B trong bảng A/B vẫn là giá trị người dùng chọn.
11. **Code 11 · Lưu bằng ô code, tùy chọn.** Cung cấp đường lưu tương đương nút **Lưu kết quả** thông qua một lời gọi có chủ đích. Nếu chạy tất cả các ô, ô này chỉ hiển thị hướng dẫn vì phần ghi file mặc định chưa được bật. Kiểm tra hồ sơ sau khi lưu trước khi dùng biểu đồ trong báo cáo. [Định dạng hồ sơ](02_thiet_ke_kien_truc.md)
12. **Markdown 12 · Kết luận và bước tiếp theo.** Ghi lại ngưỡng nào đã thử, kết quả thực, phạm vi áp dụng và điều cần kiểm tra tiếp. Dẫn lại phần mô phỏng `GestureGate` của notebook hiện tại để giải thích khi nào một dự đoán mới dẫn đến thao tác desktop. [Mẫu mô phỏng trong notebook hiện tại](../../notebooks/hand_tracking.ipynb)

Từ kernel mới, chạy ô 02 và 04, sau đó mở ô 05 để xem clip hoặc ô 07 để so sánh. Để dùng widget ở ô 08, chạy cả ô 05 và 07 từ trước. Có thể dùng **Run All Cells** để chuẩn bị toàn bộ màn hình. Ô khảo sát và ô lưu ở chế độ chờ theo mặc định. Phần lưu cần kết quả A/B đã tính với đúng hai ngưỡng sẽ ghi.

## 2. Màn hình tương tác dự kiến

```text
Tập validation · Số clip · Epoch checkpoint

Clip [chọn mẫu]   Khung hình [kéo để xem]
[Khung hình + landmark]  [Quỹ đạo cổ tay]  [Xác suất 5 nhãn]
Nhãn thật · Nhãn dự đoán · Confidence · Thời điểm frame

Ngưỡng A [0,80]   Ngưỡng B [slider]   [So sánh] [Lưu kết quả]
Trạng thái kết quả và hai ngưỡng thực dùng
[Chỉ số A, B, B − A]
[Cột chồng theo nhãn thật cho ngưỡng A và B]
```

- **Dropdown clip.** Hiển thị nhãn thật và thứ tự clip để dễ tìm. Giá trị dùng trong code là `clip_id`. Khi đổi clip, cập nhật giới hạn thanh chọn frame và đưa về frame giữa của clip mới.
- **Thanh chọn frame.** `IntSlider` theo chỉ số từ `0` đến `số frame − 1`, hiển thị kèm timestamp ms lấy từ NPZ. Sau khi thả thanh, cập nhật khung hình, landmark và vị trí đánh dấu trên quỹ đạo. Xác suất vẫn thuộc cả clip.
- **Ngưỡng B.** `FloatSlider` từ 0,01 đến 1,00 với bước 0,01. Ban đầu B bằng A. Thả thanh chỉ cập nhật giá trị chờ, lần so sánh tiếp theo dùng giá trị này để lọc trên bản dự đoán có sẵn.
- **So sánh.** Nút tính lại số liệu trên batch validation đã nạp. Vùng `Output` hiện hai ngưỡng thực dùng, bảng và biểu đồ. Nếu slider thay đổi sau khi so sánh, hiện “Ngưỡng đã thay đổi. Bấm So sánh để cập nhật.” và khóa lưu kết quả cũ.
- **Lưu kết quả.** Chỉ bật khi đã có kết quả khớp ngưỡng đang hiển thị và batch đang dùng. Khi ghi file, tạm khóa thao tác lưu. Hiện `run_id` và vị trí hồ sơ khi xong. Nếu ghi lỗi, hiện lỗi ở vùng kết quả và cho phép thử lại sau khi xử lý.

Khi nạp lại dữ liệu hoặc đổi checkpoint, tạo bản dự đoán mới và yêu cầu so sánh lại. Khi lỗi AVI chỉ xuất hiện lúc giải mã để minh họa, có thể hiện riêng landmark từ NPZ với thông báo đúng lỗi. Nếu thiếu AVI/NPZ hoặc checkpoint ở bước nạp, notebook báo tài nguyên còn thiếu và chờ dữ liệu hợp lệ. Dùng `continuous_update=False` cho các thanh kéo và gắn xử lý nút bằng `on_click`. [Sự kiện của ipywidgets](https://ipywidgets.readthedocs.io/en/latest/examples/Widget%20Events.html) · [Danh sách widget](https://ipywidgets.readthedocs.io/en/stable/examples/Widget%20List.html)

## 3. Nội dung cần nhìn thấy ở đầu ra

- **Ảnh và chuỗi đầu vào.** Hiện khung hình RGB với điểm tay đặt đúng hệ tọa độ. Quỹ đạo cổ tay có mốc đầu, cuối và điểm ở frame đang chọn. Hiện kích thước đầu vào và timestamp cạnh hình để thầy theo dõi dữ liệu cả theo không gian lẫn thời gian.
- **Phân bố xác suất.** Thanh ngang cho đủ năm lớp theo `CLASS_NAMES`, thang 0–100%. Đánh dấu nhãn thật và nhãn dự đoán bằng chữ. Confidence là giá trị của lớp dự đoán, còn toàn bộ năm thanh giúp xem mô hình phân vân ở đâu. [Thứ tự nhãn](../../src/hand_tracking/labels.py) · [Hàm dự đoán hiện tại](../../src/hand_tracking/model.py)
- **Bảng A/B.** Hiện số chấp nhận, đúng trong nhóm chấp nhận, sai trong nhóm chấp nhận, số từ chối, độ bao phủ và tỷ lệ đúng/sai trong nhóm chấp nhận. Cột `B − A` dùng đơn vị clip hoặc điểm phần trăm phù hợp từng dòng. Khi không có clip được chấp nhận, hiển thị `—` cho tỷ lệ có mẫu số bằng 0.
- **Biểu đồ theo lớp.** Hai cụm A/B dùng chung trục tung số clip. Mỗi cột chồng có ba phần với chú giải và số đếm gồm đúng được chấp nhận, sai được chấp nhận và từ chối. Đọc riêng vuốt lên/xuống. Nếu hiển thị ma trận sau lọc, thêm cột `TỪ CHỐI` và ghi rõ hàng là nhãn thật, cột là nhãn dự đoán.
- **Khảo sát nhiều ngưỡng.** Khi chạy ô tùy chọn, hiện độ bao phủ và tỷ lệ sai trong nhóm chấp nhận theo ngưỡng, kèm tiêu chí và ngưỡng ứng viên nếu có. Để trống điểm tỷ lệ không xác định, giữ số đếm khi giải thích đường biểu diễn.

## 4. Kịch bản trình bày với thầy

1. **Mở đầu, khoảng 1 phút.** “Dạ thưa thầy, em dùng phần phân loại năm nhãn để thử xem ngưỡng confidence ảnh hưởng thế nào đến số dự đoán được chấp nhận. Em giữ mô hình và dữ liệu cố định để mình thấy riêng tác động của ngưỡng.”
2. **Xem một clip, khoảng 2 phút.** Chạy ô chuẩn bị và nạp batch trước buổi gặp. Khi trình bày, chọn clip và kéo qua vài frame. “Đây là vị trí các điểm bàn tay theo thời gian. Sau khi ghép 30 bước, mô hình cho năm điểm đầu ra. Ở đây em đối chiếu nhãn thật với dự đoán của cả clip.”
3. **Thay tham số, khoảng 2 phút.** Chạy A và B đều bằng 0,80 để hai cột trùng nhau. Mời thầy chọn B, hoặc thử 0,90. Bấm **So sánh** rồi đọc số clip sai bị loại thêm, số clip đúng bị loại thêm và số clip từ chối theo từng lớp. Nếu hai cột giữ nguyên, xem các điểm confidence và kiểm tra có mẫu nào nằm giữa hai ngưỡng.
4. **Giải thích và lưu, khoảng 2 phút.** “Khi em thay ngưỡng, điểm của mô hình giữ nguyên. Phần thay đổi là quyết định chấp nhận clip. Em sẽ xem cả số lỗi còn lại và độ bao phủ trước khi chọn ngưỡng để thử tiếp.” Bấm **Lưu kết quả** nếu muốn mở hồ sơ đối chiếu sau buổi gặp.
5. **Liên hệ với demo webcam nếu cần.** Mở ứng dụng desktop ở cửa sổ riêng. Xem camera bằng `run.bat preview` hoặc mở `run.bat run` với checkpoint tương thích. Khi minh họa gửi lệnh, chủ động bật bằng F8 và dừng bằng F9. Tham số đang thử trong notebook thuộc hồ sơ nghiên cứu. Cửa sổ desktop đọc thiết lập runtime của project. [Luồng ứng dụng](../../src/hand_tracking/app.py) · [Chốt xác nhận cử chỉ](../../src/hand_tracking/control.py)

## 5. Ô nhận xét khoa học

Nội dung trong ô Markdown được điền sau khi có kết quả. Hiện số clip cạnh tỷ lệ và ghi điều kiện để thầy có thể kiểm tra lại.

```text
Điều kiện: <split, số clip, checkpoint, ngưỡng A và B, mã hồ sơ nếu đã lưu>
Quan sát: <B loại thêm bao nhiêu clip sai và clip đúng, thay đổi độ bao phủ>
Theo lớp: <lớp thay đổi rõ nhất, lỗi vuốt lên/xuống còn lại nếu quan sát thấy>
Quyết định: <đạt tiêu chí đề xuất hay chưa, dẫn số liệu>
Giả thuyết cần kiểm tra: <ảnh hưởng của dữ liệu, đặc trưng hoặc mô hình>
Kiểm chứng tiếp: <lượt đo độc lập hoặc thí nghiệm theo sự kiện với GestureGate>
```

Ví dụ giải thích khi độ bao phủ giảm. “Một phần clip có confidence nằm giữa A và B nên bị từ chối sau khi tăng ngưỡng. Để biết thay đổi này có đáng dùng tiếp không, em cần đọc cả số lần loại đúng và loại sai, đặc biệt ở từng lớp.” Nếu dữ liệu chưa đủ để đề xuất ngưỡng, ghi điều kiện nào chưa đạt theo quy tắc Giai đoạn 3. [Quy tắc chọn ngưỡng](03_quy_trinh_thuc_nghiem.md)

## 6. Checklist nghiệm thu Giai đoạn 4

- [x] Xác định thứ tự Markdown Cell, Code Cell và phụ thuộc khi chạy từ kernel mới.
- [x] Thiết kế thao tác chọn clip/frame, đổi ngưỡng, so sánh và lưu với trạng thái rõ ràng.
- [x] Xác định ảnh, quỹ đạo, biểu đồ năm lớp, bảng trước/sau và cách đọc biểu đồ theo lớp.
- [x] Định nghĩa đường chạy bằng ô code và cách hiển thị khi thiếu tài nguyên hoặc widget.
- [x] Chuẩn bị lời nói ngắn, kịch bản thao tác và mẫu điền nhận xét từ số đo thật.
- [x] Người thực hiện đề tài xác nhận thiết kế trước khi sang **Giai đoạn 5 — Kế hoạch triển khai**. [Kế hoạch triển khai](05_ke_hoach_trien_khai.md)
