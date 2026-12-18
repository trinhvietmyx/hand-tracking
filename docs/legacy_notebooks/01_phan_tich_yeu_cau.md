# Giai đoạn 1 — Phân tích yêu cầu cho Hand-Tracking

**Đề tài:** Nhận diện cử chỉ tay động và điều khiển máy tính không chạm  
**Ngày rà soát:** 23/11/2026  
**Trạng thái:** Đã xác nhận Giai đoạn 1 ngày 23/11/2026

Đề xuất dùng **JupyterLab làm nơi chạy thí nghiệm và trao đổi với giảng viên**. Notebook cho phép mở một clip, theo dõi dữ liệu qua từng bước, thay một tham số rồi so sánh kết quả. Các hàm xử lý và mô hình nên tiếp tục đặt trong module Python của project. Camera trực tiếp và thao tác với Windows có thể trình diễn qua ứng dụng desktop hiện có. [Tài liệu Notebook của JupyterLab](https://jupyterlab.readthedocs.io/en/stable/user/notebook.html)

## 1. Project hiện có gì?

- [Notebook hiện tại](../../notebooks/hand_tracking.ipynb) có 49 ô, gồm 20 ô code. Sinh viên có thể đi từ các bài liên quan, đặc biệt là IPN HandS, đến dữ liệu, trích đặc trưng, huấn luyện, dự đoán một clip, theo dấu tensor, đánh giá test và mô phỏng `GestureGate`. Việc chỉnh tham số hiện thực hiện bằng cách sửa và chạy lại ô code.
- Luồng nhận diện lấy **21 điểm xy** của bàn tay. Mỗi bước có **44 đặc trưng** gồm 42 tọa độ tương đối đã chuẩn hóa và hai tọa độ cổ tay trong ảnh. Bộ đệm lấy **30 bước ở 20 Hz**. LSTM một tầng, hidden size 64, tạo điểm số cho bốn hướng vuốt và `BACKGROUND`. [Đặc trưng và bộ đệm](../../src/hand_tracking/features.py) · [Mô hình](../../src/hand_tracking/model.py) · [Cấu hình](../../configs/collection.json)
- Dữ liệu cục bộ hiện có **250 clip tự thu**, tách theo phiên thành 150 train, 50 validation và 50 test. `data/legacy/manifest.csv` nối nhãn với video và NPZ. NPZ lưu landmark, timestamp và đặc trưng đã lấy mẫu. Việc chia theo phiên chưa đo được khả năng nhận diện với người mới. [Hướng dẫn dữ liệu](../data/DATASET_GUIDE.md) · [Module đọc dữ liệu](../../src/hand_tracking/dataset.py)
- Báo cáo `experiments/legacy/notebook/evaluation.json` ghi **40/50 clip test đúng**, accuracy **80%**, Macro-F1 **0,7619**, checkpoint ở epoch **23**. Có 9 clip vuốt lên bị đoán thành vuốt xuống và 1 clip nhầm theo chiều ngược lại. Đây là bằng chứng về phân loại clip ở lượt chạy đã lưu. Tần suất gửi nhầm lệnh và độ trễ khi dùng webcam liên tục cần phép đo riêng.
- Huấn luyện hiện cố định seed PyTorch **42**, in train loss, validation loss và validation accuracy theo từng epoch, rồi lưu checkpoint có validation loss thấp nhất. Hàm đánh giá hiện đọc tập **test** và ghi JSON. Đường đánh giá validation phục vụ so sánh cấu hình và lịch sử nhiều lần chạy là phần cần bổ sung. [Huấn luyện](../../src/hand_tracking/training.py) · [Đánh giá](../../src/hand_tracking/evaluation.py)
- `run.bat preview` mở cửa sổ xem landmark và bộ đệm. `run.bat run` tải checkpoint, nhận diện và bắt đầu với điều khiển tắt. F8 bật hoặc tạm dừng, F9 thoát. Ứng dụng trả FPS xử lý trung bình của cả vòng lặp. [Vòng lặp webcam](../../src/hand_tracking/app.py) · [Xác nhận và gửi lệnh](../../src/hand_tracking/control.py)

Kiểm tra `.venv` ghi nhận Python **3.11.0**, JupyterLab **4.6.5**, ipykernel **7.4.0**, MediaPipe **0.10.35** và PyTorch **2.15.0+cpu**. `ipywidgets` và `jupyterlab-widgets` chưa được cài trong môi trường này. Giai đoạn 1 xác định yêu cầu cho widget. Việc cài và kiểm tra widget sẽ nằm ở bước triển khai đã được duyệt.

## 2. Yêu cầu cho từng chặng nghiên cứu

Mỗi chặng trong notebook cần có câu hỏi nghiên cứu, dữ liệu và điều kiện chạy, ô code gọi module, đầu ra nhìn được, và nhận xét nêu điều đã quan sát cùng giới hạn. Một thí nghiệm nên chạy được từ kernel mới sau ô chuẩn bị chung và những ô phụ thuộc được ghi rõ.

1. **Dữ liệu đầu vào.** Chọn tập và clip. Hiển thị một khung hình hoặc đoạn video ngắn, nhãn thật, timestamp và số mẫu theo lớp. Tập validation dành cho chỉnh tham số. Tập test chỉ mở ở phần đánh giá sau khi chốt cấu hình.
2. **Tiền xử lý.** Hiển thị landmark trên một khung hình và quỹ đạo cổ tay theo thời gian. Trình bày 42 tọa độ được chuẩn hóa, hai tọa độ cổ tay toàn cục và quá trình lấy mẫu. Đối chiếu chuỗi dựng lại từ landmark có timestamp với chuỗi NPZ đã lưu trên clip được chọn.
3. **Suy luận.** Tải checkpoint tương thích, xem kích thước tensor qua LSTM và Linear, hiển thị phân bố softmax của năm nhãn và đối chiếu nhãn dự đoán với nhãn thật. Confidence là điểm mô hình gán cho dự đoán. Trường hợp vuốt dọc nhầm với confidence cao là ví dụ để thảo luận vì sao tăng ngưỡng có thể vẫn giữ lại một số mẫu sai.
4. **Huấn luyện và đánh giá.** Xem loss của train/validation và accuracy của validation theo epoch. Chọn checkpoint theo quy tắc đã ghi trước. Khi đánh giá, hiển thị accuracy, Macro-F1, recall theo lớp và ma trận nhầm lẫn với hàng là nhãn thật, cột là dự đoán.
5. **Thay tham số và so sánh.** Dùng widget cho các thay đổi có thể quan sát nhanh. Mỗi lần so sánh ghi cấu hình trước và sau, tập mẫu, checkpoint, số đo và nhận xét. Giữ các điều kiện khác cố định khi muốn giải thích ảnh hưởng của một tham số.
6. **Trình diễn trực tiếp.** Dùng clip lưu sẵn để đi qua toàn bộ luồng trong notebook. Mở camera theo thao tác riêng khi cần xem phần nhận diện trực tiếp. Chỉ bật gửi lệnh có chủ đích trong cửa sổ ứng dụng desktop.

## 3. Ba phương án trình diễn

- **Đề xuất: Notebook tương tác kết hợp ứng dụng desktop.** Dùng JupyterLab để phát lại clip, chỉnh tham số và lưu so sánh. Dùng `run.bat preview` hoặc `run.bat run` ở một tiến trình riêng khi cần camera hay điều khiển. Phần nghiên cứu dễ chạy lại trong buổi hướng dẫn. Phần trình diễn có thêm thao tác chuyển cửa sổ.
- **Xem webcam ngay trong notebook.** Kernel cục bộ đọc camera qua OpenCV và gửi ảnh đã nén vào output của notebook. Có thể xem video cạnh biểu đồ, nhưng cần giới hạn số frame, nhịp cập nhật giao diện và cách dừng tiến trình. Chỉ nên thử sau khi phát lại clip hoạt động ổn định. [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html) · [Widget bất đồng bộ](https://ipywidgets.readthedocs.io/en/stable/examples/Widget%20Asynchronous.html)
- **Notebook theo ô code.** Giữ cách sửa biến và chạy ô như hiện tại. Cách này phù hợp để học chi tiết từng phép tính và làm phương án dự phòng nếu widget thiếu. Khi giảng viên muốn đổi tham số liên tục và đối chiếu hai lần chạy, thao tác sẽ chậm hơn.

Đề xuất dùng **Python và JupyterLab** hiện có, bổ sung **ipywidgets** cho chọn clip, thanh ngưỡng, nút so sánh và vùng kết quả. Dùng **NumPy** cho mảng, **Matplotlib** cho biểu đồ cập nhật trong widget và ảnh xuất báo cáo, **PyTorch** cho LSTM. Giữ **OpenCV và MediaPipe** cho ảnh, video và landmark. `csv` và `json` đã đủ cho bảng và hồ sơ chạy nhỏ. Cân nhắc Pandas hoặc Plotly khi cần lọc nhiều bản ghi hoặc tương tác sâu hơn với biểu đồ. [Cài ipywidgets trong JupyterLab](https://ipywidgets.readthedocs.io/en/stable/user_install.html)

## 4. Bản thử đầu tiên đề xuất

**Câu hỏi:** Khi dùng cùng checkpoint và cùng tập validation, tăng hoặc giảm ngưỡng confidence làm thay đổi bao nhiêu clip được chấp nhận và bao nhiêu clip bị dự đoán sai trong số đó?

- **Điều kiện cố định:** 50 clip validation, checkpoint LSTM tương thích, cách trích đặc trưng, thứ tự lớp và thiết bị thực thi. Chạy mô hình một lần để lưu nhãn thật, nhãn dự đoán và confidence từng clip. Dùng lại các dự đoán đó cho cả hai ngưỡng.
- **Tham số thay đổi:** slider confidence, mặc định **0,80**. Nút **So sánh** áp dụng ngưỡng mới lên cùng danh sách dự đoán. Chọn một clip để xem landmark và phân bố softmax. Ô code tương đương giúp chạy lại bằng tham số nhập tay nếu widget chưa sẵn sàng.
- **Kết quả cần thấy:** số clip được chấp nhận, số bị từ chối, số sai được chấp nhận, độ bao phủ `số được chấp nhận / tổng số clip` và tỷ lệ đúng trên số được chấp nhận. Khi số chấp nhận bằng 0, tỷ lệ đúng hiển thị **không xác định**. Biểu đồ có thể tách các clip đúng chấp nhận, sai chấp nhận và bị từ chối theo nhãn thật.
- **Cách đọc:** Đây là lọc dự đoán theo confidence **ở cấp clip**. Ngưỡng cao hơn có thể loại bớt dự đoán sai lẫn một số dự đoán đúng. Kết quả của `argmax` trên toàn tập vẫn giữ nguyên với cùng checkpoint. `BACKGROUND` là một nhãn mô hình, còn bị từ chối là trạng thái sau lọc.
- **Tiêu chí chọn:** thống nhất trước mức sai chấp nhận phù hợp với buổi demo, rồi ưu tiên độ bao phủ cao hơn trong các cấu hình đạt tiêu chí đó. Kiểm tra thêm từng lớp để tránh chọn một ngưỡng gần như loại hết cử chỉ dọc. Các giá trị đo sẽ được điền sau khi thí nghiệm chạy.

Sau bản thử này, có thể thêm một thí nghiệm riêng cho `GestureGate` trên chuỗi dự đoán có timestamp. Mô phỏng hiện có giúp giải thích quy tắc. Để đánh giá chống lặp trong thực tế, cần đoạn liên tục có nền, nhiều lần vuốt, thời điểm sự kiện và nhãn chuẩn. Các clip rời hiện có phù hợp cho phân loại từng clip.

## 5. Khi nào phải chạy lại?

- **Cập nhật phần hiển thị:** chọn clip, khung hình, lớp hoặc bật/tắt lớp vẽ landmark. Widget đọc lại dữ liệu hoặc ảnh đã lưu.
- **Chạy lại bước quyết định:** chỉnh ngưỡng confidence để lọc cùng dự đoán; chỉnh `min_predictions`, `stable_ms`, `cooldown_ms` và `background_ms` để chạy lại Gate trên cùng chuỗi thời gian. Gate hiện dùng confidence tối thiểu 0,80, ít nhất ba dự đoán cùng nhãn và 150 ms ổn định. Sau xác nhận, Gate cần đồng thời qua 1 giây và có `BACKGROUND` ổn định 300 ms để mở lại.
- **Chạy lại suy luận:** đổi sang checkpoint đã có và tương thích. Kết quả của mỗi checkpoint phải gắn với đúng phiên bản dữ liệu và đặc trưng.
- **Huấn luyện lại:** thay số epoch, learning rate, batch size, seed hoặc kiến trúc LSTM để so sánh mô hình đã học. Một checkbox bỏ tọa độ cổ tay, thay nhịp lấy mẫu, độ dài chuỗi hay chiều gương cần tập đặc trưng và checkpoint tương thích với cấu hình thử. Loader hiện kiểm tra hợp đồng đặc trưng và cấu hình trước khi dùng checkpoint.

## 6. Giới hạn khi đo và trình diễn webcam

- **JupyterLab cục bộ trên Windows:** OpenCV mở camera tại máy chạy kernel. Nếu kernel ở máy khác, `VideoCapture(0)` tìm thiết bị ở máy đó. Muốn lấy camera của trình duyệt từ xa cần một đường truyền hình riêng và quyền truy cập từ trình duyệt. [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)
- **Trình diễn trong notebook:** ưu tiên ảnh tĩnh, video ngắn hoặc lượt đọc có giới hạn. Vòng lặp đồng bộ dài có thể giữ kernel bận, khiến nút dừng chưa được xử lý kịp. Nếu bổ sung dạng xem trực tiếp, cần kiểm tra ngắt, giải phóng camera khi lỗi và khả năng mở lại camera sau khi dừng. [Widget bất đồng bộ](https://ipywidgets.readthedocs.io/en/stable/examples/Widget%20Asynchronous.html)
- **Trình diễn gửi lệnh:** chạy ứng dụng desktop cục bộ, đóng phiên webcam khác trước đó, giữ F8 tắt trong lúc chuẩn bị và F9 để thoát. PyAutoGUI tác động lên desktop của tiến trình chạy. Cửa sổ HighGUI dùng cơ chế xử lý sự kiện riêng, nên tách tiến trình camera giúp notebook vẫn sẵn sàng cho phần giải thích. [OpenCV HighGUI](https://docs.opencv.org/4.x/d7/dfc/group__highgui.html) · [Code ứng dụng](../../src/hand_tracking/app.py)
- **Ba loại số đo:** 20 Hz là nhịp lấy mẫu đặc trưng. FPS xử lý là số frame đã xử lý chia cho thời gian chạy đo được. Độ trễ xác nhận cử chỉ cần mốc bắt đầu hoặc kết thúc động tác đã định nghĩa trước và timestamp Gate phát sự kiện. Độ trễ từ phát lệnh đến phản hồi hiển thị của ứng dụng đích cần thêm mốc quan sát ở ứng dụng đó.
- **Đánh giá theo sự kiện:** khi có video liên tục gán nhãn, có thể đo số lệnh đúng, sai, bỏ sót, lặp, lệnh nhầm mỗi phút và độ trễ theo p50/p95. Cần công bố quy tắc ghép sự kiện chuẩn với sự kiện dự đoán, số lần chạy và điều kiện thiết bị. Với thời gian xử lý từng bước, ghi rõ độ phân giải, camera/backend, thiết bị, warm-up và phần đo có bao gồm hiển thị hay không.

## 7. Yêu cầu về khả năng tái lập

- **Khóa điều kiện so sánh:** ghi định danh tập dữ liệu và split, phiên bản code, cấu hình, checkpoint, seed, Python, thư viện và CPU/GPU. Có thể dùng hash của manifest và checkpoint để phát hiện dữ liệu hoặc trọng số thay đổi. Seed hỗ trợ lặp lại trong cùng môi trường. Khi đổi phiên bản thư viện hoặc thiết bị, kết quả số có thể khác. [Tái lập trong PyTorch](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
- **Giữ ranh giới tập dữ liệu:** mọi clip và cửa sổ của cùng bản ghi thuộc một tập. Các phiên nằm ở các split riêng. Nếu sau này thêm tiền xử lý cần học thống kê, chỉ fit trên train. Dùng validation để chọn checkpoint hoặc ngưỡng. Tập test hiện tại đã được xem kết quả, vì vậy nếu dùng các lỗi đó để dẫn dắt cải tiến thì nên dùng một test độc lập cho lần báo cáo cuối.
- **Lưu mỗi lần chạy riêng:** ghi thời điểm bắt đầu, thời lượng, tham số, số clip theo lớp, metric, biểu đồ và checkpoint nếu có. Đề xuất đặt kết quả dưới `experiments/legacy/notebook/` và trọng số dưới `data/models/checkpoints/legacy/notebook/` theo mã lần chạy. Những đường dẫn này là định hướng cho thiết kế tiếp theo. File ảnh hoặc video thật cần giữ cục bộ nếu có thông tin nhận dạng. [Quy tắc ignore hiện tại](../../.gitignore)
- **Ghi nguồn số liệu:** kết quả đã chạy có hồ sơ tương ứng. Ghi giả thuyết và ví dụ mô phỏng theo đúng loại bằng chứng. Ví dụ, “vuốt lên nhầm thành xuống” là quan sát trên tập test đã lưu, còn ảnh hưởng của góc camera hoặc cách thu là giả thuyết cần kiểm tra.

## 8. Checklist nghiệm thu Giai đoạn 1

- [x] Xác định chức năng phục vụ nghiên cứu, so sánh, trình diễn và báo cáo.
- [x] Đối chiếu code, notebook, môi trường, phân chia dữ liệu và báo cáo đã lưu.
- [x] Đề xuất phương án notebook kết hợp ứng dụng desktop và lý do chọn công nghệ.
- [x] Xác định thí nghiệm đầu tiên, dữ liệu cố định, tham số điều chỉnh và chỉ số cần quan sát.
- [x] Phân biệt thay đổi hiển thị, chạy lại bước quyết định, suy luận lại và huấn luyện lại.
- [x] Nêu giới hạn webcam và cách phân biệt FPS, nhịp lấy mẫu, độ trễ và chất lượng gửi lệnh.
- [x] Nêu điều kiện để so sánh có thể chạy lại, gồm nhật ký thí nghiệm và ranh giới train/validation/test.
- [x] Người thực hiện đề tài xác nhận phạm vi và phương án trước khi sang **Giai đoạn 2 — Thiết kế kiến trúc**.

Đã thống nhất dùng **so sánh ngưỡng confidence trên validation** làm bản tương tác đầu tiên và dùng **ứng dụng desktop hiện có** cho camera, phím nóng và demo gửi lệnh. [Thiết kế kiến trúc Giai đoạn 2](02_thiet_ke_kien_truc.md)
