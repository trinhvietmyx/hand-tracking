# Giai đoạn 2 — Thiết kế kiến trúc nghiên cứu Hand-Tracking

**Ngày:** 23/11/2026  
**Trạng thái:** Đã xác nhận Giai đoạn 2 ngày 23/11/2026

Phương án đã duyệt ở Giai đoạn 1 dùng JupyterLab để nghiên cứu và so sánh trên dữ liệu đã lưu, đồng thời dùng ứng dụng desktop hiện có để trình diễn điều khiển Windows. Bản đầu tiên cho phép giảng viên thay ngưỡng confidence, áp dụng hai ngưỡng lên cùng dự đoán của 50 clip validation và lưu lại kết quả. [Phân tích yêu cầu Giai đoạn 1](01_phan_tich_yeu_cau.md)

## 1. Tổ chức theo mục đích sử dụng

- **Học phương pháp và đọc code:** tiếp tục dùng `hand_tracking.ipynb` cho bài báo IPN HandS, đường đi dữ liệu, các chiều tensor trong LSTM và kết quả test đã lưu. Sinh viên có thể mở `speaker_notes.md` khi cần lời trình bày. [Notebook hiện tại](../../notebooks/hand_tracking.ipynb) · [Lời trình bày](speaker_notes.md)
- **Chạy so sánh nhanh:** thêm notebook `02_thi_nghiem_nguong.ipynb` làm màn hình thực nghiệm. Một lần mở kernel có thể chọn clip, xem khung hình và landmark, xem xác suất năm lớp và so sánh ngưỡng mà không phải chạy phần huấn luyện của notebook hiện tại.
- **Đo và lưu kết quả:** đặt phần suy luận theo lô, tính thống kê và ghi kết quả trong module Python. Widget và ô code gọi cùng các hàm để giảng viên có thể chạy dù thiếu giao diện widget.
- **Demo webcam:** tiếp tục dùng `run.bat preview` để xem camera hoặc `run.bat run` khi cần điều khiển trong phiên Windows có cửa sổ. F8/F9 và hành động chuột, bàn phím thuộc tiến trình desktop. [Lệnh trên Windows](../../run.bat) · [Vòng lặp camera](../../src/hand_tracking/app.py)

Cấu trúc đề xuất dưới đây dùng dấu `+` cho file hoặc thư mục cần bổ sung khi triển khai. Các file dữ liệu và đầu ra nằm dưới các thư mục đã được Git bỏ qua. [Quy tắc lưu cục bộ](../../.gitignore)

```text
Hand-Tracking/
├── configs/
│   ├── default.json                       # Hợp đồng input và cấu hình ứng dụng
│   └── + notebook_threshold.json          # Mặc định dành cho thí nghiệm ngưỡng
├── notebooks/
│   ├── hand_tracking.ipynb                 # Đọc bài báo, code và kết quả hiện có
│   └── + 02_thi_nghiem_nguong.ipynb         # Xem clip, thay ngưỡng, so sánh
├── docs/legacy_notebooks/
│   ├── 01_phan_tich_yeu_cau.md
│   ├── 02_thiet_ke_kien_truc.md
│   └── speaker_notes.md
├── src/hand_tracking/
│   ├── dataset.py, features.py, model.py   # Đọc dữ liệu, đặc trưng, LSTM
│   ├── training.py, evaluation.py         # Huấn luyện và đánh giá hiện có
│   ├── control.py, app.py                  # Gate và điều khiển desktop
│   ├── + experiments.py                   # Dự đoán validation và số liệu theo ngưỡng
│   └── + experiment_store.py              # Lưu và đọc hồ sơ lần chạy
├── data/legacy/                           # Manifest, AVI, NPZ và metadata phiên
├── data/models/checkpoints/legacy/notebook/
│   ├── gesture_lstm.pt                    # Checkpoint có sẵn cho bản thử đầu
│   └── + runs/<run_id>/gesture_lstm.pt      # Chỉ sinh khi triển khai huấn luyện mới
└── experiments/legacy/notebook/
    ├── evaluation.json                    # Báo cáo test hiện có
    └── + runs/<run_id>/                    # Các lần so sánh đã lưu
```

Về sau có thể thêm notebook huấn luyện và notebook phát lại `GestureGate` nếu từng chủ đề cần chạy độc lập. Bản thử đầu ưu tiên một notebook tương tác có thể chạy từ kernel mới với checkpoint hiện có.

## 2. Module dùng chung và ranh giới của notebook

**Đọc dữ liệu và đặc trưng.** Dùng `load_split(config, "validation")` để lấy features, nhãn và metadata đúng cùng thứ tự. Dùng `clip_id` làm khóa chọn mẫu, `CLASS_NAMES` làm thứ tự lớp. Khi minh họa, từ dòng manifest của clip đã chọn đọc AVI và NPZ với `allow_pickle=False`, rồi dùng `extract_features()` và `SequenceBuffer` để đối chiếu luồng từ landmark đến đặc trưng. Thí nghiệm ngưỡng dùng các features đã lưu. Loader hiện yêu cầu cả AVI lẫn NPZ có mặt và báo lỗi nếu thiếu một file. Nếu AVI có mặt nhưng trình xem không giải mã được, phần minh họa dùng landmark từ NPZ và giải thích lỗi, còn thống kê dùng batch đã kiểm tra. [Dữ liệu](../../src/hand_tracking/dataset.py) · [Đặc trưng](../../src/hand_tracking/features.py)

**Suy luận và so sánh.** `experiments.py` dùng `load_gesture_model()` để kiểm tra hợp đồng checkpoint và thực hiện forward theo lô trong `torch.inference_mode()`. Một bản dự đoán gồm danh sách clip theo thứ tự, nhãn thật, xác suất của năm lớp, nhãn `argmax`, confidence và epoch checkpoint. Hàm tính thống kê nhận bản dự đoán và hai ngưỡng. Cả ô code lẫn widget gọi hàm này để có cùng kết quả. `evaluate_model()` hiện đọc test cố định nên chỉ dùng cho đường đánh giá test của project. [Mô hình](../../src/hand_tracking/model.py) · [Đánh giá hiện tại](../../src/hand_tracking/evaluation.py)

**Vẽ và tương tác.** OpenCV giải mã khung hình AVI của clip đã chọn. Notebook dùng Matplotlib để hiển thị khung hình, landmark và đồ thị. Cách này dùng thư viện đang có và tránh lệ thuộc vào khả năng phát AVI của trình duyệt. Các callback `ipywidgets` đọc giá trị đang chọn, gọi hàm xử lý và hiển thị kết quả. Có thể kiểm thử dự đoán, ngưỡng và số liệu trực tiếp bằng Python trên CPU. [Tài liệu cài ipywidgets](https://ipywidgets.readthedocs.io/en/stable/user_install.html)

**Lưu hồ sơ.** `experiment_store.py` chuẩn hóa hồ sơ và ghi các file cho một lượt so sánh. Module nhận kết quả đã tính để việc ghi và đọc hồ sơ có thể kiểm tra độc lập. Chỉ lưu một lượt khi người dùng bấm **Lưu kết quả** hoặc chủ động gọi ô lưu. Các lượt chưa lưu có thể chạy lại từ đầu trong cùng kernel.

## 3. Đường đi dữ liệu và trạng thái giao diện

```text
Manifest + NPZ validation → load_split → đặc trưng, nhãn, metadata theo clip
Checkpoint notebook       → load_gesture_model → LSTM
Đặc trưng + LSTM           → forward + softmax → dự đoán trong bộ nhớ
Dự đoán + ngưỡng A và B    → thống kê theo ngưỡng → bảng và biểu đồ
Clip được chọn             → khung hình / landmark / quỹ đạo / xác suất 5 lớp
Kết quả đã so sánh          → Lưu kết quả → hồ sơ lần chạy cục bộ
```

1. **Chuẩn bị:** tìm thư mục gốc theo `configs/collection.json` và `src/hand_tracking`, kể cả khi JupyterLab được mở từ thư mục `notebooks`. Chọn kernel `.venv`, đọc cấu hình và kiểm tra checkpoint cùng tập validation.
2. **Tạo bản dự đoán:** đọc một lượt input validation, xác thực shape `[N, 30, 44]`, số lớp và dữ liệu hữu hạn. Giữ thứ tự clip của batch cùng thứ tự hàng trong mảng xác suất `[N, 5]`. Clip hiển thị và ngưỡng đều tham chiếu bản dự đoán này.
3. **Tương tác:** dropdown chọn clip cập nhật hình và xác suất. Baseline lấy `confidence_threshold` từ cấu hình mặc định, hiện là 0,80. Slider chọn ngưỡng B từ 0,01 đến 1,00, bước 0,01. Nút **So sánh** chạy trên cùng bản dự đoán. Ô code nhận hai giá trị ngưỡng để thực hiện thao tác tương đương.
4. **Kiểm soát kết quả cũ:** thay slider sau khi so sánh đánh dấu kết quả cũ và yêu cầu chạy lại trước khi lưu. Khi thay checkpoint, đổi cấu hình đầu vào hoặc nạp lại dữ liệu, tạo bản dự đoán mới. Khi tải dữ liệu bị lỗi, hiển thị tên tài nguyên cần kiểm tra và khóa thao tác so sánh hoặc lưu cho đến khi có đầu vào hợp lệ.

Hai ngưỡng chỉ làm thay đổi trạng thái chấp nhận hoặc từ chối của mỗi clip. Clip được chấp nhận khi confidence lớn hơn hoặc bằng ngưỡng. `BACKGROUND` vẫn là một trong năm nhãn. Giao diện ghi số mẫu chấp nhận, từ chối và sai được chấp nhận, độ bao phủ, tỷ lệ đúng trong nhóm chấp nhận, cùng số mẫu theo lớp. Trường hợp chấp nhận 0 mẫu, tỷ lệ đúng hiển thị `—` và ghi `null` trong JSON. Accuracy và Macro-F1 `argmax` trên cùng batch có thể hiện như số nền cố định của checkpoint.

## 4. Cấu hình và địa chỉ lưu hồ sơ

`configs/collection.json` lưu hợp đồng dữ liệu tự thu của notebook. `configs/notebook_threshold.json` dành cho thực nghiệm. Nó chứa đường dẫn đến cấu hình chính, checkpoint do notebook huấn luyện tại `D:/DataApp/DevCache/hand-tracking/local-collection/model.pt`, ngưỡng B khởi tạo và thư mục lưu `experiments/legacy/notebook/runs/`. Các đường dẫn tính từ gốc project. Ngưỡng B khởi tạo bằng baseline để hai cột kết quả ban đầu có thể kiểm tra chéo. Split của notebook đầu tiên cố định là **validation**. Hai ngưỡng thực dùng được ghi vào hồ sơ. `load_config()` tiếp tục đọc đúng schema của `ProjectConfig` và đường dẫn của ứng dụng. Notebook đọc các tùy chọn thực nghiệm riêng rồi chọn checkpoint notebook khi tạo bản cấu hình cho lần chạy. [Loader hiện tại](../../src/hand_tracking/config.py) · [Cấu hình bộ tự thu](../../configs/collection.json)

Mỗi lần lưu tạo thư mục mới có mã kết hợp thời gian UTC và hậu tố duy nhất. Có thể ghi các file vào thư mục tạm cùng cấp, rồi đổi sang tên cuối cùng sau khi ghi thành công để tránh đọc nhầm hồ sơ chưa hoàn tất.

```text
experiments/legacy/notebook/runs/<run_id>/
├── run.json           # Cấu hình thực dùng, định danh đầu vào, môi trường, thời gian
├── predictions.csv   # Clip ID, nhãn thật, dự đoán, confidence, xác suất theo lớp
├── comparison.json   # Số liệu tổng và theo lớp ở ngưỡng A/B
└── comparison.png    # Biểu đồ đã hiển thị cho lượt so sánh
```

- `run.json` ghi phiên bản schema, loại thí nghiệm, split, số clip theo lớp, tham số, phiên bản Python/thư viện, thiết bị, commit và trạng thái có sửa file chưa commit nếu có Git. Ghi riêng thời gian suy luận và thời điểm lưu. Seed được ghi khi có huấn luyện.
- Ghi SHA-256 của checkpoint và manifest, phiên bản đặc trưng và dấu vết của batch thực tế. Dấu vết batch tính từ danh sách `clip_id` có thứ tự, nhãn và tensor đã nạp cùng thông tin shape/dtype. Nhờ vậy lần thay NPZ trong khi manifest giữ nguyên vẫn tạo đầu vào khác. Hai ngưỡng trong cùng hồ sơ luôn dùng cùng bản dự đoán đã nạp.
- Hai hồ sơ dùng làm đối chiếu ngưỡng cần trùng split, checkpoint, batch và thứ tự lớp. Phiên bản code/môi trường đi kèm để người đọc nhận ra thay đổi. Nếu muốn so hai checkpoint thì coi đó là thí nghiệm khác, giữ cùng batch và ghi rõ checkpoint là biến thay đổi.
- `predictions.csv` ghi khóa clip và điểm số phục vụ đối chiếu cục bộ. Dữ liệu thô, video, đường dẫn máy và kết quả cấp clip vẫn ở máy. Khi chia sẻ báo cáo ra ngoài, chỉ xuất số liệu tổng hợp hoặc hình đã kiểm tra.

## 5. Chạy và mở rộng theo từng phần

**Bản đầu dùng CPU và dữ liệu đã lưu.** Có thể chạy từ đầu notebook sau khi có Python, thư viện và đúng checkpoint. `ipywidgets` được bổ sung vào nhóm tùy chọn `notebooks` khi triển khai. JupyterLab và kernel nên cùng nằm trong `.venv`. Nếu hai môi trường tách riêng, cần thành phần hiển thị widget ở phía JupyterLab và `ipywidgets` ở phía kernel. Việc khảo sát ngưỡng có thể chạy bằng ô code ngay cả khi giao diện widget chưa hiển thị. [Cấu hình gói hiện tại](../../pyproject.toml) · [Tài liệu Jupyter Widgets](https://ipywidgets.readthedocs.io/en/stable/user_install.html)

**Huấn luyện và đánh giá cuối.** Khi thêm thí nghiệm huấn luyện, dùng `training.py` cho train và validation, ghi lịch sử `loss`/`accuracy` theo epoch và lưu checkpoint vào `data/models/checkpoints/legacy/notebook/runs/<run_id>/`. Kết quả test chỉ xuất trong bước đánh giá sau khi chốt. Nếu mở rộng lên đánh giá người mới, lưu phiên thu và định danh người tham gia theo cách phù hợp để đặt toàn bộ clip của cùng người vào một split. [Huấn luyện](../../src/hand_tracking/training.py) · [Đánh giá](../../src/hand_tracking/evaluation.py)

**Gate và webcam.** Bước sau có thể gọi `GestureGate.update()` trên chuỗi dự đoán có timestamp và hiện lần xác nhận, thời gian khóa và mở khóa. Chỉ tính chất lượng theo sự kiện khi có chuỗi liên tục gán nhãn tương ứng. Webcam, phím nóng và cơ chế gửi lệnh hiện được chạy trong tiến trình desktop. [GestureGate và gửi lệnh](../../src/hand_tracking/control.py)

## 6. Checklist nghiệm thu Giai đoạn 2

- [x] Chọn notebook thử nghiệm đầu và xác định chỗ dùng notebook trình bày hiện có.
- [x] Xác định module nào xử lý dữ liệu, mô hình, so sánh, tương tác và lưu kết quả.
- [x] Xác định cấu hình notebook, đầu vào validation, checkpoint và đường đi dữ liệu.
- [x] Xác định giao diện cập nhật khi đổi clip, ngưỡng hoặc dữ liệu, và cách chạy bằng ô code.
- [x] Xác định nội dung hồ sơ, cách phân biệt từng lần chạy và điều kiện đối chiếu công bằng.
- [x] Xác định ranh giới giữa so sánh cấp clip, kiểm tra Gate và trình diễn desktop.
- [x] Người thực hiện đề tài xác nhận thiết kế trước khi sang **Giai đoạn 3 — Thiết kế quy trình thực nghiệm**.

Đã thống nhất thêm **một notebook tương tác riêng** để so sánh ngưỡng, với hồ sơ được ghi khi người dùng chọn **Lưu kết quả**. [Quy trình thực nghiệm Giai đoạn 3](03_quy_trinh_thuc_nghiem.md)
