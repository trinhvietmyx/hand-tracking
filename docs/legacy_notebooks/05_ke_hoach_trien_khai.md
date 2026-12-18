# Giai đoạn 5 — Kế hoạch triển khai notebook Hand-Tracking

> Khi triển khai ở Giai đoạn 6, dùng `superpowers:executing-plans` để làm và nghiệm thu từng bước. Các checkbox trong phần triển khai sẽ được đánh dấu sau khi có bằng chứng kiểm tra.

**Ngày:** 23/11/2026  
**Trạng thái:** Đã phê duyệt và hoàn tất triển khai ngày 23/11/2026

**Mục tiêu:** Dựng notebook `02_thi_nghiem_nguong.ipynb` để xem dữ liệu và so sánh hai ngưỡng confidence trên cùng 50 clip validation, rồi lưu lượt so sánh theo yêu cầu.

**Kiến trúc:** Module `experiments.py` nạp cấu hình, suy luận theo lô, tính số liệu A/B và khảo sát ngưỡng. Notebook điều phối, vẽ và gắn widget vào các hàm đó. `experiment_store.py` lưu bản dự đoán và kết quả đã tính vào một hồ sơ cục bộ.

**Công nghệ:** Python 3.11, JupyterLab, NumPy, PyTorch CPU, Matplotlib, OpenCV, ipywidgets và `unittest`.

**Đặc tả:** [Thiết kế kiến trúc](02_thiet_ke_kien_truc.md) · [Quy trình thực nghiệm](03_quy_trinh_thuc_nghiem.md) · [Thiết kế 12 ô](04_thiet_ke_notebook_mau.md)

## 1. Phạm vi áp dụng

- Dùng `val_01`, đủ **50 clip, 10 clip mỗi nhãn**, với đặc trưng `[50, 30, 44]`, checkpoint `D:/DataApp/DevCache/hand-tracking/local-collection/model.pt` và thứ tự nhãn `CLASS_NAMES`. Hai ngưỡng lấy điểm từ một lần suy luận trên CPU. A đọc từ `confidence_threshold` của cấu hình hiện tại là **0,80**. B ban đầu bằng A và nhận giá trị **0,01–1,00** theo bước **0,01**.
- Tái sử dụng `load_config()`, `load_split()`, `load_gesture_model()`, `extract_features()` và `SequenceBuffer`. Notebook thực nghiệm có đường chạy từ kernel mới bằng các ô code. Cài `ipywidgets` khi triển khai giao diện. [Mã nguồn hiện tại](../../src/hand_tracking)
- Kết quả A/B được lưu khi bấm **Lưu kết quả** hoặc bật cờ lưu trong ô 11. Ô 10 khảo sát nhiều ngưỡng và ô 11 ghi file đặt cờ `False` mặc định.
- Điều khiển webcam trình diễn qua ứng dụng desktop hiện có. Huấn luyện lại, điều chỉnh `GestureGate` và đánh giá theo người mới là các thí nghiệm tiếp theo. Báo cáo test hiện có chỉ xuất hiện như mốc lịch sử trong phần giải thích.
- Số liệu công bố phải lấy từ lượt chạy thực. Mọi AVI, NPZ, checkpoint và hồ sơ cấp clip thuộc các thư mục đã ignore. Ảnh có người quay nằm ở output cục bộ. Các hồ sơ công khai, nếu cần, dùng số liệu tổng hợp. [Quy tắc ignore](../../.gitignore)

## 2. Thứ tự phụ thuộc và file bàn giao

```text
1. Cấu hình + dự đoán validation
   → 2. So sánh A/B + khảo sát ngưỡng
      → 3. Notebook chạy bằng ô code
         → 4. Lưu và đọc lại hồ sơ
            → 5. Widget tương tác
               → 6. Chạy thử, nghiệm thu và trình diễn
```

- **Thêm** `configs/notebook_threshold.json` và `src/hand_tracking/experiments.py` để chỉ định dữ liệu chạy, nạp mô hình và tính số liệu.
- **Thêm** `src/hand_tracking/experiment_store.py` để xuất `run.json`, `predictions.csv`, `comparison.json` và `comparison.png` theo từng `run_id`.
- **Thêm** `notebooks/02_thi_nghiem_nguong.ipynb` theo thiết kế 12 ô. **Sửa** nhóm `notebook` trong `pyproject.toml` ở bước bổ sung widget. [Khai báo dependency hiện tại](../../pyproject.toml)
- **Thêm** `tests/test_experiments.py` và `tests/test_experiment_store.py` cho các trường hợp số liệu hoặc lưu lỗi có thể làm sai báo cáo. Dùng dữ liệu nhỏ có nhãn rõ trong kiểm thử. Lượt nghiệm thu end-to-end dùng validation thật.

## 3. Các điểm phải kiểm tra trước khi nghiệm thu

- **Tập hoặc checkpoint sai:** bước 1 báo thiếu file, batch khác quy ước đã duyệt hoặc checkpoint sai hợp đồng. Thiếu AVI/NPZ ở bước nạp phải ngăn so sánh. AVI có mặt nhưng giải mã lỗi trong phần xem clip được xử lý riêng ở bước 3.
- **Ngưỡng biên:** bước 2 xác minh clip bằng ngưỡng được giữ, `A = B` cho kết quả giống nhau và nhóm rỗng có tỷ lệ `null`. Nâng ngưỡng không thể tăng số chấp nhận hay số sai được chấp nhận.
- **Mất liên kết giữa kết quả và lần chạy:** bước 4 kiểm tra hồ sơ luôn gắn với đúng batch, checkpoint, hai ngưỡng và biểu đồ. Một lần ghi dở không xuất hiện như hồ sơ hoàn tất.
- **Kết quả cũ và phụ thuộc ngầm:** bước 5 kiểm tra đổi slider vô hiệu hóa lưu kết quả cũ. Bước 6 dùng kernel mới để kiểm tra đường chạy bằng code và đường chạy bằng widget.
- **Nhầm ý nghĩa khoa học:** bước 6 kiểm tra trước/sau sử dụng đủ 50 clip validation, đúng mẫu số cho từng tỷ lệ và ghi rõ chỉ số ở cấp clip. Kịch bản nói phân biệt phần thử ngưỡng với chất lượng điều khiển desktop.

## 4. Các bước triển khai và tiêu chí nghiệm thu

### Bước 1. Nạp cấu hình và tạo bản dự đoán validation

**File:** `configs/notebook_threshold.json`, `src/hand_tracking/experiments.py`, `tests/test_experiments.py`.

**Giao diện đề xuất:** `load_threshold_settings(project_root: Path) -> ThresholdSettings` và `predict_validation(settings: ThresholdSettings) -> ValidationPredictions`. `ThresholdSettings` chứa `ProjectConfig` với checkpoint notebook, đường dẫn thư mục lưu và giá trị khởi tạo B. `ValidationPredictions` chứa `features`, `targets`, các dòng manifest theo thứ tự, `probabilities`, nhãn dự đoán, confidence, epoch, thời gian suy luận và thông tin nguồn dữ liệu.

- [x] Khai báo `project_config`, `checkpoint_path`, `runs_dir` và `threshold_b` trong cấu hình thực nghiệm. Đường dẫn tính từ gốc project. `threshold_b: null` nghĩa là lấy A khi khởi tạo. Đích mặc định là `experiments/legacy/notebook/runs/`.
- [x] Kiểm tra cấu hình và gọi đúng `load_split(config, "validation")`, giữ thứ tự hàng. Kiểm tra 50 clip khác nhau, 10 clip mỗi lớp và hợp đồng shape. Báo rõ cách khắc phục nếu thiếu file, đổi dataset hoặc checkpoint không khớp.
- [x] Chạy một forward trong `torch.inference_mode()`, lấy năm xác suất theo thứ tự `CLASS_NAMES`, `argmax` và confidence. Kiểm tra shape `[50, 5]`, tính hữu hạn và tổng mỗi hàng. Ghi thời gian của batch, dấu vết `clip_id`/nhãn/đặc trưng theo thứ tự, SHA-256 của manifest và checkpoint tại lúc nạp.
- [x] Kiểm tra đường đi với một mô hình giả kiểm đếm số lần gọi và loader trả một batch hợp lệ. Trường hợp batch sai, lỗi loader hoặc xác suất không hữu hạn phải dừng rõ ràng. Chạy một lượt đọc validation và checkpoint thật để xác nhận đầu ra và epoch.

**Đạt khi** thu được một bộ dự đoán và đủ thông tin nguồn để dùng cho các bước sau. [Bộ đọc dữ liệu](../../src/hand_tracking/dataset.py) · [Mô hình và loader](../../src/hand_tracking/model.py)

### Bước 2. Tính A/B và đề xuất ngưỡng

**File:** `src/hand_tracking/experiments.py`, `tests/test_experiments.py`. Dùng bộ dự đoán của bước 1.

**Giao diện đề xuất:** `compare_thresholds(batch: ValidationPredictions, *, threshold_a: float, threshold_b: float) -> ThresholdComparison` và `sweep_thresholds(batch: ValidationPredictions, *, threshold_a: float) -> ThresholdSweep`. Kết quả A/B có hai ngưỡng, tổng và theo lớp, độ bao phủ, tỷ lệ đúng/sai trong nhóm chấp nhận và chênh lệch `B − A`. Kết quả sweep có số liệu theo ngưỡng và ứng viên được chọn hoặc `None`.

- [x] Kiểm tra ngưỡng hữu hạn trong `(0, 1]` và dùng `confidence >= threshold` trên điểm chưa làm tròn. Tính số đúng/sai được chấp nhận, số từ chối, các tỷ lệ và số đếm theo nhãn thật. Accuracy và Macro-F1 `argmax` trên cả batch dùng làm số mốc chung.
- [x] Định nghĩa bảng JSON theo quy trình đã duyệt. Tỷ lệ có mẫu số bằng 0 dùng `None` trong Python, `null` trong JSON và `—` khi hiển thị. Hiệu tỷ lệ được biểu diễn theo điểm phần trăm. Nếu một vế không xác định, phần hiệu cũng không xác định.
- [x] Khảo sát lưới 0,80 đến 1,00, bước 0,01. Ứng viên cần loại thêm ít nhất một mẫu sai, mất không quá năm mẫu chấp nhận và giữ ít nhất 5/10 mẫu mỗi nhãn. Xếp theo độ bao phủ cao nhất, số sai còn lại ít nhất và ngưỡng thấp nhất. Ngưỡng đề xuất được ghi riêng với B do người dùng chọn.
- [x] Dùng bộ mẫu kiểm thử biết trước nhãn và confidence để kiểm tra bằng ngưỡng, 0 mẫu chấp nhận, nâng ngưỡng, `A = B`, ứng viên không đạt và hòa thứ hạng. Cả hai hàm nhận batch đã tính. Kiểm tra đường này không cần gọi mô hình thêm.

**Đạt khi** toàn bộ số đếm tổng và theo lớp nhất quán, cùng batch và cùng ngưỡng cho cùng kết quả, quy tắc chọn ngưỡng có kết quả xác định. [Công thức và tiêu chí chọn](03_quy_trinh_thuc_nghiem.md)

### Bước 3. Dựng đường chạy bằng ô code

**File:** `notebooks/02_thi_nghiem_nguong.ipynb`. Dùng hai hàm so sánh và khảo sát ở bước 2.

- [x] Tạo notebook với kernel `Python (Hand-Tracking)` và đúng thứ tự 12 ô đã duyệt. Ô 02 xác định gốc dự án từ thư mục gốc hoặc `notebooks/`. Ô 04 hiện shape, số mẫu theo lớp, epoch và thời gian batch thật.
- [x] Ô 05 dùng `clip_id` và chỉ số frame để lấy AVI/NPZ cùng clip. Đọc ảnh bằng OpenCV, hiển thị RGB, landmark và quỹ đạo cổ tay với timestamp. Nếu đọc ảnh lỗi, hiển thị landmark từ NPZ. Vẽ năm xác suất, hiển thị nhãn thật/dự đoán và đối chiếu lại chuỗi đặc trưng từ landmark. Giải phóng `VideoCapture` sau khi đọc clip.
- [x] Ô 07 chạy A/B bằng giá trị nhập tay và hiển thị bảng cùng cột chồng theo lớp. Ô 10 gọi sweep khi bật cờ. Đưa hàm vẽ dùng lại vào các ô khai báo để ô widget có thể dùng đúng biểu đồ của đường chạy bằng code.
- [x] Chạy ô 02, 04, 05 và 07 từ kernel mới, rồi đổi B từ 0,80 sang 0,90. Kiểm tra tổng vẫn là 50, nhãn `argmax` giữ nguyên và hai cột ghi đúng ngưỡng đã chọn. Khi A/B cho cùng số liệu, kiểm tra khoảng confidence giữa hai ngưỡng rồi ghi nhận kết quả thực.

**Đạt khi** có thể xem một clip và so sánh A/B ngay trong notebook bằng code trước khi cài widget. [Thiết kế từng ô](04_thiet_ke_notebook_mau.md)

### Bước 4. Lưu và kiểm tra lại hồ sơ

**File:** `src/hand_tracking/experiment_store.py`, `tests/test_experiment_store.py`, ô 11 của notebook.

**Giao diện đề xuất:** `save_experiment(*, runs_dir: Path, batch: ValidationPredictions, comparison: ThresholdComparison, figure_png: bytes, sweep: ThresholdSweep | None = None) -> Path` và `load_experiment(run_dir: Path) -> SavedExperiment`. Kết quả trả về đường dẫn đã ghi hoàn chỉnh hoặc hồ sơ đã đọc lại. Ảnh PNG là biểu đồ được tạo từ chính lượt A/B đã chốt.

- [x] Kiểm tra thông tin nguồn của kết quả A/B và sweep khớp batch. Lưu ngưỡng thực dùng, split, số clip, thời gian, môi trường và fingerprint. Ghi CSV một clip một dòng, theo cùng thứ tự và năm cột xác suất có tên lớp.
- [x] Ghi đủ `run.json`, `predictions.csv`, `comparison.json` và `comparison.png` ở thư mục tạm cùng cấp. Đổi tên sang `run_id` mới sau khi ghi xong. Đọc lại và xác thực hồ sơ đủ file, đúng schema, đúng số dòng và đúng nhãn.
- [x] Ô 11 chỉ ghi khi người dùng bật cờ lưu. Kiểm tra lưu bằng thư mục tạm, gồm hai lần lưu có ID khác nhau, ảnh được đọc lại và mô phỏng lỗi ghi giữa chừng. Lượt lỗi phải có thông báo rõ và không để lại thư mục kết quả có tên chính thức.

**Đạt khi** mở lại một lượt lưu, đối chiếu được hai ngưỡng, số liệu và ảnh với output vừa chạy. [Cấu trúc hồ sơ](02_thiet_ke_kien_truc.md)

### Bước 5. Thêm widget và kiểm tra tương tác

**File:** nhóm `notebook` trong `pyproject.toml`, ô 08 của notebook.

- [x] Bổ sung `ipywidgets>=8,<9` trong nhóm `notebook` và cài vào `.venv` đang dùng cho JupyterLab và kernel. Kiểm tra hiển thị thử một widget. Khi thiếu widget, hiện hướng dẫn dùng ô 05 và 07 để tiếp tục.
- [x] Tạo dropdown clip, `IntSlider` chọn frame và `FloatSlider` chọn ngưỡng B. Thay clip đưa frame về giữa và cập nhật phần minh họa. Kết quả A/B vẫn dùng toàn bộ 50 clip. Nút **So sánh** gọi đúng hàm của ô 07.
- [x] Nút **Lưu kết quả** gọi phần lưu của bước 4 trên đúng lượt vừa hiển thị. Đổi B hoặc nạp lại batch đánh dấu kết quả cũ và khóa lưu. Callback của widget từ batch cũ phải từ chối thao tác, kể cả khi người dùng chưa chạy lại ô 08. Tạm khóa nút khi đang ghi. Khi lỗi, hiện nguyên nhân ở vùng output và phục hồi trạng thái tương tác phù hợp.
- [x] Trong JupyterLab, thử theo thứ tự đổi clip, kéo frame, đặt B = 0,90, bấm **So sánh**, kéo B lần nữa và kiểm tra nút lưu bị khóa. So sánh lại rồi lưu. Nạp lại ô 04 và xác nhận widget cũ không thể lưu. Chạy lại ô widget để kiểm tra một lần bấm chỉ thực hiện một thao tác.

**Đạt khi** người xem có thể thay tham số, so sánh và lưu bằng widget, với kết quả khớp đường chạy bằng code ở cùng tham số.

### Bước 6. Chạy thử toàn bộ và chuẩn bị trình diễn

**Đầu vào:** Notebook hoàn chỉnh, tài nguyên validation và checkpoint đã kiểm tra ở bước 1.

- [x] Chạy kiểm thử từ gốc dự án bằng `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. Kiểm tra các bài mới về số liệu và lưu hồ sơ cùng bộ kiểm thử ứng dụng hiện có.
- [x] Mở JupyterLab bằng `.\.venv\Scripts\python.exe -m jupyterlab notebooks`, chọn đúng kernel, chạy **Restart Kernel and Run All Cells**. Kết quả mặc định A/B khớp nhau, cờ khảo sát và lưu ở chế độ chờ. Kiểm tra một lượt với ngưỡng B khác A và một lượt lưu có chủ đích.
- [x] Đối chiếu số liệu thật với các bất biến ở bước 2, kiểm tra năm lớp và số đếm, ghi đường dẫn một hồ sơ có thể mở lại. Kiểm tra notebook phiên bản chia sẻ chỉ chứa nội dung hoặc kết quả đã rà soát. Giữ ảnh gốc, kết quả theo clip và dữ liệu thật ở máy.
- [x] Tập trình bày theo thứ tự xem clip, đọc xác suất, so sánh, giải thích số liệu và lưu. Nếu cần minh họa webcam, mở ứng dụng desktop riêng và báo riêng kết quả quan sát. Ghi rõ phần nào đã chạy và phần nào còn cần đo.

**Đạt khi** notebook chạy từ kernel mới, widget dùng được, kết quả có hồ sơ đối chiếu và kiểm thử hồi quy đạt. Nghiệm thu căn cứ vào các số đếm thực tế, kể cả khi chưa có ngưỡng ứng viên đạt tiêu chí.

## 5. Checklist nghiệm thu Giai đoạn 5

- [x] Có thứ tự phụ thuộc từ cấu hình và dữ liệu đến giao diện và kiểm thử.
- [x] Chỉ rõ file cần thêm hoặc sửa, hàm dùng chung và các đầu ra cần bàn giao.
- [x] Có tiêu chí đạt, tình huống lỗi và cách kiểm tra ở từng bước.
- [x] Kế hoạch bám theo thiết kế 12 ô và quy trình thực nghiệm đã duyệt.
- [x] Người thực hiện đề tài phê duyệt kế hoạch trước khi sang **Giai đoạn 6 — Triển khai thực tế**.

## 6. Xác minh thực tế

- 71/71 kiểm thử đạt khi chạy toàn bộ unittest tại gốc dự án.
- JupyterLab trên bản sao validation chạy đủ ô từ kernel mới. Đã kiểm tra chọn clip, đổi frame, so sánh, khóa lưu sau khi đổi ngưỡng, lưu một lần, nạp lại batch và chạy lại ô widget.
- Notebook đã bàn giao được chạy lại qua đường code trên dữ liệu thật tại dự án. Hồ sơ có 50 dòng dự đoán và ảnh PNG đọc được. Khi mô phỏng lỗi lúc vẽ, notebook từ chối ghi kết quả cũ.
- Không có ngưỡng đạt tiêu chí trong 21 ngưỡng khảo sát. Phép đo điều khiển desktop theo sự kiện được trình bày riêng khi có dữ liệu phù hợp. [Kết quả và cách trình bày](06_ket_qua_trien_khai.md)
