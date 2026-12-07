# Hand Tracking

Ứng dụng Python dùng webcam để nhận diện bốn hướng vuốt tay, chuyển slide và cuộn trang. MediaPipe trích 21 điểm mốc trên bàn tay, OpenCV đọc khung hình và mô hình LSTM phân loại chuỗi chuyển động.

![Minh họa bàn tay và các điểm mốc chuyển động](docs/media/banner.png)

Vuốt trái hoặc phải để gửi phím mũi tên tương ứng. Vuốt lên hoặc xuống để cuộn trang. Ứng dụng khởi động ở **Control OFF**. Nhấn **F8** để bật hoặc tạm dừng điều khiển và **F9** để thoát từ bất kỳ cửa sổ nào.

## Cài đặt trên Windows

Cài Python 3.11 và chạy các lệnh PowerShell từ thư mục clone. Ví dụ dưới đây lưu môi trường Python và bộ nhớ đệm trên ổ D. Nếu máy dùng ổ dữ liệu khác, sửa biến `$devCache`.

```powershell
git clone https://github.com/trinhvietmyx/hand-tracking.git
cd hand-tracking

$devCache = 'D:\DataApp\DevCache\CodexData'
$venvPath = Join-Path $devCache 'python-envs\hand-tracking'
$env:PIP_CACHE_DIR = Join-Path $devCache 'pip-cache'
$env:TEMP = Join-Path $devCache 'hand-tracking-tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path (Split-Path $venvPath), $env:TEMP -Force | Out-Null
py -3.11 -m venv $venvPath
New-Item -ItemType Junction -Path .venv -Target $venvPath | Out-Null

.\.venv\Scripts\python.exe -m pip install -e ".[app,research]"
```

Nếu dự án đã có môi trường tại `.venv`, dùng lại môi trường đó và chạy lệnh `pip install` ở trên.

## Thử với webcam

Tải `hand_landmarker.task` và đặt tại `assets/hand_landmarker/hand_landmarker.task`. Lệnh `preview` hiển thị hình webcam và các điểm mốc mà không cần checkpoint LSTM. [Nguồn tải và checksum của Hand Landmarker](docs/project/HAND_LANDMARKER.md)

```powershell
.\run.bat preview
```

Để nhận diện cử chỉ, chuẩn bị checkpoint LSTM tương ứng trước khi chạy. Repository theo dõi mã nguồn, cấu hình và báo cáo. Tệp mô hình, dữ liệu và kết quả thực nghiệm được lưu cục bộ. [Các đường dẫn checkpoint](docs/research/CHECKPOINTS.md)

- **Demo legacy** dùng checkpoint `models/checkpoints/legacy/gesture_lstm.pt` từ dữ liệu tự thu. Chạy `.un.bat run` hoặc chọn **7** trong menu `.un.bat`. [Hướng dẫn thu dữ liệu legacy](docs/data/COLLECTION.md)
- **Ứng viên IPN HandS** dùng checkpoint E4 seed 42 từ quy trình bên dưới. Chạy `.un.bat --config configs/ipn_hands_candidate.json run` hoặc chọn **1** trong menu. Dùng lệnh sau để ghi telemetry cho một phiên thử. Mỗi phiên cần tên tệp mới. Log JSONL ghi dự đoán, trạng thái tracking và sự kiện điều khiển, không chứa ảnh hay video. [Quy trình nghiệm thu webcam](docs/evaluation/REALTIME_EVALUATION.md)

```powershell
.\run.bat --config configs/ipn_hands_candidate.json check
.\run.bat --config configs/ipn_hands_candidate.json run --evaluation-log experiments/ipn_hands/realtime/p01_session01.jsonl
```

## Tái lập nghiên cứu IPN HandS

Đề tài dùng landmark từ IPN HandS, chia 50 người thành 30 train, 7 validation và 13 test. Bốn cử chỉ cần nhận diện cùng lớp nền tạo thành bài toán 5 lớp. Quy trình kiểm tra checksum của ba ZIP nguồn và tạo các split NPZ theo nguồn landmark và độ dài cửa sổ. [Hướng dẫn dữ liệu](docs/data/DATASET_GUIDE.md) · [Tiền xử lý](docs/data/DATA_PREPROCESSING.md)

```powershell
.\run.bat --config configs/ipn_hands.json ipn-download --include-mphands
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage prepare
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e1
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e2
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e3
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e4
```

E1 so sánh nguồn landmark và biểu diễn chuyển động. E2 khảo sát số tầng LSTM. E3 khảo sát kích thước tầng ẩn và độ dài chuỗi. E4 so sánh ứng viên và baseline qua ba seed trên cùng tập validation. [Kế hoạch thực nghiệm](docs/research/EXPERIMENT_PLAN.md) · [Notebook IPN HandS](notebooks/03_ipn_hands.ipynb) · [Notebook phân tích dữ liệu](notebooks/04_ipn_dataset_analysis.ipynb)

Kiểm tra split validation và phát lại chuỗi theo thời gian để đánh giá bộ lọc xác nhận cử chỉ. Chọn một đường dẫn JSON mới cho mỗi lần chạy.

```powershell
.\run.bat --config configs/ipn_hands_candidate.json dataset-check --split validation
.\.venv\Scripts\python.exe scripts/evaluate_ipn_runtime_gate.py --output experiments/ipn_hands/runs/runtime_validation_tai_lap.json
```

## Kết quả

- **E4 validation.** Ứng viên LSTM một tầng, hidden size 32, nhận 20 khung hình với 44 đặc trưng mỗi khung. Macro-F1 trung bình qua ba seed là **0,6933**, so với **0,5941** của baseline hidden size 64. [Kết quả huấn luyện](docs/research/TRAINING_RESULTS.md)
- **Test IPN HandS.** Lần đánh giá mô tả đạt **0,5846 Macro-F1** trên các cửa sổ đủ landmark, với độ bao phủ **58,63%**. Tập test đã được xem trong các vòng phát triển trước. [Báo cáo đánh giá mô hình](docs/evaluation/MODEL_EVALUATION.md)
- **Webcam.** Ứng viên IPN vẫn đang ở giai đoạn thử nghiệm. Kiểm thử tự động bao phủ bộ lọc và telemetry với thiết bị giả lập. Nghiệm thu webcam trên người tham gia mới vẫn đang chờ thực hiện. [Quy trình và kết quả phát lại validation](docs/evaluation/REALTIME_EVALUATION.md)

![Đường cong huấn luyện của ứng viên và baseline trong thí nghiệm E4](docs/media/ipn_hands/e4_learning_curves.png)

## Kiểm thử và tài liệu

```powershell
.\run.bat test
```

Bộ kiểm thử bao phủ việc chia dữ liệu theo người, xử lý landmark, tính tương thích của checkpoint, xác nhận cử chỉ và ghi sự kiện điều khiển. [Mục lục tài liệu](docs/README.md) · [Cấu trúc dự án](docs/PROJECT_STRUCTURE.md) · [Báo cáo nghiên cứu](docs/research/FINAL_RESEARCH_REPORT.md)

## Nguồn dữ liệu

Nhãn và landmark IPN HandS được phát hành theo CC BY 4.0. Khi sử dụng dữ liệu, trích dẫn cả hai công trình của Benitez-Garcia và cộng sự. [Dữ liệu và giấy phép](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md#license) · [Bài IPN HandS, 2025](https://doi.org/10.3390/app15116321) · [Bài IPN Hand](https://arxiv.org/abs/2005.02134)
