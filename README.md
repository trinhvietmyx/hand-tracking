<p align="center">
  <img src="docs/media/banner.png" width="900" alt="Hand Tracking với hình minh họa các điểm mốc bàn tay">
</p>

<h1 align="center">Hand Tracking</h1>

<p align="center">
  <strong>Chuyển slide, cuộn trang và điều chỉnh âm lượng bằng cử chỉ tay qua webcam.</strong><br>
  Đồ án nhận diện cử chỉ động với OpenCV, MediaPipe và LSTM.
</p>

<p align="center">
  <a href="pyproject.toml"><img src="docs/media/badges/python.svg" alt="Python 3.11–3.12" width="108"></a>
  <a href="src/hand_tracking/landmarks.py"><img src="docs/media/badges/mediapipe.svg" alt="MediaPipe" width="108"></a>
  <a href="src/hand_tracking/camera.py"><img src="docs/media/badges/opencv.svg" alt="OpenCV" width="108"></a>
  <a href="src/hand_tracking/model.py"><img src="docs/media/badges/pytorch.svg" alt="PyTorch" width="108"></a>
  <a href="notebooks/03_ipn_hands.ipynb"><img src="docs/media/badges/jupyter.svg" alt="Notebook IPN HandS" width="108"></a>
</p>

<p align="center">
  <a href="#demo"><strong>Xem demo</strong></a> ·
  <a href="#bat-dau"><strong>Cài đặt</strong></a> ·
  <a href="#su-dung">Điều khiển</a> ·
  <a href="#ket-qua">Kết quả IPN HandS</a> ·
  <a href="#tai-lieu">Tài liệu</a>
</p>

<a name="demo"></a>

## Demo chuyển động IPN HandS

<p align="center">
  <img src="docs/media/ipn_hands/landmark-demo.gif" width="720" alt="GIF phát lại bốn cử chỉ IPN HandS với 21 điểm mốc MediaPipe Hands và đường đi cổ tay.">
</p>

GIF phát lại bốn đoạn **TLT, TRT, TUP và TDN** từ dữ liệu IPN HandS công bố cùng bài báo. Hình hiển thị 21 điểm mốc MediaPipe Hands, đường đi cổ tay và nhãn gốc của từng đoạn. Ứng viên IPN trong menu được huấn luyện trên cùng nguồn landmark. [Xem ảnh tĩnh](docs/media/ipn_hands/landmark-demo-still.png) · [Nguồn và cách tạo hình](docs/media/README.md#demo-ipn-hands)

<a name="bat-dau"></a>

## Cài đặt trên Windows

Cần **Git**, **Python 3.11**, **PowerShell** và **webcam**. Ví dụ đặt môi trường Python và cache trên ổ D. Có thể sửa `$devCache` theo ổ dữ liệu của máy.

### 1. Clone và cài phụ thuộc

```powershell
git clone https://github.com/trinhvietmyx/hand-tracking.git
cd hand-tracking

$devCache = 'D:\DataApp\DevCache\CodexData'
$venvPath = Join-Path $devCache 'python-envs\hand-tracking'
$env:PIP_CACHE_DIR = Join-Path $devCache 'pip-cache'
$env:TEMP = Join-Path $devCache 'hand-tracking-tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path (Split-Path $venvPath), $env:TEMP -Force | Out-Null

if (-not (Test-Path .venv)) {
    py -3.11 -m venv $venvPath
    New-Item -ItemType Junction -Path .venv -Target $venvPath | Out-Null
}
.\.venv\Scripts\python.exe -m pip install -e ".[app,research]"
```

### 2. Mở camera và xem điểm mốc

```powershell
$modelDir = 'assets/hand_landmarker'
$modelUrl = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
Invoke-WebRequest -Uri $modelUrl -OutFile (Join-Path $modelDir 'hand_landmarker.task')

.\run.bat --config configs/ipn_hands_candidate.json preview
```

Đưa một bàn tay vào khung hình để xem các điểm mốc và bộ đệm 20 khung hình theo cấu hình IPN. `preview` chỉ cần mô hình MediaPipe vừa tải. Nhấn <kbd>Q</kbd>, <kbd>Esc</kbd> hoặc đóng cửa sổ để thoát. [Nguồn và SHA-256 của mô hình](docs/project/HAND_LANDMARKER.md)

<a name="su-dung"></a>

## Nhận diện và điều khiển

Chạy `run.bat` để mở menu. Chế độ nhận diện cần checkpoint LSTM đúng với cấu hình. Dữ liệu, checkpoint và log của từng phiên được lưu cục bộ. [Vị trí checkpoint](docs/research/CHECKPOINTS.md)

- **1 · Chạy nhận diện IPN.** Dùng bản xác nhận nhanh 7 lớp cho bốn hướng Throw, hai cử chỉ Zoom và nền. Ghi log JSONL và khởi động ở Control OFF. [So sánh validation](docs/research/CHECKPOINTS.md#ứng-viên-xác-nhận-nhanh-7-lớp)
- **2 · Xem trước camera.** Hiển thị camera và điểm mốc bàn tay.
- **3 · Tùy chọn nâng cao.** Chạy mô hình huấn luyện theo luồng liên tục, nghiệm thu IPN 5 lớp, chạy bản đối chứng 7 lớp, mở demo legacy hoặc chạy kiểm thử. [Hướng dẫn thử webcam](docs/evaluation/IPN7_WEBCAM_PILOT.md)

Mở ngón (`ZIN – Zoom in`) để **tăng âm lượng hệ thống**. Chụm ngón (`ZOT – Zoom out`) để **giảm âm lượng hệ thống**. Mỗi lượt xác nhận gửi một phím âm lượng.

Ở mục **1**, bật điều khiển bằng **F8**, rồi mở hoặc chụm ngón trong một nhịp. Ứng dụng phát lệnh trực tiếp khi nhận ra chuyển động rõ của ngón tay. Màn hình chỉ hiện trạng thái tay, điều khiển và lệnh gần nhất. Các chỉ số nhận diện nằm trong log JSONL.

```powershell
$ipnConfig = "configs/ipn_hands_stream7.json"
.\run.bat --config $ipnConfig check
.\run.bat --config $ipnConfig run
```

Ứng dụng khởi động ở **Control OFF**. Trong chế độ nhận diện có cửa sổ, nhấn <kbd>F8</kbd> để bật hoặc tạm dừng điều khiển và <kbd>F9</kbd> để thoát toàn cục. Đưa trình chiếu hoặc trình duyệt lên trước để nhận lệnh.

- **← Vuốt trái** về slide trước · **Vuốt phải →** sang slide tiếp theo
- **↑ Vuốt lên** cuộn lên · **↓ Vuốt xuống** cuộn xuống

<details>
<summary>Ghi log JSONL cho một phiên thử IPN</summary>

```powershell
$ipnConfig = "configs/ipn_hands_candidate.json"
$logPath = "experiments/ipn_hands/realtime/p01_session01.jsonl"
.\run.bat --config $ipnConfig run --evaluation-log $logPath
```

Dùng tên tệp mới cho mỗi phiên. JSONL lưu dự đoán, trạng thái tracking và sự kiện điều khiển. [Nội dung log và quy trình thử](docs/evaluation/REALTIME_EVALUATION.md#ghi-telemetry-cho-buổi-thử)

</details>

<a name="luong-xu-ly"></a>

## Từ webcam đến thao tác

**Webcam → 21 điểm mốc → 44 đặc trưng mỗi khung → LSTM → GestureGate → phím hoặc cuộn trang.**

OpenCV đọc khung hình và MediaPipe xác định điểm mốc. Bộ đệm lấy mẫu ở 20 Hz trước khi đưa chuỗi vào LSTM. GestureGate xác nhận theo độ tin cậy, độ ổn định và thời gian chờ giữa các lệnh. [Sơ đồ cấu hình legacy](docs/media/pipeline.svg) · [Đặc tả tiền xử lý](docs/data/DATA_PREPROCESSING.md)

<a name="ket-qua"></a>

## Kết quả IPN HandS

Nghiên cứu dùng dữ liệu từ **50 người**, chia theo người thành **30 train / 7 validation / 13 test**. Ứng viên E4 dùng LSTM một tầng, kích thước ẩn 32 và chuỗi **20 × 44**. [Phân tích dữ liệu](docs/data/DATASET_ANALYSIS.md)

> **0,6933 Macro-F1 validation** cho ứng viên và **0,5941** cho baseline hidden size 64, trung bình trên ba seed của E4. [Kết quả huấn luyện](docs/research/TRAINING_RESULTS.md)

![Đường cong loss và Macro-F1 validation của ứng viên và baseline E4 qua ba seed](docs/media/ipn_hands/e4_learning_curves.png)

- **Test IPN HandS.** Macro-F1 **0,5846** trên các cửa sổ có đủ landmark để chấm, với độ bao phủ **58,63%**. Tập test đã được xem trong các vòng phát triển trước. [Đánh giá mô hình](docs/evaluation/MODEL_EVALUATION.md)
- **Webcam.** Ứng viên IPN còn chờ nghiệm thu với người tham gia mới. Báo cáo hiện có mô tả kết quả phát lại các clip validation. [Đánh giá theo thời gian](docs/evaluation/REALTIME_EVALUATION.md)

<details>
<summary><strong>Tái lập thí nghiệm E1–E4 và phát lại validation</strong></summary>

```powershell
.\run.bat --config configs/ipn_hands.json ipn-download --include-mphands
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage prepare
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e1
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e2
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e3
.\.venv\Scripts\python.exe scripts/run_ipn_experiments.py --stage e4
```

Ba ZIP nguồn được kiểm tra checksum trước khi tạo các split NPZ. E1 so sánh nguồn điểm mốc và biểu diễn chuyển động. E2 khảo sát số tầng LSTM. E3 khảo sát kích thước ẩn và độ dài chuỗi. E4 đối chiếu ứng viên và baseline trên validation qua ba seed. [Hướng dẫn dữ liệu](docs/data/DATASET_GUIDE.md) · [Kế hoạch E1–E4](docs/research/EXPERIMENT_PLAN.md)

```powershell
$ipnConfig = "configs/ipn_hands_candidate.json"
.\run.bat --config $ipnConfig dataset-check --split validation
$reportPath = "experiments/ipn_hands/runs/runtime_validation_tai_lap.json"
.\.venv\Scripts\python.exe scripts/evaluate_ipn_runtime_gate.py --output $reportPath
```

Chọn đường dẫn JSON mới cho mỗi lần phát lại.

</details>

<a name="kiem-thu"></a>
<a name="tai-lieu"></a>

## Kiểm thử và tài liệu

```powershell
.\run.bat test
```

- **Dự án.** [Mục lục tài liệu](docs/README.md) · [Cấu trúc mã nguồn và dữ liệu](docs/PROJECT_STRUCTURE.md)
- **Notebook.** [Thí nghiệm IPN HandS](notebooks/03_ipn_hands.ipynb) · [Phân tích dữ liệu](notebooks/04_ipn_dataset_analysis.ipynb) · [Notebook legacy](notebooks/hand_tracking.ipynb)
- **Báo cáo.** [Báo cáo nghiên cứu](docs/research/FINAL_RESEARCH_REPORT.md) · [Báo cáo kiểm thử](docs/evaluation/TEST_REPORT.md)

## Nguồn dữ liệu và trích dẫn

Nhãn và điểm mốc IPN HandS được phát hành theo **CC BY 4.0**. Khi sử dụng dữ liệu, trích dẫn cả hai công trình của Benitez-Garcia và cộng sự. [Nguồn dữ liệu và giấy phép](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md#license) · [IPN HandS, 2025](https://doi.org/10.3390/app15116321) · [IPN Hand](https://arxiv.org/abs/2005.02134)
