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
  <a href="#luong-xu-ly">Kiến trúc</a> ·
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

Cần **Git**, **PowerShell** và **Python 3.11**. Gói Python hỗ trợ 3.11–3.12. Cần webcam để mở preview hoặc nhận diện. Chạy các lệnh dưới đây trong PowerShell, bắt đầu từ thư mục làm việc trên ổ D.

### 1. Clone và cài phụ thuộc

```powershell
git clone https://github.com/trinhvietmyx/hand-tracking.git
cd hand-tracking

$projectRoot = (Get-Location).Path
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = Join-Path $projectRoot '.cache\matplotlib'
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null

if (-not (Test-Path -LiteralPath '.\.venv')) {
    py -3.11 -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install -e ".[app,research]"
```

Nếu cần chạy notebook, dùng `.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"` để cài JupyterLab, kernel và widget vào cùng môi trường. [Khai báo phụ thuộc](pyproject.toml) · [Hướng dẫn đọc notebook](docs/README.md#notebook)

### 2. Xem trước camera

Với bản clone mới, tải mô hình MediaPipe vào `data/models/hand_landmarker/`. Nếu `data/models/hand_landmarker/hand_landmarker.task` đã có, chạy trực tiếp lệnh `preview` ở cuối khối.

```powershell
$modelDir = Join-Path (Get-Location).Path 'data\models\hand_landmarker'
$modelUrl = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
$taskPath = Join-Path $modelDir 'hand_landmarker.task'
if (-not (Test-Path -LiteralPath $taskPath -PathType Leaf)) {
    Invoke-WebRequest -Uri $modelUrl -OutFile $taskPath
}
.\run.bat preview
```

Đưa một bàn tay vào khung hình để xem các điểm mốc. `preview` chỉ cần tệp MediaPipe `.task`. Nhấn <kbd>Q</kbd>, <kbd>Esc</kbd> hoặc đóng cửa sổ để thoát. [Nguồn và SHA-256 của mô hình](docs/project/HAND_LANDMARKER.md)

<a name="su-dung"></a>

## Nhận diện và điều khiển

Chạy `.\run.bat` để mở menu. Mục **1** nhận diện cử chỉ và ghi log JSONL, mục **2** xem trước camera, mục **3** chạy kiểm thử. Menu và CLI mặc định dùng [cấu hình IPN HandS 7 lớp](configs/ipn_hands_stream7.json).

Chế độ `run` cần tệp `.task`, checkpoint LSTM tại `checkpoint_path` và `manifest.json` trong `processed_dir`. Dùng checkpoint đi cùng manifest đã tạo khi huấn luyện vì loader kiểm tra SHA-256 của manifest. Với cấu hình mặc định, hai tệp này nằm ở `candidate/model.pt` và `processed/manifest.json` dưới `experiments/local-artifacts/ipn-hands-stream7/`. [Vị trí và cách chọn checkpoint](docs/research/CHECKPOINTS.md)

Nếu máy dùng đường dẫn khác, sao chép preset thành `configs/ipn_hands.local.json`, chỉnh các đường dẫn rồi truyền tệp đó qua `--config`.

<details>
<summary>Tạo checkpoint nếu máy chưa có</summary>

```powershell
$ipnConfig = 'configs/ipn_hands_stream7.json'
.\run.bat --config $ipnConfig ipn-download --include-mphands
.\run.bat --config $ipnConfig ipn-prepare
.\.venv\Scripts\python.exe scripts/train_ipn_zoom.py --config $ipnConfig
```

`ipn-prepare` cần `processed_dir` mới. Nếu đã có dữ liệu đúng giao thức, dùng lại thư mục đó. Script train cần `output_dir` mới, chọn checkpoint trên validation và lưu vào `checkpoint_path`. [Dữ liệu đầu vào](docs/data/DATASET_GUIDE.md)

</details>

```powershell
$ipnConfig = 'configs/ipn_hands_stream7.json'
.\run.bat --config $ipnConfig check
.\run.bat --config $ipnConfig run
```

`check` đọc cấu hình và báo tình trạng của các tệp model mà không mở camera. `run` khởi động ở **Control OFF**. Nhấn <kbd>F8</kbd> để bật hoặc tạm dừng điều khiển, <kbd>F9</kbd> để thoát. Đưa ứng dụng cần điều khiển lên trước để nhận lệnh.

| Cử chỉ | Thao tác |
|---|---|
| Vuốt trái hoặc phải | Về slide trước hoặc sang slide tiếp theo |
| Vuốt lên hoặc xuống | Cuộn theo hướng vuốt |
| Mở hoặc chụm ngón | Tăng hoặc giảm âm lượng hệ thống |

Mở hoặc chụm ngón trong một nhịp để phát lệnh âm lượng. [Quy trình thử webcam 7 lớp](docs/evaluation/IPN7_WEBCAM_PILOT.md)

<details>
<summary>Ghi log JSONL cho một phiên thử IPN</summary>

```powershell
$ipnConfig = "configs/ipn_hands_stream7.json"
$logPath = "experiments/ipn_hands/realtime/p01_session01.jsonl"
.\run.bat --config $ipnConfig run --evaluation-log $logPath
```

Dùng tên tệp mới cho mỗi phiên. JSONL lưu dự đoán, trạng thái tracking và sự kiện điều khiển. [Nội dung log và quy trình thử](docs/evaluation/REALTIME_EVALUATION.md#protocol-cần-chạy)

</details>

<a name="luong-xu-ly"></a>

## Kiến trúc

![Từ webcam qua LSTM bảy lớp đến lệnh Windows](docs/media/pipeline.svg)

Cấu hình webcam mặc định dùng cửa sổ **20 × 44**. `GestureGate` quyết định thời điểm xác nhận dựa trên dự đoán, tín hiệu chuyển động, độ ổn định và thời gian chờ giữa các lệnh.

- **Một điểm vào.** `run.bat`, `python -m hand_tracking` và lệnh cài đặt `hand-tracking` dùng cùng `cli.main()` cho các lệnh ứng dụng. CLI chỉ nạp dependency camera và mô hình khi lệnh cần chúng. [CLI](src/hand_tracking/cli.py)
- **Tách hiển thị khỏi điều phối.** `app.py` quản lý vòng webcam và suy luận. `preview.py` vẽ khung hình và đọc phím cho cả preview và công cụ thu clip. `control.py` giữ quy tắc xác nhận và gửi thao tác hệ điều hành. [Runtime](src/hand_tracking/app.py) · [Preview](src/hand_tracking/preview.py) · [Điều khiển](src/hand_tracking/control.py)
- **Dùng chung phần tính chuyển động.** Webcam và replay chia sẻ đặc trưng và tín hiệu từ cửa sổ dự đoán. Mỗi luồng giữ cách xử lý mất dấu tay, điều kiện aperture và thứ tự cập nhật gate của mình. Log JSONL lưu sự kiện và số liệu, không lưu ảnh hay video. [Đặc trưng](src/hand_tracking/features.py) · [Replay](src/hand_tracking/runtime_replay.py)
- **Giữ khả năng tái lập.** Preset JSON chọn nguồn dữ liệu và mô hình. Checkpoint giữ hợp đồng đặc trưng, thứ tự nhãn và fingerprint manifest. Các thí nghiệm IPN chia dữ liệu theo người và chọn mô hình trên validation. [Tiền xử lý](docs/data/DATA_PREPROCESSING.md) · [Quyết định nghiên cứu](docs/project/DECISION_LOG.md)

## Cấu trúc thư mục

```text
src/hand_tracking/   Mã ứng dụng, dữ liệu, mô hình và đánh giá
configs/             Preset webcam, thu clip và kế hoạch thực nghiệm
scripts/             Điểm vào huấn luyện, replay và xuất báo cáo
tests/               Kiểm thử unittest và fixture mô phỏng
notebooks/           Phân tích và trình bày thực nghiệm
docs/                Hướng dẫn, quyết định kỹ thuật và hồ sơ nghiên cứu
data/                Dữ liệu, checkpoint và model MediaPipe cục bộ
experiments/         Kết quả chạy, log JSONL và các tệp Stream7 trong local-artifacts/
```

Mô hình và dữ liệu chạy thực tế được giữ cục bộ. Xem [sơ đồ dữ liệu đầy đủ](docs/PROJECT_STRUCTURE.md) và [quy ước phát triển](CLAUDE.md).

<a name="ket-qua"></a>

## Kết quả IPN HandS Stream7

Mô hình phân loại **7 lớp** gồm nền, bốn hướng vuốt và hai động tác mở hoặc chụm ngón. IPN HandS có 50 người, chia thành 30 người huấn luyện, 7 người xác thực và 13 người kiểm thử.

| Checkpoint seed 42, epoch 19 | Validation | Test |
|---|---:|---:|
| Số người | 7 | 13 |
| Cửa sổ đủ điều kiện | 1.756/4.171 (42,10%) | 4.571/7.873 (58,06%) |
| Dự đoán đúng | 1.622/1.756 | 4.153/4.571 |
| Accuracy | 92,37% | 90,86% |
| Macro-precision | 0,5402 | 0,4130 |
| Macro-recall | 0,9462 | 0,8370 |
| Macro-F1 | 0,6666 | **0,5240** |

**Ứng viên E5 α=0** đạt Macro-F1 validation trung bình 0,8455 qua ba seed. Checkpoint seed 2026, epoch 10 đạt Macro-F1 test 0,7230 so với 0,5240 của baseline. Webcam vẫn dùng baseline. [So sánh E5, E6 và E7](docs/research/STREAM7_E5_E7.md)

[Replay validation](docs/evaluation/STREAM7_E5_SEQUENCE.md) trên 175 lượt cho F1 sự kiện 65,48% với baseline và 70,42% với E5 sau khi bổ sung nhận diện chuỗi. E5 đúng 100 lượt, gồm 13/28 lượt vuốt trái và 4/6 cặp Zoom đúng thứ tự. Có 7 lần nhầm nền so với 13 của baseline. Giữ baseline làm mặc định trong khi chờ thử webcam độc lập.

Nền chiếm 4.351/4.571 cửa sổ test. Macro-F1 trung bình ba seed trên validation là 0,6376. Kết quả phân loại chưa thể hiện tỷ lệ phát lệnh đúng trên webcam. [Chỉ số từng lớp](docs/evaluation/MODEL_EVALUATION.md) · [Thử webcam](docs/evaluation/IPN7_WEBCAM_PILOT.md)

<details>
<summary>Kiểm tra dữ liệu và phát lại validation Stream7</summary>

```powershell
$ipnConfig = "configs/ipn_hands_stream7.json"
.\run.bat --config $ipnConfig dataset-check --split validation
$reportPath = "experiments/local-artifacts/ipn-hands-stream7/runtime_validation_tai_lap.json"
.\.venv\Scripts\python.exe scripts/evaluate_ipn_runtime_gate.py --config $ipnConfig --thresholds 0.99 --output $reportPath
```

Chọn đường dẫn JSON mới cho mỗi lần phát lại mô hình chính.

</details>

<a name="kiem-thu"></a>
<a name="tai-lieu"></a>

## Kiểm thử và tài liệu

```powershell
.\run.bat test
```

- **Dự án.** [Mục lục tài liệu](docs/README.md) · [Cấu trúc mã nguồn và dữ liệu](docs/PROJECT_STRUCTURE.md)
- **Notebook.** [Mục đích và thứ tự đọc notebook](docs/README.md#notebook)
- **Báo cáo.** [Báo cáo nghiên cứu](docs/research/FINAL_RESEARCH_REPORT.md) · [Báo cáo kiểm thử](docs/evaluation/TEST_REPORT.md)

## Nguồn dữ liệu và trích dẫn

Nhãn và điểm mốc IPN HandS được phát hành theo **CC BY 4.0**. Khi sử dụng dữ liệu, trích dẫn cả hai công trình của Benitez-Garcia và cộng sự. [Nguồn dữ liệu và giấy phép](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md#license) · [IPN HandS, 2025](https://doi.org/10.3390/app15116321) · [IPN Hand](https://arxiv.org/abs/2005.02134)
