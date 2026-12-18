# Cấu trúc dự án Hand-Tracking

Cập nhật ngày 27/11/2026. Tài liệu ghi lại đợt sắp xếp dữ liệu IPN HandS và vị trí hiện tại của các hướng dẫn, kế hoạch và báo cáo. [Mục lục tài liệu](README.md) · [Kế hoạch chuyển đổi IPN HandS](project/MIGRATION_PLAN.md)

## Hiện trạng trước khi sắp xếp

- Ba ZIP IPN HandS và thông tin nguồn cùng nằm trong `data/external/ipn_hands/downloads/`. Bốn bộ NPZ và manifest nằm rải rác trong `data/ipn_hands/`, `data/ipn_hands_mphands/` và `data/ipn_hands_experiments/`.
- 250 clip tự thu dùng các thư mục `data/raw/`, `data/processed/`, `data/sessions/`, `data/removed/` và `data/manifest.csv`. Các đường dẫn cũ xuất hiện cả trong manifest, chỉ mục khôi phục và trường `source_clip` của NPZ.
- Checkpoint demo, checkpoint notebook và hai checkpoint GT có đường dẫn riêng dưới `models/`. Checkpoint nghiên cứu E1–E4 nằm cạnh metadata và báo cáo mỗi lượt dưới `outputs/`. Notebook và tài liệu thiết kế dùng chung thư mục `notebook/`.
- Mã nguồn đã có bố cục `src/hand_tracking/`; cấu hình, kịch bản thực nghiệm, kiểm thử và báo cáo đã có các thư mục riêng. Bộ kiểm thử chạy được 117/117 trước khi di chuyển.

## Cây thư mục sau khi sắp xếp

```text
hand-tracking/
├── README.md
├── pyproject.toml · requirements*.txt · run.bat · .gitignore
├── src/hand_tracking/                     # Package ứng dụng và nghiên cứu
├── scripts/                               # Phân tích, thực nghiệm, xuất hình, replay
├── configs/                               # Hồ sơ demo, IPN, notebook và kế hoạch E1–E4
├── tests/                                 # Bộ unittest
├── data/
│   ├── raw/ipn_hands/
│   │   ├── sources.json
│   │   ├── annotations/                  # ZIP annotation và provenance
│   │   └── landmarks/
│   │       ├── ground_truth/              # ZIP landmark GT
│   │       └── mediapipe_hands/           # ZIP dự đoán Hands và provenance
│   ├── processed/ipn_hands/
│   │   ├── ground_truth/len30/
│   │   └── mediapipe_hands/
│   │       ├── len20/
│   │       ├── len30/
│   │       └── len40/
│   ├── legacy/
│   │   ├── manifest.csv
│   │   ├── raw/                           # AVI theo split/nhãn
│   │   ├── processed/                     # NPZ theo split/nhãn
│   │   ├── sessions/                      # Hợp đồng từng phiên thu
│   │   └── removed/                       # Bản lưu có thể khôi phục
│   ├── archives/                         # Snapshot, checksum và model đã lưu trữ
│   └── models/
│       ├── checkpoints/
│       │   └── ipn_hands/
│       │       ├── baseline/gesture_lstm.pt
│       │       └── motion/gesture_lstm.pt
│       └── hand_landmarker/hand_landmarker.task
├── experiments/
│   ├── ipn_hands/
│   │   ├── baseline/
│   │   ├── motion/
│   │   ├── candidate/
│   │   └── runs/                          # E1, E2, E3H, E3T, E3TP, E4 và báo cáo chung
│   └── legacy/
│       ├── evaluation.json
│       └── notebook/
├── notebooks/
│   ├── 02_thi_nghiem_nguong.ipynb
│   ├── 03_ipn_hands.ipynb
│   ├── 04_ipn_dataset_analysis.ipynb
│   └── hand_tracking.ipynb
└── docs/
    ├── README.md                          # Mục lục và quy ước lưu tài liệu
    ├── PROJECT_STRUCTURE.md
    ├── project/                           # Lộ trình, tiến độ, nhật ký và thiết lập
    ├── data/                              # Dữ liệu IPN HandS và bộ thu legacy
    ├── research/                          # Kế hoạch, thử nghiệm, checkpoint và báo cáo
    ├── evaluation/                        # Đánh giá mô hình, webcam và kiểm thử
    ├── legacy_notebooks/                  # Thiết kế, quy trình và lời trình bày
    ├── media/                             # Hình và tư liệu dẫn trong báo cáo
    └── superpowers/plans/                 # Kế hoạch triển khai đã lưu
```

Các thư mục dữ liệu và kết quả cục bộ xuất hiện khi có tệp. Launcher tạo `experiments/ipn_hands/realtime/` khi ghi log nghiệm thu đầu tiên.

## Vai trò và quy ước

- Mỗi thư mục dưới `data/processed/ipn_hands/<nguồn>/len<N>/` chứa một `manifest.json` và ba NPZ `train`, `validation`, `test`. GT là landmark đã hiệu chỉnh. MediaPipe Hands là dự đoán do tác giả cung cấp. Annotation thời gian dùng chung từ archive phát hành. [Hướng dẫn dữ liệu](data/DATASET_GUIDE.md)
- `configs/ipn_hands_stream7.json` cấu hình mô hình chính cho menu và dòng lệnh. `configs/collection.json` phục vụ thu và quản lý clip tự ghi. `ipn_hands_baseline.json`, `ipn_hands.json` và `ipn_experiment_plan.json` phục vụ nghiên cứu dữ liệu IPN HandS.
- `data/models/checkpoints/` chứa checkpoint độc lập. Mỗi lượt E1–E4 giữ checkpoint, log, cấu hình và checksum cùng nhau dưới `experiments/ipn_hands/runs/` để kiểm tra lại hồ sơ. [Checkpoint](research/CHECKPOINTS.md) · [Kết quả thực nghiệm](research/EXPERIMENT_ARTIFACTS.md)
- `src/hand_tracking/` chứa bộ đọc dữ liệu, đặc trưng, mô hình, huấn luyện, đánh giá và ứng dụng. `scripts/` chứa các điểm vào của quy trình nghiên cứu, còn `notebooks/` chứa các notebook để phân tích và trình bày.
- Các manifest, NPZ, checkpoint, ZIP, báo cáo máy và log lịch sử giữ byte gốc. Khi cần đối chiếu một đường dẫn cũ trong artifact, dùng bản đồ dưới đây. Bộ đọc và công cụ thu/khôi phục legacy đọc được các đường dẫn đã lưu trước đây.
- Git bỏ qua ZIP/NPZ/AVI, manifest cục bộ, checkpoint, kết quả máy, archive, các bản notebook thực thi và cache. README, notebook nguồn, hình dùng trong tài liệu và các tệp `.gitkeep` của split legacy có thể được theo dõi.

## Các tệp và thư mục đã thay đổi

### Di chuyển dữ liệu và kết quả

- `data/external/ipn_hands/downloads/` → `data/raw/ipn_hands/`. ZIP annotation và provenance vào `annotations/`; ZIP GT vào `landmarks/ground_truth/`; ZIP Hands và provenance vào `landmarks/mediapipe_hands/`; `sources.json` nằm ở gốc IPN.
- `data/ipn_hands/` → `data/processed/ipn_hands/ground_truth/len30/`.
- `data/ipn_hands_mphands/` → `data/processed/ipn_hands/mediapipe_hands/len30/`.
- `data/ipn_hands_experiments/mediapipe_hands_len{20,40}/` → `data/processed/ipn_hands/mediapipe_hands/len{20,40}/`.
- `data/{raw,processed}/<split>/`, `data/sessions/`, `data/removed/` và `data/manifest.csv` → các vị trí tương ứng dưới `data/legacy/`. Sáu tệp `.gitkeep` đi cùng các split.
- `archives/` → `data/archives/`, gồm snapshot trước IPN HandS và hồ sơ các model launcher đã lưu trữ.
- `assets/hand_landmarker/` → `data/models/hand_landmarker/`, giữ model MediaPipe dùng cho webcam.
- `models/gesture_lstm.pt` và `models/notebook/` → `data/models/checkpoints/legacy/`. Checkpoint và thư mục motion dưới `models/ipn_hands/` → `data/models/checkpoints/ipn_hands/baseline/` và `data/models/checkpoints/ipn_hands/motion/`.
- Báo cáo baseline trực tiếp dưới `outputs/ipn_hands/` → `experiments/ipn_hands/baseline/`. `motion/` và `candidate/` giữ tên dưới `experiments/ipn_hands/`. `outputs/ipn_hands/experiments/` → `experiments/ipn_hands/runs/`.
- `outputs/evaluation.json` và `outputs/notebook/` → `experiments/legacy/`. Hướng dẫn kết quả hiện nằm trong [hồ sơ thực nghiệm](research/EXPERIMENT_ARTIFACTS.md).
- `notebook/` → `notebooks/`, gồm bốn notebook và ba tệp checkpoint tự động cục bộ. Sáu tài liệu theo giai đoạn và `speaker_notes.md` chuyển tiếp sang `docs/legacy_notebooks/`.

### Cập nhật đường dẫn sử dụng

- Đã cập nhật `.gitignore`, `run.bat` và `README.md` ở gốc dự án.
- Tám cấu hình JSON gồm `default`, `legacy`, `ipn_hands`, `ipn_hands_baseline`, `ipn_hands_candidate`, `ipn_hands_mphands`, `ipn_experiment_plan` và `notebook_threshold`.
- Các module `config.py`, `cli.py`, `dataset.py`, `dataset_cleanup.py`, `training.py`, `experiments.py`, `ipn_sources.py`, `ipn_hands.py` và `runtime_replay.py` dùng vị trí mới hoặc nhận diện tham chiếu cũ.
- Các kịch bản `evaluate_ipn_runtime_gate.py`, `ipn_dataset_analysis.py`, `ipn_experiment_report.py`, `plot_ipn_e4_curves.py` và `run_ipn_experiments.py` dùng cấu trúc mới.
- Các notebook `hand_tracking.ipynb`, `02_thi_nghiem_nguong.ipynb` và `04_ipn_dataset_analysis.ipynb` cập nhật nguồn đường dẫn và liên kết. `03_ipn_hands.ipynb` lấy đường dẫn từ cấu hình. Notebook tham khảo có thể đọc `reference/` ngay trong repo hoặc thư mục `reference/` cùng cấp với repo.
- Các kiểm thử `test_cli.py`, `test_dataset.py` và `test_evaluation.py` bao phủ đường dẫn mới và dữ liệu legacy đã di chuyển.
- Hướng dẫn dữ liệu, checkpoint, hồ sơ thực nghiệm và Hand Landmarker lần lượt nằm trong `docs/data/DATASET_GUIDE.md`, `docs/research/CHECKPOINTS.md`, `docs/research/EXPERIMENT_ARTIFACTS.md` và `docs/project/HAND_LANDMARKER.md`. Mẫu CSV ghi lượt thử webcam nằm cạnh protocol trong `docs/evaluation/`.

## Kết quả xác minh

- **Toàn vẹn.** SHA-256 trước và sau khớp cho 859 tệp với tổng dung lượng 1.740.231.989 byte. Phép đối chiếu bao gồm dữ liệu gốc và đã xử lý, checkpoint, báo cáo, log, snapshot và tư liệu. Đầu ra đã lưu của cả bốn notebook khớp.
- **Nguồn IPN.** Cả ba ZIP vượt kiểm tra CRC và khớp SHA-256 đã ghim. GT và MediaPipe Hands khớp checksum công bố. Annotation giữ checksum thực nhận bắt đầu bằng `520dfbf3`, khác checksum công bố bắt đầu bằng `4686a2eb`. [Chi tiết checksum](data/DATASET_ANALYSIS.md#nguồn-và-tính-toàn-vẹn)
- **Bộ đọc.** Nạp được cả 15 split. Số mẫu train / validation / test lần lượt là GT 30 bước 9.338 / 2.020 / 4.390, MediaPipe Hands 20 bước 9.297 / 1.817 / 4.669, 30 bước 5.888 / 1.070 / 3.058, 40 bước 4.055 / 742 / 2.213 và legacy 150 / 50 / 50. Chạy thử khôi phục ở chế độ xem trước nhận diện đủ 24 clip trong ba bản lưu legacy.
- **Ứng dụng và thực nghiệm.** `run.bat test` đạt 118/118. `run.bat check` với cấu hình ứng viên tìm thấy checkpoint và model MediaPipe. Năm checkpoint hiện có nạp và suy luận CPU được. 32 lượt IPN và một lượt notebook legacy đọc lại được với checksum theo hồ sơ.
- **Notebook và Git.** Đã kiểm tra import, đường dẫn và các cell đọc dữ liệu liên quan của bốn notebook từ thư mục `notebooks/`. `git check-ignore` xác nhận các mẫu dữ liệu, checkpoint, đầu ra và cache được loại trừ.
- **Phạm vi xác minh.** Các kiểm tra đọc dữ liệu có sẵn và chạy suy luận. Cấu hình MediaPipe Hands 30 bước có dữ liệu split, checkpoint độc lập của cấu hình này chưa có từ trước. Nghiệm thu webcam thực địa vẫn thuộc giai đoạn riêng trong kế hoạch.
