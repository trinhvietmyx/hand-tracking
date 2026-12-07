# Chuyển đổi nghiên cứu sang IPN HandS

Ngày thực hiện 26/11/2026.

Đã tích hợp dữ liệu chính thức, tạo tập theo người, huấn luyện hai thí nghiệm và đánh giá trên người chưa xuất hiện trong train/validation. Phần thay thế checkpoint cho demo webcam cần nghiệm thu tiếp. Cấu hình mặc định tiếp tục dùng checkpoint cũ để bảo toàn chức năng đang chạy. Cấu hình nghiên cứu mới là `configs/ipn_hands.json`.

**1. Nguồn nghiên cứu và dữ liệu**

Phân tích archive nguồn, hash, phân bố lớp, coverage GT/MediaPipe và quy trình tái lập được trình bày riêng trong [DATASET_ANALYSIS.md](../data/DATASET_ANALYSIS.md) và [notebook phân tích](../../notebooks/04_ipn_dataset_analysis.ipynb).

Hợp đồng kỹ thuật đang dùng cho split, feature 44 chiều, lấy mẫu, missing landmarks, mirror và augmentation được ghi trong [DATA_PREPROCESSING.md](../data/DATA_PREPROCESSING.md).

Bài tham chiếu là “IPN HandS — Efficient Annotation Tool and Dataset for Skeleton-Based Hand Gesture Recognition”, Applied Sciences 2025, 15(11), 6321, DOI 10.3390/app15116321. Tác giả dùng bản mở rộng IPN Hand với skeleton 2D hiệu chỉnh và nhãn thời gian mới. Mô hình bài báo có ba tầng LSTM, mỗi tầng 256 nút, 14 lớp cử chỉ và loại nền khỏi thí nghiệm phân loại. [Bài báo](https://doi.org/10.3390/app15116321)

Bản phát hành IPN HandS tháng 10/2026 cung cấp GT JSON và annotation mới cho 200 video, 50 người, 14 cử chỉ cộng NOG. Nguồn RGB có kích thước 640×480 và nhịp 30 FPS. Skeleton có 21 điểm, x/y chuẩn hóa theo kích thước ảnh. Z và các điểm thân người mang tính phụ trợ nên pipeline dùng x/y bàn tay. [Nguồn phát hành](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md)

IPN Hand gốc có 28 bối cảnh với biến đổi ánh sáng, phông nền, khoảng cách camera và chuyển động tự nhiên. Tính đa dạng cao hơn bộ tự thu một người. Phân chia gốc gồm 37 người train và 13 người test. [Bài IPN Hand](https://arxiv.org/html/2005.02134)

Hai gói được tải trực tiếp từ Google Drive được liên kết trong kho tác giả. Dự án dùng skeleton GT, tránh phải chạy lại MediaPipe trên 200 video. Annotation và skeleton được cấp CC BY 4.0. Khi chia sẻ dữ liệu dẫn xuất, cần ghi công tác giả, dẫn giấy phép và mô tả các phép biến đổi. [Giấy phép](https://creativecommons.org/licenses/by/4.0/)

- GT ZIP nhận được SHA-256 `493bf53638d5b1477e28f05c41884f0cabdcb7b84f20d68f3d5d94e0b46fad4d`, khớp README.
- Annotation ZIP từ đúng URL chính thức nhận được SHA-256 `520dfbf3d52ecab6535d8841bba55e94d6b512596ed1cff4505d2c1345bcbaec`.
- README công bố annotation SHA-256 `4686a2ebf70a6036166c261bc6992d050cfba08c3b18edcdd460b3fa9f30ec71`. Hai lần tải trả cùng tệp nhưng khác checksum công bố. ZIP vượt kiểm tra CRC. Đây là sai khác nguồn còn mở, chưa xác định nguyên nhân.
- Mã tải pin đúng phiên bản thực nhận, đồng thời lưu cả checksum công bố và checksum thực nhận. Gói khác checksum bị từ chối.
- Tệp thực nhận chứa 7763 đoạn và 801,476 frame. Bảng bài báo ghi 7.770 đoạn và 801.456 frame. Báo cáo dùng số đếm thực nhận và giữ ghi chú khác phiên bản.

**2. Phạm vi và ánh xạ**

Đề tài tiếp tục là nhận diện bốn hướng và điều khiển slide/cuộn trang bằng một tay. Các lớp của IPN được thích nghi thành năm lớp đầu ra.

- TLT, ID 7 → SWIPE_LEFT trên ảnh gương.
- TRT, ID 8 → SWIPE_RIGHT trên ảnh gương.
- TUP, ID 5 → SWIPE_UP.
- TDN, ID 6 → SWIPE_DOWN.
- NOG và mười cử chỉ ngoài bốn lệnh → BACKGROUND.

Tên source ID/code vẫn được giữ trong từng dòng manifest. Với ảnh không gương, ánh xạ hai hướng ngang được đổi tương ứng. Các video train đầu tiên đã được kiểm tra quỹ đạo cổ tay để đối chiếu quy ước hướng.

“Throw” trong nguồn có tư thế và ranh giới động tác khác thao tác vuốt bàn tay mở của bộ cũ. Nhóm BACKGROUND cũng bao gồm các động tác có chủ ý ngoài phạm vi điều khiển. Vì thế, đây là thí nghiệm năm lớp dành cho ứng dụng, với tiêu chí riêng. Chỉ số bài báo 14 lớp và kết quả bộ cũ cần được trình bày kèm giao thức của từng bên.

**3. Pipeline đã triển khai**

- `ipn_sources.py` tải nguồn chính thức, kiểm tra checksum và ghi nguồn CC BY 4.0.
- `ipn_hands.py` đọc ZIP trực tiếp, xác minh taxonomy và timeline, chọn tay hoạt động theo tên video, chuyển hệ tọa độ và gọi lại `extract_features()`.
- Annotation dùng chỉ số frame bắt đầu từ 1, bao gồm cả frame đầu và cuối. Timeline mới được kiểm tra liên tục đến đúng frame count.
- Khung hình 320×240 và `Annot_List.txt` của IPN Hand cũ dùng timeline khác. Pipeline lấy toàn bộ ranh giới từ gói IPN HandS.
- Đặc trưng giữ 42 tọa độ cục bộ và hai tọa độ cổ tay. Một cửa sổ kéo dài 1,45 giây, lấy 30 mốc ở 20 Hz và kết thúc tại ranh giới cử chỉ.
- Cửa sổ nền được lấy trong các đoạn ngoài bốn hướng. Cửa sổ có hướng khác xen vào được bỏ để tránh nhãn mâu thuẫn.
- Các khoảng mất dấu tối đa 100 ms có đủ hai đầu mới được nội suy. Cửa sổ thiếu dữ liệu, thiếu tay hoạt động hoặc có nhãn tay hoạt động trùng bị loại.
- Chọn tay theo thành phần R/L trong ID video. Các điểm của tay khác không được ghép xen vào cùng chuỗi.
- Giữ nguyên LSTM một tầng, hidden size 64, 28.485 tham số và 5 logits.
- Mọi model load kiểm tra source, cấu hình, taxonomy và fingerprint manifest. Checkpoint legacy được đọc theo hợp đồng cũ.
- Train/evaluate IPN dùng NPZ và manifest riêng. Thư viện camera chỉ cần khi thu hoặc chạy webcam.

**4. Phân chia và chống rò rỉ dữ liệu**

Nhóm người được gán trước khi tạo cửa sổ. ID người là hai thành phần đầu của tên video, phù hợp với 50 nhóm và phân chia chính thức. Giữ 52 video của 13 người test. Từ 37 người train của nguồn, chọn 7 người validation bằng seed 42.

- train gồm 30 người, 9,338 cửa sổ. Theo thứ tự BACKGROUND/LEFT/RIGHT/UP/DOWN, số mẫu là 8968/91/87/96/96.
- validation gồm 7 người, 2,020 cửa sổ. Theo thứ tự BACKGROUND/LEFT/RIGHT/UP/DOWN, số mẫu là 1948/19/22/17/14.
- test gồm 13 người, 4,390 cửa sổ. Theo thứ tự BACKGROUND/LEFT/RIGHT/UP/DOWN, số mẫu là 4208/44/46/46/46.

Ba tập người có giao rỗng. Các video, cửa sổ chồng lấp và phép phản chiếu của cùng một người ở cùng split. Các lượt phản chiếu chỉ xuất hiện trong train. Số cửa sổ không tương đương số người hay số quan sát độc lập.

Trong các đoạn hướng được gán nhãn ở nguồn, pipeline giữ 370/473 đoạn train, 72/112 đoạn validation và 182/208 đoạn test. Vì vậy 26 đoạn hướng test chưa có cửa sổ hợp lệ để phân loại theo giao thức này. Các chỉ số chính được tính trên cửa sổ giữ lại.

Danh sách đầy đủ các video và người có trong `data/processed/ipn_hands/ground_truth/len30/manifest.json`. Từng tệp NPZ có SHA-256 để phát hiện thay đổi. Checkpoint chứa fingerprint manifest đã dùng lúc huấn luyện.

Các ứng viên bị loại được ghi nguyên số theo split và lý do.

- test:missing_hand_or_short_context gồm 1,252 cửa sổ.
- test:other_direction gồm 79 cửa sổ.
- train:missing_hand_or_short_context gồm 3,244 cửa sổ.
- train:other_direction gồm 207 cửa sổ.
- validation:missing_hand_or_short_context gồm 923 cửa sổ.
- validation:other_direction gồm 75 cửa sổ.

**5. Huấn luyện và kết quả thật**

Đã chạy hai lượt, mỗi lượt 30 epoch, CPU hai luồng, seed 42, batch size 64, Adam và learning rate 0,001. Mất cân bằng lớp được xử lý bằng trọng số CE tính riêng từ train. Checkpoint được chọn theo validation loss có trọng số thấp nhất.

Baseline giữ nguyên đầu vào tuyệt đối. Nó đạt accuracy 92.94%, Macro-F1 65.05% trên test IPN, nhưng chỉ đúng 1/50 clip cũ trong kiểm tra chuyển miền riêng.

Biến thể motion đưa cổ tay về vị trí tương đối của frame đầu trong mỗi chuỗi, giữ nguyên quỹ đạo. Train được bổ sung bản phản chiếu của chính skeleton thật, cùng đổi nhãn LEFT/RIGHT. Các đầu vào gốc được giữ trong tệp NPZ. Phép chuẩn hóa nằm trong `GestureLSTM.forward()`, nên train, evaluate và webcam cùng áp dụng một phép tính. Số lớp LSTM và số tham số học đều giữ nguyên.

Checkpoint motion được chọn ở epoch 21. Có 9,338 cửa sổ gốc và 18,676 cửa sổ train sau phản chiếu. Thời gian lượt motion là 76.4 giây.

- Accuracy test đạt 95.03%, đúng 4172/4390.
- Macro-Precision đạt 56.78%.
- Macro-Recall đạt 98.10%.
- Macro-F1 đạt 69.56%.
- Trong 182 cửa sổ cử chỉ hướng, đúng 180. Đây là chỉ số có điều kiện trên các cửa sổ hướng hợp lệ.
- Trong 4.208 cửa sổ nền, có 216 cửa sổ bị argmax thành hướng. Đây là dự đoán trước ngưỡng confidence và GestureGate. Số này cần được phân biệt với số lệnh OS phát nhầm trong một luồng webcam.

- BACKGROUND có support 4208, precision 99.95%, recall 94.87%, F1 97.34%.
- SWIPE_LEFT có support 44, precision 43.56%, recall 100.00%, F1 60.69%.
- SWIPE_RIGHT có support 46, precision 41.82%, recall 100.00%, F1 58.97%.
- SWIPE_UP có support 46, precision 43.14%, recall 95.65%, F1 59.46%.
- SWIPE_DOWN có support 46, precision 55.42%, recall 100.00%, F1 71.32%.

Ma trận nhầm lẫn có hàng là nhãn thật và cột là nhãn dự đoán, theo BACKGROUND, LEFT, RIGHT, UP, DOWN.

```text
 3992    57    64    58    37
    0    44     0     0     0
    0     0    46     0     0
    2     0     0    44     0
    0     0     0     0    46
```

Hình xuất bản nằm tại `experiments/ipn_hands/motion/confusion_matrix.png` và `training_curve.png`. Báo cáo JSON có chỉ số riêng cho toàn bộ 13 người test.

Cả hai thí nghiệm và thứ tự khám phá được giữ lại. Biến thể chuẩn hóa được thêm sau khi quan sát lỗi chuyển miền và phân bố train. Tập test IPN đã được đánh giá ở cả hai thí nghiệm. Đây là đánh giá phát triển có công bố đầy đủ, cần một đợt xác nhận độc lập khi chốt tuyên bố hiệu năng cuối.

**6. Tương thích và giới hạn triển khai**

Kết quả chuyển miền của biến thể motion trên 50 clip test tự thu là 10/50, tương ứng 20%. Cả 10 clip đúng đều thuộc BACKGROUND. Những clip này giữ nhãn cho toàn động tác, trong khi giao thức IPN tạo cửa sổ kết thúc tại biên động tác. Sự khác nhau về canh thời gian, tư thế tay và nguồn landmark cần được xem xét khi diễn giải.

Vì bằng chứng chuyển miền còn yếu, cấu hình mặc định và menu chạy demo tiếp tục dùng checkpoint legacy. Nghiên cứu IPN dùng cấu hình riêng. Đây là phần chuyển đổi chưa được nghiệm thu cho thay thế vận hành webcam. Có thể chạy `--config configs/ipn_hands.json run` để kiểm tra có giám sát, bắt đầu Control OFF.

Offline dùng GT đã hiệu chỉnh, còn webcam dùng MediaPipe. Các video thiếu tay đã bị lọc, và một số frame nguồn có hai tay trong khi runtime yêu cầu đúng một tay. Các khác biệt này có thể ảnh hưởng đến độ chính xác ngoài thực tế.

Bốn lệnh cũ và F8/F9 được giữ ở adapter hiện có. Kết quả 37/40 lượt và kiểm thử nền cũ tiếp tục được gắn với checkpoint cũ. Cần đo lại 40 lượt, nền năm phút, tốc độ và độ trễ cho checkpoint mới để nghiệm thu vận hành.

**7. Cấu trúc và bảo toàn**

- `archives/before-ipn-hands-2026-11-26/legacy-project.zip` giữ 663 tệp cũ, gồm mã, cấu hình, notebook, dữ liệu, checkpoint và kết quả.
- `archives/before-ipn-hands-2026-11-26/sha256.json` ghi SHA-256 từng tệp.
- `data/raw/ipn_hands/` giữ ba ZIP chính thức trong `annotations/`, `landmarks/ground_truth/` và `landmarks/mediapipe_hands/`.
- `data/processed/ipn_hands/ground_truth/len30/` giữ manifest và ba NPZ dùng chung cho hai thí nghiệm.
- `models/checkpoints/ipn_hands/baseline/gesture_lstm.pt` và `experiments/ipn_hands/baseline/` giữ baseline.
- `models/checkpoints/ipn_hands/motion/gesture_lstm.pt` và `experiments/ipn_hands/motion/` giữ biến thể motion.
- `configs/legacy.json` giữ cấu hình bộ tự thu. Các notebook cũ được gắn rõ với cấu hình này.
- `notebooks/03_ipn_hands.ipynb` đọc dữ liệu và báo cáo thật của nghiên cứu mới.

**8. Tái lập**

Chạy từ thư mục gốc hand-tracking. Môi trường đang dùng Python 3.11, NumPy 2.4.6 và PyTorch 2.15.0+cpu. Metadata package đầy đủ được lưu trong kết quả.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
.\run.bat --config configs/ipn_hands.json ipn-download
.\run.bat --config configs/ipn_hands.json ipn-prepare --validation-subjects 7 --seed 42
.\run.bat --config configs/ipn_hands.json dataset-check --split train
.\run.bat --config configs/ipn_hands.json dataset-check --split validation
.\run.bat --config configs/ipn_hands.json dataset-check --split test
.\run.bat --config configs/ipn_hands.json train --epochs 30 --batch-size 64 --seed 42 --threads 2
.\run.bat --config configs/ipn_hands.json evaluate
.\.venv\Scripts\python.exe scripts/ipn_experiment_report.py
.\run.bat test
```

`ipn-prepare` từ chối ghi đè tập đã chuẩn bị. Khi thử giao thức khác, đặt processed_dir mới trong một bản cấu hình riêng. Các ZIP hiện có được kiểm tra checksum và dùng lại. Lệnh train và evaluate cập nhật checkpoint/báo cáo trong output_dir đã chọn, nên cần dùng cấu hình với thư mục riêng khi mở thí nghiệm mới.

Thêm `--legacy-transfer` cho script báo cáo khi có các clip cũ để tái lập phép kiểm tra chuyển miền. Pipeline huấn luyện và đánh giá IPN vận hành độc lập với dữ liệu tự thu.

**9. Checklist nghiệm thu**

- [x] Xác định đúng IPN HandS và nguồn phát hành của tác giả.
- [x] Ghi điều kiện CC BY 4.0 và trích dẫn hai công trình.
- [x] Tải GT, xác minh checksum GT và pin annotation thực nhận.
- [x] Phát hiện và công bố sai khác checksum cùng số lượng so với bài báo.
- [x] Kiểm tra frame timeline mới, taxonomy và mã nguồn dữ liệu.
- [x] Chia theo 30/7/13 người với giao rỗng.
- [x] Giữ kiến trúc LSTM một tầng 64 nút và năm hành động.
- [x] Huấn luyện thật, lưu lịch sử và fingerprint dữ liệu/checkpoint.
- [x] Đánh giá Accuracy, Precision, Recall, F1 và Confusion Matrix trên 13 người mới.
- [x] Bảo toàn dữ liệu/checkpoint/kết quả legacy và cấu hình demo.
- [x] Kiểm thử hồi quy và các trường hợp sai dữ liệu.
- [ ] Làm rõ nguyên nhân annotation ZIP khác checksum công bố với tác giả.
- [ ] Xác nhận hiệu năng chuyển miền trên thao tác vuốt mở tay và MediaPipe webcam.
- [ ] Đo lại 40 lượt, nền năm phút, tốc độ và độ trễ với checkpoint IPN.
- [ ] Chuyển cấu hình demo mặc định sang IPN sau khi nghiệm thu vận hành.

**10. Tài liệu tham khảo**

Benitez-Garcia, G., Olivares-Mercado, J., Sanchez-Perez, G., Takahashi, H. (2025). IPN HandS — Efficient Annotation Tool and Dataset for Skeleton-Based Hand Gesture Recognition. Applied Sciences, 15(11), 6321. DOI 10.3390/app15116321.

Benitez-Garcia, G., Olivares-Mercado, J., Sanchez-Perez, G., Yanai, K. (2021). IPN Hand — A Video Dataset and Benchmark for Real-Time Continuous Hand Gesture Recognition. ICPR 2020, 4340–4347. [Nguồn bài gốc](https://arxiv.org/abs/2005.02134)

[Nguồn tải và schema chính thức](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md)
