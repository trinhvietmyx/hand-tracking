# Tiền xử lý và hợp đồng dữ liệu IPN HandS

Cập nhật: 26/11/2026. Tài liệu mô tả pipeline đang được dùng bởi configs/ipn_hands.json; nó không thay đổi giao thức đã tạo các checkpoint hiện tại. Phân tích thống kê nguồn nằm trong [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md).

## 1. Đầu vào và phiên bản

Pipeline đọc annotation và landmarks GT của IPN HandS, không đọc RGB hay annotation IPN Hand đời cũ. Mã dùng timeline HandS: 640×480, 30 FPS, frame đánh số từ 1, segment đầu/cuối đều inclusive. Trước khi sinh tập, ipn-prepare xác minh checksum hai ZIP nguồn, taxonomy 15 lớp, danh sách 148/52 video, frame count và split.

Ở lần phân tích 26/11/2026, annotation ZIP pin có hash thực nhận khác hash công bố trong README tác giả; GT hash khớp. Sai khác và số đếm 7.763 đoạn / 801.476 frame được ghi trong report; không tự đổi archive. Ba thư mục dữ liệu và NPZ đã xử lý bị .gitignore loại khỏi Git. [Vị trí dữ liệu cục bộ](DATASET_GUIDE.md)

`configs/ipn_hands.json` giữ giao thức GT làm baseline. Cấu hình nghiên cứu `configs/ipn_hands_mphands.json` dùng manifest, `processed_dir`, checkpoint và output riêng cho MPHands. E1/E4 đã chọn MPHands cho ứng viên 5 lớp. Xem cấu hình webcam hiện hành trong [hướng dẫn checkpoint](../research/CHECKPOINTS.md).

## 2. Chia nhóm trước khi tạo cửa sổ

Mỗi video được gán theo ID người trước khi parse thành mẫu: 30 người train, 7 validation, 13 test. 148 video ở split train chính thức của tác giả được chia tiếp thành train/validation; 52 video test giữ nguyên. Không một người nào nằm ở hai tập. Sau đó từng timeline mới được quét để sinh cửa sổ trong chính split của video.

Manifest gồm video/người, split, mã lớp nguồn và lớp ứng dụng, ranh giới segment, frame cuối cửa sổ, chỉ số NPZ, hợp đồng feature và hash từng NPZ. Loader kiểm tra ID duy nhất, tính nhất quán subject/split/label, thứ tự chỉ số, shape, dtype, giá trị hữu hạn và checksum artifact. ipn-prepare từ chối ghi vào processed_dir đã có; giao thức mới cần thư mục/cấu hình mới.

## 3. Landmark và đặc trưng 44 chiều

Mỗi frame chọn đúng một bàn tay có handedness bằng token R/L trong ID video. Không chọn tùy tiện nếu thiếu tay hoặc có hơn một tay cùng handedness. X/y chuẩn hóa của 21 điểm được đổi sang pixel với kích thước 640×480. Khi config bật gương, x được đổi thành 1−x trước khi trích đặc trưng.

Một hàm extract_features() dùng chung tạo 44 số float32:

1. 42 giá trị x/y cục bộ, trừ tọa độ cổ tay rồi chia theo median khoảng cách từ cổ tay tới bốn khớp gốc ngón.
2. 2 giá trị x/y cổ tay toàn ảnh sau khi chuẩn hóa cả hai trục theo cạnh dài nhất.

Bàn tay được scale-normalize để giữ hình dạng tương đối. Quỹ đạo toàn cục còn nằm ở hai chiều cổ tay; với model motion-relative, GestureLSTM.forward() trừ vị trí cổ tay ở frame đầu của chuỗi. Vì thế phép biến đổi này được áp dụng như nhau trong train, evaluation và inference. Phiên bản được ghi là xy_palm_v1; tensor đầu vào là `[N, sequence_length, 44]` (30 frame ở cấu hình GT baseline, 20 frame ở candidate E4).

Landmark bị thiếu/mơ hồ và sample thiếu context không được tự điền thành cử chỉ. Khi có ít nhất hai quan sát, chuỗi được nội suy tuyến tính lên lưới 20 Hz; nếu khoảng giữa các frame landmark hữu hạn vượt 100 ms thì mẫu bị loại. Tọa độ landmark có thể ngoài ảnh; pipeline giữ giá trị để không cắt mất điểm do tracker hoặc annotation.

## 4. Nhãn ứng dụng

| ID nguồn | Mã nguồn | Nhãn ứng dụng |
|---:|---|---|
| 5 | TUP — Throw up | SWIPE_UP |
| 6 | TDN — Throw down | SWIPE_DOWN |
| 7 | TLT — Throw left | SWIPE_LEFT khi ảnh được mirror |
| 8 | TRT — Throw right | SWIPE_RIGHT khi ảnh được mirror |
| 0–4, 9–14 | NOG và các gesture khác | BACKGROUND |

Khi không mirror, hai nhãn ngang được đảo trong action_label(). Mapping này dựa trên hướng màn hình của luồng camera, không khẳng định Throw đồng nghĩa với Swipe mở bàn tay. Một điểm kiểm tra cục bộ: segment TLT tại video 1CM42_30_R_#146, frame 824–861 có cổ tay đổi x từ 0,317 sang 0,464 trong frame nguồn; sau mirror, delta đổi dấu và hướng sang trái. Đây là kiểm tra dấu hướng trên ví dụ thật, không thay thế nghiệm thu với webcam hoặc mọi cách thực hiện gesture.

NOG và mười gesture ngoài phạm vi gộp vào BACKGROUND. Nền vì vậy bao gồm hoạt động tay khác, không chỉ trường hợp không có gesture.

## 5. Cửa sổ thời gian và lấy mẫu

- GT baseline config dùng chuỗi 30 frame ở 20 Hz, tương đương 1,45 giây; candidate E4 dùng 20 frame ở 20 Hz, tương đương 0,95 giây giữa mẫu đầu và mẫu cuối.
- Nguồn IPN HandS ở 30 FPS; các mốc cách nhau 50 ms được nội suy trên feature đã trích.
- Cửa sổ cử chỉ có hướng kết thúc tại frame cuối segment. Nếu ngữ cảnh cửa sổ chứa cử chỉ hướng khác, ứng viên bị bỏ để tránh nhãn mâu thuẫn.
- Ứng viên BACKGROUND được sinh với stride 45 frame nguồn (xấp xỉ độ dài một cửa sổ) và thêm điểm cuối segment; cửa sổ chứa cử chỉ hướng bị bỏ.
- Cửa sổ không đủ lịch sử, không đủ quan sát hợp lệ hoặc có gap dài bị loại. Manifest thống kê nguyên nhân loại theo split.
- Webcam giữ một SequenceBuffer causal cùng chiều dài, sample rate và ngưỡng gap. Nó phát chuỗi khi lưới 50 ms mới được hoàn thành; mất tay/gap quá dài reset lịch sử. Không dùng frame tương lai.

Offline cắt hướng tại ranh giới segment để tạo nhãn tham chiếu; webcam không biết ranh giới segment trước và tạo cửa sổ trượt trên tín hiệu sống. Vì vậy sampling rate, thứ tự feature và biến đổi tensor khớp nhau, còn vị trí pha của lưới và ngữ cảnh quanh onset/offset không đồng nhất hoàn toàn. Phải đánh giá trên event/webcam trước khi kết luận model hoạt động tương đương offline.

## 6. Mất cân bằng và tăng cường

Số cửa sổ hướng ít hơn nhiều so với BACKGROUND. Hiện train_model() tính class-weighted cross entropy chỉ từ nhãn train. Validation và test không dùng class weights để thay đổi phân bố hoặc nhân bản mẫu.

Cấu hình motion bật mirror augmentation chỉ sau khi split: phản chiếu feature x local, thay cổ tay x bằng 1−x, đổi nhãn LEFT/RIGHT và giữ nguyên nhãn dọc/BACKGROUND. Baseline tuyệt đối không bật augmentation này. Các NPZ gốc không bị thay đổi bởi augmentation.

Không fitting thêm scaler, mean/std hoặc bộ lọc từ validation/test. Nếu có thí nghiệm normalization/augmentation khác, ghi thành config/protocol riêng.

## 7. Tính nhất quán, leakage và giới hạn

- Cùng extract_features() được gọi bởi offline IPN và webcam.
- Cùng thứ tự 21 landmark, tỷ lệ ảnh, 44 chiều và SequenceBuffer/20 Hz được khóa bằng config/checkpoint.
- Split theo người xảy ra trước mọi cửa sổ; mirror augmentation chỉ thêm trên train. Manifest xác minh không rò người, split và artifact.
- Model checkpoint ghi feature version, label order, sampling config, mirror contract và hash manifest; IPN checkpoint không tải vào config legacy hoặc manifest khác.
- Baseline dữ liệu dùng GT. Candidate E4 huấn luyện bằng landmark MPHands công bố và dùng MediaPipe tại webcam. Trên archive MPHands, coverage có điều kiện GT-valid là 87,78%, với sai số trung bình 5,71 px trên frame ghép. Cần phép đo riêng để kiểm tra điều kiện webcam thực tế.
- IPN HandS test đã được xem ở hai lượt model trước; metric đó là kết quả phát triển. Không dùng lại test để chọn config mới.
- Manifest hiện lưu raw_path tuyệt đối của máy tạo dữ liệu. Tính toàn vẹn được kiểm tra bằng hash; khi tái lập ở máy khác, phải tạo manifest/tập mới thay vì sửa đường dẫn trong manifest đã gắn với checkpoint.

## 8. Tái lập

Từ root dự án:

~~~powershell
.\run.bat --config configs/ipn_hands.json ipn-download
.\run.bat --config configs/ipn_hands.json ipn-prepare --validation-subjects 7 --seed 42
.\run.bat --config configs/ipn_hands.json dataset-check --split train
.\run.bat --config configs/ipn_hands.json dataset-check --split validation
.\run.bat --config configs/ipn_hands.json dataset-check --split test
~~~

Lệnh ipn-prepare tạo manifest và các NPZ ở data/processed/ipn_hands/ground_truth/len30/. Không chạy lại trên thư mục đã có; dùng processed_dir mới cho một protocol khác.

