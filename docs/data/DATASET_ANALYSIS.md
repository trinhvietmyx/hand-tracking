# Phân tích bộ dữ liệu IPN HandS

Cập nhật: 26/11/2026. Phân tích này dùng ba archive nguồn đã pin và manifest được chuẩn bị trong dự án. Báo cáo JSON đầy đủ, gồm kết quả theo từng split, nằm trong `experiments/ipn_hands/motion/dataset_analysis/analysis.json`. Notebook có cell tái chạy toàn bộ phân tích là [notebooks/04_ipn_dataset_analysis.ipynb](../../notebooks/04_ipn_dataset_analysis.ipynb).

## Tóm tắt

- Archive annotation thực nhận có **200 video, 801.476 frame và 7.763 đoạn**; taxonomy có 15 mã gồm NOG và 14 cử chỉ.
- Phân chia ứng dụng giữ người độc lập: train/validation/test lần lượt có **30/7/13 người**, không có giao giữa các nhóm. Danh sách video train/test gốc của tác giả có 148/52 video.
- MPHands có một tay hoạt động hợp lệ ở **562.033 frame**. Trong **636.184 frame** có tay hoạt động hợp lệ theo GT, có **558.453 frame ghép được**; coverage có điều kiện là **87,78%**. Tử số chỉ tính khi cả GT và MPHands có đúng một tay hoạt động hợp lệ; frame GT hợp lệ nhưng MPHands thiếu hoặc mơ hồ vẫn nằm trong mẫu số.
- Trên các frame ghép được, trung bình sai khác giữa 21 landmark là **5,71 px** (median 3,26 px; p95 18,98 px), tương đương trung bình **0,714% đường chéo ảnh 640×480**. Đây là mức đồng thuận giữa hai nguồn landmark theo phép đo dưới đây, không phải điểm số nhận diện cử chỉ.
- Tệp annotation có checksum khác giá trị README của tác giả. Báo cáo giữ nguyên hash và số lượng từ archive thực nhận, không tự quy kết nguyên nhân.

## Nguồn và tính toàn vẹn

| Archive | SHA-256 cục bộ | So với README tác giả | CRC ZIP |
|---|---|---|---|
| IPN_HandS_annotations.zip | 520dfbf3d52ecab6535d8841bba55e94d6b512596ed1cff4505d2c1345bcbaec | Khác giá trị được công bố 4686a2ebf70a6036166c261bc6992d050cfba08c3b18edcdd460b3fa9f30ec71 | Đạt |
| IPN_HandS_landmarks_GT.zip | 493bf53638d5b1477e28f05c41884f0cabdcb7b84f20d68f3d5d94e0b46fad4d | Khớp | Đạt |
| IPN_HandS_landmarks_MPHands.zip | e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598 | Khớp checksum README | Đạt |

README phát hành mô tả annotation, GT và hai biến thể landmark MediaPipe; định dạng landmark dùng frame key theo video, tọa độ x/y chuẩn hóa và timeline frame 1-based, inclusive. README cũng lưu ý detector có thể bỏ sót hoặc gán nhãn tay không hoàn hảo. [README nguồn chính thức](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md)

Checksum annotation trong dự án là checksum của archive nhận từ URL tải chính thức và được xác minh lại khi phân tích. Archive có thể đọc được và CRC từng member đạt, nhưng SHA-256 này không trùng hash được công bố. Số liệu bài báo là 7.770 đoạn và 801.456 frame, trong khi archive hiện pin có 7.763 đoạn và 801.476 frame. Chưa có xác nhận của tác giả giải thích sai khác; vì vậy các con số bên dưới mô tả chính xác archive cục bộ, không ép khớp với bảng trong bài báo. [Bài IPN HandS](https://doi.org/10.3390/app15116321)

## Quy mô và phân bố

Timeline annotation được kiểm tra liên tục từ frame 1 đến đúng frame count của từng video, không hở hoặc chồng lấn; toàn bộ key landmark GT và MPHands phải khớp với tập frame của annotation. Tập có 50 người. Project manifest chia 30 người train, 7 validation, 13 test; các giao giữa ba nhóm đều rỗng. Các con số split theo video chính thức của tác giả là 148 video train và 52 video test. Từ 37 người thuộc phần train này, dự án trích 7 người validation, giữ 13 người test.

| Mã lớp | ID | Số đoạn | Số frame gán nhãn | Thời lượng đoạn trung bình (frame) |
|---|---:|---:|---:|---:|
| NOG | 0 | 2.592 | 262.763 | 101,4 |
| P1F | 1 | 1.217 | 222.147 | 182,5 |
| P2F | 2 | 1.189 | 225.121 | 189,3 |
| C1F | 3 | 204 | 5.997 | 29,4 |
| C2F | 4 | 186 | 5.608 | 30,2 |
| TUP | 5 | 201 | 6.172 | 30,7 |
| TDN | 6 | 200 | 5.314 | 26,6 |
| TLT | 7 | 197 | 5.939 | 30,1 |
| TRT | 8 | 195 | 5.813 | 29,8 |
| OP2 | 9 | 194 | 10.151 | 52,3 |
| 2C1 | 10 | 199 | 9.878 | 49,6 |
| 2C2 | 11 | 215 | 10.508 | 48,9 |
| ZIN | 12 | 232 | 8.431 | 36,3 |
| ZOT | 13 | 208 | 7.281 | 35,0 |
| GRB | 14 | 534 | 10.353 | 19,4 |
| **Tổng** |  | **7.763** | **801.476** |  |

![Số đoạn và frame gán nhãn theo lớp](../media/ipn_hands/ipn_hands_class_distribution.png)

## Tay và mức bao phủ landmark

Với mỗi video, tay hoạt động được suy ra từ token R/L trong ID video. Một landmark được chọn khi frame có chính xác một bàn tay mang handedness đó, đủ 21 điểm x/y hữu hạn. So sánh ghép GT và MPHands theo cùng ID video và frame key. Tọa độ chuẩn hóa được đổi sang pixel theo 640×480.

| Nguồn / trạng thái tay hoạt động | Số frame |
|---|---:|
| GT: đúng một tay hoạt động hợp lệ | 636.184 |
| GT: tay hoạt động vắng | 165.292 |
| MPHands: đúng một tay hoạt động hợp lệ | 562.033 |
| MPHands: tay hoạt động vắng | 237.127 |
| MPHands: nhiều tay cùng handedness hoạt động (mơ hồ) | 2.316 |
| GT và MPHands cùng có đúng một tay hợp lệ | 558.453 |

Coverage được tính là matched / valid_GT_active × 100 = 558.453 / 636.184 × 100 = 87,7817%. Các frame không có GT hợp lệ không vào mẫu số; frame có GT hợp lệ nhưng thiếu/mơ hồ ở MPHands vẫn vào mẫu số và không vào tử số. Đây là coverage có điều kiện trên tay hoạt động được gán nhãn trong GT, không phải coverage trên toàn bộ 801.476 frame và không đại diện trực tiếp cho webcam.

Sai số mỗi frame ghép là trung bình của 21 khoảng cách Euclid giữa cặp điểm GT/MPHands tương ứng, sau khi đổi x/y sang pixel. Median và p95 được tính trên các giá trị sai số frame này. Chuẩn hóa phần trăm chia sai số pixel cho đường chéo sqrt(640² + 480²). Frame mất tay hoặc mơ hồ không được nội suy và không tham gia phân bố sai số; chúng vẫn được tính vào mẫu số coverage nếu GT hợp lệ.

| Chỉ số trên frame ghép | Kết quả |
|---|---:|
| Sai số trung bình | 5,7147 px |
| Sai số trung vị | 3,2559 px |
| Sai số p95 | 18,9771 px |
| Trung bình theo đường chéo ảnh | 0,7143% |

![Coverage và sai số landmark theo lớp nguồn](../media/ipn_hands/ipn_hands_gt_vs_mphands.png)

Kết quả theo lớp giữ nguyên mã nguồn để tránh nhập nhằng với lớp điều khiển của ứng dụng.

| Mã lớp | Coverage (%) | Sai số trung bình (px) | Sai số p95 (px) |
|---|---:|---:|---:|
| NOG | 91,43 | 4,19 | 12,81 |
| P1F | 87,79 | 6,22 | 20,38 |
| P2F | 83,30 | 6,76 | 23,01 |
| C1F | 94,64 | 4,32 | 14,33 |
| C2F | 94,87 | 4,25 | 13,42 |
| TUP | 93,96 | 5,10 | 16,66 |
| TDN | 87,56 | 5,50 | 18,77 |
| TLT | 88,64 | 5,95 | 18,29 |
| TRT | 85,33 | 5,70 | 17,18 |
| OP2 | 97,46 | 3,32 | 8,83 |
| 2C1 | 94,01 | 4,21 | 12,30 |
| 2C2 | 94,17 | 4,29 | 13,29 |
| ZIN | 95,59 | 3,91 | 11,37 |
| ZOT | 96,40 | 3,50 | 8,27 |
| GRB | 95,75 | 4,06 | 11,82 |

![Chuỗi landmark GT và MPHands](../media/ipn_hands/ipn_hands_landmark_sequence.png)

![Quỹ đạo cổ tay GT và MPHands](../media/ipn_hands/ipn_hands_wrist_trajectory.png)

Hai hình ví dụ dùng đoạn TRT trong video test 1CM42_30_R_#146, frame 3730–3754. Chỉ vẽ skeleton/đường đi landmark vì archive RGB không được đưa vào báo cáo. Khoảng trống trên quỹ đạo là frame MPHands thiếu hoặc mơ hồ; không nội suy.

## Ánh xạ sang nhãn ứng dụng và giới hạn

Mục tiêu ứng dụng vẫn là bốn hướng vuốt và lớp BACKGROUND. Theo ipn_hands.action_label, mapping trên dữ liệu đã phản chiếu của pipeline hiện tại là:

| Mã nguồn | Nhãn ứng dụng |
|---|---|
| TUP / TDN | SWIPE_UP / SWIPE_DOWN |
| TLT / TRT | SWIPE_LEFT / SWIPE_RIGHT |
| NOG và P1F, P2F, C1F, C2F, OP2, 2C1, 2C2, ZIN, ZOT, GRB | BACKGROUND |

Đây là gộp lớp phục vụ phạm vi lệnh của ứng dụng. Đặc biệt, TLT/TRT là Throw Left/Right trong taxonomy nguồn; việc gán vào SWIPE_LEFT/RIGHT là phép thích nghi nhãn, không khẳng định động tác nguồn đồng nghĩa với thao tác vuốt lòng bàn tay của người dùng. BACKGROUND vì thế gồm cả động tác có chủ ý ngoài phạm vi điều khiển, không chỉ tư thế đứng yên.

Bài báo nghiên cứu nhận dạng 14 lớp cử chỉ và loại NOG khỏi thí nghiệm phân loại; giao thức dự án gộp thành bốn hướng cộng BACKGROUND, chọn cửa sổ 30×44 tại 20 Hz và giữ LSTM một tầng 64 nút. Bài báo dùng giao thức khác (64 frame, stride 32 và LSTM ba tầng 256 nút), nên các metric hoặc kiến trúc không thể so sánh trực tiếp. [Bài báo và giao thức gốc](https://doi.org/10.3390/app15116321)

Phân tích này đối chiếu hai nguồn landmark đã phát hành; sai số không phải lỗi chuẩn tuyệt đối của MediaPipe và không đo chất lượng phân loại. Chỉ một tay hoạt động được chấm, mặc dù một số frame có hai tay. Landmark detector, cách gán handedness, ranh giới segment và mapping ứng dụng đều ảnh hưởng kết quả. Việc xác nhận nguyên nhân lệch checksum annotation còn phụ thuộc phản hồi của tác giả; đánh giá MediaPipe trên webcam và người mới là công việc nghiệm thu riêng.

## Tái lập

Từ thư mục gốc dự án, cài nhóm research và notebook. Lệnh `ipn-download --include-mphands` tải ba ZIP vào `data/raw/ipn_hands/` theo loại dữ liệu. Phân tích tự kiểm tra cả ba SHA-256 và CRC trước khi đọc.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -e ".[research,notebook]"
.\run.bat --config configs/ipn_hands.json ipn-download --include-mphands
.\.venv\Scripts\python.exe scripts/ipn_dataset_analysis.py
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/04_ipn_dataset_analysis.ipynb --output 04_ipn_dataset_analysis.executed.ipynb
~~~

Lệnh phân tích ghi JSON vào `experiments/ipn_hands/motion/dataset_analysis/` và cập nhật bốn hình PNG được dẫn trong báo cáo tại `docs/media/ipn_hands/`.

