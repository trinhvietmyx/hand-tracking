# Kế hoạch chuyển đổi sang bộ dữ liệu IPN HandS

- **Dự án:** Nhận diện cử chỉ tay động và điều khiển máy tính không chạm
- **Ngày lập:** 26/11/2026
- **Trạng thái:** Đã hoàn thành nghiên cứu offline và tích hợp cấu hình IPN thử nghiệm. Nghiệm thu webcam độc lập vẫn đang chờ thiết bị và người tham gia. [Tiến độ theo Phase](IMPLEMENTATION_PROGRESS.md)
- **Phạm vi của tài liệu:** Chuyển nguồn dữ liệu huấn luyện chính sang IPN HandS, đánh giá lại mô hình và nghiệm thu tích hợp webcam. Bộ dữ liệu tự thu cũ được giữ làm tư liệu so sánh/legacy, không còn là nguồn huấn luyện chính.

## 1. Tóm tắt và định hướng

Định hướng đề xuất là nhận diện bốn cử chỉ tay động theo hướng từ chuỗi landmark bàn tay, sau đó ánh xạ kết quả sang điều khiển slide và cuộn trang. IPN HandS cung cấp bộ xương đã hiệu chỉnh và nhãn thời gian; MediaPipe Hands trích landmark từ webcam khi chạy; LSTM phân loại chuỗi chuyển động. Đây là ba vai trò riêng biệt.

Phạm vi đầu ra giữ năm lớp ứng dụng:

| Lớp ứng dụng | Nhãn IPN HandS | Hành vi |
|---|---|---|
| SWIPE_LEFT | TLT, ID 7 | Điều hướng sang trái |
| SWIPE_RIGHT | TRT, ID 8 | Điều hướng sang phải |
| SWIPE_UP | TUP, ID 5 | Cuộn lên |
| SWIPE_DOWN | TDN, ID 6 | Cuộn xuống |
| BACKGROUND | NOG và 10 cử chỉ ngoài phạm vi | Không phát lệnh |

Ánh xạ trên là ánh xạ bài toán ứng dụng, không có nghĩa “throw” trong IPN giống hệt động tác vuốt mở tay của người dùng. Khác biệt về tư thế, thời điểm bắt đầu/kết thúc cử chỉ, cách chọn tay và nguồn landmark phải được đo trong thí nghiệm chuyển miền và kiểm tra webcam.

### Trạng thái đã có trong dự án

Theo docs/research/IPN_HANDS_MIGRATION.md và docs/project/ROADMAP.md:

- Đã tải và kiểm tra nguồn GT cùng annotation; đã tạo pipeline IPN riêng.
- Đã chia theo người thành 30 train / 7 validation / 13 test và tạo cửa sổ sau khi chia nhóm.
- Đã huấn luyện LSTM một tầng 64 nút trên năm lớp với hai biến thể: đầu vào tuyệt đối và đặc trưng chuyển động tương đối kèm phản chiếu train.
- Đã có kết quả offline, ma trận nhầm lẫn, báo cáo theo người và kiểm tra chuyển miền ban đầu.
- Cấu hình IPN và legacy được tách riêng. Cấu hình mặc định vẫn dùng checkpoint legacy vì mô hình IPN chưa qua nghiệm thu webcam.
- Còn thiếu xác nhận độc lập cho luồng MediaPipe thời gian thực, kiểm thử người dùng với checkpoint IPN, và quyết định có thay mô hình mặc định hay không.

Vì vậy kế hoạch tập trung vào kiểm chứng, đối chứng khoa học và nghiệm thu triển khai; không mô tả công việc đã hoàn tất như thể chưa bắt đầu.

## 2. Căn cứ dữ liệu và giới hạn

IPN HandS mở rộng IPN Hand với landmark bàn tay 2D đã được hiệu chỉnh và nhãn thời gian tinh chỉnh. Bộ dữ liệu gồm 200 video từ 50 người, 14 lớp cử chỉ cùng NOG; video gốc 640×480, 30 fps. Mỗi bàn tay có 21 landmark; x/y chuẩn hóa theo kích thước ảnh. Gói phát hành của tác giả có landmark GT, dự đoán MediaPipe Hands và MediaPipe Holistic. Xem [bài báo IPN HandS](https://doi.org/10.3390/app15116321) và [README bộ dữ liệu của tác giả](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md).

Bài báo dùng 14 lớp cử chỉ, bỏ NOG, chuỗi tối đa 64 frame, LSTM ba tầng 256 nút và đánh giá ở cấp mẫu cử chỉ. Bài báo chia theo người: 37 train và 13 test; báo cáo accuracy, average recall và ma trận nhầm lẫn, lặp thí nghiệm ba lần. Những con số trong bài báo không thể so trực tiếp với dự án vì dự án dùng năm lớp gồm BACKGROUND, cửa sổ 30 × 44 ở 20 Hz và quy tắc lấy cửa sổ riêng. Tham khảo kết quả bài báo để hiểu cơ sở phương pháp, không dùng làm mục tiêu so sánh trực tiếp.

README tác giả quy định timeline HandS dùng frame 640×480, đánh số từ 1 và tính cả frame đầu/cuối. Không trộn timeline này với ảnh 320×240 hoặc Annot_List.txt của bản IPN Hand cũ. Dữ liệu cấp theo CC BY 4.0; báo cáo, notebook và dữ liệu dẫn xuất cần ghi công, đường dẫn nguồn và mô tả phép biến đổi.

### Sai khác nguồn cần giữ minh bạch

Báo cáo dự án ghi nhận GT ZIP có hash trùng công bố; annotation ZIP nhận từ URL chính thức có hash khác README, dù tải lặp lại cho cùng tệp và vượt kiểm tra CRC. Tệp thực nhận có 7.763 đoạn và 801.476 frame, trong khi tài liệu công bố có số đếm khác. Kế hoạch không tự suy đoán nguyên nhân:

1. Giữ nguyên ZIP đã dùng, hash công bố và hash thực nhận trong manifest.
2. Ghi rõ số lượng thực dùng trong từng kết quả.
3. Không thay ZIP đang ghim giữa các thí nghiệm.
4. Nếu sau này nhận được bản đã xác nhận khác, tạo phiên bản dữ liệu và manifest mới; không ghi đè kết quả cũ.

## 3. Thành phần cần giữ, sửa, bổ sung hoặc ngừng dùng làm mặc định

| Phân loại | Thành phần | Quyết định |
|---|---|---|
| Giữ | MediaPipe Hands cho webcam, bộ trích landmark, bộ đệm chuỗi, adapter điều khiển, F8/F9, cơ chế Control OFF lúc khởi động | Tái sử dụng; kiểm tra lại cùng checkpoint IPN |
| Giữ | LSTM một tầng 64 nút, 30 bước thời gian, 44 đặc trưng, năm lớp | Là baseline triển khai hiện tại; chưa xem là mô hình cuối trước khi so sánh |
| Giữ | Cấu hình, checkpoint, notebook, dữ liệu và kết quả legacy | Lưu trữ bất biến để tái lập và đối chiếu; không xóa |
| Sửa | Bộ nạp dữ liệu và nhãn | Dùng taxonomy/timeline IPN HandS; giữ mã lớp gốc trong manifest; ánh xạ thành 4 lệnh và BACKGROUND |
| Sửa | Tiền xử lý | Đồng bộ chọn tay, hệ tọa độ, lấy mẫu thời gian, xử lý thiếu landmark và cửa sổ train với webcam |
| Sửa | Huấn luyện/chọn checkpoint | Chỉ chọn qua validation theo người; tách output/checkpoint theo cấu hình và nguồn landmark |
| Sửa | Đánh giá | Bổ sung macro-F1, coverage, event precision/recall, false commands mỗi phút và latency; không dựa vào accuracy đơn lẻ |
| Bổ sung | So sánh GT và MediaPipe Hands | Đo khoảng cách giữa landmark hiệu chỉnh với nguồn đầu vào thật của webcam |
| Bổ sung | Thí nghiệm ablation đặc trưng/kiến trúc | So sánh tuyệt đối/tương đối, độ sâu/độ rộng LSTM trên cùng split và cùng giao thức |
| Bổ sung | Kiểm thử webcam bằng checkpoint IPN | Thử người chưa dùng để huấn luyện, kiểm tra nền, mất track, lệnh trùng, độ trễ |
| Ngừng làm mặc định | Dữ liệu tự thu và checkpoint legacy trong pipeline huấn luyện chính | Chỉ dùng trong cấu hình legacy hoặc phép thử chuyển miền có ghi rõ giới hạn |
| Chưa làm | Chuyển checkpoint IPN thành mặc định | Chỉ thực hiện sau khi đạt các tiêu chí nghiệm thu và được xác nhận trong kế hoạch triển khai |

## 4. Phương pháp xử lý dữ liệu

### 4.1. Tải và kiểm kê

- Dùng đúng gói tải từ repository/trang chính thức của tác giả.
- Ghi URL nguồn, ngày tải, hash SHA-256, kích thước tệp và trạng thái kiểm tra ZIP.
- Tách dữ liệu gốc, dữ liệu đã xử lý và kết quả thí nghiệm thành thư mục riêng.
- Không commit ZIP dung lượng lớn hoặc dữ liệu có bản quyền vào repository nếu chưa cần; quản lý theo hướng dẫn giấy phép.

**Đầu ra:** manifest nguồn dữ liệu và báo cáo kiểm tra hash/số lượng.

### 4.2. Đọc nhãn và ghép frame

- Đọc temporal annotations theo chỉ số frame 1-based inclusive trên timeline IPN HandS.
- Xác minh frame count, taxonomy và lớp không cử chỉ; từ chối dữ liệu sai schema hoặc thiếu lớp.
- Không dùng bộ frame/nhãn của IPN Hand cũ để bổ sung.
- Lưu cả class ID/code nguồn và lớp ứng dụng đã ánh xạ.

**Đầu ra:** bảng đoạn cử chỉ đã xác minh, mỗi hàng có video, subject, class nguồn, class ứng dụng, start/end frame.

### 4.3. Chọn tay và đặc trưng

- Chọn một bàn tay nhất quán trong mỗi video; không trộn landmark của hai tay thành một chuỗi.
- Dùng 21 landmark x/y, không dùng z làm đặc trưng chính vì z tương đối và không được hiệu chỉnh như x/y.
- Giữ cấu trúc hiện tại 42 tọa độ cục bộ cộng 2 tọa độ cổ tay toàn cục = 44 đặc trưng mỗi bước.
- Chuẩn hóa cùng hệ tọa độ và quy ước ảnh gương như webcam. Kiểm tra lại đổi hướng trái/phải sau khi phản chiếu.
- Cửa sổ hiện tại có 30 mốc tại 20 Hz, dài 1,45 giây và kết thúc tại ranh giới cử chỉ.
- Chỉ nội suy khoảng mất track tối đa 100 ms khi có hai đầu mút hợp lệ. Cửa sổ thiếu tay, thiếu lịch sử hoặc có tay mục tiêu không xác định được phải được loại với lý do được ghi lại.
- Cửa sổ nền lấy từ đoạn không thuộc bốn lệnh; đoạn có hướng khác xen giữa không được gán nhãn nền nếu tạo nhãn mâu thuẫn.

**Đầu ra:** các chuỗi NPZ cùng manifest chứa subject/video/split/nhãn, chính sách tiền xử lý, hash và lý do loại mẫu.

### 4.4. Chia dữ liệu và mất cân bằng lớp

- Chia theo người trước khi tạo cửa sổ. Giữ nhóm train/validation/test tách rời hoàn toàn.
- Cấu hình hiện tại: 30 người train, 7 validation lấy từ 37 người train chính thức, 13 người test chính thức.
- Mọi cửa sổ chồng lấn, phép phản chiếu và các frame từ cùng video phải ở cùng split.
- Tính class weight chỉ từ train. Phản chiếu và đổi nhãn trái/phải chỉ áp dụng train.
- Báo cáo số người, số video, số cửa sổ, số đoạn cử chỉ và coverage riêng; không coi các cửa sổ chồng lấn là quan sát độc lập.

**Đầu ra:** manifest split cố định, thống kê lớp và danh sách bị loại theo lý do.

## 5. Kế hoạch mô hình và huấn luyện

### 5.1. Baseline và đối chứng

Giữ nguyên mô hình 1 tầng LSTM, hidden size 64, 44 đầu vào mỗi bước và 5 logits làm baseline. Thí nghiệm kiến trúc cần giữ cùng phân chia, cùng cách lấy mẫu, cùng hàm mất mát, cùng số seed và cùng bước chọn checkpoint.

Các đối chứng đề xuất:

1. Mốc đơn giản luôn dự đoán BACKGROUND để phát hiện accuracy gây hiểu lầm.
2. LSTM 1×64 trên tọa độ tuyệt đối.
3. LSTM 1×64 trên đặc trưng motion-relative.
4. LSTM 1×128 và 2×64; thêm 3×64 nếu thời gian huấn luyện cho phép.
5. SVM hoặc Random Forest trên đặc trưng chuyển động tổng hợp nếu đủ thời gian, để xem mô hình tuần tự có mang lại ích lợi thực nghiệm.

Cấu hình 3×256 của bài báo có thể là tham khảo đọc hiểu hoặc phép tái lập riêng. Không so điểm của cấu hình này trực tiếp với bài báo khi vẫn dùng năm lớp và pipeline cửa sổ của dự án.

### 5.2. So sánh nguồn landmark

Trên cùng video và cùng nhãn, tạo đầu vào từ:

- **GT → GT:** mốc hiệu năng với landmark đã hiệu chỉnh.
- **MediaPipe Hands → MediaPipe Hands:** hiệu năng khi huấn luyện và kiểm tra cùng nguồn landmark tự động.
- **GT → MediaPipe Hands:** đo suy giảm khi chuyển từ nhãn sạch sang nguồn runtime.

Đánh giá riêng coverage và lỗi mất tay. Không chỉ chấm độ chính xác trên những cửa sổ MediaPipe còn đầy đủ, vì như vậy có thể bỏ qua các trường hợp khó nhất khi chạy webcam.

### 5.3. Quy trình huấn luyện

- Cố định seed, batch size, optimizer, learning rate, số epoch tối đa và quy tắc chọn checkpoint trước khi so sánh.
- Dùng class-weighted cross entropy như baseline hiện có; cân nhắc focal loss hoặc hiệu chỉnh ngưỡng chỉ khi được ghi thành thí nghiệm riêng.
- Dùng validation để chọn checkpoint và ngưỡng. Ghi learning curve, macro-F1/recall, precision, confusion matrix và kết quả theo người.
- Lặp tối thiểu ba seed cho các cấu hình cốt lõi; báo cáo trung bình và độ lệch chuẩn.
- Lưu cấu hình, hash manifest, phiên bản thư viện, log, checkpoint và mã nguồn tương ứng mỗi thí nghiệm.

## 6. Kế hoạch đánh giá khoa học

### Tình trạng tập test hiện có

Hai thí nghiệm hiện tại đã chạy trên 13 người test IPN. Vì vậy, các điểm số hiện có là kết quả phát triển đã được công bố đầy đủ, không phải tập test hoàn toàn mù cho mọi quyết định tiếp theo. Không tiếp tục dùng nhóm test này để tinh chỉnh lặp đi lặp lại rồi báo cáo như kiểm tra độc lập.

Khi cần ước lượng tổng quát hóa vững hơn, bổ sung group cross-validation theo người với quy tắc chọn siêu tham số bên trong tập train của từng fold, hoặc dùng đánh giá webcam độc lập với người chưa tham gia huấn luyện. Ghi rõ mọi lần xem kết quả test trước đây.

### Chỉ số bắt buộc

**Offline, ở cấp cửa sổ:** accuracy (chỉ số phụ), macro-precision, macro-recall/balanced accuracy, macro-F1, precision/recall/F1 từng lớp, confusion matrix, số support và coverage.

**Ở cấp đoạn/sự kiện:** tỷ lệ phát hiện đúng từng cử chỉ, precision của lệnh, bỏ sót, lệnh nhầm hướng, lệnh trùng và false commands mỗi phút.

**Tốc độ thời gian thực:** FPS, latency suy luận, độ trễ p50/p95 từ lúc kết thúc cử chỉ đến khi phát lệnh, số frame mất hoặc không có landmark. Ghi cấu hình máy và camera.

### Giả thuyết cần kiểm tra

- Motion-relative cải thiện macro-F1 hoặc khả năng tổng quát hóa theo người so với tọa độ tuyệt đối.
- Huấn luyện trên MediaPipe Hands giảm chênh lệch so với webcam so với chỉ huấn luyện trên GT.
- LSTM sâu hơn không nhất thiết tăng hiệu quả thực tế khi số người và số cửa sổ hợp lệ hạn chế.
- Bộ lọc confidence/ổn định/cooldown giảm lệnh sai, nhưng có thể tăng latency hoặc giảm recall.

### Phòng tránh leakage và overfitting

- Chia theo subject/video trước khi phân cửa sổ; không random split ở cấp cửa sổ.
- Không để cửa sổ chồng lấn, dữ liệu phản chiếu hoặc mẫu trích từ cùng video đi qua nhiều split.
- Tính thống kê chuẩn hóa, class weight và mọi lựa chọn siêu tham số từ train.
- Chỉ hiệu chỉnh threshold bằng validation. Khóa checkpoint/threshold trước kiểm tra webcam cuối.
- Báo cáo các cử chỉ không tạo được cửa sổ, mẫu bị loại, kết quả theo người và độ biến thiên giữa seed.

## 7. Pipeline webcam và điều khiển máy tính

Luồng của cấu hình ứng viên IPN:

Webcam RGB → MediaPipe Hands → chọn một tay → chuẩn hóa và trích 44 đặc trưng → bộ đệm 20 × 44 ở 20 Hz → LSTM năm lớp → bộ từ chối theo confidence/độ ổn định → ánh xạ lệnh slide/cuộn.

Quy tắc vận hành:

- Không phát lệnh nếu không tìm thấy tay hoặc chất lượng chuỗi không đủ.
- Phát lệnh khi lớp hướng vượt threshold và ổn định qua số dự đoán/thời gian tối thiểu đã hiệu chỉnh.
- Reset trạng thái khi về BACKGROUND hoặc mất tay; cooldown ngăn phát lặp.
- Khởi động ở Control OFF; giữ phím dừng khẩn cấp F9 và phím bật/tắt F8.
- Kiểm tra hướng trên ảnh gương và không gương để tránh đảo trái/phải.
- Đo số lệnh OS thật phát ra; không thay thế chỉ số này bằng số cửa sổ argmax nhầm.

Cấu hình ứng viên khóa confidence 0,98 theo replay validation, với ổn định 150 ms, tối thiểu 3 dự đoán, cooldown 1.000 ms và reset nền 300 ms. Control tắt khi khởi động. [Kết quả causal replay](../evaluation/MODEL_EVALUATION.md)

## 8. Roadmap chuyển đổi theo giai đoạn

Ước lượng còn lại khoảng 3–5 tuần làm việc tập trung, không tính thời gian chờ người tham gia thử nghiệm. Giai đoạn dữ liệu, pipeline và huấn luyện baseline đã có một phần; các bước dưới đây tập trung vào việc làm sạch luận cứ, so sánh có kiểm soát và nghiệm thu runtime.

### Giai đoạn 0 — Kiểm kê và đóng băng trạng thái hiện tại

- **Mục tiêu:** không mất kết quả legacy và phân biệt rõ trạng thái đã làm/chưa làm.
- **Công việc:** xác nhận cấu hình IPN/legacy, checkpoint, manifest, hash, output và tài liệu hướng dẫn.
- **Công nghệ:** Git, SHA-256, manifest JSON, cấu hình tách biệt.
- **Đầu vào:** repository và docs/research/IPN_HANDS_MIGRATION.md.
- **Đầu ra:** danh sách hiện trạng và bản sao kết quả có thể tái lập.
- **Thời gian/ưu tiên:** 0,5–1 ngày, P0; phần lưu trữ đã được ghi nhận là có.
- **Nghiệm thu:** checkpoint và kết quả legacy không bị ghi đè; mọi kết quả mới chỉ tới đúng manifest.
- **Rủi ro/ứng phó:** nhầm cấu hình mặc định; dùng cấu hình IPN/legacy tách biệt và ghi rõ trong log.

### Giai đoạn 1 — Xác nhận nguồn và quy tắc dữ liệu

- **Mục tiêu:** cố định phiên bản IPN HandS dùng trong báo cáo.
- **Công việc:** rà hash, CRC, số đoạn/frame, taxonomy, chỉ số frame và split người.
- **Công nghệ:** SHA-256, ZIP CRC, parser hiện có, kiểm tra thống kê.
- **Đầu vào:** hai ZIP chính thức và manifest hiện tại.
- **Đầu ra:** biên bản phiên bản dữ liệu và chênh lệch chưa giải thích.
- **Thời gian/ưu tiên:** 1 ngày, P0; phần lớn đã làm, sai khác annotation còn mở.
- **Nghiệm thu:** có thể tái tạo đúng số lượng hiện tại; không dùng lẫn timeline cũ.
- **Rủi ro/ứng phó:** thay đổi gói dữ liệu làm vô hiệu checkpoint; pin hash, tạo manifest mới nếu đổi.

### Giai đoạn 2 — Kiểm tra tiền xử lý và coverage

- **Mục tiêu:** xác nhận đầu vào huấn luyện tương thích với webcam.
- **Công việc:** kiểm tra tọa độ, chọn tay, hướng ảnh gương, sampling 20 Hz, 30 frame, nội suy tối đa 100 ms, số mẫu loại theo nguyên nhân.
- **Công nghệ:** pipeline IPN hiện có, biểu đồ quỹ đạo, kiểm tra một số video đại diện.
- **Đầu vào:** GT/annotation IPN và đặc trưng 30 × 44.
- **Đầu ra:** đặc tả tiền xử lý được khóa và bảng coverage.
- **Thời gian/ưu tiên:** 2–3 ngày, P0; pipeline đã có nhưng cần đối chiếu runtime.
- **Nghiệm thu:** cùng một chuỗi được biến đổi giống nhau ở train/evaluate/webcam; nhãn trái/phải sau gương đúng.
- **Rủi ro/ứng phó:** sample lọc làm chỉ số quá lạc quan; báo cáo tỷ lệ giữ/bỏ và lý do.

### Giai đoạn 3 — Thí nghiệm nguồn landmark và đặc trưng

- **Mục tiêu:** lượng hóa khoảng cách GT–MediaPipe và giá trị của chuẩn hóa motion.
- **Công việc:** chạy GT→GT, MediaPipe→MediaPipe, GT→MediaPipe; so tuyệt đối với motion-relative trên cùng split.
- **Công nghệ:** GT/MPHands, LSTM 1×64, cùng seed và giao thức.
- **Đầu vào:** dữ liệu/nhãn đã xác minh và split theo người.
- **Đầu ra:** bảng macro metrics, coverage, confusion matrix theo nguồn/đặc trưng.
- **Thời gian/ưu tiên:** 4–6 ngày, P0.
- **Nghiệm thu:** mỗi cấu hình có cùng nhãn, video, split và cách lấy cửa sổ; báo cáo cả trường hợp mất tay.
- **Rủi ro/ứng phó:** đầu ra MediaPipe thiếu landmark; giữ chỉ số coverage và tính không phát hiện được là lỗi sự kiện.

### Giai đoạn 4 — So sánh kiến trúc và chọn mô hình

- **Mục tiêu:** xác định mô hình phù hợp giữa chất lượng và tốc độ.
- **Công việc:** baseline luôn nền, LSTM 1×64, 1×128, 2×64; thêm 3×64 hoặc baseline SVM/Random Forest nếu còn thời gian; lặp ba seed cho cấu hình cốt lõi.
- **Công nghệ:** PyTorch, weighted CE thống nhất, validation theo người.
- **Đầu vào:** split và biến thể đặc trưng đã khóa.
- **Đầu ra:** checkpoint ứng viên, tham số, learning curve, macro-F1 và latency.
- **Thời gian/ưu tiên:** 4–6 ngày, P0.
- **Nghiệm thu:** chọn theo validation macro-F1 cùng chi phí suy luận; test cũ được ghi là đã xem.
- **Rủi ro/ứng phó:** accuracy bị chi phối bởi BACKGROUND; không chọn bằng accuracy đơn lẻ.

### Giai đoạn 5 — Hiệu chỉnh phát hiện sự kiện

- **Mục tiêu:** giảm phát lệnh sai và lệnh lặp.
- **Công việc:** hiệu chỉnh threshold, ổn định qua thời gian, số dự đoán, reset nền, cooldown; thử NOG và các cử chỉ ngoài phạm vi.
- **Công nghệ:** GestureGate hiện có và log sự kiện.
- **Đầu vào:** checkpoint ứng viên và validation.
- **Đầu ra:** cấu hình từ chối và thống kê false activation/latency.
- **Thời gian/ưu tiên:** 2–3 ngày, P0.
- **Nghiệm thu:** ngưỡng được khóa từ validation; log phân biệt dự đoán sai với lệnh OS thật.
- **Rủi ro/ứng phó:** tăng threshold làm bỏ sót; báo cáo đường đánh đổi recall/false-positive.
- **Kết quả offline:** Ở ngưỡng 0,98, gate nhận đúng 21/112 lượt và báo nhầm 14 lần trong 60,43 phút nền (0,232/phút). Cả năm ngưỡng đã thử đều vượt giới hạn báo nhầm và thấp hơn mục tiêu phát hiện. Candidate chỉ dùng cho nghiên cứu có giám sát. [Báo cáo mô hình](../evaluation/MODEL_EVALUATION.md)

### Giai đoạn 6 — Kiểm thử webcam độc lập

- **Mục tiêu:** xác nhận mô hình IPN chạy với MediaPipe và người dùng ngoài train.
- **Công việc:** tối thiểu 5 người chưa dùng khi huấn luyện; 10 lượt mỗi hướng/người; ít nhất 5 phút nền mỗi người; đo p50/p95 latency, FPS, mất track và lệnh trùng. Nếu không lưu hình/video, vẫn ghi log thời gian và nhãn lượt thử.
- **Công nghệ:** webcam, MediaPipe Hands, bản demo Control OFF cho tới khi bắt đầu lượt thử.
- **Đầu vào:** checkpoint và threshold đã khóa.
- **Đầu ra:** bảng kết quả theo người/hướng và biên bản lỗi.
- **Thời gian/ưu tiên:** 3–5 ngày cộng lịch người tham gia, P0.
- **Nghiệm thu đề xuất:** trung bình ≥90% lượt phát hiện đúng, mỗi hướng ≥80%, mục tiêu ≤1 lệnh sai/10 phút nền gộp, p95 từ cuối cử chỉ đến lệnh ≤500 ms. Ghi tổng thời lượng nền để diễn giải số false commands.
- **Rủi ro/ứng phó:** khác biệt ánh sáng, tay thuận, khoảng cách; ghi điều kiện và không dùng test này để huấn luyện trước báo cáo.

### Giai đoạn 7 — Quyết định chuyển mô hình mặc định

- **Mục tiêu:** chỉ thay checkpoint demo nếu hệ thống đạt tiêu chí đã chốt.
- **Công việc:** so checklist, rà nhãn trái/phải, xác minh F8/F9, trạng thái Control OFF, hoàn tác được sang legacy.
- **Công nghệ:** cấu hình riêng, checkpoint có fingerprint manifest.
- **Đầu vào:** kết quả giai đoạn 3–6.
- **Đầu ra:** quyết định đạt/chưa đạt và phương án demo.
- **Thời gian/ưu tiên:** 0,5–1 ngày, P0.
- **Nghiệm thu:** mọi ngưỡng quan trọng đạt; nếu không, IPN giữ chế độ nghiên cứu và legacy tiếp tục là demo mặc định.
- **Rủi ro/ứng phó:** chuyển mặc định khi chỉ có điểm offline; yêu cầu đủ kết quả webcam và kiểm tra thao tác dừng.

### Giai đoạn 8 — Báo cáo và tái lập

- **Mục tiêu:** trình bày được lý do chọn dữ liệu, kiến trúc và giới hạn.
- **Công việc:** hoàn thiện sơ đồ pipeline, bảng so sánh, số liệu lớp, phân tích false activation, tài liệu môi trường và trích dẫn.
- **Đầu vào:** artifacts và quyết định nghiệm thu.
- **Đầu ra:** báo cáo đồ án, hướng dẫn chạy và gói kết quả tái lập.
- **Thời gian/ưu tiên:** 3–4 ngày, P1.
- **Nghiệm thu:** tách rõ số liệu bài báo, số liệu offline dự án, số liệu webcam; nêu sai khác hash và giới hạn chuyển miền.
- **Rủi ro/ứng phó:** tuyên bố hiệu năng vượt quá bằng chứng; ghi số mẫu hợp lệ, coverage và giới hạn dữ liệu.

## 9. Tiêu chí nghiệm thu tổng thể

### Dữ liệu

- [x] Dẫn nguồn tác giả và giấy phép CC BY 4.0.
- [x] Lưu hash thực nhận và hash công bố; ghi sai khác, không che giấu.
- [x] Xác nhận schema, taxonomy, frame 1-based inclusive, frame count và timeline.
- [x] Chia theo người trước khi tạo cửa sổ; không có người/video chéo split.
- [x] Manifest ghi nhãn gốc, nhãn ứng dụng, cửa sổ, fingerprint và lý do loại mẫu.

### Mô hình và thí nghiệm

- [x] Có baseline luôn nền và LSTM 1×64.
- [x] So sánh tuyệt đối/motion-relative và tối thiểu hai cấu hình kiến trúc với điều kiện công bằng.
- [x] Có đánh giá GT/MediaPipe và tỷ lệ coverage.
- [x] Báo cáo macro-F1, từng lớp, confusion matrix, seed và kết quả theo người.
- [x] Không sử dụng test IPN đã xem để tinh chỉnh; ghi rõ trạng thái test phát triển.

### Webcam và điều khiển

- [ ] Webcam dùng đúng cùng thứ tự landmark, chuẩn hóa, sampling và phép motion như huấn luyện.
- [ ] Mất tay/nền/chuỗi không đủ không phát lệnh.
- [ ] Đã đo người mới, cả bốn hướng, nền, lệnh lặp và latency.
- [ ] Control OFF khi khởi động; F8/F9 hoạt động và có thể khôi phục legacy.
- [x] Giữ checkpoint legacy làm mặc định khi IPN chưa đạt tiêu chí runtime.

### Tài liệu và tái lập

- [x] Có cấu hình, seed, hash, phiên bản thư viện, log, checkpoint và báo cáo theo từng thí nghiệm.
- [x] Trích dẫn IPN HandS, IPN Hand gốc và MediaPipe.
- [x] Phân biệt kết quả IPN 5 lớp với benchmark IPN HandS 14 lớp của bài báo.
- [x] Nêu rõ cử chỉ “throw” khác thao tác vuốt mở tay và kết quả chuyển miền còn giới hạn.

## 10. Rủi ro chính và biện pháp kiểm soát

| Rủi ro | Mức độ | Tác động | Biện pháp |
|---|---|---|---|
| Cử chỉ throw không tương đương vuốt mở tay | Cao | Mô hình tốt offline nhưng sai khi điều khiển | Kiểm tra video/trajectory, đánh giá webcam độc lập; không tuyên bố tương đương |
| GT khi train khác MediaPipe khi chạy | Cao | Suy giảm khả năng chuyển miền | Thí nghiệm GT/MPHands; báo cáo coverage; ưu tiên mô hình có bằng chứng runtime |
| Nền áp đảo và class weight tạo nhiều dự đoán hướng | Cao | Kích hoạt nhầm lệnh OS | Macro metrics, event metrics, threshold, ổn định, cooldown |
| Tập test IPN đã được dùng trong hai thí nghiệm | Cao | Lạc quan do điều chỉnh dựa trên test | Ghi nhận đã xem; validation để chọn; group CV và webcam người mới để xác nhận |
| Mất tay/thiếu lịch sử bị lọc | Cao | Chỉ số cửa sổ hợp lệ quá cao | Báo coverage và tính thất bại ở cấp sự kiện |
| Lệch timeline hoặc dùng nhãn IPN cũ | Cao | Nhãn sai toàn bộ chuỗi | Dùng riêng timeline HandS, xác minh frame count |
| Hash annotation khác công bố | Trung bình | Khó tái lập chính xác | Ghim đúng ZIP, lưu cả hash và số lượng; không tự thay dữ liệu |
| Mất cân bằng giữa bốn hướng | Trung bình | Macro recall/precision bất ổn theo lớp | Class weight từ train, báo cáo từng lớp và theo người |
| Chuyển checkpoint gây hỏng demo | Trung bình | Điều khiển không hoạt động ổn định | Giữ cấu hình legacy, triển khai có thể hoàn tác, kiểm tra Control OFF/F9 |

## 11. Tài liệu tham khảo và tài liệu dự án

1. Benitez-Garcia et al. (2025). [IPN HandS: Efficient Annotation Tool and Dataset for Skeleton-Based Hand Gesture Recognition](https://doi.org/10.3390/app15116321), Applied Sciences 15(11), 6321.
2. [Repository IPN HandS của tác giả: schema, split, checksum và giấy phép](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md).
3. Benitez-Garcia et al. (2021). [IPN Hand: A Video Dataset and Benchmark for Real-Time Continuous Hand Gesture Recognition](https://arxiv.org/abs/2005.02134).
4. Zhang et al. (2020). [MediaPipe Hands: On-device Real-time Hand Tracking](https://arxiv.org/abs/2006.10214).
5. Tài liệu hiện trạng dự án: docs/research/IPN_HANDS_MIGRATION.md, docs/project/ROADMAP.md, configs/ipn_hands.json, configs/ipn_hands_baseline.json.

