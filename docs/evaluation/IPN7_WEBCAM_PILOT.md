# Thử webcam cho IPN HandS 7 lớp

Phiên thử sơ bộ gồm **60 lượt**, chia đều cho bốn hướng Throw và hai cử chỉ Zoom, cùng **5 phút nền**. Mỗi lượt có một nhãn dự kiến và hai mốc bấm tay. Dùng cùng khoảng cách, ánh sáng, góc máy và tay thuận khi so sánh hai cấu hình. Ghi các điều kiện này trong báo cáo. Kết quả một người mô tả phiên thử đó. Nghiệm thu cần các phiên độc lập theo [roadmap](REALTIME_EVALUATION.md#protocol-cần-chạy).

## So sánh hai preset

Chạy hai phiên riêng với cùng người và điều kiện. Mục 1 dùng baseline 0,99. Để thử E5 với nhánh nhận diện chuỗi, chạy `.\run.bat --config configs/ipn_hands_stream7_e5.json run --evaluation-log experiments/ipn_hands/realtime/e5_sequence_01.jsonl` với tên log mới cho từng phiên. Giữ Control OFF, dùng đúng log và CSV theo phiên. [Kết quả replay](STREAM7_E5_SEQUENCE.md).

## Thu phiên thử

Mở [run.bat](../../run.bat) và chọn **1** để chạy mô hình IPN HandS 7 lớp. Menu in đường dẫn JSONL của phiên thử.

1. Giữ **Control OFF** trong toàn bộ phiên. Đợi cửa sổ camera hiện, đưa một tay vào khung hình rồi mở PowerShell thứ hai từ thư mục dự án.
2. Dán đường dẫn log của phiên vào biến `$log`. Chạy các lệnh sau để tự đánh dấu và lưu CSV riêng trong dự án.

```powershell
$log = 'experiments/ipn_hands/realtime/ipn_stream7_123_456.jsonl'
$root = 'experiments/ipn_hands/webcam-ipn7'
$id = [IO.Path]::GetFileNameWithoutExtension($log)
New-Item -ItemType Directory -Path $root -Force | Out-Null
$markers = Join-Path $root "$id-trials.csv"
$report = Join-Path $root "$id-report.json"
.\.venv\Scripts\python.exe scripts/webcam_trials.py mark --log $log --markers $markers
```

3. Giữ tay thực hiện cử chỉ trong tầm camera. Bấm Enter bằng tay còn lại, làm một động tác được yêu cầu rồi bấm Enter ngay khi kết thúc. Công cụ để nghỉ 2 giây giữa các lượt. Khi thử nền, giữ tay trong khung hình ở một phần thời gian và thêm cử động nhẹ hoặc rung nhẹ ở phần còn lại, theo cách giống nhau ở mỗi cấu hình.
4. Khi công cụ báo đã lưu CSV, đợi khoảng một giây rồi bấm **F9** để đóng webcam. Chạy lệnh chấm trong cùng cửa sổ PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/webcam_trials.py score --log $log --markers $markers --output $report
```

## Thử hai cử chỉ nối tiếp

Với E5, ghi riêng các lượt mở rồi chụm, chụm rồi mở, vuốt trái rồi lên và vuốt phải rồi trái. Dùng cùng thứ tự cho baseline. Đánh dấu thời gian từng động tác và kiểm tra hai sự kiện xác nhận đúng nhãn, đúng thứ tự, không lặp. Thử thêm một lượt mở rồi thu tay tự nhiên để kiểm tra kích hoạt nhầm. Trong log, `source=sequence_motion` cho biết xác nhận đến từ nhánh mới. Tách các lượt bổ sung khỏi 60 lượt đơn.

Giữ tay trong khung hình và thử **Throw trái → Throw lên** liền nhau. Với Zoom ở mục **1**, thử mở rồi chụm ngón ngay để kiểm tra rằng chuyển động quay về không tạo thêm lệnh. Sau đó thử mở, giữ yên ngón tại chỗ khoảng nửa giây, rồi chụm để ra lệnh ngược. Giữ Control OFF và xem các sự kiện `gesture_confirmed` trong JSONL trước khi thử gửi lệnh lên ứng dụng.

Mục **1** có thể xác nhận hai hướng Throw nối tiếp dù mô hình chưa dự đoán `BACKGROUND` ở giữa. Khi nhãn mới xuất hiện sau 500 ms, bộ lọc yêu cầu ít nhất hai dự đoán có chuyển động đúng hướng và bằng chứng gần đây trong khoảng đổi hướng tối đa 1.450 ms. Lặp cùng một cử chỉ vẫn qua kiểm tra nhả động tác.

Với `ZIN`, mở khoảng cách giữa ngón cái với ngón trỏ và ngón giữa. Với `ZOT`, chụm các ngón lại. Thực hiện một nhịp tự nhiên, giữ cổ tay tương đối ổn định. Mục **1** xác nhận trực tiếp khi theo dõi được chuyển động rõ của ngón tay. Màn hình hiện cử chỉ vừa nhận ở `Seen` khi điều khiển tắt và lệnh vừa gửi ở `Last` khi điều khiển bật. JSONL ghi xác nhận trực tiếp ở `gesture_confirmed.source=finger_motion`.

Sau một `ZIN` đã xác nhận và khoảng giữ ngón, mục **1** dùng ngưỡng 0,85 cho nhịp chụm mới có dấu hiệu chuyển động gần đây. Nhịp chụm cần ít nhất hai dự đoán có chuyển động và đủ thời gian ổn định. Khung cuối có thể được tính khi ngón vừa dừng để hoàn tất một nhịp chụm đã bắt đầu.

## Đọc kết quả

- `per_gesture` ghi số lượt thử, đúng, bỏ sót, nhầm và số xác nhận lặp theo lớp. Cửa sổ chấm bắt đầu tại mốc bắt đầu lượt và kết thúc 500 ms sau mốc kết thúc. Xác nhận đầu tiên khớp nhãn thì tính đúng. Không có xác nhận thì bỏ sót. Xác nhận đầu tiên thuộc nhãn khác thì tính nhầm. Cùng một nhãn xuất hiện thêm trong lượt thì cộng vào số lặp.
- `background_confirmations_per_minute` tính kích hoạt nhầm trên khoảng nền đã đánh dấu. `confirmations_between_trials` ghi các xác nhận ngoài các khoảng chấm. Chọn một tên phiên riêng cho mỗi lần lặp để giữ được cả hai báo cáo.
- Mốc bấm tay cho biết khoảng chấm gần đúng. Các số này mô tả xác nhận của bộ lọc ở Control OFF. Kiểm tra lệnh thật như chuyển slide, cuộn trang hoặc điều chỉnh âm lượng ở một phiên Control ON riêng và đối chiếu `action_dispatched`.

Cử chỉ **ZIN** tăng âm lượng (`VOLUME UP`) và **ZOT** giảm âm lượng (`VOLUME DOWN`). Khi Control ON, `Last` hiển thị lệnh đã gửi. [Lệnh và checkpoint](../research/CHECKPOINTS.md#ứng-viên-xác-nhận-nhanh-7-lớp)
