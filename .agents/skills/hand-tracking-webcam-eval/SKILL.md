---
name: hand-tracking-webcam-eval
description: Chấm điểm và so sánh các cấu hình nhận diện cử chỉ IPN HandS 7 lớp của repo hand-tracking qua thử webcam sơ bộ hoặc từ log JSONL, mốc CSV và báo cáo chấm điểm sẵn có.
---

# Đánh giá webcam IPN HandS 7 lớp

Chạy lệnh từ thư mục gốc repo. Dùng [quy trình thử webcam IPN 7 lớp](../../../docs/evaluation/IPN7_WEBCAM_PILOT.md) để thu dữ liệu và [scripts/webcam_trials.py](../../../scripts/webcam_trials.py) để chấm.

## Chọn cấu hình và dữ liệu

- Dùng cấu hình người dùng chỉ định. Nếu cần chọn cặp mặc định, dùng `configs/ipn_hands_stream7.json` (menu chính **1**) và `configs/ipn_hands_zoom7.json` (Nâng cao **3**, bản đối chứng). `configs/ipn_hands_continuous7.json` ở Nâng cao **1** là cấu hình luồng liên tục.
- Nếu đã có báo cáo JSON của `score`, dùng báo cáo đó. Nếu có JSONL và CSV, chấm từng cặp cùng `session_id`. Đối chiếu cấu hình theo thông tin lúc chạy hoặc nhật ký phiên và đối chiếu `checkpoint_sha256` khi có. Tên log tự đặt và hash checkpoint riêng lẻ có thể chưa đủ để xác định cấu hình. Ghi rõ phiên nào chưa xác định được cấu hình trước khi so sánh theo nhóm.
- Nếu cần thu mới, mỗi cấu hình có phiên riêng. Giữ cùng người thử, camera, góc, khoảng cách, ánh sáng, tay thuận và cách thực hiện. Ghi lại thứ tự chạy và mọi khác biệt. Phiên chuẩn dùng 10 lượt cho mỗi cử chỉ Throw trái/phải/lên/xuống và hai cử chỉ Zoom, cùng 5 phút nền. Nếu rút ngắn, dùng cùng số lượt và thời lượng nền cho các cấu hình, rồi ghi rõ đây là phiên rút gọn.

## Thu phiên mới và chấm điểm

1. Kiểm tra cấu hình và các tệp mô hình bằng `.\run.bat --config $config check`. Chọn mục tương ứng trong `run.bat` và lấy đường dẫn JSONL in ra. Với cấu hình chỉ định qua CLI, đặt `$log` thành đường dẫn JSONL mới dưới `D:\DataApp\DevCache\hand-tracking\webcam-ipn7` và chạy `.\run.bat --config $config run --evaluation-log $log`. Giữ **Control OFF** suốt phiên.
2. Khi cửa sổ camera đã có khung hình, đặt `$log` trong PowerShell thứ hai trên cùng máy thành đường dẫn log đang ghi. Tạo CSV và báo cáo riêng theo phiên. Người thử làm động tác và bấm Enter tại hai mốc của từng lượt theo hướng dẫn của `mark`.

   ```powershell
   $root = 'D:\DataApp\DevCache\hand-tracking\webcam-ipn7'
   New-Item -ItemType Directory -Path $root -Force | Out-Null
   $id = [IO.Path]::GetFileNameWithoutExtension($log)
   $markers = Join-Path $root "$id-trials.csv"
   $report = Join-Path $root "$id-report.json"
   .\.venv\Scripts\python.exe scripts/webcam_trials.py mark --log $log --markers $markers
   ```

3. Khi `mark` chạy xong, chờ khoảng một giây rồi nhấn **F9** để ứng dụng ghi `session_ended`. Sau đó chạy `score`. Với phiên đã có CSV, bỏ qua `mark` và trỏ `$markers` đến CSV gốc. Dùng đường dẫn đầu ra mới vì script mở tệp ở chế độ tạo mới.

   ```powershell
   .\.venv\Scripts\python.exe scripts/webcam_trials.py score --log $log --markers $markers --output $report
   ```

Nếu `score` từ chối, xử lý nguyên nhân theo thông báo. Log phải kết thúc với `status: completed`, CSV phải cùng phiên và toàn bộ cửa sổ chấm phải nằm trong các khung hình đã ghi. Nếu phiên thiếu dữ liệu, ghi lại phần thiếu và dùng phiên mới khi cần so sánh đủ lượt. Giữ nguyên mốc đo và log gốc.

## So sánh kết quả

- Nêu cấu hình, `session_id`, checkpoint, điều kiện và số lượt của mỗi phiên. Lập bảng tổng số đúng/tổng lượt và tỷ lệ đúng, số bỏ sót, số sai nhãn, số xác nhận lặp, số kích hoạt trong nền/thời lượng nền và số kích hoạt mỗi phút nền. Báo riêng `confirmations_between_trials` vì các xác nhận này ở ngoài cửa sổ chấm.
- Dùng `per_gesture` để so sánh từng cử chỉ và chỉ ra thay đổi lớn nhất. `score` xét xác nhận đầu tiên trong khoảng từ lúc bắt đầu đến 500 ms sau khi kết thúc cử chỉ, rồi đếm các lần lặp theo nhãn. Khi cần xem các lượt nhầm hoặc lặp, dùng `trials` và chuỗi `gesture_confirmed`. Phần thử cử chỉ nối tiếp trong tài liệu có thể giúp kiểm tra thêm lỗi Throw hoặc Zoom.
- Nếu gộp nhiều phiên tương đương, giữ số liệu từng phiên và tính tỷ lệ từ tổng số đúng chia tổng lượt, hoặc tổng kích hoạt trong nền chia tổng phút nền. Giá trị `null` nghĩa là thiếu mẫu số. Nêu rõ nếu điều kiện hoặc phạm vi thử khác nhau trước khi diễn giải chênh lệch.
- Gọi kết quả là **thử webcam sơ bộ ở Control OFF**, đo xác nhận cử chỉ. Khi cần nghiệm thu với người tham gia độc lập hoặc đo phát lệnh thật và độ trễ, xem [quy trình đánh giá thời gian thực](../../../docs/evaluation/REALTIME_EVALUATION.md#protocol-cần-chạy).
