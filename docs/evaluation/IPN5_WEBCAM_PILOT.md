# Kịch bản thử webcam IPN HandS 5 lớp

Buổi thử kỹ thuật gồm **40 lượt cử chỉ của một người** và **5 phút nền**. Dùng [CSV đã điền thứ tự lượt](ipn5_webcam_pilot_trials.csv) và `configs/ipn_hands_candidate.json`. Có thể dùng kết quả để chọn cấu hình demo và ghi nhận lỗi. Giao thức [nghiệm thu độc lập](REALTIME_EVALUATION.md#protocol-cần-chạy) cần tối thiểu 5 người mới.

## Chuẩn bị và ghi log

- Chọn một tay và giữ nguyên trong phiên. Đặt camera ngang tầm tay, đo khoảng cách từ tay ở vị trí nghỉ đến camera. Hướng trái/phải tính theo ảnh xem trước đã lật gương.
- Mở tài liệu hoặc ứng dụng thử với nội dung có thể chuyển trang và cuộn. Bấm thử phím `Left`/`Right` và con lăn ở vị trí giữa nội dung. Nếu cần hai ứng dụng, hướng ngang dùng trình chiếu, hướng dọc dùng một trang dài. Giữ ứng dụng đích có focus và đặt con trỏ trên vùng cuộn trước khi bắt đầu lượt.
- Khởi động ở Control OFF. Làm nóng một lượt mỗi hướng ngoài 40 lượt để kiểm tra tay, vùng nhìn và việc ứng dụng đích đứng yên khi Control OFF. Bật F8 trước khi bắt đầu đo. Giữ Control ON trong 40 lượt và 5 phút nền. Dùng F8 để tạm dừng khi cần chỉnh máy hoặc ứng dụng. Bật lại trước lượt kế tiếp. Dùng F9 để kết thúc phiên.

Chạy đoạn sau trong PowerShell tại thư mục gốc repo. Đổi `P01` thành mã ẩn danh của người thử nếu cần. Mỗi lần chạy tạo một thư mục riêng trên ổ D, điền mã phiên vào CSV và lưu JSONL cạnh CSV.

```powershell
$participant = 'P01'
$sessionId = 'ipn5_{0}_{1}' -f $participant, (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$sessionDir = Join-Path 'D:\DataApp\DevCache\hand-tracking\webcam-ipn5' $sessionId
$null = New-Item -ItemType Directory -Path $sessionDir -ErrorAction Stop
$csvPath = Join-Path $sessionDir 'trials.csv'
$logPath = Join-Path $sessionDir "$sessionId.jsonl"

Import-Csv -LiteralPath '.\docs\evaluation\ipn5_webcam_pilot_trials.csv' -Encoding UTF8 |
    ForEach-Object {
        $_.session_id = $sessionId
        $_.participant_code = $participant
        $_
    } | Export-Csv -LiteralPath $csvPath -NoTypeInformation -Encoding UTF8 -NoClobber -ErrorAction Stop

Write-Host "CSV: $csvPath"
Write-Host "JSONL: $logPath"
.\run.bat --config configs/ipn_hands_candidate.json run --evaluation-log "$logPath"
```

## 40 lượt cử chỉ

Thực hiện mỗi lượt theo nhịp **ra hiệu → thực hiện một lần → quan sát 1,5 giây sau khi cử chỉ kết thúc → đưa tay về vị trí nghỉ → chờ ít nhất 2 giây**. Giữ cử chỉ trong khung hình. Trong khoảng chuyển giữa lượt, ghi chú riêng nếu ứng dụng phát lệnh bất ngờ. Nếu buổi thử bị gián đoạn, ghi rõ lý do vào dòng đã có và giữ nguyên mã lượt.

- **A · T01–T08 · Chuẩn.** Ánh sáng đều, 60 cm, góc 0°, tốc độ thường. Thứ tự **Trái, Lên, Phải, Xuống, Lên, Trái, Xuống, Phải**.
- **B · T09–T16 · Xa hơn.** Ánh sáng đều, 85 cm, góc 0°, tốc độ thường. Thứ tự **Xuống, Phải, Lên, Trái, Phải, Xuống, Trái, Lên**.
- **C · T17–T24 · Lệch góc.** Ánh sáng đều, 60 cm, lệch ngang khoảng 20° so với trục nhìn thẳng, tốc độ thường. Thứ tự **Phải, Xuống, Trái, Lên, Xuống, Lên, Phải, Trái**.
- **D · T25–T32 · Ánh sáng thấp hơn.** 60 cm, góc 0°, tốc độ thường. Giảm độ sáng so với A, vẫn nhìn rõ tay. Thứ tự **Lên, Trái, Xuống, Phải, Trái, Phải, Lên, Xuống**.
- **E · T33–T40 · Chậm hơn.** Ánh sáng đều, 60 cm, góc 0°, mỗi cử chỉ khoảng 0,45–0,60 giây. Thứ tự **Trái, Xuống, Lên, Phải, Lên, Phải, Xuống, Trái**.

Mỗi khối có hai lượt cho mỗi hướng. Tốc độ thường khoảng 0,25–0,40 giây. Ghi điều kiện thực tế vào CSV nếu khác thiết lập dự kiến. Mã `SWIPE_LEFT`, `SWIPE_RIGHT`, `SWIPE_UP`, `SWIPE_DOWN` lần lượt có lệnh dự kiến `PREV SLIDE`, `NEXT SLIDE`, `SCROLL UP`, `SCROLL DOWN`.

## 5 phút nền

Quay về điều kiện chuẩn, giữ Control ON và thực hiện từng đoạn đủ **60 giây**. Đánh dấu đầu và cuối mỗi đoạn. Ghi riêng thời gian chuyển tư thế giữa các đoạn.

1. `BG01` · Giữ tay nghỉ trong khung hình.
2. `BG02` · Không có tay trong khung hình.
3. `BG03` · Chỉ tay, co duỗi ngón tại chỗ và giữ cổ tay tương đối yên.
4. `BG04` · Đổi tư thế nhẹ, cho tay khuất ngắn rồi xuất hiện lại. Tránh động tác Throw rõ ràng.
5. `BG05` · Giữ tay nghỉ ở khoảng 85 cm.

Trong CSV, ghi số giây thực đo ở `background_duration_s` và đếm `action_dispatched` trong từng đoạn vào `background_false_activation_count`. Dùng `background_false_activation=1` nếu có ít nhất một lệnh và `0` nếu đã quan sát đủ đoạn mà không có lệnh. Báo cáo số lệnh theo tổng số phút nền đã đo.

## Điền CSV và đối chiếu JSONL

- `trial_start_monotonic_ms`, `gesture_end_monotonic_ms`, `trial_end_monotonic_ms` là mốc bắt đầu, kết thúc động tác và hết thời gian quan sát. Dòng nền chỉ cần mốc đầu và cuối. Dùng cùng đồng hồ monotonic của máy chạy app. Các mốc này do người thử đánh dấu. App ghi telemetry liên tục theo khung hình.
- `detected_gesture` và `detected_at_monotonic_ms` lấy từ `gesture_confirmed.gesture` và `gesture_confirmed.timestamp_ms` của xác nhận đầu tiên trong cửa sổ lượt. Nếu đã quan sát đủ lượt và không có xác nhận thì để trống hai trường này, ghi `trial_result=MISSED`. Ghi `track_lost=1` nếu thấy mất dấu trong khi thực hiện cử chỉ. Có thể đối chiếu các dòng `frame` với `valid_hand=false`.
- `command_dispatched` lấy `action` từ sự kiện `action_dispatched` đầu tiên trong cửa sổ lượt. `command_count` đếm mọi lần gửi lệnh trong cửa sổ. Đặt `duplicate_command=1` nếu cùng lệnh được gửi lại trong một lượt. Dùng `target_effect_ok=1` nếu thấy ứng dụng đích thực hiện đúng tác động của lệnh đầu, `0` nếu thấy tác động sai hoặc không thấy tác động. Nếu chưa kiểm tra được thì để trống.
- `trial_result` dùng `OK` nếu hướng đúng và ứng dụng thực hiện đúng một lệnh, `WRONG_GESTURE` nếu xác nhận đầu sai hướng, `ACTION_ERROR` nếu đã xác nhận đúng nhưng không gửi được lệnh hoặc ghi `action_error`, `WRONG_EFFECT` nếu lệnh đầu đã gửi nhưng hiệu ứng sai, `EXTRA_COMMAND` nếu lệnh đầu đúng và có thêm lệnh trong lượt. Chỉ dùng `INVALID` cho gián đoạn ngoài phép thử như ứng dụng đích mất focus trước khi ra hiệu. Giữ dòng và ghi lý do. Lượt mất tracking trong khi thử vẫn được tính.
- `command_dispatched_at_monotonic_ms` lấy `dispatched_at_monotonic_ms` của lệnh đúng đầu tiên. Điền `end_to_dispatch_ms` bằng mốc này trừ `gesture_end_monotonic_ms`. Giữ giá trị âm nếu gửi lệnh trước khi động tác kết thúc. Chỉ tổng hợp p50/p95 trên lượt có mốc đáng tin cậy và ghi số lượt được tính. Nếu thiếu mốc hoặc chỉ ước lượng thô, để trống `end_to_dispatch_ms` và ghi phương pháp trong `notes`.

Nếu có người quan sát, có thể mở thêm một PowerShell cạnh ứng dụng đích và chạy đồng hồ sau trước buổi thử. Người quan sát đọc mốc mà không đổi focus của ứng dụng đích. Các mốc đọc bằng mắt là xấp xỉ, phù hợp để khoanh vùng lượt trong log. Ghi rõ cách đo và sai số ước tính trước khi sử dụng cho thống kê độ trễ. Dừng đồng hồ bằng Ctrl+C sau khi kết thúc app.

```powershell
$clock = @'
import time
while True:
    print(f'\r{time.monotonic_ns() // 1_000_000} ms', end='', flush=True)
    time.sleep(0.1)
'@
.\.venv\Scripts\python.exe -c $clock
```

Sau F9, kiểm tra `session_started` có đúng `session_id` và `session_ended` có `status=completed`. FPS của cả phiên có trong `average_processing_fps` ở bản tóm tắt PowerShell. Nếu chỉ còn JSONL, tính FPS trong từng khoảng quan sát từ `(số frame - 1) × 1000 / (timestamp cuối - timestamp đầu)` khi có ít nhất hai frame. Tổng hợp số lượt đúng trên số lượt hợp lệ theo từng hướng, số lượt bỏ sót, lệnh lặp và số lệnh trong 5 phút nền.

```powershell
Get-Content -LiteralPath $logPath -TotalCount 1 | ConvertFrom-Json
Get-Content -LiteralPath $logPath -Tail 1 | ConvertFrom-Json
```
