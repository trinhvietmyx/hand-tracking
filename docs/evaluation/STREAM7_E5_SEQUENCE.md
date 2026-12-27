# Stream7-E5 · Vuốt trái và chuyển chiều Zoom

E5 mới nhận đúng **100/175 lượt**, so với 88 của E5 trước và 92 của baseline. F1 sự kiện tăng từ 64,47% lên **70,42%**. Nhánh mới chỉ bật trong [preset E5](../../configs/ipn_hands_stream7_e5.json). Menu mặc định vẫn chạy baseline.

## Kết quả replay

Ba lần chạy dùng cùng 28 video MPHands thuộc 7 người validation, 175 cử chỉ và 59,27 phút nền. E5 trước là [bản có ngưỡng riêng từng cử chỉ](STREAM7_E5_GATE.md). Hai bản E5 dùng cùng trọng số, cùng bảng ngưỡng, cùng số dự đoán và thời gian ổn định.

| Chỉ số | Baseline 0,99 | E5 trước | E5 mới |
|---|---:|---:|---:|
| Lượt đúng | 92 | 88 | 100 |
| Lượt thiếu xác nhận đúng | 83 | 87 | 75 |
| Tổng xác nhận | 106 | 98 | 109 |
| Sai nhãn | 1 | 2 | 2 |
| Xác nhận lặp | 0 | 0 | 0 |
| Kích hoạt nhầm trong nền | 13 | 8 | 7 |
| Kích hoạt nhầm / 10 phút nền | 2,19 | 1,35 | 1,18 |
| Recall sự kiện | 52,57% | 50,29% | 57,14% |
| Precision sự kiện | 86,79% | 89,80% | 91,74% |
| F1 sự kiện | 65,48% | 64,47% | 70,42% |
| Cặp đúng thứ tự | 0/6 | 0/6 | 4/6 |
| p95 trễ sau kết thúc (ms) | 166,7 | 221,7 | 200,0 |

| Cử chỉ | Baseline 0,99 | E5 trước | E5 mới |
|---|---:|---:|---:|
| SWIPE_LEFT | 12/28 | 9/28 | 13/28 |
| SWIPE_RIGHT | 13/28 | 13/28 | 13/28 |
| SWIPE_UP | 15/28 | 16/28 | 16/28 |
| SWIPE_DOWN | 17/28 | 17/28 | 17/28 |
| ZOOM_IN | 17/33 | 16/33 | 18/33 |
| ZOOM_OUT | 18/30 | 17/30 | 23/30 |

So với E5 trước, vuốt trái tăng 4 lượt đúng, mở ngón tăng 2 và chụm ngón tăng 6. Ba hướng vuốt còn lại giữ nguyên số lượt đúng. So với baseline, E5 mới giảm 6 lần nhầm nền nhưng thêm 1 lần sai nhãn và p95 cao hơn 33,3 ms.

## Cử chỉ nối tiếp

Sáu cặp đều là **hai cử chỉ Zoom khác chiều liền nhau**. Có 5 cặp mở rồi chụm và 1 cặp chụm rồi mở. E5 nhận đủ hai nhãn theo đúng thứ tự ở 4/5 cặp mở rồi chụm và 0/1 cặp chiều ngược lại. Không có cặp vuốt liên tiếp trong tập này. Không suy rộng tỷ lệ 4/6 cho mọi chuỗi cử chỉ.

| Mã người có cặp | Cặp đúng / tổng cặp của E5 mới |
|---|---:|
| 1CM42_18 | 2/2 |
| 1CV12_8 | 1/2 |
| 4CM11_14 | 1/1 |
| 4CM11_15 | 0/1 |

## Số lượt đúng theo người

| Người | Số lượt | Baseline 0,99 | E5 trước | E5 mới |
|---|---:|---:|---:|---:|
| 1CM42_18 | 26 | 9 | 8 | 11 |
| 1CM42_32 | 24 | 19 | 18 | 18 |
| 1CM42_7 | 24 | 6 | 5 | 6 |
| 1CV12_6 | 24 | 20 | 20 | 20 |
| 1CV12_8 | 26 | 11 | 11 | 14 |
| 4CM11_14 | 26 | 10 | 9 | 14 |
| 4CM11_15 | 25 | 17 | 17 | 17 |

## Cơ chế xác nhận

- [SequenceMotion](../../src/hand_tracking/sequence_motion.py) đọc các điểm mốc đã quan sát trên dòng thời gian camera. Không dùng nhãn thật để xác nhận. Nguồn xác nhận mới được ghi là `sequence_motion` trong log.
- **Vuốt trái.** Kiểm tra cổ tay dịch trái, các ngón chuyển từ hướng lên sang trái và giữ hướng cuối ít nhất 30 ms. Chỉ xét chuyển động trong 475 ms gần nhất. Xóa lịch sử khi khoảng trống quá 220 ms, nhiều tay hoặc điểm mốc không hợp lệ. Bộ lọc giữ cơ chế chống phát lệnh khi tay quay lại.
- **Zoom.** Đo khoảng cách ngón cái tới cả ngón trỏ và ngón giữa theo kích thước lòng bàn tay. Kiểm tra hai tư thế đầu và cuối đã giữ ổn định, biên độ, độ dịch cổ tay và chuyển động các ngón còn lại. Trong 650 ms đầu khi bắt đầu theo dõi, một động tác mở rõ có thể được xác nhận trước khi LSTM đủ mẫu.
- **Đổi chiều.** [GestureGate](../../src/hand_tracking/control.py) cho phép tín hiệu ngược chiều có đủ bằng chứng trong khoảng 300–750 ms từ xác nhận Zoom trước. Nhánh chụm nhanh yêu cầu quan sát đủ chu trình chụm, mở và chụm lại. Sau khi mất tay ít nhất 1 giây và hết cooldown, E5 bỏ trạng thái Zoom cũ khi tay trở lại. Các nhánh LSTM và theo dõi ngón tay trước đây vẫn hoạt động.
- F8 xóa lịch sử nhánh mới. Khi so sánh webcam, dùng Control OFF và ghi phiên riêng cho từng preset. Đối chiếu cả động tác chủ đích và động tác đưa tay về nghỉ.

## Giới hạn

Cửa sổ ghép sự kiện kéo dài tới 500 ms sau khi cử chỉ kết thúc. Mỗi lượt thật khớp tối đa một lần. Precision là số lượt đúng chia tổng xác nhận. F1 sự kiện bằng hai lần số lượt đúng chia tổng số lượt thật và số xác nhận. p95 tính trên các lượt đúng theo mốc video, với độ trễ âm đặt bằng 0.

Đã xem lỗi và hiệu chỉnh quy tắc trên chính tập validation này. Không nạp tập test, không huấn luyện lại và không gửi lệnh hệ điều hành. Đây là kết quả thăm dò. Recall 57,14% còn dưới mục tiêu 90% và 1,18 lần nhầm mỗi 10 phút vẫn vượt mức đề xuất 1 lần. Cần [thử webcam](IPN7_WEBCAM_PILOT.md) trên người mới, nhất là chụm rồi mở, hai hướng vuốt nối tiếp và trường hợp vô tình thu tay.

## Tái lập

Từ gốc dự án, dùng đường dẫn đầu ra mới. Tùy chọn `--no-sequence-motion` giữ nguyên ngưỡng từng nhãn và tắt riêng nhánh mới để đối chiếu.

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$out = "experiments/local-artifacts/ipn-hands-stream7/e5-e7-v1/sequence-reproduction"
$py = ".\.venv\Scripts\python.exe"
$script = "scripts/evaluate_ipn_runtime_gate.py"
$e5 = "configs/ipn_hands_stream7_e5.json"
& $py $script --config configs/ipn_hands_stream7.json --thresholds 0.99 --output "$out/baseline.json"
& $py $script --config $e5 --no-sequence-motion --output "$out/previous.json"
& $py $script --config $e5 --output "$out/optimized.json"
```

Hồ sơ gốc ở `experiments/local-artifacts/ipn-hands-stream7/e5-e7-v1/sequence-v1/`. Hai báo cáo đối chứng trùng kết quả tổng và từng người của đợt trước. Tệp `before.json` lưu preset E5 trước thay đổi.

- SHA-256 baseline `b9d61f2705e12490cc2a0042d9a90cd6e7846ad238189312524393555f8366a8`
- SHA-256 E5 `0251fe655e352f1664f44898be0de1bfe4163443353eea73109429ca3050ad7f`
- SHA-256 manifest `5dc745cbe28e3e0a94a230c8a0d5761768aebe97c7bce8d522ba32a3a4512b0f`
