# GestureGate theo cử chỉ cho Stream7-E5

> Hồ sơ bước hiệu chỉnh theo từng nhãn. [Kết quả E5 mới nhất](STREAM7_E5_SEQUENCE.md) bổ sung nhận diện chuỗi.

**E5 tăng từ 83 lên 88 lượt đúng trên 175 lượt validation**. F1 sự kiện tăng từ 61,48% lên 64,47%. Baseline vẫn đạt 65,48% và được giữ làm mặc định. So với baseline, E5 nhận đúng ít hơn 4 lượt, giảm 5 lần kích hoạt nhầm nền và có thêm 1 xác nhận sai nhãn.

## Cấu hình đã lưu

[Preset E5](../../configs/ipn_hands_stream7_e5.json) dùng cùng checkpoint seed 2026, epoch 10. Bảng dưới áp dụng cho nhánh dự đoán thông thường. Khi không có quy tắc riêng, dùng ngưỡng chung 0,84, thời gian 100 ms và 3 dự đoán như [đợt hiệu chỉnh trước](STREAM7_E5_REPLAY.md).

| Cử chỉ | Ngưỡng | Ổn định tối thiểu | Dự đoán liên tiếp |
|---|---:|---:|---:|
| SWIPE_LEFT | 0,84 | 100 ms | 3 |
| SWIPE_RIGHT | 0,65 | 50 ms | 2 |
| SWIPE_UP | 0,84 | 100 ms | 3 |
| SWIPE_DOWN | 0,65 | 65 ms | 3 |
| ZOOM_IN | 0,90 | 33 ms | 2 |
| ZOOM_OUT | 0,84 | 100 ms | 3 |

[GestureGate](../../src/hand_tracking/control.py) kiểm tra cả thời gian từ dự đoán hợp lệ đầu tiên và số dự đoán liên tiếp cùng nhãn. Khi mất tay, đổi nhãn hoặc không đạt điều kiện, chuỗi bằng chứng phải bắt đầu lại. Các nhánh hỗ trợ chuyển động, xác nhận trực tiếp bằng ngón tay và quy tắc chuyển cử chỉ vẫn có điều kiện riêng. Thời gian chờ sau lệnh là 750 ms. Các mốc ổn định trong bảng không phải độ trễ toàn hệ thống.

## So sánh trên cùng 28 video của 7 người

Thời lượng nền là 59,3 phút. Baseline dùng 0,99. E5 chung dùng ngưỡng 0,84 cho cả sáu nhãn. E5 riêng dùng bảng trên. Mỗi cử chỉ có tối đa một lượt khớp từ đầu động tác tới 500 ms sau khi kết thúc. F1 sự kiện bằng hai lần số lượt đúng chia cho tổng số lượt thực và số xác nhận. p95 tính trên các lượt khớp theo thời gian video, đặt độ trễ âm về 0.

| Chỉ số | Baseline 0,99 | E5 chung | E5 riêng |
|---|---:|---:|---:|
| Lượt đúng | 92 | 83 | 88 |
| Lượt thiếu xác nhận đúng | 83 | 92 | 87 |
| Tổng xác nhận | 106 | 95 | 98 |
| Sai nhãn | 1 | 4 | 2 |
| Xác nhận lặp | 0 | 0 | 0 |
| Kích hoạt nhầm trong nền | 13 | 8 | 8 |
| Kích hoạt nhầm / 10 phút nền | 2,19 | 1,35 | 1,35 |
| Recall sự kiện | 52,57% | 47,43% | 50,29% |
| Precision sự kiện | 86,79% | 87,37% | 89,80% |
| F1 sự kiện | 65,48% | 61,48% | 64,47% |
| Cặp đúng thứ tự | 0/6 | 0/6 | 0/6 |
| p95 trễ sau kết thúc (ms) | 166,7 | 166,7 | 221,7 |

| Cử chỉ | Baseline 0,99 | E5 chung | E5 riêng |
|---|---:|---:|---:|
| SWIPE_LEFT | 12/28 | 9/28 | 9/28 |
| SWIPE_RIGHT | 13/28 | 11/28 | 13/28 |
| SWIPE_UP | 15/28 | 16/28 | 16/28 |
| SWIPE_DOWN | 17/28 | 15/28 | 17/28 |
| ZOOM_IN | 17/33 | 20/33 | 16/33 |
| ZOOM_OUT | 18/30 | 12/30 | 17/30 |

So với E5 chung, vuốt phải và vuốt xuống tăng 2 lượt đúng mỗi hướng. Chụm ngón tăng 5 nhưng mở ngón giảm 4. Hai nhãn Zoom dùng chung trạng thái chờ và chuyển chiều nên thay đổi một nhãn có thể ảnh hưởng tới nhãn kia. p95 tăng 55 ms trên các lượt khớp. Cả ba cấu hình đều không nhận đủ hai động tác theo thứ tự trong 6 cặp nối tiếp.

E5 riêng vẫn thấp hơn mục tiêu 90% lượt đúng và vượt mức tối đa 1 lần nhầm mỗi 10 phút nền. Ưu tiên kiểm tra vuốt trái, hai chiều Zoom và lệnh nối tiếp trong phiên webcam Control OFF trước khi cân nhắc thay baseline.

## Theo người

| Người | Số lượt | Baseline 0,99 | E5 chung | E5 riêng |
|---|---:|---:|---:|---:|
| 1CM42_18 | 26 | 9 | 7 | 8 |
| 1CM42_32 | 24 | 19 | 16 | 18 |
| 1CM42_7 | 24 | 6 | 5 | 5 |
| 1CV12_6 | 24 | 20 | 18 | 20 |
| 1CV12_8 | 26 | 11 | 11 | 11 |
| 4CM11_14 | 26 | 10 | 9 | 9 |
| 4CM11_15 | 25 | 17 | 17 | 17 |

## Chọn cấu hình

1. [Tạo bộ nhớ đệm](../../scripts/cache_stream7_validation.py) từ luồng dự đoán E5 và tín hiệu chuyển động MPHands trên validation. Kiểm tra checkpoint và manifest, tái lập 83 lượt đúng, 8 lần nhầm nền, 4 sai nhãn và 0 lặp trước khi tìm kiếm.
2. [Tìm kiếm hai vòng](../../scripts/tune_stream7_gate.py) với sáu cặp (ms, số dự đoán) gồm (33, 2), (50, 2), (65, 2), (65, 3), (100, 3), (125, 4). Vòng đầu dùng 9 ngưỡng từ 0,55 đến 0,99. Vòng sau thử thêm một lưới 12 ngưỡng từ 0,45 đến 0,94 quanh cấu hình đã chọn. Mỗi vòng thay từng nhãn, dùng chênh lệch số lượt để đề xuất tối đa 40 tổ hợp, rồi chạy lại toàn bộ chuỗi với từng tổ hợp được chấm.
3. Trong 811 cấu hình khác nhau, chọn F1 sự kiện cao nhất với tối đa 8 kích hoạt nhầm nền, 4 sai nhãn và 0 lặp. Nếu hòa, ưu tiên nhiều lượt đúng, rồi ít sai nhãn và ít nhầm nền. Kết quả là tốt nhất trong phạm vi tìm kiếm này.
4. Chạy lại từ dữ liệu gốc cho cả ba cấu hình. Baseline và E5 chung khớp báo cáo cũ theo tổng và từng người. E5 riêng khớp các số đếm khi tìm kiếm. Không dùng test hay huấn luyện lại. Tập validation đã dùng để chọn tham số nên chưa thể kết luận hiệu quả trên người mới.

## Tái lập từ thư mục gốc

Dùng thư mục đầu ra mới và giữ nguyên checkpoint, manifest cùng nguồn MPHands. Bỏ hai lệnh tạo bộ nhớ đệm và tìm kiếm nếu chỉ muốn tái lập ba báo cáo.

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$out = "experiments/local-artifacts/ipn-hands-stream7/e5-e7-v1/gate-reproduction"
$e5 = "configs/ipn_hands_stream7_e5.json"
$py = ".\.venv\Scripts\python.exe"
$replay = "scripts/evaluate_ipn_runtime_gate.py"
& $py scripts/cache_stream7_validation.py $e5 "$out/streams"
& $py scripts/tune_stream7_gate.py $e5 $out --workers 5
& $py $replay --config configs/ipn_hands_stream7.json --thresholds 0.99 --output "$out/baseline.json"
& $py $replay --config $e5 --no-sequence-motion --global-only --thresholds 0.84 --output "$out/shared.json"
& $py $replay --config $e5 --no-sequence-motion --output "$out/optimized.json"
```

Hồ sơ gốc nằm tại `experiments/local-artifacts/ipn-hands-stream7/e5-e7-v1/gate-v1/`. Tệp `selection.json` chứa quy tắc đã chọn và `search.jsonl` lưu thông số cùng số lượt đúng, nhầm nền, sai nhãn và lặp. Trong báo cáo tối ưu, 0,84 là giá trị dự phòng. Xem `runtime_gate.gesture_gate` để biết thông số từng nhãn.

- SHA-256 baseline `b9d61f2705e12490cc2a0042d9a90cd6e7846ad238189312524393555f8366a8`
- SHA-256 E5 `0251fe655e352f1664f44898be0de1bfe4163443353eea73109429ca3050ad7f`
- SHA-256 manifest `5dc745cbe28e3e0a94a230c8a0d5761768aebe97c7bce8d522ba32a3a4512b0f`

[Thử webcam](IPN7_WEBCAM_PILOT.md) · [Tiêu chí nghiệm thu](REALTIME_EVALUATION.md)
