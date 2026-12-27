# Replay Stream7 · Baseline và E5

Trên cùng **28 video validation của 7 người**, baseline giữ ngưỡng 0,99 và nhận đúng 92/175 lượt. E5 ở ngưỡng 0,99 chỉ nhận đúng 47 lượt. Sau khi chọn ngưỡng chung **0,84**, E5 nhận đúng **83/175** với **8 kích hoạt nhầm** trong 59,3 phút nền.

**Giữ baseline làm mặc định.** So với E5 ở 0,99, ngưỡng 0,84 tăng 36 lượt đúng, đồng thời thêm 8 lần nhầm nền và 3 xác nhận sai nhãn. So với baseline, E5 giảm 5 lần nhầm nền nhưng nhận đúng ít hơn 9 lượt. F1 sự kiện thấp hơn 4,00 điểm phần trăm. Cả hai còn cách mục tiêu recall 90% và tối đa 1 lần nhầm mỗi 10 phút nền.

E5 ở 0,84 nhận thêm 3 lượt mở ngón và 1 lượt vuốt lên so với baseline. Chụm ngón giảm nhiều nhất, từ 18 xuống 12 lượt đúng. Cả hai đều không nhận đủ hai cử chỉ theo thứ tự trong 6 cặp liền nhau. Cần kiểm tra riêng chuyển chiều Zoom và bỏ sót vuốt ngang khi thử webcam.

> Hồ sơ giai đoạn dùng ngưỡng chung. [E5 hiện tại dùng quy tắc theo từng cử chỉ](STREAM7_E5_GATE.md). Thêm `--no-sequence-motion --global-only` như lệnh dưới đây để tái lập giai đoạn này.

## Kết quả theo sự kiện

| Chỉ số | Baseline 0,99 | E5 0,99 | E5 0,84 |
|---|---:|---:|---:|
| Lượt đúng | 92 | 47 | 83 |
| Lượt thiếu xác nhận đúng | 83 | 128 | 92 |
| Tổng xác nhận | 106 | 48 | 95 |
| Sai nhãn | 1 | 1 | 4 |
| Xác nhận lặp | 0 | 0 | 0 |
| Kích hoạt nhầm trong nền | 13 | 0 | 8 |
| Kích hoạt nhầm / 10 phút nền | 2,19 | 0,00 | 1,35 |
| Recall sự kiện | 52,57% | 26,86% | 47,43% |
| Precision sự kiện | 86,79% | 97,92% | 87,37% |
| F1 sự kiện | 65,48% | 42,15% | 61,48% |
| Cặp đúng thứ tự | 0/6 | 0/6 | 0/6 |
| p95 trễ sau kết thúc (ms) | 166,7 | 136,7 | 166,7 |

| Cử chỉ | Baseline 0,99 | E5 0,99 | E5 0,84 |
|---|---:|---:|---:|
| SWIPE_LEFT | 12/28 | 6/28 | 9/28 |
| SWIPE_RIGHT | 13/28 | 11/28 | 11/28 |
| SWIPE_UP | 15/28 | 13/28 | 16/28 |
| SWIPE_DOWN | 17/28 | 10/28 | 15/28 |
| ZOOM_IN | 17/33 | 7/33 | 20/33 |
| ZOOM_OUT | 18/30 | 0/30 | 12/30 |

## Cách đọc kết quả

- Đây là phát lại chuỗi điểm mốc MPHands theo thời gian, gồm cả bộ xác nhận, nhánh chuyển động ngón tay và quy tắc riêng theo hướng. Chỉ thay `confidence_threshold` của E5. Các ngưỡng riêng, khởi động sớm, thời gian ổn định, số dự đoán tối thiểu và cooldown giữ nguyên.
- Một lượt được tính đúng khi có xác nhận đúng nhãn từ lúc bắt đầu đến 500 ms sau khi kết thúc. Mỗi lượt ghép tối đa một lần. Một xác nhận sai nhãn có thể trùng với lượt thiếu xác nhận đúng. Không cộng hai cột này để tính số lượt. Các xác nhận không khớp được phân thành sai nhãn, lặp hoặc nhầm nền theo [mã chấm sự kiện](../../src/hand_tracking/runtime_replay.py).
- Precision = số lượt đúng / tổng xác nhận. Recall = số lượt đúng / 175. F1 sự kiện = 2 × số lượt đúng / (175 + tổng xác nhận). [Macro-F1 trên cửa sổ](../research/STREAM7_E5_E7.md) đo một nhiệm vụ khác.
- p95 chỉ tính lượt khớp, quy thời điểm xác nhận trước khi kết thúc về độ trễ 0. Đây là thời gian theo mốc video. Chưa đo độ trễ gửi lệnh hệ điều hành hay FPS webcam.

## Lượt đúng theo người

| Người | Số lượt | Baseline 0,99 | E5 0,99 | E5 0,84 |
|---|---:|---:|---:|---:|
| 1CM42_18 | 26 | 9 | 3 | 7 |
| 1CM42_32 | 24 | 19 | 10 | 16 |
| 1CM42_7 | 24 | 6 | 3 | 5 |
| 1CV12_6 | 24 | 20 | 9 | 18 |
| 1CV12_8 | 26 | 11 | 9 | 11 |
| 4CM11_14 | 26 | 10 | 4 | 9 |
| 4CM11_15 | 25 | 17 | 9 | 17 |

## Hiệu chỉnh ngưỡng

Dùng [quy tắc một sai số chuẩn của dự án](../../src/hand_tracking/runtime_replay.py#L185). Với mỗi ngưỡng, tính trung bình recall các cử chỉ của từng người, sau đó lấy trung bình bảy người. Giữ các ngưỡng có điểm ít nhất 41,75%, bằng điểm cao nhất trừ một sai số chuẩn tại điểm đó. Trong nhóm này, chọn tỷ lệ kích hoạt nhầm nền thấp nhất. Nếu bằng nhau, ưu tiên điểm theo người cao hơn, rồi ngưỡng thấp hơn.

Ngưỡng 0,84 và 0,90 cùng có 8 lần nhầm nền. Ngưỡng 0,84 thắng nhờ macro-recall trung bình theo người 47,30% so với 46,35%, dù có 4 xác nhận sai nhãn so với 1 ở 0,90. Ngưỡng 0,82 đạt F1 sự kiện cao hơn một chút (61,54%) nhưng có 9 lần nhầm nền. Quy tắc lựa chọn ưu tiên số lần nhầm nền trong nhóm đủ điều kiện.

Lượt đầu quét 17 ngưỡng và chọn 0,90. Lượt hai bổ sung 13 ngưỡng, tập trung quanh vùng 0,80–0,92. Đã đối chiếu cả chỉ số tổng và từng người ở 17 ngưỡng trùng nhau. Hai lượt dùng lại cùng validation. Kết quả hiệu chỉnh cần được kiểm tra trên người mới. Tập test không được nạp trong hai lượt.

| Ngưỡng E5 | Macro-recall TB theo người | Đủ điều kiện | Đúng | Nhầm nền | Sai nhãn | Lặp | F1 sự kiện |
|---:|---:|:---:|---:|---:|---:|---:|---:|
| 0,5 | 50,04% | Có | 88 | 26 | 15 | 0 | 57,89% |
| 0,6 | 48,85% | Có | 86 | 19 | 12 | 0 | 58,90% |
| 0,7 | 48,37% | Có | 85 | 14 | 10 | 0 | 59,86% |
| 0,75 | 48,49% | Có | 85 | 12 | 10 | 0 | 60,28% |
| 0,8 | 47,90% | Có | 84 | 9 | 7 | 0 | 61,09% |
| 0,81 | 47,90% | Có | 84 | 9 | 6 | 0 | 61,31% |
| 0,82 | 47,90% | Có | 84 | 9 | 5 | 0 | 61,54% |
| 0,83 | 47,30% | Có | 83 | 9 | 5 | 0 | 61,03% |
| 0,84 | 47,30% | Có | 83 | 8 | 4 | 0 | 61,48% |
| 0,85 | 46,23% | Có | 81 | 8 | 4 | 0 | 60,45% |
| 0,86 | 45,63% | Có | 80 | 8 | 4 | 0 | 59,93% |
| 0,87 | 46,23% | Có | 81 | 8 | 3 | 0 | 60,67% |
| 0,88 | 46,23% | Có | 81 | 8 | 3 | 0 | 60,67% |
| 0,89 | 45,75% | Có | 80 | 8 | 3 | 0 | 60,15% |
| 0,895 | 46,35% | Có | 81 | 8 | 1 | 0 | 61,13% |
| 0,9 | 46,35% | Có | 81 | 8 | 1 | 0 | 61,13% |
| 0,905 | 45,75% | Có | 80 | 8 | 1 | 0 | 60,61% |
| 0,91 | 43,49% | Có | 76 | 8 | 1 | 0 | 58,46% |
| 0,915 | 43,29% | Có | 75 | 9 | 1 | 0 | 57,69% |
| 0,92 | 41,03% | Không | 71 | 8 | 1 | 0 | 55,69% |
| 0,93 | 39,68% | Không | 68 | 7 | 1 | 0 | 54,18% |
| 0,94 | 37,30% | Không | 64 | 7 | 1 | 0 | 51,82% |
| 0,95 | 35,44% | Không | 61 | 5 | 1 | 0 | 50,41% |
| 0,96 | 30,20% | Không | 52 | 4 | 1 | 0 | 44,83% |
| 0,97 | 28,41% | Không | 49 | 2 | 1 | 0 | 43,17% |
| 0,98 | 27,82% | Không | 48 | 0 | 1 | 0 | 42,86% |
| 0,985 | 27,82% | Không | 48 | 0 | 1 | 0 | 42,86% |
| 0,99 | 27,22% | Không | 47 | 0 | 1 | 0 | 42,15% |
| 0,995 | 26,63% | Không | 46 | 0 | 1 | 0 | 41,44% |
| 0,999 | 26,63% | Không | 46 | 0 | 1 | 0 | 41,44% |

## Truy xuất và tái lập

- Baseline seed 42, epoch 19, SHA-256 `b9d61f2705e12490cc2a0042d9a90cd6e7846ad238189312524393555f8366a8`.
- E5 seed 2026, epoch 10, SHA-256 `0251fe655e352f1664f44898be0de1bfe4163443353eea73109429ca3050ad7f`.
- Manifest chung có SHA-256 `5dc745cbe28e3e0a94a230c8a0d5761768aebe97c7bce8d522ba32a3a4512b0f`. Đã đối chiếu danh sách video, người, nhãn, thông số bộ xác nhận và thời lượng nền.
- Thư mục cục bộ `experiments/local-artifacts/ipn-hands-stream7/e5-e7-v1/replay-v1/` chứa `baseline.json`, `e5.json` và `e5_refined.json`. Báo cáo `e5_locked.json` kiểm tra lại preset E5 sau khi lưu ngưỡng 0,84. Giữ thứ tự các ngưỡng trong báo cáo. Công cụ yêu cầu đường dẫn đầu ra mới.

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$out = "experiments/local-artifacts/ipn-hands-stream7/e5-e7-v1/replay-reproduction"
$script = "scripts/evaluate_ipn_runtime_gate.py"
.\.venv\Scripts\python.exe $script --config configs/ipn_hands_stream7.json --thresholds 0.99 --output "$out/baseline.json"
.\.venv\Scripts\python.exe $script --config configs/ipn_hands_stream7_e5.json --no-sequence-motion --global-only --thresholds 0.5 0.6 0.7 0.75 0.8 0.81 0.82 0.83 0.84 0.85 0.86 0.87 0.88 0.89 0.895 0.9 0.905 0.91 0.915 0.92 0.93 0.94 0.95 0.96 0.97 0.98 0.985 0.99 0.995 0.999 --output "$out/e5_refined.json"
```

[Preset E5](../../configs/ipn_hands_stream7_e5.json) · [Thử webcam](IPN7_WEBCAM_PILOT.md) · [Tiêu chí nghiệm thu](REALTIME_EVALUATION.md)
