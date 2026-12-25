# Stream7 · Thí nghiệm E5, E6 và E7

**E5 α=0** đứng đầu validation với Macro-F1 trung bình **0,8455**. Đã khóa seed 2026, epoch 10 trước khi chấm test. Trên cùng 4.571 cửa sổ test, Macro-F1 đổi từ **0,5240** sang **0,7230** (+19,90 điểm phần trăm). Ứng dụng vẫn dùng checkpoint gốc seed 42.

## So sánh validation

| Cấu hình | Seed 42 | Seed 123 | Seed 2026 | Macro-F1 TB ± SD | Nền nhầm | Recall cử chỉ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0,6666 | 0,6142 | 0,6320 | 0,6376 ± 0,0267 | 137,7 | 91,75% |
| E5 α=0,75 | 0,7468 | 0,7265 | 0,6732 | 0,7155 ± 0,0380 | 92,3 | 91,11% |
| E5 α=0,50 | 0,7661 | 0,7861 | 0,7408 | 0,7644 ± 0,0227 | 65,7 | 90,16% |
| E5 α=0,25 | 0,8265 | 0,8264 | 0,7976 | 0,8168 ± 0,0167 | 37,3 | 87,94% |
| E5 α=0 | 0,8320 | 0,8494 | 0,8549 | 0,8455 ± 0,0120 | 22,7 | 85,08% |
| E6 nền khó | 0,7502 | 0,6298 | 0,6799 | 0,6866 ± 0,0605 | 112,3 | 90,48% |
| E7 chuyển động | 0,6497 | 0,6936 | 0,6043 | 0,6492 ± 0,0446 | 131,0 | 91,75% |
| Kết hợp | 0,8265 | 0,8092 | 0,7571 | 0,7976 ± 0,0361 | 47,0 | 88,89% |

Ba cột seed là Macro-F1 của từng checkpoint. SD là độ lệch chuẩn mẫu. Hai cột cuối lấy trung bình ba seed. “Nền nhầm” đếm số cửa sổ nền bị phân loại thành cử chỉ trên 1.651 mẫu nền. “Recall cử chỉ” là tỷ lệ nhận đúng nhãn trên 105 mẫu cử chỉ, gộp theo số mẫu.

## Test sau khi khóa lựa chọn

| Chỉ số | Baseline | E5 α=0 |
|---|---:|---:|
| Accuracy | 90,86% | 96,87% |
| Macro-precision | 0,4130 | 0,6852 |
| Macro-recall | 0,8370 | 0,7865 |
| Macro-F1 | 0,5240 | 0,7230 |
| Nền bị nhận thành cử chỉ | 372/4.351 | 85/4.351 |
| Cử chỉ đúng nhãn | 174/220 | 162/220 |

| Lớp | Số mẫu | F1 gốc | F1 mới | Chênh lệch (điểm %) | Precision mới | Recall mới |
|---|---:|---:|---:|---:|---:|---:|
| BACKGROUND | 4351 | 0,9532 | 0,9858 | +3,26 | 0,9912 | 0,9805 |
| SWIPE_LEFT | 30 | 0,3742 | 0,7536 | +37,94 | 0,6667 | 0,8667 |
| SWIPE_RIGHT | 24 | 0,5517 | 0,5970 | +4,53 | 0,4651 | 0,8333 |
| SWIPE_UP | 39 | 0,4354 | 0,7105 | +27,52 | 0,7297 | 0,6923 |
| SWIPE_DOWN | 36 | 0,4828 | 0,8060 | +32,32 | 0,8710 | 0,7500 |
| ZOOM_IN | 51 | 0,3354 | 0,5345 | +19,91 | 0,4769 | 0,6078 |
| ZOOM_OUT | 40 | 0,5354 | 0,6739 | +13,85 | 0,5962 | 0,7750 |

### Diễn giải

- E5 giảm dần mức bù tần suất lớp. Với α = 0, mọi lớp có trọng số 1. Cấu hình này có Macro-F1 cao nhất ở từng seed trên validation. Trên test, số lần nhận nền thành cử chỉ giảm 287/372 (77,15%). Cả bảy lớp đều tăng F1, nhiều nhất là SWIPE_LEFT (+37,94 điểm phần trăm).
- Đổi lại, mô hình nhận đúng ít hơn 12 cửa sổ cử chỉ. Recall gộp sáu cử chỉ giảm từ 79,09% xuống 73,64%. ZOOM_IN vẫn có F1 thấp nhất. Đây là kết quả phân loại cửa sổ trước bộ xác nhận, chưa đo được độ trễ hay số lệnh sai thực tế.
- E6 tăng Macro-F1 trung bình khoảng 4,90 điểm phần trăm nhưng dao động lớn giữa seed. E7 tăng khoảng 1,16 điểm và giảm ở hai trong ba seed. Cấu hình kết hợp vượt E5 α = 0,50 cùng mức trọng số nhưng thấp hơn E5 α = 0. Không thể tách riêng đóng góp của từng thay đổi trong cấu hình kết hợp.
- So sánh test dùng hai checkpoint đã chọn theo validation với seed khác nhau. Bảng validation theo cùng seed phù hợp hơn để xem tác động của từng thay đổi.

### Ma trận nhầm lẫn test của ứng viên

Hàng là nhãn thật, cột là dự đoán, đánh số 0–6 theo thứ tự bảng trên.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4266 | 13 | 16 | 10 | 4 | 34 | 8 |
| 1 | 4 | 26 | 0 | 0 | 0 | 0 | 0 |
| 2 | 4 | 0 | 20 | 0 | 0 | 0 | 0 |
| 3 | 11 | 0 | 1 | 27 | 0 | 0 | 0 |
| 4 | 8 | 0 | 1 | 0 | 27 | 0 | 0 |
| 5 | 2 | 0 | 5 | 0 | 0 | 31 | 13 |
| 6 | 9 | 0 | 0 | 0 | 0 | 0 | 31 |

## Cách so sánh

Mỗi cấu hình dùng cùng cách chia 30/7/13 người, MPHands, chuỗi 20 mẫu ở 20 Hz, phản chiếu tập train và LSTM một tầng 32 đơn vị. Có 11.218 cửa sổ train trước phản chiếu, 1.756 cửa sổ validation. Ba seed là 42, 123 và 2026.

| Nhóm | Thay đổi duy nhất so với baseline, trừ dòng kết hợp |
|---|---|
| Baseline | Nạp lại ba checkpoint gốc, kiểm tra SHA-256 và tái lập từng Macro-F1 validation. Mô hình mặc định là seed 42, epoch 19. |
| E5 | Đổi trọng số thành `(N / (7 × n_c))^α`. Thử α bằng 0,75, 0,50, 0,25 và 0. Baseline dùng 1. Đếm sau phản chiếu. |
| E6 | Mỗi checkpoint gốc dự đoán trên train chưa phản chiếu. Lấy các cửa sổ nền bị nhận thành cử chỉ, thêm hai bản sao cho cả mẫu gốc và mẫu phản chiếu. Giữ trọng số trước khi tăng mẫu. |
| E7 | Thêm 8 chiều vào 44 chiều gốc. Gồm vận tốc và gia tốc cổ tay theo x/y, hai khoảng cách từ ngón cái tới ngón trỏ và giữa, cùng hai tốc độ thay đổi khoảng cách. |
| Kết hợp | α = 0,50 cùng tăng mẫu nền khó như E6 và dùng 52 chiều như E7. |

E6 tìm thấy lần lượt **741, 948 và 727** mẫu nền khó theo thứ tự seed. Tập train sau phản chiếu và tăng mẫu có 25.400, 26.228 và 25.344 cửa sổ. Mẫu lặp làm tăng số bước cập nhật mỗi epoch. Vì vậy khác biệt với baseline có thể bao gồm ảnh hưởng của cả số lần cập nhật. Không khai thác cửa sổ validation hay test để tăng mẫu.

E7 tính sai phân lùi theo giây. Vận tốc đầu chuỗi và hai gia tốc đầu chuỗi được đặt bằng 0 trước chuẩn hóa. Khoảng cách ngón dùng tọa độ đã chuẩn hóa theo lòng bàn tay. Tám chiều mới được chuẩn hóa bằng trung bình và độ lệch chuẩn trên train sau phản chiếu, lưu cùng trọng số. Số tham số tăng từ 10.215 lên 11.239.

## Chọn mô hình

- Dùng Adam, learning rate 0,001, batch 64, tối đa 30 epoch. Dừng khi loss validation không cải thiện ít nhất 0,0001 trong 5 epoch. Mỗi lượt giữ epoch có cross-entropy validation tốt nhất theo quy tắc này. Không so sánh trực tiếp loss giữa các mức α.
- Xếp cấu hình theo Macro-F1 validation trung bình ba seed. Trong cấu hình đứng đầu, chọn seed có Macro-F1 validation cao nhất. Lưu quyết định vào `selection.json` trước khi chạy lệnh chấm test riêng.
- Các checkpoint mới dùng CPU một luồng mỗi tiến trình. Baseline là kết quả huấn luyện gốc, được kiểm tra lại trên cùng manifest. Ba seed dùng chung phân chia người nên độ lệch chuẩn chỉ phản ánh biến động giữa các lượt huấn luyện.
- Đợt nghiên cứu trước đã phân tích lỗi của test để hình thành các giả thuyết E5–E7. Phép so sánh test này mang tính mô tả. Cần người dùng mới để đánh giá độc lập.

## Tái lập trên Windows

Từ gốc dự án, dùng thư mục đầu ra mới. Biến `$base` trỏ tới thư mục chứa ba checkpoint gốc có SHA-256 khớp với `candidate/selection.json`.

```powershell
$env:PYTHONPATH = "$PWD\src"
$root = "experiments/local-artifacts/ipn-hands-stream7"
$base = "$root/runs-h0imovoi"
$out = "$root/e5-e7-reproduction"
foreach ($seed in 42,123,2026) {
    .\.venv\Scripts\python.exe scripts/stream7_ablations.py --seed $seed --baseline $base --output $out
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
.\.venv\Scripts\python.exe scripts/score_stream7_ablations.py $out
```

Lệnh xếp hạng nạp lại 21 checkpoint và đối chiếu từng ma trận nhầm lẫn validation với báo cáo huấn luyện. Sau khi khóa lựa chọn, lệnh chấm riêng là `.\.venv\Scripts\python.exe scripts/score_stream7_ablations.py $out --test-winner`. Không dùng test để chọn lại seed hoặc thay đổi α.

Kết quả gốc nằm dưới `experiments/local-artifacts/ipn-hands-stream7/e5-e7-v1/`. Mỗi thư mục seed có `baseline.json`, `hard.json` và các thư mục cấu hình chứa `experiment.pt` cùng `validation.json`. Checkpoint thí nghiệm chứa thông tin biến đổi đầu vào và dùng trình đọc riêng. Giữ nguyên `candidate/model.pt` cho webcam.

[Huấn luyện](../../scripts/stream7_ablations.py) · [Xếp hạng và chấm](../../scripts/score_stream7_ablations.py) · [Baseline](../evaluation/MODEL_EVALUATION.md)


## Kiểm tra ứng viên riêng

Lệnh `--export-winner` xuất ứng viên 44 chiều đã chọn sang định dạng webcam, sau đó nạp lại bằng bộ đọc mặc định và so sánh ma trận validation. Bản xuất tại `e5-e7-v1/export/model.pt` có SHA-256 `0251fe655e352f1664f44898be0de1bfe4163443353eea73109429ca3050ad7f`. [Preset E5](../../configs/ipn_hands_stream7_e5.json) dùng thư mục và checkpoint riêng, quy tắc xác nhận theo cử chỉ và ngưỡng dự phòng 0,84. Khi tái lập trong thư mục mới, cần đổi cả hai đường dẫn tương ứng trong bản sao preset.

```powershell
.\run.bat --config configs/ipn_hands_stream7_e5.json check
.\run.bat --config configs/ipn_hands_stream7_e5.json run
```

Chế độ mặc định của cả hai preset là Control OFF. [Replay validation](../evaluation/STREAM7_E5_SEQUENCE.md) trên 175 lượt cho F1 sự kiện 65,48% với baseline và 70,42% với E5 sau khi bổ sung nhận diện chuỗi. E5 đúng 100 lượt, gồm 13/28 lượt vuốt trái và 4/6 cặp Zoom đúng thứ tự. Có 7 lần nhầm nền so với 13 của baseline. Giữ baseline làm mặc định trong khi chờ thử webcam độc lập.
