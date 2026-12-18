# Checkpoint

- `models/checkpoints/legacy/gesture_lstm.pt` dùng cho demo legacy. `models/checkpoints/legacy/notebook/gesture_lstm.pt` dùng trong notebook legacy.
- `models/checkpoints/ipn_hands/baseline/gesture_lstm.pt` lưu baseline GT. `models/checkpoints/ipn_hands/motion/gesture_lstm.pt` lưu biến thể cổ tay tương đối và phản chiếu train.
- Checkpoint của mỗi lượt E1–E4 nằm cạnh lịch sử và metadata lượt đó trong `experiments/ipn_hands/runs/`. Cấu hình ứng viên trỏ trực tiếp đến checkpoint E4 đã khóa.

Mỗi checkpoint chứa cấu hình mô hình và hợp đồng đặc trưng. Checkpoint IPN còn chứa fingerprint manifest. Mỗi cấu hình trong `configs/` chỉ định checkpoint cho một luồng demo hoặc nghiên cứu. [Cấu trúc dự án](../PROJECT_STRUCTURE.md)

## IPN HandS 7 lớp

Cấu hình đối chứng [ipn_hands_zoom7.json](../../configs/ipn_hands_zoom7.json) dùng LSTM một tầng, 32 đơn vị ẩn và 20 khung hình. Nó tách `ZIN` và `ZOT` khỏi nền, giữ mã và lệnh của bốn hướng Throw. Khi bật điều khiển, `ZIN` gửi phím tăng âm lượng hệ thống và `ZOT` gửi phím giảm âm lượng hệ thống. Bộ lọc Zoom kiểm tra thay đổi khoảng cách ngón cái tới đầu ngón trỏ và ngón giữa, nên động tác vẫn có thể xác nhận khi cổ tay đứng yên. [Nhãn nguồn IPN HandS](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md#temporal-annotations) · [Chạy bản đối chứng và ghi log](../evaluation/IPN7_WEBCAM_PILOT.md#thu-phiên-thử)

Các tệp sinh ra nằm dưới `D:/DataApp/DevCache/hand-tracking/ipn-hands-zoom7/`. Bộ dữ liệu có 9.099 mẫu train, 1.756 validation và 4.571 test. Train có 103 mẫu Zoom in và 91 mẫu Zoom out trước phản chiếu. Checkpoint ở `candidate/model.pt`, kèm `selection.json`, `training_history.json` và `validation.json`. Macro-F1 validation của seed 42, 123 và 2026 lần lượt là **0,6800**, **0,5818** và **0,5146**. Seed 42, epoch 22 được chọn. Các lượt huấn luyện giữ nguyên chia người và không chấm tập test.

Trên 1.756 cửa sổ validation, Zoom in có precision/recall **45,0% / 93,1%**, Zoom out có precision/recall **31,4% / 94,1%**. Trong replay liên tục qua bộ lọc ở ngưỡng 0,98, ứng dụng xác nhận đúng **16/33 Zoom in**, **11/30 Zoom out** và **16/112 Throw**. Replay ghi 10 xác nhận nhầm trong khoảng 59,3 phút nền và 0 xác nhận lặp. Đây là kết quả offline. Cấu hình 7 lớp dành cho thử nghiệm webcam.

Để chạy lại từ thư mục dự án với thư mục dữ liệu và ứng viên mới:

```powershell
.\run.bat --config configs/ipn_hands_zoom7.json ipn-prepare --seed 42 --validation-subjects 7
.\.venv\Scripts\python.exe scripts/train_ipn_zoom.py --threads 2
```

Hai lệnh từ chối ghi đè thư mục dữ liệu hoặc thư mục ứng viên đã có. Sửa `processed_dir`, `output_dir` và `checkpoint_path` trong một cấu hình mới nếu cần bảo toàn các kết quả hiện tại khi chạy lại.

## Ứng viên xác nhận nhanh 7 lớp

Mục **1** ở menu chính chạy [ipn_hands_stream7.json](../../configs/ipn_hands_stream7.json) với Control OFF khi khởi động. Ứng viên giữ LSTM một tầng, 32 đơn vị ẩn, 20 khung hình và đủ bảy nhãn. Tập train tăng từ 9.099 lên **11.218** cửa sổ nhờ lấy thêm các mốc cách nhau 100 ms trong nửa cuối mỗi cử chỉ. Validation giữ nguyên 1.756 cửa sổ. Ba seed 42, 123 và 2026 đạt Macro-F1 validation lần lượt **0,6666**, **0,6142** và **0,6320**. Checkpoint seed 42, epoch 19 nằm tại `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/candidate/model.pt`. Tập test chưa được chấm.

Khi mất dấu tay tối đa 100 ms, ứng viên giữ đệm và chỉ nội suy sau khi thấy tay trở lại. Bộ lọc dùng ngưỡng xác suất 0,99, thời gian ổn định 100 ms, tối thiểu 3 dự đoán, cooldown 750 ms và chờ nền 300 ms. Bản xác nhận nhanh cho phép dùng ngưỡng 0,97 riêng với Zoom in khi độ mở ròng của nhóm ngón đạt ít nhất 65% tổng biến thiên khoảng cách ngón và biên độ cổ tay tối đa bằng 15% cạnh dài khung hình. Ngưỡng riêng này giúp cứu các lượt mô hình đã chọn Zoom in nhưng có xác suất thấp hơn 0,99. Ở cả hai ngưỡng, khoảng cách giữa ngón cái và đầu ngón trỏ, ngón giữa vẫn phải tăng ít nhất 0,25 lần chiều dài lòng bàn tay.

Các cấu hình được phát lại trên cùng 28 video validation với 175 cử chỉ và 59,3 phút nền.

| Chỉ số | Bản đối chứng 7 lớp | Bản xác nhận nhanh trước khi chỉnh Zoom in | Bản xác nhận nhanh sau khi chỉnh Zoom in |
| --- | ---: | ---: | ---: |
| Throw left đúng | 4/28 | 10/28 | 10/28 |
| Throw right đúng | 4/28 | 11/28 | 11/28 |
| Throw up đúng | 5/28 | 11/28 | 11/28 |
| Throw down đúng | 3/28 | 12/28 | 12/28 |
| Zoom in đúng | 16/33 | 11/33 | 17/33 |
| Tỷ lệ xác nhận Zoom in đúng trong số lệnh Zoom in được xác nhận |  | 11/16 (68,8%) | 17/22 (77,3%) |
| Zoom out đúng | 11/30 | 15/30 | 15/30 |
| Tổng xác nhận đúng | 43/175 | 70/175 | 76/175 |
| Lượt không có xác nhận đúng | 132 | 105 | 99 |
| Xác nhận sai nhãn trong lượt | 4 | 2 | 2 |
| Xác nhận nhầm trên nền | 10 | 9 | 7 |
| Xác nhận lặp | 0 | 0 | 0 |
| P95 độ trễ sau khi kết thúc cử chỉ | 427 ms | 300 ms | 300 ms |
| P95 độ trễ sau khi kết thúc riêng Zoom in |  | 67 ms | 53 ms |

Độ trễ sau khi kết thúc tính trên các lượt đúng. Xác nhận trong lúc thực hiện cử chỉ được tính độ trễ bằng 0 cho chỉ số này. Bản cập nhật giữ nguyên thời điểm xác nhận của cả 70 lượt đúng trước đó và nhận thêm 6 lượt Zoom in. Các báo cáo nằm trong `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/` dưới tên `stream_validation_8b41e1c4.json`, `stream_validation_zoom_in_20261212.json` và `zoom_in_paired_comparison_20261212.json`.

### Cập nhật Throw up

Bản xác nhận nhanh giữ LSTM một tầng và kiểm tra hướng cổ tay trong đoạn 150–600 ms. Để lọc rung, độ dịch chuyển ròng lên trên phải đạt ít nhất 60% quãng đường dọc trong đoạn được xét. Khi cổ tay đi lên ít nhất 7% cạnh dài khung hình, độ dịch chuyển ròng đạt 75% quãng đường dọc và đỉnh chuyển động nằm trong khoảng 350 ms gần nhất, bộ lọc có thể dùng ngưỡng 0,92 với ba dự đoán trong ít nhất 90 ms. Sau một cử chỉ khác, Throw up có chuyển động mạnh có thể được xác nhận khi đã qua cooldown cộng 300 ms. Lặp lại Throw up vẫn cần về nền.

Replay cùng 28 video cho **15/28 Throw up đúng**, tăng từ **11/28** khi giữ chung cấu hình đổi cử chỉ. Cả **66 lượt đúng** của ba hướng Throw và hai cử chỉ Zoom còn lại giữ nguyên thời điểm xác nhận. Tổng số lượt đúng tăng từ **77 lên 81/175**. Số xác nhận nhầm trên nền giảm từ **8 xuống 7**, xác nhận sai nhãn giữ ở **2** và không có xác nhận lặp. Cả 15 lần bộ lọc xác nhận Throw up trong bản cập nhật đều khớp nhãn. Báo cáo replay và đối chiếu từng lượt nằm trong `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/` dưới tên `stream_validation_throw_up_steady_20261214.json` và `throw_up_steady_paired_20261214.json`.

Kết quả replay vẫn dưới mục tiêu 90% xác nhận đúng và tối đa một kích hoạt nhầm mỗi 10 phút. Kiểm thử mô phỏng xác nhận luồng Control ON gửi `SCROLL UP` và rung nhẹ vẫn hiển thị `Non-gesture`. Cần đo lại các lượt thực tế trên webcam bằng [quy trình 60 lượt và 5 phút nền](../evaluation/IPN7_WEBCAM_PILOT.md).

### Điều chỉnh đổi cử chỉ và Zoom ở mục 1

Phát lại hai log webcam qua bộ lọc mới giữ được cả 10 xác nhận trước đó. Phiên mới nhất có thêm một xác nhận Throw trái và ba xác nhận Zoom. Cặp `ZIN → ZOT` cách nhau **860 ms**, với tay được theo dõi liên tục và không có dự đoán `BACKGROUND` trong mô hình giữa hai xác nhận. Đây là phát lại dự đoán từ log, và ý định người thử chưa được đánh dấu trong hai phiên.

Trên cùng 28 video validation, lượt xác nhận đúng tăng từ **81 lên 86/175**, lệnh nhầm trên nền tăng từ **7 lên 13**, lệnh sai nhãn tăng từ **2 lên 3**, và không có lệnh lặp. Cả hai phiên bản nhận đủ theo thứ tự **1/6** cặp IPN liền nhau. Báo cáo đối chiếu nằm tại `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/menu1_transition_zoom_paired_20261214.json`.

### Giữ ngón trước khi đổi chiều Zoom

Log webcam `ipn_stream7_818_32764.jsonl` ghi một lệnh hệ điều hành `ZOOM OUT` sau khi xác nhận nhãn `ZOOM_IN`, theo ánh xạ phím tại thời điểm thử. Trong một lượt ở Control OFF, màn hình hiện nhãn ngược sau 219 ms, dù bộ lọc không xác nhận thêm. Mục **1** chỉ nhận chiều ngược sau một khoảng giữ yên ngón 225 ms, sau đó có chuyển động mới.

Trên cùng 28 video, bản giữ ngón nhận đúng **30/63** lượt Zoom, so với **38/63** trước đó. Bốn hướng Throw giữ nguyên **48/112** lượt đúng. Số lệnh sai nhãn giảm từ 3 xuống 2, lệnh nhầm trên nền giữ ở 13 và không có lệnh lặp. Báo cáo nằm tại `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/menu1_zoom_hold_final_validation_20261214.json`. [Cách thử giữ ngón và đổi chiều](../evaluation/IPN7_WEBCAM_PILOT.md#thử-hai-cử-chỉ-nối-tiếp)

Mục **1** dùng ngưỡng 0,85 cho `ZOOM_OUT` sau `ZOOM_IN` đã xác nhận, một khoảng giữ ngón và dấu hiệu chụm mới. Ngưỡng `ZOOM_OUT` thông thường giữ ở 0,975 khi có chuyển động gần đây. Phát lại `ipn_stream7_4394_15700.jsonl` giữ nguyên xác nhận mở ngón đầu phiên và nhận thêm nhịp chụm sau lần mở thứ hai. Trên validation, số lượt đúng tăng từ 78 lên 79/175, lệnh nhầm trên nền tăng từ 13 lên 15, số lệnh sai nhãn giữ ở 2 và không có lệnh lặp. Báo cáo nằm tại `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/menu1_zoom_out_rearmed_paired_20261214.json`.

### Làm mượt độ tin cậy riêng cho `ZOOM_OUT`

Mục **1** dùng EMA với trọng số 0,8 cho điểm hiện tại trong chuỗi dự đoán liên tiếp cùng nhãn `ZOOM_OUT`. Cả điểm hiện tại và điểm EMA phải đạt ngưỡng của bộ lọc. EMA bắt đầu lại sau khi mất dấu tay hoặc đổi nhãn dự đoán. Quy tắc này lấy ý tưởng làm mượt theo lớp từ [bộ lọc của Maestro](https://github.com/ntsrigaud/Maestro/blob/v1.0.0/src/maestro/pipeline/stabilization.py).

Phát lại cùng checkpoint và 28 video validation của 7 người cho **79/175 lượt đúng ở cả hai cấu hình**, giữ đủ từng lượt trước đó. Trên 59,27 phút nền, số kích hoạt nhầm giảm **15 → 14** (0,253 → 0,236 mỗi phút), trong đó nhầm `ZOOM_OUT` giảm **9 → 8**. Số xác nhận sai nhãn là 2 và số lệnh lặp là 0 ở cả hai cấu hình. P95 độ trễ sau khi kết thúc cử chỉ là 210 ms ở cả hai cấu hình. Ba lượt đúng được xác nhận muộn hơn 33–67 ms.

Hệ số 0,8 được chọn trên chính tập validation này. EMA 0,4 giảm còn 12 kích hoạt nhầm nhưng bỏ sót một lượt đúng trước đó, còn việc tăng số dự đoán liên tiếp không cho cấu hình giảm nhầm giữ đủ 79 lượt. Kết quả đo từ phát lại landmark validation. Báo cáo theo từng lượt nằm tại `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/maestro-gate-ab-20261214/paired_replay_comparison.json`.

### Giữ bộ đệm khi khung hình đến trễ

Mục **1** chấp nhận tối đa 110 ms giữa hai khung nhận diện được một bàn tay liên tiếp và nội suy khi khung sau đã đến. Nếu MediaPipe ghi nhận mất dấu tay giữa hai khung, giới hạn vẫn là 100 ms.

Phát lại 28 video validation gốc ở 30 FPS qua cả hai bộ đệm cho cùng chuỗi dự đoán và cùng kết quả **79/175 lượt đúng, 14 kích hoạt nhầm trên nền, 2 xác nhận sai nhãn và 0 lệnh lặp**. Phát lại thời điểm khung hình và trạng thái theo dõi từ log webcam `ipn_stream7_27046_7449.jsonl` giữ đủ 20 mẫu ở cả ba lần trước đó tụt từ 20 xuống 1 khi trễ 109–110 ms. Số cửa sổ sẵn sàng suy luận trong log tăng từ 455 lên 508. Log này chỉ cho phép kiểm tra bộ đệm vì nó lưu thời điểm và trạng thái theo dõi tay. [Cấu hình mục 1](../../configs/ipn_hands_stream7.json)

Trong phép thử riêng với 201 khoảng trễ 109–110 ms được mô phỏng trên cùng 28 video, lượt đúng tăng **72 → 79** và kích hoạt nhầm trên nền tăng **13 → 14**. Vị trí chèn trễ dựa vào các khung có landmark hợp lệ và được chọn độc lập với nhãn cử chỉ. Hai báo cáo validation và báo cáo theo thời điểm webcam nằm trong `D:/DataApp/DevCache/hand-tracking/ipn-hands-stream7/valid-frame-gap-ab-20261214/`.

### Nhận Zoom sau khi tay trở lại

Trong phiên thử webcam ở Control OFF, bộ lọc đã nhận Throw nhưng màn hình chỉ cập nhật bộ đếm cho Zoom. Màn hình nay cập nhật mọi xác nhận cử chỉ ở Control OFF. Log của phiên cũng ghi một lần chờ về nền kéo dài sau Throw lên, dù ở lần thử mở ngón sau đó mô hình đã đủ điểm và bộ đệm có đủ 20 mẫu.

Mục **1** có thể xác nhận một cử chỉ Zoom sau Throw nếu đã qua cooldown, MediaPipe báo mất tay liên tục ít nhất 1 giây trước khi thấy lại và có chuyển động ngón đúng chiều gần thời điểm xác nhận. Phát lại dự đoán của phiên webcam giữ cả 7 xác nhận cũ và thêm 4 xác nhận Zoom.

Trên 28 video validation, bộ lọc giữ đủ 79 lượt đúng cũ và nhận thêm một lượt, đạt **80/175**. Số kích hoạt nhầm trên nền, xác nhận sai nhãn và lệnh lặp lần lượt là **14, 2 và 0** ở cả hai cấu hình. P95 độ trễ sau khi kết thúc cử chỉ tăng từ 210 lên 268 ms. Kết quả webcam là phát lại log đã ghi. [Cấu hình mục 1](../../configs/ipn_hands_stream7.json)

### Nhận chuyển động mở và chụm khi LSTM dự đoán nền

Trong hai lượt webcam có hướng dẫn, LSTM gán `BACKGROUND` cho cả 510 cửa sổ trong khoảng mở và chụm. Video cho thấy khoảng cách giữa đầu ngón cái và ngón trỏ đổi rõ, trong khi cổ tay gần như đứng yên. Khi trích lại điểm mốc từ bản quay, điểm `ZOOM_IN` cao nhất ở lượt mở đầu tiên khoảng 0,25. Ở hai lượt chụm, điểm `ZOOM_OUT` cao nhất khoảng 0,002 và 0,001.

Mục **1** dùng thêm khoảng cách ngón cái–ngón trỏ cho một cặp mở rồi chụm sau Throw. Quy tắc chỉ được xét trong vòng 10 giây kể từ khi tay trở lại sau ít nhất 1 giây mất dấu, với chuyển động ngón rõ, cổ tay ít dịch chuyển và đủ thời gian giữ ngón trước khi chụm. Log giữ nhãn gốc của LSTM và ghi `source: aperture` khi xác nhận bằng khoảng cách ngón.

Phát lại với landmark trích lại từ video và thời điểm, dự đoán gốc của log nhận đủ **2/2 lần mở và 2/2 lần chụm**. Trên 28 video validation, chuỗi xác nhận giữ nguyên **80/175 lượt đúng, 14 kích hoạt nhầm trên nền, 2 sai nhãn và 0 lặp**. Nhánh khoảng cách ngón không phát lệnh nào trên tập validation gốc. Kết quả hai lượt Zoom là phát lại video, chưa đo trên phiên webcam mới. [Cấu hình mục 1](../../configs/ipn_hands_stream7.json)

### Chuyển sang Throw trái hoặc phải sau Throw lên

Sau khi xác nhận Throw lên, mục **1** có thể xác nhận Throw trái hoặc phải trước khi thấy lớp nền. Bộ lọc cần ít nhất 350 ms sau lần xác nhận trước, tối thiểu ba dự đoán ổn định theo cấu hình hiện tại, và hai dự đoán có bằng chứng chuyển động gần đây. Trong 350 ms gần nhất, một nhịp cổ tay đúng chiều phải dịch ngang ít nhất 3% cạnh dài khung hình và lớn ít nhất 1,5 lần dịch chuyển dọc; độ dịch chuyển ròng phải đạt ít nhất nửa quãng đường ngang. Bằng chứng nhịp ngang phải mới trong 100 ms khi xác nhận.

Trên cùng 28 video validation, chuỗi xác nhận giữ nguyên **80/175 lượt đúng, 14 kích hoạt nhầm trên nền, 2 sai nhãn và 0 lặp**. Tập này không có lần xác nhận nào đi qua quy tắc chuyển hướng mới. Khi phát lại dự đoán từ phiên webcam trước với quỹ đạo cổ tay trích lại từ video, bộ lọc xác nhận thêm Throw trái ở **21,172 giây**, sau Throw lên ở **15,453 giây**, và giữ các xác nhận đã có. Báo cáo nằm tại `D:/DataApp/DevCache/hand-tracking/webcam-review/up-horizontal-ab-20261214/horizontal_switch_ab.json`.

### Xác nhận Throw phải và Throw xuống

Trong phiên webcam ngày 16/12, khoảng 98,1–98,7 giây, bàn tay xoay sang phải trong khi cổ tay dịch chuyển ít. Mô hình dự đoán `SWIPE_RIGHT` với xác suất cao nhất 0,901 và bộ xác nhận ghi `rightward_motion=false`. Khoảng 115,2–115,6 giây, mô hình dự đoán `SWIPE_DOWN` với xác suất cao nhất 0,975 rồi mất dấu tay. Phiên này chưa có mốc đánh dấu từng lượt.

Mục **1** dùng thêm hướng chuyển động trong 550 ms gần nhất. Với Throw phải, bộ lọc xét nhịp cổ tay dịch phải rõ hoặc chuyển động xoay các ngón sang phải. Nhánh hỗ trợ tích lũy dự đoán từ 0,86 và cần ít nhất 0,95 ở khung xác nhận. Với Throw xuống, bộ lọc xét chuyển động gập các ngón xuống khi cổ tay dịch ít và cho phép ngưỡng 0,70. Sau Throw phải, một nhịp xuống mới có thể xác nhận khi đã qua cooldown và thêm 300 ms, có ít nhất hai dự đoán hỗ trợ và khung xác nhận đạt ngưỡng chung 0,99. Nhật ký ghi bằng chứng hình học ở `frame.prediction.throw_motion_supported`.

Phát lại cùng checkpoint trên 28 video validation cho **12/28 Throw phải** và **13/28 Throw xuống**, trước đó lần lượt là **11/28** và **12/28**. Tổng lượt đúng tăng từ **80 lên 82/175**, giữ đủ 80 lượt đúng cũ. Số xác nhận nhầm trong 59,27 phút nền là **14** ở cả hai lượt phát lại. Số xác nhận sai nhãn là **2** và số lặp là **0**. Các ngưỡng được chọn trên tập validation và được điều chỉnh thêm qua lượt thử webcam. Báo cáo theo từng lượt nằm ở `D:/DataApp/DevCache/hand-tracking/webcam-review/throw-right-down-20261216/validation-before-after-final-v2.json`.

Phát lại log webcam có hướng dẫn với bộ lọc cuối cho **2/4 Throw phải** và **3/4 Throw xuống**, so với **0/4** và **2/4** ở cấu hình trước khi chỉnh. Hai bộ lọc đều ghi **0 xác nhận trong 26,5 giây nền** và **1 xác nhận trong khoảng chuẩn bị**. Đây là kết quả của một phiên ngắn ở Control OFF được dùng để điều chỉnh bộ lọc.

### Nhận diện sớm khi mở webcam hoặc nhấn F8

Nhánh LSTM chính của mục **1** bắt đầu suy luận khi bộ đệm có **14 mẫu theo thời gian**, tương đương khoảng **650 ms** kể từ mẫu đầu tiên ở 20 Hz. LSTM vẫn nhận cửa sổ 20 mẫu. Ứng dụng lặp mẫu hợp lệ đầu tiên ở đầu cửa sổ để bù phần còn thiếu. Trước mốc 20 mẫu, bộ lọc yêu cầu hướng chuyển động phù hợp trong 350 ms gần nhất và xác suất tối thiểu **0,996**. Nhấn **F8** vẫn xóa bộ đệm và trạng thái xác nhận, để chỉ dùng chuyển động quan sát sau khi đổi chế độ. Log ghi `prediction.startup_window` cho các cửa sổ được bù mẫu.

Phát lại 28 video validation cho **86/175 lượt đúng**, trước đó là **82/175**. Cả hai cấu hình có **14 kích hoạt nhầm trong khoảng 59,3 phút nền**. Trong mô phỏng khởi động và nhấn F8, mỗi tình huống gồm 175 lượt. Cấu hình mới xác nhận sớm hơn ở 15 lượt khi khởi động và 14 lượt sau F8. Mức rút ngắn trung vị của các lượt sớm hơn lần lượt là **200 ms** và **150 ms**. Có **0 kích hoạt nhầm** ở cả hai cấu hình trên 167 đoạn nền mô phỏng khởi động lại. Phép đo dùng cùng dữ liệu validation để chọn ngưỡng. Báo cáo đối chiếu nằm tại `D:/DataApp/DevCache/hand-tracking/webcam-review/startup-f8-20261216/startup-comparison.json`.

### Theo dõi trực tiếp động tác điều chỉnh âm lượng

Mục **1** theo dõi khoảng cách từ ngón cái đến ngón trỏ và ngón giữa theo thời gian của khung hình. Luồng này xác nhận trực tiếp khi thấy một chuyển động mở hoặc chụm rõ với cổ tay ổn định. Chuyển động được xác nhận từ luồng này có `source=finger_motion` trong log. Nhánh LSTM có thể xác nhận các cử chỉ nằm ngoài dạng chuyển động trực tiếp.

Bản thử trước dùng một dự đoán LSTM cùng chiều từ **0,97** để xác nhận chuyển động ngón tay. Bản đó đạt **88/175** lượt đúng và **14 kích hoạt nhầm trên 59,3 phút nền** trong 28 video validation. Các báo cáo của bản thử nằm tại `D:/DataApp/DevCache/hand-tracking/webcam-review/finger-stream-20261216/`.

## Huấn luyện theo luồng IPN HandS

Bản huấn luyện theo luồng liên tục dùng [ipn_hands_continuous7.json](../../configs/ipn_hands_continuous7.json). Sáu cử chỉ điều khiển dùng nhãn nguồn `TLT`, `TRT`, `TUP`, `TDN`, `ZIN`, `ZOT`. `NOG` và các động tác ngoài phạm vi được gộp vào cùng một lớp nền. Nhãn của mỗi cửa sổ train lấy từ đoạn chú thích tại thời điểm quan sát cuối cửa sổ.

Bản huấn luyện này tạo cửa sổ từ chuỗi video đang chạy bằng cùng bộ đệm và quy tắc mất dấu ngắn như replay. Tập train có **12.171 cửa sổ**, trong đó **69** cửa sổ có ngữ cảnh chứa hai hoặc nhiều lớp điều khiển khác nhau và **737** cửa sổ nền còn chứa chuyển động của cử chỉ trước đó. Cách chia người và các tệp cửa sổ validation/test giống bản xác nhận nhanh. Replay trên video validation báo thêm số cặp cử chỉ khác loại liền nhau được nhận đúng cả hai theo thứ tự.

Trên cùng **28 video validation**, ứng viên seed **2026**, epoch **14**, ở ngưỡng **0,98** cho kết quả sau. Cột bản xác nhận nhanh ghi kết quả trước đợt chỉnh Zoom mới nhất ở mục 1.

| Chỉ số | Bản xác nhận nhanh | Bản luồng liên tục |
| --- | ---: | ---: |
| Cử chỉ xác nhận đúng | 81/175 | 78/175 |
| Cặp cử chỉ liền nhau nhận đúng cả hai theo thứ tự | 1/6 | 1/6 |
| Lệnh nhầm trên 59,3 phút nền | 7 | 5 |
| Lệnh sai nhãn trong lượt | 2 | 1 |
| Lệnh trùng | 0 | 0 |

Sáu cặp liền nhau trong tập này đều là hai nhãn Zoom. Kết quả chưa đo được khả năng đổi liên tiếp giữa các hướng Throw trên webcam. Ở ngưỡng 0,94, seed 2026 nhận đúng 90/175 lượt và 2/6 cặp, nhưng phát 15 lệnh nhầm trên nền. Bản luồng liên tục dùng 0,98 để giảm số lệnh nhầm. Báo cáo đã chọn nằm tại `D:/DataApp/DevCache/hand-tracking/ipn-hands-continuous7/candidate_098/runtime_validation.json`.

Từ thư mục dự án, chạy các lệnh sau để tạo dữ liệu và chọn checkpoint nếu thư mục đích chưa có. Quá trình chọn seed dùng F1 theo sự kiện trên validation và ghi báo cáo vào thư mục checkpoint.

```powershell
$env:PYTHONPATH = 'src'
$ipn = 'configs/ipn_hands_continuous7.json'
.\run.bat --config $ipn ipn-prepare --seed 42 --validation-subjects 7
.\.venv\Scripts\python.exe scripts/train_ipn_zoom.py --config $ipn --threads 2
```

Khi so sánh webcam, chạy bản luồng liên tục bằng dòng lệnh và mô hình chính bằng mục **1**. Giữ cùng động tác và điều kiện ghi hình. [Cách thu phiên thử](../evaluation/IPN7_WEBCAM_PILOT.md#thu-phiên-thử)
