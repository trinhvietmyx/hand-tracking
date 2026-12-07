# Real-time Evaluation — IPN HandS

## Trạng thái

**BLOCKED — chưa thực hiện webcam evaluation độc lập.** Đã có causal replay trên clip validation công bố, nhưng chưa có số đo FPS, latency thật, lệnh OS sai/lặp hay mất track từ webcam candidate IPN. Replay offline không thay thế lượt thử với camera và người mới.

Điều kiện ngoài workspace còn thiếu: camera chạy với môi trường thực tế và tối thiểu 5 người chưa xuất hiện trong tập train. Vì vậy Phase 7 trong [IMPLEMENTATION_PROGRESS.md](../project/IMPLEMENTATION_PROGRESS.md) chưa đạt; checkpoint IPN chưa được đặt làm mặc định.

## Những gì đã tích hợp

- Candidate config riêng: `configs/ipn_hands_candidate.json`, model LSTM 1×32, input 20×44, nguồn train MediaPipe Hands IPN; `control_enabled=false`.
- Ứng dụng hiện có đường MediaPipe Hands → chọn tay → chuẩn hóa/trích 44 đặc trưng → buffer causal → classifier → gesture gate → adapter điều khiển.
- Cửa sổ demo IPN hiển thị `TLT - Throw left`, `TRT - Throw right`, `TUP - Throw up` và `TDN - Throw down`. `NOG - Non-gesture / other` đại diện cho lớp nền gộp NOG và các cử chỉ ngoài phạm vi. Log JSONL dùng mã hành động như `SWIPE_LEFT` để đối chiếu lượt thử.
- Khi biên độ cổ tay trong chuỗi nhỏ hơn hoặc bằng 1% cạnh dài khung hình, cấu hình candidate hiển thị `Non-gesture` và xử lý chuỗi như lớp nền. JSONL giữ dự đoán LSTM trong `prediction.label` và ghi kết quả sau lọc trong `prediction.decision`. Đây là ngưỡng thử nghiệm cho webcam.
- `Throw up` cần một nhịp cổ tay đi lên ít nhất 2% cạnh dài khung hình trong khoảng 150–600 ms, sau khi lấy trung vị ba mẫu để giảm nhiễu. Trong nhịp này, độ dịch chuyển dọc phải ít nhất bằng độ dịch chuyển ngang. Cổ tay có thể quay về vị trí ban đầu trong cùng chuỗi. Nếu dự đoán Up thiếu điều kiện chuyển động, ứng dụng hiện `Non-gesture` và ghi `prediction.upward_motion=false`.
- Config candidate/model load thành công. Đây là kiểm tra cấu hình và artifact, không phải bằng chứng camera/E2E.
- Ngưỡng chung của candidate là 0,98 với ổn định 150 ms, ít nhất 3 dự đoán, cooldown 1.000 ms và reset nền 300 ms. Với `Throw right`, nếu cổ tay dịch rõ sang phải ít nhất 4% cạnh dài khung hình, bộ lọc cho phép ngưỡng 0,90 trong tối thiểu 75 ms và vẫn cần ít nhất 3 dự đoán có bằng chứng chuyển động. Cờ `prediction.rightward_motion` trong JSONL ghi lại bằng chứng này.
- Sau khi hết cooldown, `Throw right` có đủ bằng chứng chuyển động có thể được xác nhận tiếp mà không cần chờ nhãn `BACKGROUND`. Sau một lần xác nhận Right, bộ lọc chỉ nhận Right tiếp theo khi đã quan sát được ít nhất 300 ms liên tục không còn chuyển động sang phải trong khi vẫn tracking. Log mới ghi `prediction.rightward_motion` cho mọi cửa sổ có dự đoán, kể cả khi mô hình gán nhãn khác.
- Điều khiển tắt lúc khởi động; F8 bật/tạm dừng, F9 thoát. Chưa nghiệm thu an toàn phát lệnh OS bằng người tham gia.

## Causal replay offline trên validation

Trước khi thêm bộ lọc tay đứng yên, đã phát lại 28 video thuộc 7 validation subject, dùng 111.692 frame MPHands và 22.911 cửa sổ causal hợp lệ. Candidate threshold 0,98 chỉ nhận diện đúng 21/112 gesture (18,75%), bỏ sót 91 và tạo 14 false activation trong 60,43 phút annotation background (**0,232/phút**). p95 thời điểm confirmation sau end là 300 ms trên các gesture đã phát hiện. Không threshold từ 0,80 đến 0,98 đạt đồng thời event recall và false-activation goal của roadmap. Đây là evidence cho thấy candidate chưa đủ chất lượng để chuyển mặc định; nó không đo FPS/latency thực hoặc lệnh thật. Xem [MODEL_EVALUATION.md](MODEL_EVALUATION.md) và report cục bộ `experiments/ipn_hands/runs/runtime_validation_20261126_v2.json`.

Ngày 30/11, một phiên thử webcam ghi 11 dự đoán Right liên tiếp trong 563 ms, với điểm cao nhất 95,75%. Bộ lọc loại chuỗi vì ngưỡng chung là 98%. Khi phát lại cùng 28 video validation sau khi bổ sung điều kiện cổ tay, số lượt Right đúng tăng từ **4/28 lên 5/28**, tổng lượt đúng tăng từ **21/112 lên 22/112**, và số kích hoạt nhầm trên nền giảm từ **14 xuống 13**. Ba hướng còn lại giữ nguyên số lượt đúng. Kết quả này dùng tập validation và cần kiểm tra lại trên webcam. Report cục bộ nằm ở `experiments/ipn_hands/runs/runtime_validation_right_motion_20261130_b3f6930c.json`.

Phiên thử tiếp theo ở Control OFF có hai đoạn đủ điều kiện chuyển động Right nhưng bộ lọc còn chờ nền sau một xác nhận Up. Sau khi tách điều kiện Right khỏi reset nền chung, replay 28 video validation vẫn ghi **5/28 Right**, **22/112 lượt đúng**, **13 kích hoạt nhầm trên nền** và **0 xác nhận lặp**. Khi phát lại log webcam cũ, đoạn ở giây 72,9 được xác nhận theo quy tắc mới. Log cũ thiếu bằng chứng chuyển động khi mô hình gán nhãn khác, nên cần một phiên mới để xác minh việc tách hai lượt Right. Report cục bộ nằm ở `experiments/ipn_hands/runs/runtime_validation_right_rearm_20261130_b364011c.json`.

Ngày 06/12, thử bộ lọc Up trên cùng 28 video validation. So với bản trước, số xác nhận Up không khớp lượt thật giảm từ **13 xuống 5** và tổng lượt kích hoạt nhầm trên nền giảm từ **13 xuống 6**. Cả **9 lượt Up** từng nhận đúng vẫn được phát hiện. **5 lần xác nhận Right** giữ nguyên video và thời điểm. Cần thử lại trên webcam vì log cũ thiếu thông tin độ dịch chuyển dọc của cổ tay.

## Ghi telemetry cho buổi thử

Sau khi có thể chạy camera và người tham gia, tạo một JSONL log mới cho mỗi session:

```powershell
.\run.bat --config configs/ipn_hands_candidate.json run --evaluation-log experiments/ipn_hands/realtime/p01_session01.jsonl
```

Lệnh từ chối nếu đường dẫn log đã tồn tại; mỗi người/session cần một tên file duy nhất. Telemetry chỉ lưu metadata máy/cấu hình/checkpoint, thời điểm monotonic, tình trạng tracking, frame interval, prediction/confidence, gate confirmation, trạng thái Control, kết quả dispatch và latency. Không ghi ảnh, video hay landmark thô. Session header có thời gian UTC để đối chiếu; trial label và mã participant ẩn danh nhập riêng trong [realtime_trial_log_template.csv](realtime_trial_log_template.csv).

Event chính: `session_started`, `control_toggled`, `frame`, `gesture_confirmed`, `action_dispatched`/`action_error`, `stop_requested`, `session_ended`. Khi Control OFF, gate chạy ở chế độ dry-run và ghi các gesture được xác nhận nhưng không gọi adapter OS; F8 vẫn cần bật chủ động trong phần thử phát lệnh. Summary ghi FPS quan sát được, p50/p95 frame processing và model inference, khoảng cách giữa frame, gap >100 ms, số confirmation/dispatch/error và stop reason. `processing_ms` đo đến trước khi ghi record `frame`; FPS quan sát bao gồm overhead ghi log. Trường `timestamp_ms` dùng để nối event với khung hình. `dispatched_at_monotonic_ms` là thời điểm adapter gửi lệnh trả về, cùng đồng hồ monotonic với timestamp khung hình. `dispatch_ms` là thời lượng gọi adapter.

Gắn kết quả với `session_id` và `trial_id`. Ghi `gesture_end_monotonic_ms` theo đồng hồ `time.monotonic_ns() / 1_000_000` trên máy chạy app. Nếu bấm mốc bằng tay, ghi phương pháp đánh dấu và sai số ước tính trong `notes`. Tính độ trễ tới lần gửi lệnh đúng bằng `dispatched_at_monotonic_ms - gesture_end_monotonic_ms`, giữ riêng giá trị âm nếu lệnh được gửi sớm. Chỉ tính p50/p95 trên lượt có mốc hợp lệ và ghi số lượt làm mẫu số. Dùng mã người tham gia ẩn danh trong tên file và CSV.

## Protocol cần chạy

Theo tiêu chí trong [MIGRATION_PLAN.md](../project/MIGRATION_PLAN.md):

1. Tuyển ít nhất 5 người chưa xuất hiện trong train; mỗi người thực hiện 10 lượt cho mỗi hướng (LEFT/RIGHT/UP/DOWN) và tối thiểu 5 phút giữ trạng thái nền. Ghi mã người ẩn danh, phiên máy/camera và điều kiện thử.
2. Bao phủ các mức ánh sáng, khoảng cách, góc tay/camera, tốc độ cử chỉ; thử NOG/cử chỉ ngoài phạm vi, không có tay, mất tracking và chuỗi chưa đủ dài.
3. Chạy với `configs/ipn_hands_candidate.json`, Control OFF trong hướng dẫn/thử đầu; ghi nhãn từng lượt, thời điểm bắt đầu/kết thúc, kết quả nhận diện, track loss, false activation, duplicate command và command dự định. Chỉ bật phát lệnh OS sau khi người vận hành chủ động bật F8 trong lượt an toàn.
4. Đo FPS và latency p50/p95 từ lúc kết thúc cử chỉ đến lúc hệ thống phát lệnh. Tách model-only latency khỏi toàn pipeline; ghi CPU/GPU, camera, độ phân giải, phiên bản MediaPipe và thời lượng nền. Dùng ngưỡng chung và điều kiện riêng cho Right đã khóa trên validation. Đánh giá độc lập trên lượt webcam mới.
5. Không lưu video/hình nếu không cần; timestamp và nhãn lượt vẫn đủ để tính metric. Báo cáo số liệu theo từng người và từng hướng, không chỉ trung bình gộp.

### Ngưỡng đề xuất trong roadmap

| Tiêu chí | Ngưỡng nghiệm thu |
|---|---:|
| Tỷ lệ phát hiện đúng trung bình | ≥90% lượt |
| Tỷ lệ đúng từng hướng | ≥80% |
| Lệnh sai trong nền | ≤1 trên 10 phút nền gộp |
| p95 từ kết thúc gesture đến lệnh | ≤500 ms |
| FPS, mất track, duplicate | Ghi nhận và phân tích theo điều kiện; roadmap chưa đặt ngưỡng số |

Chỉ kết luận PASS khi có log thực tế cho protocol và kiểm tra Control OFF/F8/F9. Nếu tiêu chí chưa đạt, giữ IPN ở chế độ nghiên cứu và legacy làm mặc định. Cần cập nhật báo cáo này cùng [TEST_REPORT.md](TEST_REPORT.md) sau khi có lượt thử thực địa.
