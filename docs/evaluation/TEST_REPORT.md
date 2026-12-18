# Test Report — IPN HandS Migration

Đây là báo cáo kiểm thử đợt chuyển đổi IPN HandS 5 lớp. Để kiểm tra cấu hình hiện hành, chạy `.\run.bat --config configs/ipn_hands_stream7.json check`.

## Kết quả tự động ngày 27/11/2026

- Lệnh: `.\run.bat test`
- Kết quả **117/117 test đạt**.
- Regression bao phủ dữ liệu/timeline, split theo người, feature/mirror, thiếu landmark, checkpoint/source contract, runner, event scoring, gate replay và tính toàn vẹn artifact; có kiểm tra common-endpoint selection cho sweep sequence length.
- Lệnh `check` đã xác minh preset E4 `configs/ipn_hands_candidate.json` trước khi preset này được bỏ khỏi repo. `load_gesture_model` nạp trực tiếp checkpoint seed 42 đã lưu ở epoch 28, kiến trúc LSTM 1×32, input 20×44 và 10.149 tham số.
- Test với camera và adapter giả lập xác nhận Control OFF chỉ ghi confirmation. Khi Control ON, log giữ mốc khung hình và ghi thêm mốc hoàn thành gửi lệnh trên cùng đồng hồ monotonic.

Regression suite xác nhận phần mềm và artifact trong môi trường phát triển. Không được diễn giải là E2E webcam hoặc kiểm thử khả năng tương tác OS.

## Đánh giá mô hình đã thực hiện

Sau khi khóa candidate bằng validation, test split được chấm một lần và report ghi `descriptive_only=true`. Báo cáo đánh dấu test đã được xem trong các lượt phát triển trước; kết quả không được dùng chọn seed, checkpoint, threshold hoặc cấu hình. Xem [MODEL_EVALUATION.md](MODEL_EVALUATION.md), artifacts cục bộ tại `experiments/ipn_hands/candidate/`.

## Ma trận phạm vi

| Hạng mục | Trạng thái | Bằng chứng/giới hạn |
|---|---|---|
| Unit/regression | PASS | 117/117 |
| Dataset/config/checkpoint contract | PASS | Các split/manifest đã được kiểm tra; candidate config và checkpoint load thành công |
| E1–E4 runner/artifact integrity | PASS | Hash run được xác minh; 12/5/3/3/3/6 run cho E1/E2/E3H/E3T/E3TP/E4 |
| Offline validation | PASS, giới hạn | Cùng endpoint trong E4, per-class/per-subject/coverage/latency; xem model report |
| Validation event replay | PASS, không độc lập | 28 clip, 7 người, causal SequenceBuffer + GestureGate, threshold sweep; candidate không đạt false-activation/event-recall goals |
| IPN test độc lập | KHÔNG | Test đã được xem trong phát triển trước; lần report hiện tại chỉ mô tả |
| Webcam integration/E2E | CHƯA CHẠY | JSONL telemetry sẵn sàng; camera và tương tác runtime chưa được xác nhận trong phiên nghiệm thu này |
| Người dùng ngoài train/điều kiện đa dạng | BLOCKED | Cần ít nhất 5 người mới và các lượt thử theo protocol |
| False/duplicate OS commands, FPS, webcam p50/p95 | CHƯA ĐO | Không suy ra từ offline windows hoặc model-only benchmark |

## Hạn chế và bước để đóng test gate

Phase webcam cần chạy protocol [REALTIME_EVALUATION.md](REALTIME_EVALUATION.md), bao gồm bốn hướng, nền tối thiểu 5 phút/người, ngoài phạm vi, mất tracking, ánh sáng/khoảng cách/góc/tốc độ, FPS và end-to-end latency. Ghi sai/duplicate command tách biệt với cửa sổ model dự đoán nhầm.
