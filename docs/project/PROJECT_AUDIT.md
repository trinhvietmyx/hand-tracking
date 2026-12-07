# Project Audit — Hand Tracking / IPN HandS

Ngày audit: 2026-11-26  
Phạm vi: mã ứng dụng trong `src/hand_tracking`, cấu hình, kiểm thử, hướng dẫn, pipeline IPN HandS, dữ liệu/checkpoint/kết quả cục bộ và các notebook liên quan. Mục tiêu Phase 0 của Master Prompt.

## Kết luận

- **Phase 0: PASS.** Hiện trạng, tài sản legacy, nguồn IPN, checkpoint và các điều kiện cần xử lý tiếp đã được kiểm kê. Kiểm thử và kiểm tra dữ liệu cục bộ đều chạy thành công.
- **Độ sẵn sàng nghiên cứu: CHƯA HOÀN TẤT.** Phase tiếp theo là **Phase 1 — Dataset Analysis**. Không cần tải hoặc chuẩn bị lại dữ liệu để bắt đầu; cần hoàn tất phân tích, trực quan hóa, đối chiếu nguồn landmark và tạo đầu ra nghiên cứu còn thiếu.
- **Verdict kiến trúc: FIX.** Không thấy chu trình import trong gói Python. Có một phụ thuộc ngược từ luồng thu dữ liệu sang module webcam/UI, một tài liệu dữ liệu legacy gây hiểu nhầm, và chưa có CI gate. Đây là các việc sửa được; không ngăn dự án chạy tại máy hiện tại.

## Phạm vi và giới hạn audit

Đã đọc các module ứng dụng và nghiên cứu trong `src/hand_tracking`, các cấu hình JSON, `pyproject.toml`, `run.bat`, README, roadmap, hướng dẫn chuyển IPN, các test và script báo cáo. Đã kiểm tra trực tiếp các ZIP, NPZ, manifest, checkpoint, archive legacy và trạng thái Git. Đã lập đồ thị import nội bộ từ AST; không tìm thấy chu trình.

Chưa đọc lại nội dung bài báo IPN HandS và README nguồn tác giả từ web trong Phase 0; đây là đầu vào bắt buộc của Phase 1. Notebook IPN đã được kiểm kê nhưng chưa chạy lại. Mã trong các reference/submodule và nội dung đầy đủ của các notebook legacy không nằm trong phần đánh giá sâu này. Chưa đánh giá bằng webcam, điều khiển OS thực, ánh sáng/góc quay hoặc người tham gia mới.

## Kiến trúc hiện tại

```mermaid
flowchart TD
    R[run.bat / python -m hand_tracking] --> CLI[cli.py]
    CLI --> CFG[config.py]
    CLI --> APP[app.py: webcam loop]
    APP --> CAM[camera.py]
    APP --> MP[landmarks.py: MediaPipe]
    APP --> FEAT[features.py: SequenceBuffer]
    APP --> MODEL[model.py / checkpoint]
    APP --> GATE[control.py: GestureGate]
    GATE --> OS[PyAutoGUI / phím hệ điều hành]
    CLI --> SRC[ipn_sources.py: archive + provenance]
    SRC --> IPN[ipn_hands.py: split, timeline, NPZ, manifest]
    IPN --> DATA[dataset.py: load_split dispatch]
    DATA --> TRAIN[training.py]
    DATA --> EVAL[evaluation.py]
    TRAIN --> MODEL
    EVAL --> MODEL
    COLLECT[collection.py: legacy capture] --> DATA
    COLLECT --> APP
    EXP[experiments.py] --> DATA
    EXP --> MODEL
    EXP --> STORE[experiment_store.py]
```

`cli.py` là router; `config.py` resolve đường dẫn và kiểm tra hợp đồng; nhánh webcam dùng `Camera`, `HandTracker`, `SequenceBuffer`, model và `GestureGate`; nhánh IPN tải/kiểm tra archive, chuẩn bị split theo người rồi dùng chung loader, LSTM, trainer và evaluator. Nhánh tự thu cũ vẫn tồn tại riêng để đối chứng và rollback.

## Trạng thái đã xác minh

### Dữ liệu và bảo toàn legacy

- Có hai ZIP IPN HandS cục bộ: annotation (82,274 bytes) và landmark GT (674,282,839 bytes). Cả hai ZIP vượt `ZipFile.testzip()`.
- `verify_sources()` xác nhận GT SHA-256 `493bf53638d5b1477e28f05c41884f0cabdcb7b84f20d68f3d5d94e0b46fad4d` khớp giá trị công bố. Annotation SHA-256 thực nhận là `520dfbf3d52ecab6535d8841bba55e94d6b512596ed1cff4505d2c1345bcbaec`, khác giá trị công bố `4686a2ebf70a6036166c261bc6992d050cfba08c3b18edcdd460b3fa9f30ec71`. Nguồn/tệp thực nhận đã được pin rõ; nguyên nhân khác biệt còn mở (`src/hand_tracking/ipn_sources.py:13-24`, `docs/research/IPN_HANDS_MIGRATION.md:17-21`).
- Đã chạy `run.bat --config configs/ipn_hands.json dataset-check` cho cả ba split; đều trả `status: valid`, shape `[N, 30, 44]`: train 9,338; validation 2,020; test 4,390 mẫu. Số lượng theo lớp khớp báo cáo migration (`docs/research/IPN_HANDS_MIGRATION.md:53-72`). Các kiểm tra này xác minh mảng/manifest, không thay thế phân tích chất lượng dữ liệu.
- Archive `archives/before-ipn-hands-2026-11-26/legacy-project.zip` có 663 entry, không lỗi CRC. Đã so SHA-256 toàn bộ 663 entry với `sha256.json`; không có mismatch. Đây là bằng chứng archive legacy hiện có thể đọc và khớp manifest.
- ZIP nguồn, NPZ, checkpoint, output và archive đều bị `.gitignore` loại (`.gitignore:128-152`). Chúng có trên máy hiện tại nhưng không tự đi theo Git clone. README có lệnh tải và chuẩn bị lại IPN.
- Cấu hình mặc định vẫn dùng checkpoint legacy; cấu hình nghiên cứu motion trỏ tới checkpoint IPN riêng. `control_enabled` vẫn false (`configs/default.json:1-25`, `configs/ipn_hands.json:1-29`). Đây là quyết định an toàn phù hợp với kết quả chuyển miền hiện tại.

### Mô hình, kết quả và kiểm thử

- Pipeline đã có loader IPN, chia theo người trước khi tạo cửa sổ, manifest/hash, baseline và biến thể motion. Báo cáo lưu split 30/7/13 người, 200 video, 801,476 frame nguồn; dữ liệu ứng dụng có 5 lớp.
- Hai lượt huấn luyện hiện có đều dùng seed 42, 30 epoch và cùng kiến trúc một tầng, hidden size 64; một lượt tọa độ tuyệt đối, một lượt motion-relative cộng phản chiếu train (`docs/research/IPN_HANDS_MIGRATION.md:74-89`). Code cố định số epoch và lưu checkpoint có validation loss thấp nhất (`src/hand_tracking/training.py:47,102,129-151`); chưa có early stopping, so sánh 1–5 tầng hoặc ba seed như yêu cầu nghiên cứu.
- Kết quả motion được báo cáo là accuracy 95.03%, Macro-F1 69.56% trên 4,390 cửa sổ test. Nền chiếm 4,208 mẫu; 216 cửa sổ nền có argmax thành hướng trước confidence gate. Test đã được xem trong cả hai lượt và được tài liệu ghi là kết quả phát triển, không phải test mù mới (`docs/research/IPN_HANDS_MIGRATION.md:84-109`). Không dùng nhóm test này để tiếp tục chọn mô hình.
- Đã chạy `run.bat test`: **84/84 unit test đạt**. Test camera/tracker dùng fake I/O; không kiểm thử webcam hoặc gửi lệnh OS thật (`tests/test_camera_landmarks.py`, `tests/test_preview.py`, `docs/research/IPN_HANDS_MIGRATION.md:119`).
- Ba split đã được nạp và xác minh thành công. Không chạy lại train/evaluate trong Phase 0 vì chúng ghi đè checkpoint/output của các lượt đã lưu.

## Findings ưu tiên

### P1 — Sai khác checksum annotation chưa được xác minh với tác giả

**Mức độ: High (độ tin cậy cao).** Gói annotation có checksum riêng được pin và ZIP hợp lệ, nhưng khác checksum được công bố và khác số đếm trong bài báo: 7,763 đoạn / 801,476 frame thực nhận so với 7,770 / 801,456 được ghi trong báo cáo. Giữ tệp này là cần thiết để tái lập kết quả hiện tại; chưa nên tuyên bố đây là bản phát hành khớp hoàn toàn checksum công bố. Phase 1 phải kiểm tra schema/số liệu, ghi rõ provenance và làm rõ với tác giả nếu có thể.

Evidence: `src/hand_tracking/ipn_sources.py:13-24`; `docs/research/IPN_HANDS_MIGRATION.md:17-21,166`.

### P1 — Mô hình IPN chưa có bằng chứng webcam độc lập

**Mức độ: High (độ tin cậy cao).** Offline dùng landmark GT còn runtime dùng MediaPipe; phép chuyển miền cũ đạt 10/50 và cả 10 mẫu đúng đều là BACKGROUND. Chưa có báo cáo lượt thử người mới, false commands/phút, FPS hoặc latency p50/p95 cho checkpoint IPN. Cấu hình mặc định vì vậy vẫn dùng legacy; chưa chuyển checkpoint mặc định.

Evidence: `docs/research/IPN_HANDS_MIGRATION.md:111-119`; `configs/default.json:21-25`; `configs/ipn_hands.json:21-29`; `src/hand_tracking/app.py:59-92,116-150`.

### P2 — Tài liệu thư mục data vẫn mô tả workflow legacy như hiện trạng

**Mức độ: Medium (độ tin cậy cao).** `data/README.md:3-35` mô tả kế hoạch 250 clip tự thu, trỏ tới đường dẫn máy cá nhân và kết luận “hiện chưa huấn luyện LSTM”, trong khi README hiện tại đã chuyển nghiên cứu chính sang IPN HandS và có hai lượt huấn luyện. Đánh dấu rõ nội dung đó là legacy, thay đường dẫn tuyệt đối bằng liên kết tương đối và trỏ sang báo cáo IPN.

### P2 — Module thu dữ liệu phụ thuộc vào module webcam/UI

**Mức độ: Medium (độ tin cậy cao).** `collection.py:9` nhập `draw_preview` và `poll_key` từ `app.py:26,46`; `app.py` còn sở hữu vòng lặp webcam/inference. Không có chu trình import, nhưng hai module capture và preview bị ghép qua hai helper UI. Nếu tiếp tục mở rộng collection, chuyển helper trình bày/đọc phím sang module giao diện dùng chung để giữ chiều phụ thuộc rõ.

### P3 — Không có CI gate cho unit test

**Mức độ: Low (độ tin cậy cao).** Có lệnh local `run.bat test` và lượt hiện tại đạt, nhưng không có `.github/workflows` hoặc cấu hình lint/type-check/test tự động được tìm thấy trong repository. Lỗi hồi quy chỉ bị phát hiện nếu người phát triển chạy lệnh local.

### P3 — Hướng dẫn cài app trên máy mới chưa đưa lệnh cài app ngay cạnh hướng dẫn webcam

**Mức độ: Low (độ tin cậy cao).** README hướng dẫn cài `.[research]` ở dòng 14, nhưng webcam cần `.[app]` theo `pyproject.toml`; README chỉ nêu tên nhóm phụ thuộc ở dòng 41 mà không đưa lệnh cài đặt. Không ảnh hưởng môi trường hiện tại, nhưng làm tăng ma sát tái lập trên máy mới.

## Đánh giá theo Phase của Master Prompt

Quy ước: **FAIL** nghĩa là tiêu chí chấp nhận của phase chưa đạt/đầu ra còn thiếu, không có nghĩa lệnh hoặc mã nguồn bị crash. Master Prompt là chuẩn đánh số trong file tiến độ; `MIGRATION_PLAN.md` có roadmap 0–8 riêng, nên cần đọc theo nội dung đầu ra thay vì đồng nhất số phase.

| Phase | Trạng thái hiện tại | Bằng chứng / phần còn thiếu |
|---|---|---|
| 0 — Context & Audit | **PASS** | Audit này; archive legacy, cấu hình, dữ liệu, test và phần còn tồn đọng đã được xác minh. |
| 1 — Dataset Analysis | **FAIL — tiếp tục tại đây** | Chưa có `DATASET_ANALYSIS.md` hoặc notebook phân tích chuyên biệt; chưa hoàn tất trực quan hóa/noise/coverage, so sánh GT–MediaPipe, xác minh mapping cử chỉ và đọc bài báo gốc trong nghiên cứu này. |
| 2 — Data Engineering & Preprocessing | **FAIL (đã có phần lớn pipeline)** | Loader, split theo người, cửa sổ, manifest/hash và test đã có; chưa hoàn tất đối chiếu preprocessing với nguồn MediaPipe/runtime và tài liệu `DATA_PREPROCESSING.md`. |
| 3 — Research & Experiment Design | **FAIL** | Hai biến thể đã chạy nhưng chưa có `EXPERIMENT_PLAN.md` chứa giả thuyết, giao thức và điều kiện so sánh được khóa trước. |
| 4 — Model Training | **FAIL** | Chưa có sweep kiến trúc, ba seed cho cấu hình cốt lõi, early stopping hoặc log đủ để đáp ứng kế hoạch huấn luyện. |
| 5 — Evaluation & Optimization | **FAIL (offline một phần đã có)** | Có accuracy, precision/recall/F1, per-class/per-subject và confusion matrix; thiếu coverage theo nguồn, metric sự kiện/lệnh OS, latency/inference và xác nhận độc lập vì test đã được dùng trong phát triển. |
| 6 — Real-time Integration | **FAIL (code đã tích hợp)** | Đường chạy IPN, buffer, gate, hotkey và OS adapter hiện có; chưa được đo với webcam/IPN độc lập. |
| 7 — Testing & Validation | **FAIL (unit tests PASS)** | 84 unit test đạt; chưa có E2E với người mới, điều kiện ánh sáng/góc/tốc độ, ngoài phạm vi, false command, FPS hoặc latency p50/p95. |
| 8 — Research Documentation & Finalization | **FAIL (tài liệu migration đã có)** | README, migration report và notebook IPN đã có; các đầu ra tổng hợp như `TRAINING_RESULTS.md`, `MODEL_EVALUATION.md`, `REALTIME_EVALUATION.md`, `TEST_REPORT.md`, `FINAL_RESEARCH_REPORT.md` chưa có. |

## Phase tiếp theo và tiêu chí vào

Tiếp tục **Master Prompt Phase 1 — Dataset Analysis**. Không tải/chuẩn bị lại các tệp đã xác minh. Phân tích trên bản annotation có hash thực nhận đã pin, giữ nguyên cảnh báo khác checksum, đọc bài báo và schema tác giả, tạo thống kê/biểu đồ và kiểm tra landmark/temporal coverage. Tìm nguồn MediaPipe Hands chính thức tương ứng với cùng video để so sánh; nếu nguồn đó không sẵn có cục bộ hoặc không thể xác minh, ghi cụ thể giới hạn thay vì giả lập kết quả. Phase 2 chỉ bắt đầu sau khi có báo cáo phân tích và tiêu chí chất lượng dữ liệu rõ.

## Not assessed

- Bài báo IPN HandS và README nguồn tác giả chưa được đọc trực tiếp trong audit này; là công việc Phase 1.
- Các source submodule tham khảo, toàn bộ cell notebook legacy và việc chạy lại notebook chưa được đánh giá.
- Webcam vật lý, điều khiển OS thật và thử nghiệm người dùng mới cần phần cứng/người tham gia; chưa thể kết luận từ unit test giả lập.
- Audit bảo mật/performance chuyên biệt nằm ngoài phạm vi Phase 0 này.
