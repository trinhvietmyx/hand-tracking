# Quy ước Hand Tracking

Đọc [README](README.md) để thiết lập và chạy ứng dụng. Dùng [mục lục `docs/`](docs/README.md) để tìm đặc tả và quyết định đã ghi lại.

## Trách nhiệm theo thư mục

- `src/hand_tracking/` là nơi đặt logic dùng chung. `cli.py` xử lý tham số, `app.py` điều phối webcam, `preview.py` vẽ và đọc phím, `control.py` xác nhận cử chỉ và gửi lệnh hệ điều hành.
- `features.py`, các bộ đọc dữ liệu, `model.py` và `training.py` giữ hợp đồng đặc trưng, dữ liệu và checkpoint. Webcam và replay dùng chung phần tính chuyển động đã được đối chiếu. Mỗi luồng giữ thứ tự cập nhật trạng thái và điều kiện aperture riêng.
- `scripts/` chứa điểm vào thực nghiệm và báo cáo. `notebooks/` trình bày và phân tích bằng cách gọi package dùng chung. Tránh sao chép pipeline vào từng script hoặc cell.
- `configs/` chứa preset và kế hoạch thực nghiệm. Dùng `configs/*.local.json` cho thiết lập theo máy. `tests/` chứa `unittest` và fixture mô phỏng.
- Khi đánh giá webcam, dùng [skill `hand-tracking-webcam-eval`](.agents/skills/hand-tracking-webcam-eval/SKILL.md).

## Vị trí tài liệu

- Lưu tài liệu Markdown mới trong `docs/`. Chọn nhóm phù hợp trong mục lục `docs/README.md`.
- Cập nhật mục lục và các liên kết nội bộ khi thêm hoặc di chuyển tài liệu.
- Dùng `README.md` hiện có ở gốc để giới thiệu dự án và làm mô tả gói Python.

## Tên và giao diện

- Dùng `snake_case` cho module, hàm và biến, `PascalCase` cho lớp, `UPPER_SNAKE_CASE` cho hằng, `test_*.py` cho tệp kiểm thử. Đặt tên theo vai trò và dùng hậu tố đơn vị như `_ms` hoặc `_hz` khi có thể nhầm.
- Khi refactor, giữ tên lệnh, đối số CLI, đường import đang dùng và định dạng đầu ra. Giữ thứ tự ID nhãn, phiên bản đặc trưng, shape đầu vào, fingerprint manifest và schema JSONL/NPZ/checkpoint trừ khi yêu cầu thay đổi hợp đồng đó.
- Giữ `check` và `--help` chạy với dependency tối thiểu. Chỉ nạp camera, ML và bộ điều khiển ở lệnh cần chúng. Giữ Control OFF khi khởi động và hành vi F8/F9.

## Giới hạn thay đổi

- Dùng hàm và module hiện có trước. Giữ wrapper chuyển tiếp khi nó phục vụ tương thích. Tránh layer chỉ có một triển khai, cờ cấu hình suy đoán hoặc dependency mới cho việc có thể làm gọn bằng stack hiện tại.
- Giữ model, dataset, venv, cache, build, log, dữ liệu người dùng và kết quả thực nghiệm phát sinh ngoài Git. Đặt cache, môi trường, model, bản build và tệp tạm lớn dưới `D:\DataApp\DevCache`. Giữ riêng tư liệu được dẫn trong tài liệu cùng thông tin nguồn.
- Giữ artifact lịch sử, backup và đường đọc dữ liệu cũ khi chưa có yêu cầu loại bỏ. Khi thử giao thức hoặc mô hình mới, dùng thư mục đầu ra mới. Chọn mô hình và ngưỡng trên validation theo kế hoạch thực nghiệm.
- Chạy `.\run.bat test` sau khi sửa code. Dùng thêm kiểm tra CLI, replay hoặc webcam mô phỏng theo bề mặt bị ảnh hưởng. Với parser, kiểm tra cả dữ liệu cũ và lỗi trả về. Với gate, đối chiếu thời điểm xác nhận, nguồn tín hiệu và sự kiện JSONL.

## 5 quy tắc giữ code gọn

1. Mỗi diff giải quyết một việc.
2. Tìm caller trước khi sửa, gộp hoặc xóa code.
3. Tái sử dụng logic đã có khi hành vi khớp.
4. Chỉ thêm abstraction, cấu hình hoặc dependency khi có nhu cầu cụ thể.
5. Dọn phần thừa do thay đổi tạo ra và kiểm tra qua điểm vào thật.
