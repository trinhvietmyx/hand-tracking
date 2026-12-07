# Giai đoạn 6 — Chạy notebook và kết quả đối chiếu ngưỡng

**Ngày kiểm tra:** 23/11/2026

Notebook thực nghiệm đã có 12 ô, dùng chung module Python cho suy luận, so sánh và lưu hồ sơ. Mở notebook để xem clip, khung hình, landmark, quỹ đạo cổ tay và xác suất năm lớp. Thay ngưỡng B để quan sát clip nào bị từ chối hoặc được chấp nhận. [Mở notebook](../../notebooks/02_thi_nghiem_nguong.ipynb) · [Kế hoạch triển khai](05_ke_hoach_trien_khai.md)

## Mở và trình bày với thầy

Mở PowerShell tại thư mục gốc Hand-Tracking và chạy:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebooks
```

1. Mở `02_thi_nghiem_nguong.ipynb` và chọn **Python (Hand-Tracking)**. Chạy **Run All Cells** từ kernel mới. Hai ngưỡng khởi đầu đều bằng 0,80.
2. Đến ô **08**, chọn clip và kéo **Frame**. Nhãn thật, dự đoán và confidence giải thích kết quả cho cả clip. Hình và quỹ đạo đổi theo frame.
3. Đặt **Ngưỡng B** thành 0,90 và bấm **So sánh**. Đọc số sai được chấp nhận, độ bao phủ và cột theo từng nhãn thật. Bấm **Lưu kết quả** nếu cần lưu hai ngưỡng cùng hình để mở lại sau.
4. Có thể bật `RUN_SWEEP = True` ở ô **10** để kiểm tra quy tắc chọn ngưỡng. Nếu giao diện widget chưa hiển thị, đổi `threshold_b` trong ô **07** và chạy lại. Để ghi lượt đã so sánh bằng code, bật `SAVE_CODE_RESULT = True` ở ô **11**.

`ipywidgets` 8.1.9 đã được kiểm tra trong môi trường Python 3.11 của dự án. Khi thiết lập lại môi trường, nhóm dependency `notebook` đã bao gồm widget. Các hướng dẫn cài đặt và yêu cầu dữ liệu nằm trong README. [Hướng dẫn dự án](../../README.md)

## Kết quả trên 50 clip validation thật

Batch thuộc phiên `val_01`, có 10 clip mỗi nhãn. Checkpoint LSTM dùng ở epoch 23. Accuracy argmax trên đủ 50 clip là **94%** và Macro-F1 là **0,9397**. Đây là hai số mốc trước khi lọc theo ngưỡng.

- **Ngưỡng 0,80.** Chấp nhận 45 clip, gồm 45 đúng và 0 sai. Từ chối 5 clip. Độ bao phủ 90%.
- **Ngưỡng 0,90.** Chấp nhận 44 clip, gồm 44 đúng và 0 sai. Từ chối 6 clip. Độ bao phủ 88%.
- Ngưỡng 0,90 làm mất thêm một clip `SWIPE_DOWN` được dự đoán đúng. Số dự đoán sai đi qua bộ lọc vẫn là 0 ở cả hai ngưỡng. Khảo sát 21 ngưỡng từ 0,80 đến 1,00 không tìm được ứng viên đạt tiêu chí giảm thêm ít nhất một lỗi. Giữ 0,80 làm mốc trên validation theo quy trình đã duyệt. [Tiêu chí chọn ngưỡng](03_quy_trinh_thuc_nghiem.md)

Có thể nói với thầy: “Dạ, khi tăng ngưỡng lên 0,90 trên tập validation này, em loại thêm một clip dự đoán đúng và không loại được thêm lỗi. Độ bao phủ giảm từ 90% xuống 88%, nên em giữ 0,80 làm mốc. Để đánh giá thao tác chuyển slide và cuộn trang, em cần đo riêng trên chuỗi webcam có nhãn sự kiện.”

Hồ sơ cục bộ của lượt chạy này nằm ở `experiments/legacy/notebook/runs/20261123T092601979823Z-df6e7935/`. Hồ sơ chứa `run.json` để đối chiếu checkpoint và batch, `predictions.csv` để xem từng dự đoán, `comparison.json` để xem số liệu và `comparison.png` để trình bày.

## Nghiệm thu

- [x] Chạy notebook từ kernel mới, kiểm tra shape đầu vào và đầu ra, xem clip và đối chiếu chuỗi đặc trưng với NPZ.
- [x] Xác nhận JupyterLab cập nhật khi chọn clip, đổi frame và đổi ngưỡng. Kết quả cũ bị khóa lưu và widget cũ được đóng khi nạp lại batch.
- [x] Kiểm tra một lần bấm tạo một hồ sơ, đọc lại 50 dòng trong hồ sơ thật, và từ chối lưu kết quả cũ nếu lần vẽ mới lỗi.
- [x] Chạy kiểm thử mới và kiểm thử hồi quy của dự án. **71/71 bài đạt**.

Thí nghiệm đã chạy ở cấp clip. Demo webcam và phép đo độ trễ theo sự kiện tiếp tục dùng ứng dụng desktop và dữ liệu riêng theo quy trình, khi cần trình bày phần gửi lệnh.
