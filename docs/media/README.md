# Hình ảnh và demo

Các tệp minh họa được lưu trong repository để dùng đường dẫn tương đối. Phần bên dưới ghi nguồn dữ liệu và cách tạo từng hình.

## Demo IPN HandS

[GIF](ipn_hands/landmark-demo.gif) và [ảnh tĩnh](ipn_hands/landmark-demo-still.png) lấy điểm mốc từ `IPN_HandS_landmarks_MPHands.zip` và nhãn gốc từ `IPN_HandS_annotations.zip`. Hai tệp minh họa dùng bốn đoạn trong video test công bố `1CM42_30_R_#146`. [Bộ dữ liệu IPN HandS](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md) · [Benitez-Garcia và cộng sự, 2025](https://doi.org/10.3390/app15116321) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

- **TLT · Throw left.** Frame 824–861.
- **TRT · Throw right.** Frame 3730–3754. Ảnh tĩnh dùng frame 3753.
- **TUP · Throw up.** Frame 3571–3594.
- **TDN · Throw down.** Frame 1191–1222.

Mỗi khung vẽ 21 điểm xy của tay hoạt động và quỹ đạo cổ tay từ đầu đoạn. Tọa độ x được lật ngang như cấu hình webcam. Khung thiếu landmark có thông báo riêng và ngắt đường quỹ đạo. Thời gian hiện trên hình tính theo timeline nguồn 30 FPS. GIF chiếu chậm khoảng 14 khung/giây và dừng ngắn ở cuối từng đoạn. Các nhãn hiển thị lấy trực tiếp từ annotation. [Phân tích landmark và tiền xử lý](../data/DATASET_ANALYSIS.md)

## Banner và badges

- `banner.png`: minh họa khái niệm được tạo bằng công cụ **imagegen** tích hợp, không phải ảnh chụp ứng dụng hoặc mô hình giải phẫu để đo đạc. Banner không biểu diễn độ chính xác, FPS hoặc kết quả thực nghiệm.
- `badges/*.svg`: đồ họa vector tĩnh cho các công nghệ có trong `pyproject.toml`. Python 3.11–3.12 là khoảng phiên bản khai báo; môi trường kiểm tra là Python 3.11/Windows.

## Sơ đồ Stream7

![Luồng xử lý bảy lớp](pipeline.svg)

Mỗi cửa sổ 20 × 44 đi qua LSTM một tầng với 32 đơn vị ẩn. Bảy đầu ra gồm nền, bốn hướng vuốt, mở ngón và chụm ngón. Bộ xác nhận kết hợp dự đoán với chuyển động tay trước khi gửi lệnh. [Chi tiết](../data/DATA_PREPROCESSING.md)

## Prompt tạo banner

Công cụ: **imagegen tích hợp**, nền không trong suốt. Ảnh gốc được sao chép nguyên vẹn vào `banner.png`.

<details>
<summary>Prompt đã dùng</summary>

```text
Create a polished editorial banner for the actual open-source student project named HAND-TRACKING. Very wide landscape 3:1 aspect ratio, intended as a GitHub README header. Light icy blue background (#edf3ff), rich cobalt blue (#2749c9), dark navy typography, tiny warm amber accents. Left 55%: striking legible custom geometric sans-serif typography with the exact title 'HAND-TRACKING' and underneath only the exact subtitle 'Dynamic gestures. Touchless control.' Right 45%: a tasteful technical illustration of ONE anatomically plausible open hand with FIVE fingers, represented as fine cobalt wire lines and distinct landmark nodes, with a few quiet horizontal motion trails to suggest a swipe. A subtle sampling grid and small timing ticks can appear behind the hand. Composition should feel like an intentional computer vision research identity with generous clean negative space, not a generic AI dashboard. Keep the hand and all text comfortably inside the canvas. This is a conceptual illustration, not an application screenshot. Do not depict a person, face, real room, computer UI, software window, metric, accuracy score, badge, certification, third party logo or simulated demo. No decorative cards, no neon green, no purple gradients, no photographic background, no watermark. Only the title and subtitle specified above may be written.
```

</details>

GitHub hỗ trợ [PNG, GIF và SVG](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files). Các file SVG ở đây chỉ dùng đồ họa và chữ; không có script, font bên ngoài hoặc tài nguyên nhúng từ dịch vụ khác.
