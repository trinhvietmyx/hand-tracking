# Nghiệm thu webcam Stream7

**Chưa đủ bằng chứng nghiệm thu độc lập.** [Phiên sơ bộ](IPN7_WEBCAM_PILOT.md) gồm 60 lượt và 5 phút nền với Control OFF. Báo cáo xác nhận cử chỉ riêng với kiểm tra gửi lệnh thực tế. [Các phép thử đã có](TEST_REPORT.md)

## Protocol cần chạy

Phạm vi đề xuất cho Stream7 là ít nhất **300 lượt và 25 phút nền**. Mỗi người thực hiện trọn một phiên. Giữ nguyên cấu hình trong đợt đo.

1. Mời ít nhất 5 người ngoài tập huấn luyện. Mỗi người thực hiện 10 lượt cho từng cử chỉ trái, phải, lên, xuống, mở ngón và chụm ngón, thêm ít nhất 5 phút nền. Ghi mã người ẩn danh và điều kiện thử.
2. Bao phủ các mức ánh sáng, khoảng cách, góc tay/camera, tốc độ cử chỉ; thử NOG/cử chỉ ngoài phạm vi, không có tay, mất tracking và chuỗi chưa đủ dài.
3. Chạy với `configs/ipn_hands_stream7.json`, Control OFF trong hướng dẫn/thử đầu. Ghi nhãn từng lượt, thời điểm bắt đầu/kết thúc, kết quả nhận diện, track loss, false activation, duplicate command và command dự định. Chỉ bật phát lệnh OS sau khi người vận hành chủ động bật F8 trong lượt an toàn.
4. Đo FPS và latency p50/p95 từ lúc kết thúc cử chỉ đến lúc hệ thống phát lệnh. Tách model-only latency khỏi toàn pipeline, ghi CPU/GPU, camera, độ phân giải, phiên bản MediaPipe và thời lượng nền. Dùng các ngưỡng trong `configs/ipn_hands_stream7.json` và đánh giá trên lượt webcam mới.
5. Không lưu video/hình nếu không cần; timestamp và nhãn lượt vẫn đủ để tính metric. Báo cáo số liệu theo từng người và từng cử chỉ, không chỉ trung bình gộp.

### Ngưỡng đề xuất cho Stream7

| Tiêu chí | Ngưỡng nghiệm thu |
|---|---:|
| Tỷ lệ phát hiện đúng trung bình | ≥90% lượt |
| Tỷ lệ đúng từng cử chỉ | ≥80% |
| Lệnh sai trong nền | ≤1 trên 10 phút nền gộp |
| p95 từ kết thúc gesture đến lệnh | ≤500 ms |
| FPS, mất track, duplicate | Ghi nhận và phân tích theo điều kiện; chưa đặt ngưỡng số |

Chỉ kết luận PASS khi có log thực tế cho protocol và kiểm tra Control OFF/F8/F9. Tách độ trễ đến xác nhận khi Control OFF và độ trễ đến lệnh hệ điều hành khi Control ON. Cập nhật báo cáo này cùng [TEST_REPORT.md](TEST_REPORT.md) sau lượt thử thực địa.
