# Báo cáo nghiên cứu cuối kỳ — di trú sang IPN HandS

**Trạng thái:** Hoàn tất các pha phân tích dữ liệu, tiền xử lý, thiết kế, huấn luyện, đánh giá offline và tích hợp ứng viên. Nghiệm thu webcam độc lập đang chờ người tham gia và thiết bị; vì vậy báo cáo tổng kết offline này chưa chứng nhận hệ thống real-time và chưa đóng Phase 7.

## 1. Mục tiêu và lựa chọn dữ liệu

Đề tài sử dụng bộ dữ liệu được công bố trong bài báo IPN HandS thay vì tự thu thập dữ liệu làm nguồn huấn luyện chính. IPN HandS được xây dựng từ 200 video của 50 người, có 14 lớp cử chỉ và NOG; bài báo giới thiệu landmark tay 2D đã hiệu chỉnh và nhãn thời gian tinh chỉnh. Tác giả phát hành các nguồn landmark cùng schema, checksum và giấy phép CC BY 4.0 trong [repository chính thức](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md); mô tả học thuật ở [bài IPN HandS](https://doi.org/10.3390/app15116321).

Dữ liệu gốc giữ cục bộ trong `data/raw/ipn_hands/`; processed split và manifest trong `data/processed/ipn_hands/ground_truth/len30/` và thư mục riêng cho experiment. Archive legacy được giữ nguyên. ZIP landmark GT khớp hash công bố. ZIP MediaPipe Hands khớp hash công bố `e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598`. Annotation nhận từ URL tác giả có SHA-256 `520dfbf3d52ecab6535d8841bba55e94d6b512596ed1cff4505d2c1345bcbaec`, khác hash trong README (`4686a2ebf70a6036166c261bc6992d050cfba08c3b18edcdd460b3fa9f30ec71`) nhưng ZIP vượt CRC và tải lặp lại cho cùng nội dung. Bản nhận có 7.763 segment/801.476 frame, khác số công bố 7.770/801.456; nguyên nhân chưa được xác định. Không thay phiên bản hay che giấu sai khác.

## 2. Pipeline và giao thức

Người tham gia được chia trước khi tạo windows: 30 train, 7 validation, 13 test. Bài toán ứng dụng ánh xạ nguồn sang bốn hướng vuốt và lớp BACKGROUND; đây là taxonomy của dự án, không benchmark 14 lớp bài báo. Đầu vào là chuỗi 20 frame × 44 đặc trưng ở 20 Hz. Hai nguồn landmark GT/MediaPipe và hai biểu diễn absolute/motion-relative được so sánh; checkpoint IPN candidate dùng landmark MediaPipe Hands để phù hợp detector dự kiến ở runtime.

Huấn luyện dùng Adam, learning rate 0,001, batch 64, tối đa 30 epoch, early stopping patience 5 theo validation weighted cross-entropy. E1–E4 dùng metric Macro-F1 validation, seed 42/123/2026 cho cấu hình cốt lõi, one-SE và tie-break đã đăng ký trước. Không dùng test để lựa chọn. Xem [DATA_PREPROCESSING.md](../data/DATA_PREPROCESSING.md), [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) và [TRAINING_RESULTS.md](TRAINING_RESULTS.md).

## 3. Kết quả huấn luyện và chọn mô hình

E1 chọn MPHands/absolute trong các source/representation cells (mean Macro-F1 validation 0,7882, SD 0,0280; one-SE threshold 0,7684). E2/E3 screening chọn LSTM 1 tầng, hidden 32, sequence 20 theo quy tắc parsimony trong one-SE; E3 length selection dùng common 419 validation endpoints sau khi invalidation report không paired.

Trong E4, candidate LSTM 1×32 đạt Macro-F1 validation trung bình **0,6933 ± 0,0492** qua ba seed, so với baseline 1×64 **0,5941 ± 0,0138**. Chỉ candidate đạt one-SE threshold 0,6585. Candidate có 10.149 tham số và p95 model-only CPU trung bình 0,609 ms; các số này không bao gồm webcam/MediaPipe. Trên cùng validation windows, baseline luôn BACKGROUND đạt accuracy 0,9675 nhưng Macro-F1 0,1967. Candidate config riêng là `configs/ipn_hands_candidate.json`, Control OFF; checkpoint seed 42 có SHA-256 `8cb03b866b2f1405d6a09e225a2243b404fb9ef3245334c1ea04635bd474fb40`.

## 4. Đánh giá

Validation E4 có coverage cửa sổ 0,4316 (1.817/4.210). Candidate có recall cao trên lớp vuốt nhưng precision thấp hơn, đặc biệt SWIPE_UP (mean precision 0,2453, F1 0,3840). Kết quả theo người khác biệt rõ, ví dụ Macro-F1 trung bình theo seed 0,3129 ở 1CM42_7 và 0,8911 ở 1CV12_8.

Phát lại causal gate trên 28 clip MPHands validation, 7 người, tạo 22.911 chuỗi hợp lệ và chấm 112 gesture events. Threshold 0,98 được chọn trong one-SE vùng validation để giảm false activation, nhưng chỉ detect đúng **21/112 (18,75%)**, bỏ sót 91 và tạo 14 false activations trong 60,43 phút background (0,232/phút). Recall theo LEFT/RIGHT/UP/DOWN là 17,86% / 14,29% / 32,14% / 10,71%. Tất cả threshold 0,80–0,98 đều không đạt mục tiêu event recall ≥90% và ≤0,1 false activation/phút. Đây vẫn là offline replay clip, không phải camera E2E.

Sau khi khóa model/config, candidate seed 42 được đánh giá test một lần để mô tả: 4.669/7.963 cửa sổ hợp lệ (coverage 0,5863), accuracy 0,9323 và Macro-F1 0,5846. Trong test, 311 cửa sổ BACKGROUND bị phân loại thành một hướng; precision SWIPE_UP là 0,1823. Test đã được xem trong các lượt phát triển trước, do đó đây không phải kết quả test độc lập và không được dùng hiệu chỉnh. Window classification không đo được số lệnh điều khiển sai hay duplicate.

## 5. Trạng thái tích hợp và nghiệm thu

Đường app có cấu hình IPN riêng và candidate checkpoint tải được; Control OFF khi khởi động. Regression suite đạt 117/117. Những kiểm tra đó xác nhận code/config/artifact ở môi trường phát triển, chưa thay thế kiểm thử camera.

Phase webcam cần ít nhất 5 người ngoài train, 10 lượt mỗi hướng/người, 5 phút nền/người và điều kiện ánh sáng, khoảng cách, góc, tốc độ khác nhau. Roadmap đặt mục tiêu trung bình ≥90% lượt phát hiện đúng, mỗi hướng ≥80%, ≤1 lệnh sai/10 phút nền và p95 từ lúc gesture kết thúc đến lúc phát lệnh ≤500 ms. Chưa có dữ liệu thực tế cho các chỉ số này; xem [REALTIME_EVALUATION.md](../evaluation/REALTIME_EVALUATION.md). Replay cho thấy candidate cần cải thiện trước khi cân nhắc dùng điều khiển; legacy tiếp tục làm mặc định.

## 6. Kết luận và giới hạn

Migration đã tạo được pipeline tái lập cho IPN HandS, đánh giá có kiểm soát và một candidate nhỏ hơn baseline E4 theo validation. Dữ liệu chính là bộ công bố, không phải mẫu tự thu. Kết quả offline cho thấy coverage và precision các hướng còn là vấn đề; split test cũng đã được xem trong phát triển trước. Không kết luận mô hình hoạt động ổn định real-time hoặc tổng quát hóa cho người mới cho đến khi hoàn thành đánh giá webcam độc lập.

Các nguồn benchmark được trích riêng: [IPN HandS (2025)](https://doi.org/10.3390/app15116321), [README tác giả và checksum/license](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md), [IPN Hand (2021)](https://arxiv.org/abs/2005.02134), [MediaPipe Hands (2020)](https://arxiv.org/abs/2006.10214). Các kết quả dự án trong báo cáo này dùng taxonomy 5 lớp và protocol riêng, không thể so trực tiếp với benchmark 14 lớp của bài IPN HandS.
