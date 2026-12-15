# Câu ngắn · BamiBERT v2.2

Kết quả chạy lại evaluate.mjs với manifest 7aeaf86ae7fa. Dev-paraphrase đúng 56/90, challenge 46/49 và Dev-short 1.538/1.538. Các tập này do nhóm xây dựng, có dùng trong phát triển. Không dùng để ước lượng chất lượng trên người dùng mới. Với Fusion v3, chỉ các câu khớp mẫu hoặc đi qua short-head được bảo toàn, xem [hướng dẫn](../../TRAINING_REFERENCE.md).

Bản web cho phép so sánh bản câu ngắn với BamiBERT Specialist gốc. Ô nhập mới và nhập CSV dùng cùng pipeline. Bảng Dev có sẵn trên dashboard và PDF học thuật vẫn mô tả các mô hình gốc.

| Dữ liệu bổ sung | Số câu | Vai trò |
|---|---:|---|
| Train-short.csv | 1.013 | Câu tổng hợp có chủ thể và nhận xét, đủ 10 khía cạnh và 3 cảm xúc |
| Dev-short.csv | 1.538 | Biến thể cường độ, cách gọi, hai khía cạnh và ý trái chiều. Các câu chia sẻ từ vựng với Train |
| Dev-paraphrase.csv | 90 | Khung diễn đạt khác để kiểm tra khả năng khái quát |
| challenge.csv | 49 | Câu soạn riêng, gồm khẩu ngữ, viết tắt, câu hỏi và nhiều khía cạnh |

Các split UIT gốc giữ nguyên. Bộ sinh lọc câu trùng văn bản đã chuẩn hoá với UIT. Nhiều câu bổ sung cùng khuôn hoặc có quan hệ gần nghĩa. Các tập ngắn là dữ liệu tổng hợp phục vụ phát triển. Chúng chưa được người gán nhãn độc lập xác nhận. Quy ước trong bộ bổ sung xếp “điện thoại xấu” vào Thiết kế – Tiêu cực. Câu “điện thoại tệ” thuộc Nhận xét chung – Tiêu cực.

## Cơ chế và điểm số

1. Với câu tối đa 12 từ cách nhau bởi khoảng trắng, thử đối chiếu toàn bộ từng vế với các mẫu có nhãn từ Train. Hỗ trợ một số dạng viết tắt, phủ định rõ, tổ hợp nhiều khía cạnh và gõ toàn bộ không dấu. Câu có vế chưa nhận diện chuyển sang BamiBERT. Hai ý đối lập về cùng một khía cạnh cũng chuyển sang mô hình. Nhánh mẫu câu không có xác suất. Giao diện ghi “Mẫu câu” và xuất trống trường confidence.
2. Với câu ngắn ngoài mẫu, một bộ phân loại logistic cho mỗi khía cạnh đọc vector đầu tiên của encoder BamiBERT đã phát hành. Mười bộ phân loại học trên 1.013 câu tổng hợp và 55 bình luận Train UIT tối đa 12 từ. Encoder giữ cố định. Khi chạy, chỉ dùng đầu bổ sung cho câu tối đa 8 từ đủ điều kiện và kết quả vượt ngưỡng bảo thủ đã đặt trước (0,90 cho một khía cạnh hiện diện, 0,75 cho từng khía cạnh vắng mặt). Các khả năng còn lại dùng Specialist gốc.
3. Trong các tập ngắn, “đúng trọn câu” yêu cầu đúng cả 10 đầu ra, kể cả các khía cạnh vắng mặt. UIT dùng Joint Macro-F1 trên 30 cặp nhãn.

| Phép đo | Specialist | Bản câu ngắn |
|---|---:|---:|
| Dev-short, đúng trọn câu | — | 1.538 / 1.538 |
| Dev-paraphrase, đúng trọn câu | 33 / 90 | 56 / 90 |
| Challenge, đúng trọn câu | 20 / 49 | 46 / 49 |
| UIT Dev, Joint Macro-F1 | 62,47% | 62,48% |
| UIT Test, Joint Macro-F1 | 64,99% | 65,01% |

Trên Challenge, 41 câu khớp quy tắc, tám câu qua Specialist. Trên Dev-paraphrase, bảy câu qua short-head. Ba lỗi còn lại của Challenge liên quan đến màn hình ngoài nắng, bộ nhớ đầy và câu hỏi về camera. Slang có thể khớp cả ngoài giới hạn 12 từ của nhánh mẫu thông thường.

## Tái lập

Chạy từ thư mục gốc của repo. Bước huấn luyện dùng Python 3, numpy và scikit-learn. Suy luận dùng Node 22+ và ONNX/WASM đi kèm repo.

```bash
python research/short-reviews/build.py
node research/short-reviews/extract.mjs /tmp/short-states.jsonl
OPENBLAS_NUM_THREADS=1 python research/short-reviews/fit.py /tmp/short-states.jsonl
node research/short-reviews/evaluate.mjs
```

evaluate.mjs chỉ chạy lại ứng viên có thể đổi nhánh, gồm câu ngắn và câu khớp slang. Để tái lập đầy đủ, xem [quy trình](../../TRAINING_REFERENCE.md). Giữ bản sao các CSV và trọng số trước khi huấn luyện lại.
