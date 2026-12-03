# ReviewLens · Phân tích đánh giá điện thoại tiếng Việt

Một bình luận có thể khen pin và chê camera. ReviewLens tách cảm xúc theo 10 khía cạnh để người đọc báo cáo tìm được vấn đề cụ thể và xem lại bình luận gốc. Giao diện hỗ trợ tiếng Việt và tiếng Anh, đầu vào của mô hình là tiếng Việt.

**[Mở web](https://henrypham203.github.io/reviewlens-vietnamese-absa/) · [Báo cáo ML/DL](research/README.md) · [Kết quả định lượng](research/results/comparison.csv)**

| Mô hình | Joint Macro-F1 Dev | Joint Macro-F1 Test | Cách dùng |
|---|---:|---:|---|
| TF-IDF + Logistic Regression | 51,90% | 54,14% | Trình duyệt |
| fastText + BiLSTM | 54,04% | 53,26% | Python trên CPU |
| PhoBERT | 54,83% | 57,02% | Số liệu lưu ở Checkpoint 3 |
| BamiBERT Web | **62,27%** | **64,82%** | Trình duyệt |

## Chạy trang báo cáo trên máy

Clone repo và tải [ReviewLens_GitHub_Pages.zip](https://github.com/henrypham203/reviewlens-vietnamese-absa/releases/download/bamibert-web-v1/ReviewLens_GitHub_Pages.zip). Đặt ZIP ở thư mục gốc repo. Với Python 3.11+, từ thư mục đó chạy hai lệnh sau trên Windows, macOS hoặc Linux.

```sh
python research/prepare_web.py ReviewLens_GitHub_Pages.zip
python -m http.server 8000 --bind 127.0.0.1 --directory local-web
```

Mở http://127.0.0.1:8000 và giữ terminal mở. Nếu cổng bận, đổi 8000 thành 8010 ở lệnh và địa chỉ. Khi dựng lại, chọn thư mục mới bằng `--out local-web-v2` rồi dùng cùng thư mục ở lệnh chạy server. Script ghép trọng số từ release với giao diện hiện tại trong `reviewlens-cover/`.

## Dùng web để đọc phản hồi

1. Xem tỷ trọng cảm xúc và lọc theo khía cạnh như pin, camera hoặc giá. Một bình luận có thể đóng góp nhiều lượt.
2. Mở bình luận gốc để kiểm tra tín hiệu, nhất là phản hồi trung tính và các khía cạnh ít gặp.
3. Nhập bình luận tiếng Việt hoặc nhập CSV. Thử BamiBERT và TF-IDF để xem hai mô hình xử lý cùng câu ra sao. Lần mở BamiBERT đầu tiên cần tải trọng số.
4. Mục phương pháp ghi điểm của mô hình triển khai. Macro-F1, tỷ trọng cảm xúc trong tập và độ tin cậy của một dự đoán là ba đại lượng khác nhau.

## Mã nguồn và thực nghiệm

- [Hướng dẫn huấn luyện, dự đoán và phân tích lỗi](research/README.md)
- [Mã fastText + BiLSTM](research/bilstm_fasttext.py) và [checkpoint đã train](research/results/)
- [Giao diện báo cáo](reviewlens-cover/) và [nguồn dữ liệu UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD)
- [Hướng dẫn phiên bản Python/Colab trước đây](research/legacy-readme.md). Số liệu trong tài liệu lưu trữ thuộc các checkpoint tương ứng.
