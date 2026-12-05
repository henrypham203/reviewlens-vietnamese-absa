# ReviewLens · Phân tích phản hồi điện thoại tiếng Việt

[Mở web](https://henrypham203.github.io/reviewlens-vietnamese-absa/) · [Báo cáo HCMUT 15 trang](report/main.pdf) · [Mã LaTeX](report/main.tex) · [Tải bản phát hành](https://github.com/henrypham203/reviewlens-vietnamese-absa/releases/tag/bamibert-specialist-final)

Bản mặc định khi nhập câu hoặc CSV là **BamiBERT · bản câu ngắn**. Có thể chọn lại BamiBERT Specialist để tái lập báo cáo ban đầu. [Dữ liệu, cách huấn luyện và kiểm thử câu ngắn](research/short-reviews/README.md). Giao diện Việt/Anh phân tích bình luận tiếng Việt theo 10 khía cạnh.

| Mô hình | Dev Joint Macro-F1 | Test Joint Macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 51,90% | 54,14% |
| fastText + BiLSTM | 54,04% | 53,26% |
| PhoBERT (Checkpoint 3 lịch sử) | 54,83% | 57,02% |
| **BamiBERT Specialist** | **62,47%** | **64,99%** |

Trên 2.224 bình luận Test gốc, Specialist đạt 89,35% Detection Micro-F1 và 79,56% Pair Micro-F1. Joint Macro-F1 lấy trung bình trên 30 cặp khía cạnh–cảm xúc.

## Chạy trên máy

Clone repo hoặc giải nén [ReviewLens_Final.zip](https://github.com/henrypham203/reviewlens-vietnamese-absa/releases/download/bamibert-specialist-final/ReviewLens_Final.zip). Mở terminal tại thư mục chứa local-web và chạy với Python 3.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory local-web
```

Mở http://127.0.0.1:8000 trên cùng máy. Vào **Thử BamiBERT** để nhập một câu, hoặc **Nhập CSV** để phân tích tối đa 300 bình luận UTF-8. CSV cần cột `review`. Thêm `product` khi muốn so sánh hai mẫu điện thoại. Demo A51/A71 dùng nhãn gốc UIT-ViSFD, còn CSV riêng dùng dự đoán của mô hình đã chọn.

## Mã nguồn và dữ liệu

- [Web và trọng số ONNX](local-web/)
- [So sánh mô hình](research/results/comparison.csv) và [thí nghiệm Specialist](research/specialist/)
- [Dữ liệu gốc, bản tinh chỉnh và nhật ký sửa nhãn](dataset-v1/)
- [Báo cáo và mã nguồn Overleaf](report/)

Release `bamibert-web-v1` lưu bản cha 64,82% Test.
