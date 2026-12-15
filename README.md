# ReviewLens · Nhóm 2

[Demo Việt / English](https://henrypham203.github.io/reviewlens-vietnamese-absa/) · [Báo cáo HCMUT](report/main.pdf) · [LaTeX](report/main.tex) · [Mã huấn luyện và kết quả](research/v3/)

ReviewLens gán mười quyết định cho mỗi bình luận điện thoại tiếng Việt. Mỗi khía cạnh có bốn lựa chọn gồm không đề cập, tiêu cực, trung tính và tích cực.

**BamiBERT v2.2 là mặc định** vì có Joint Macro-F1 cao nhất trong bảng. **Fusion v3** là tùy chọn kết hợp BamiBERT Specialist với TF-IDF logistic bằng sáu tham số học thêm. Hai nhánh câu ngắn giữ nguyên. Mở “Thử BamiBERT” hoặc nhập CSV để đổi mô hình.

## Kết quả UIT-ViSFD

| Hệ thống | Macro-F1 Dev | Macro-F1 Test | Đúng trọn Test | Bằng chứng |
|---|---:|---:|---:|---|
| TF-IDF logistic | 51,90% | 54,14% | — | [Trọng số web](local-web/assets/weights.json) |
| fastText + BiLSTM | 54,04% | 53,26% | — | [Số đếm Test](research/results/test-pairs.csv) |
| PhoBERT | 54,83% | 57,02% | — | Mốc lịch sử đã làm tròn, thiếu dự đoán gốc |
| BamiBERT Specialist | 62,47% | 64,99% | 893/2.224 | [Số đếm](local-web/assets/bami/test-pairs.csv) |
| BamiBERT v2.2 | 62,48% | **65,01%** | 894/2.224 (40,20%) | [Đối chiếu từng câu](research/v3/Test-rows.csv) |
| Fusion v3 | Dùng để học | 64,27% | **909/2.224 (40,87%)** | [30 cặp nhãn](research/v3/Test-pairs.csv) |

Đúng trọn câu yêu cầu cả mười quyết định khớp nhãn gốc. Macro-F1 lấy trung bình 30 cặp khía cạnh và cảm xúc. Dấu gạch ngang chỉ số chưa báo cáo. PhoBERT chỉ dùng làm tham khảo. Dữ liệu Test lịch sử đã được xem qua nhiều phiên bản.

Fusion sửa 131 câu và làm sai thêm 116 câu. Mức tăng ròng 15 câu có khoảng bootstrap ghép cặp 95% từ −0,67 đến +2,07 điểm phần trăm. Pair Micro-F1 tăng từ 79,57% lên 80,21%, nhưng Storage trung tính giảm từ 50% xuống 0% F1 trên ba ví dụ. Chưa có bằng chứng chắc chắn Fusion tốt hơn tổng thể. [Kết quả và khoảng tin cậy](research/v3/Test.json).

## Chạy trên máy

Tải mã nguồn nhánh main kèm đầy đủ các phần encoder trong local-web. Từ thư mục gốc chạy lệnh sau hoặc mở RUN_WINDOWS.bat.

    python -m http.server 8000 --bind 127.0.0.1 --directory local-web

Mở http://127.0.0.1:8000/ trong trình duyệt. [Hướng dẫn demo](WEB_SETUP.md) · [Tái lập và kiểm tra](TRAINING_REFERENCE.md).

- Bảng Dev lưu sẵn ghi rõ mô hình gốc. A51/A71 dùng nhãn gốc UIT-ViSFD.
- Dữ liệu mới chạy trên thiết bị bằng mô hình đã chọn. CSV UTF-8 cần cột review, tối đa 300 dòng. Cột product dùng để đối chiếu sản phẩm.
- Các bản phát hành cũ, thư mục web và API Python cũ phục vụ lịch sử. Đường chạy báo cáo hiện tại dùng local-web, Node 24 và worker ONNX/WASM.
- Dữ liệu gốc ở dataset-v1/original. Kết quả cũ trong research/results giữ nguồn từng phiên bản. [Nghiên cứu câu ngắn](research/short-reviews/) · [So sánh mô hình](research/results/comparison.csv).
