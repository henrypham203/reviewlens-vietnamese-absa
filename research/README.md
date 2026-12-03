Bản phát hành cuối và lệnh chạy web có tại [README chính](../README.md). Thí nghiệm tăng dữ liệu bên dưới so với checkpoint cha ở thời điểm chạy.

# Thực nghiệm ABSA trên UIT-ViSFD

**Câu hỏi nghiên cứu.** Với cùng một bình luận, mô hình nào nhận diện đúng cả khía cạnh được nhắc tới lẫn cảm xúc đi kèm? Mức cải thiện có đủ để chọn mô hình chạy trên web?

## Huấn luyện tiếp BamiBERT

Bản web có thêm lựa chọn **BamiBERT · dữ liệu bổ sung (thử nghiệm)** cho bình luận mới và CSV. Đầu phân loại học tiếp với 320 bình luận ngoài, 224 câu tổng hợp và 1.152 bình luận Train gốc. Trên Dev thật, seed 42 đạt 62,21% Joint Macro-F1 so với 62,47% của bản mặc định. F1 cho phản hồi tiêu cực về dịch vụ/phụ kiện tăng từ 51,20% lên 59,06%; F1 cho pin trung tính giảm từ 49,46% xuống 45,83%. [Dữ liệu, đối chứng và kết quả theo seed](augmentation/)

## Dữ liệu và phép đo

| Tập | Bình luận | Lượt khía cạnh có nhãn cảm xúc | Quyết định NONE |
|---|---:|---:|---:|
| Train | 7.786 | 23.872 | 53.988 |
| Dev | 1.112 | 3.316 | 7.804 |
| Test | 2.224 | 6.722 | 15.518 |

Mỗi câu có 10 quyết định. Với từng cặp (khía cạnh, cảm xúc), tính F1 = 2TP/(2TP+FP+FN), lấy 0 khi mẫu số bằng 0. Lấy trung bình đều trên 10 × 3 cặp Positive, Negative, Neutral. NONE tham gia huấn luyện và ảnh hưởng số FP/FN. Nếu luôn chọn NONE thì accuracy Dev đạt 70,18%, nhưng Joint Macro-F1 bằng 0.

![Số lượt nhắc tới từng khía cạnh và cảm xúc trên Train](results/train-distribution.png)

Train chỉ có 11 lượt STORAGE–Neutral, trong khi GENERAL–Positive có 3.627 lượt. Dev chỉ có một mẫu STORAGE–Neutral. Vì mỗi cặp đóng góp cùng trọng số, cần đọc cả support khi so sánh F1. [Phân bố từng tập](results/label-distribution.csv) · [Độ dài và mã SHA-256 dữ liệu](results/splits.csv)

## Các mô hình

| Phương pháp | Dev | Test | Nguồn |
|---|---:|---:|---|
| TF-IDF + Logistic Regression | 51,90% | 54,14% | Chạy lại bộ trọng số JavaScript trên các CSV gốc |
| fastText + BiLSTM | 54,04% | 53,26% | Huấn luyện CPU, seed 42, chọn epoch 12 trên Dev |
| PhoBERT | 54,83% | 57,02% | Số liệu làm tròn của Checkpoint 3 |
| BamiBERT Specialist | **62,47%** | **64,99%** | Kết quả của đúng trọng số bản trình duyệt |

TF-IDF biểu diễn review qua trọng số các đặc trưng từ vựng. Bộ phân loại tuyến tính là mốc ML cơ bản. Ở mô hình DL, fastText học embedding skip-gram 64 chiều cùng n-gram ký tự từ 3 đến 6 trên riêng Train. BiLSTM đọc chuỗi theo hai chiều (40 đơn vị mỗi chiều), max-pooling bỏ qua padding, dropout 0,2 và tầng tuyến tính tạo 10 × 4 điểm. Chuỗi được giới hạn ở 128 token. Huấn luyện dùng AdamW, learning rate 0,003, batch 64 và cross-entropy có trọng số theo Train. Embedding được giữ cố định khi train BiLSTM.

BiLSTM cao hơn TF-IDF 2,14 điểm trên Dev và thấp hơn 0,88 điểm trên Test. Kết quả một seed chưa đủ để khẳng định ưu thế ổn định. BamiBERT Specialist cao hơn TF-IDF 10,85 điểm trên Test. Checkpoint BamiBERT lịch sử từng đạt 66,65% Dev thuộc lần chạy khác và không có điểm Test đã xác nhận cho cùng trọng số trong bảng này.

**Luồng BamiBERT trên web.** Bình luận tiếng Việt → tokenizer BamiBERT → encoder → tổng hợp biểu diễn theo khía cạnh → 10 phân phối trên bốn nhãn → chọn nhãn cao nhất cho từng khía cạnh. Khi đối chiếu kết quả, mã phân tích kiểm tra SHA của mô hình và thứ tự bình luận, nhãn Dev.

## Đọc lỗi để dùng kết quả

Trong 990 quyết định sai của BamiBERT trên Dev có 354 lượt dự đoán thừa khía cạnh, 323 lượt bỏ sót và 313 lượt nhận đúng khía cạnh nhưng sai cảm xúc. Pin tích cực có F1 khoảng 92% với 303 mẫu Dev, còn pin trung tính chỉ khoảng 49,5% với 51 mẫu.

| Bình luận Dev | Nhãn pin → dự đoán | Điều cần xem lại |
|---|---|---|
| dev:00050, “pin trâu sạc hơi lâu” | Neutral → Positive | Một câu có cả lời khen lẫn lời chê về pin. |
| dev:00230, “Hiếm thấy quả pin nào ổn định như vậy” | Positive → NONE | Lời khen gián tiếp bị bỏ sót. |
| dev:00911, “cập nhật xong là nuốt pin” | NONE → Negative | Ngữ cảnh có cả cập nhật phần mềm và hao pin. Cần xem quy tắc gán nhãn trước khi coi đây là lỗi diễn giải. |

Khi đọc báo cáo marketing, có thể dùng nhóm bình luận tiêu cực để tìm phản ánh lặp lại, rồi mở văn bản gốc trước khi kết luận về sản phẩm. [Tất cả lỗi kèm nhãn và văn bản](results/bami-dev-errors.csv)

## Chạy lại từ thư mục gốc repo

Dùng Python 3.11 trên Linux/WSL và Node.js cho bước chấm TF-IDF. Chuẩn bị thư mục gồm Train.csv, Dev.csv, Test.csv đúng tên, cột comment và label của UIT-ViSFD. Đối chiếu SHA trong splits.csv nếu dùng bản sao khác. Các lệnh dưới đây giả định dữ liệu nằm ở data/. Để chấm lại bản web, dựng local-web theo [README chính](../README.md).

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r research/requirements.txt
python research/bilstm_fasttext.py --text "Pin rất trâu nhưng camera chụp đêm quá mờ."
python research/bilstm_fasttext.py --data data --out runs/bilstm-s42
python research/analyze.py --data data --assets local-web/assets --out runs/bilstm-s42
```

Lệnh dự đoán đầu tiên tải cặp fasttext.bin và bilstm.pt đã lưu ở research/results. Với câu ví dụ, bản này dự đoán BATTERY Negative và CAMERA Negative, cho thấy nó gán sai sắc thái của “pin rất trâu”. Thư mục chạy mới giữ riêng checkpoint, đường học từng epoch trong metrics.json, precision/recall/F1 và support từng cặp trên Dev/Test. Lệnh cuối tái tạo biểu đồ, bảng đối chiếu và danh sách lỗi. [Dev](results/dev-pairs.csv) · [Test](results/test-pairs.csv) · [Lịch sử epoch](results/metrics.json)

## Đối chiếu công trình liên quan

SA2SL giới thiệu bộ UIT-ViSFD và dùng fastText cùng BiLSTM. ReviewLens học cách tổ chức baseline và nối dự đoán với ứng dụng đọc phản hồi. SA2SL công bố F1 riêng cho phát hiện khía cạnh và cảm xúc. Nhóm dùng Joint Macro-F1 trên 30 cặp nên giữ các điểm của bài báo ngoài bảng so sánh. [Bài báo SA2SL](https://arxiv.org/abs/2105.15079) · [UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD)

Dự án Vietnamese-ABSA-PhoneReviewDataset dùng UIT-ViSD4SA với nhãn theo đoạn văn bản. ReviewLens lấy ý tưởng cho phép kiểm tra kết quả ở mức bình luận, giữ nguyên đơn vị đánh giá của UIT-ViSFD. [Dự án tham khảo](https://github.com/truongedu/Vietnamese-ABSA-PhoneReviewDataset)
