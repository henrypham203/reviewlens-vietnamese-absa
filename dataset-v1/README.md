# ReviewLens · UIT-ViSFD tinh chỉnh v1

Bản rà nhãn nội bộ cho đồ án ReviewLens (Nhóm 9), dựa trên các CSV UIT-ViSFD nhóm đã sử dụng. Tham khảo nguồn gốc: https://github.com/LuongPhan/UIT-ViSFD. Đây là bản dẫn xuất do trợ lý rà theo ngữ cảnh; nhóm chưa gán nhãn độc lập hai lượt. V1 sửa có chọn lọc, chưa soát thủ công mọi câu.

## Dùng đúng phiên bản

- original/ chứa chính xác các tệp đầu vào cũ. Các điểm đã công bố dùng Dev/Test ở đây.
- refined/Train.csv chứa 45 thay đổi. Dùng để huấn luyện thử nghiệm.
- refined/Dev.csv có ba thay đổi dành cho phân tích độ nhạy khi chấm điểm. Dev này đã được rà có chủ đích và có cùng 1.112 câu với Dev gốc. Không cộng hai bản thành 2.224 câu.
- refined/Test.csv giống từng byte với original/Test.csv. Test giữ riêng cho đánh giá cuối.
- Trường index là mã từ CSV nguồn. row0 là vị trí bản ghi đếm từ 0 sau header; một bình luận có thể chiếm nhiều dòng văn bản vật lý. Nội dung bình luận, số sao, thời điểm, thứ tự và ranh giới split được bảo toàn.

## Tệp để nhóm rà

changes.csv là sổ thay đổi: split, mã câu, khía cạnh, nhãn trước/sau, lý do và nguyên văn bình luận. Có 48 thay đổi trên 48 bình luận. audit.csv gồm 335 quyết định cần chú ý: changed (48), retain (31), mixed_review (18) và pending (238). pending có nghĩa chưa có quyết định đủ chắc để sửa. mixed_review là ứng viên phân xử do một khía cạnh có ý kiến trái chiều. Danh sách ưu tiên gồm bất đồng từ lần khai thác hard negative, toàn bộ DESIGN–Neutral gốc trong Train và Dev, cùng mẫu câu ngắn của chín khía cạnh khác; đây không phải mẫu ngẫu nhiên để ước lượng tỷ lệ nhãn sai.

neutral_inventory.csv liệt kê toàn bộ 3.284 quyết định từng mang nhãn Neutral trên Train và Dev, kèm trạng thái. Một câu có thể có nhiều khía cạnh. Dùng bộ lọc status=pending hoặc mixed_review để chia việc cho người rà tiếp theo. Nhãn mới chuyển từ NONE sang Neutral có trong changes.csv. Không dùng mức tự tin của mô hình để phán quyết nhãn.

## Quy ước rà Neutral của bản nội bộ

1. Xác định đối tượng được nhận xét. Phân biệt máy đang đánh giá với máy so sánh; phân biệt ngoại hình camera với chất lượng ảnh và với chất lượng màn hình.
2. Giữ Neutral cho lời mô tả khía cạnh không biểu lộ thích/chê hoặc một đánh giá giữa thang như “pin thì bình thường”. Ví dụ “bộ nhớ 128G Ram 6G nhưng có vẻ vi sử lý này chưa đc mạnh” mô tả dung lượng; lời chê thuộc về bộ xử lý.
3. Khi người viết đánh giá rõ, xét cực tính theo đúng khía cạnh. “Pin trâu” là bằng chứng Positive; “Hao pin kinh lắm” là Negative. Đọc cả câu để kiểm tra phủ định, so sánh, điều ước, mỉa mai và ý đối lập.
4. Với trường hợp thậm chí không nhắc hoặc ngụ ý khía cạnh, mã hóa NONE bằng việc bỏ cặp đó khỏi cột label. Các nhãn OTHERS ban đầu được bảo toàn.
5. Nếu có cả ý khen và chê cho cùng khía cạnh, ghi mixed_review và giữ nhãn cũ tới khi thống nhất quy ước. Từ “nhưng” giữa hai khía cạnh khác nhau không tự động tạo cảm xúc hỗn hợp cho cả hai. Không tạo lớp thứ năm trong v1.
6. Không dùng số sao để suy đoán nhãn khía cạnh. Trước khi công bố như một tập chuẩn mới, hai thành viên có thể ghi nhãn độc lập và phân xử bất đồng có dẫn chứng.

## Kiểm tra

Chạy `python rebuild.py` từ bất kỳ thư mục nào (Python 3). Script dựng lại refined từ bản gốc + changes.csv và đối chiếu SHA-256 trong manifest.json. Điểm trên Dev tinh chỉnh cần ghi rõ phiên bản bộ nhãn. trial.json lưu đối chứng huấn luyện đầu phân loại BamiBERT với cùng bình luận, seed và số bước, chỉ thay nhãn Train; mỗi mô hình được chấm theo cả hai phiên bản Dev.

## Résultats / Kết quả thử nghiệm

Trên 1.163 câu Train (gồm đủ 45 câu đã sửa), đầu BamiBERT học hai epoch với encoder web đóng băng. Dev giữ 1.112 câu. Joint Macro-F1 (%) trên Dev gốc theo seed 42 / 73 / 101: nhãn Train cũ 62,41 / 62,25 / 62,35; nhãn Train v1 61,64 / 61,75 / 61,55. Cả hai nhánh dùng cùng thứ tự mẫu, trọng số lớp tính từ Train gốc và cấu hình optimizer. Cách chấm trên Dev v1 cũng cho cùng chiều so sánh. Thử nghiệm này chưa đánh giá huấn luyện toàn bộ 7.786 câu và không đo Test. Giữ bản web đang phát hành.

Thư mục experiment lưu mã và checkpoint thử nghiệm (seed 42). Hai script dùng cache từ các gói ReviewLens_BamiBERT_Study và ReviewLens_Hard_Negative của nhóm: đặt thư mục label-audit cạnh augmentation, hard-negative và run. Đặt nội dung gói dữ liệu này vào label-audit/v1. Chép hai script vào label-audit, chạy prepare_trial.py từ đó để lấy những dòng có sẵn, dùng encode.cjs của study với đủ 4 shard để tạo cache còn thiếu, rồi chạy trial.py. Các đường dẫn đầu vào được ghi trực tiếp trong hai script.
