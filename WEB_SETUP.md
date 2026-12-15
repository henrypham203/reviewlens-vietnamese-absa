# ReviewLens · Hướng dẫn demo Nhóm 2

Chạy RUN_WINDOWS.bat hoặc lệnh trong README. Mở http://127.0.0.1:8000/#live và đợi lượt đầu tải trọng số. Bản công khai chạy từ local-web. Không mở trực tiếp bằng file://.

## Đối chiếu hai mô hình

Nhập mỗi dòng một câu và chạy v2.2, sau đó chuyển sang Fusion v3. Mở từng dòng để xem thay đổi. Chỉ số Test bắt đầu từ 0.

| Test | Bình luận gốc | Điều cần đối chiếu |
|---|---|---|
| 1241 | Máy đẹp cấu hình ok so vs tầm giá.giá ntn thì ko có gì để chê cả. | Price từ Positive sang Neutral, đúng hơn theo nhãn |
| 1411 | Máy mượt, nhưng sao chơi game mobi lengends bị lạng quá. Camera nét. Pin xài tốt | Performance từ Neutral sang Positive, sai so với nhãn |

Trong CSV xuất dự đoán, route ghi nhánh suy luận. v22_reference chứa quyết định v2.2 khi Fusion tính lại điểm. Dòng mẫu câu giữ nguyên và không có confidence. Màu trên biểu đồ thể hiện tỷ lệ lượt nhắc. Điểm cạnh một dự đoán là điểm softmax chưa được kiểm định hiệu chuẩn.

## Xử lý sự cố

Nếu phiên bản cũ vẫn hiện, tải lại trang và kiểm tra hai ô chọn mô hình. Khi báo lỗi tải trọng số, kiểm tra đủ các phần trong local-web/assets/bami/encoder.json và tệp local-web/assets/weights.json. Để giữ kết quả đánh giá thủ công, xuất CSV trước khi đóng lô.
