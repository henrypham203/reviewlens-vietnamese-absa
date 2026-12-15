# Tái lập ReviewLens · Nhóm 2

Mốc trước Fusion là 3ba4be9d9f85. Thư mục training lưu quy trình huấn luyện BamiBERT cũ. Phiên bản mới dùng encoder cố định và lớp kết hợp trong research/v3. Mọi lệnh dưới đây chạy tại gốc repo bằng Node 24 và Python có numpy, scipy. Trên Windows dùng cmd.exe cho chuyển hướng JSONL để giữ UTF-8. Chạy trong bản sao nếu muốn giữ nguyên kết quả đã phát hành.

## Kiểm tra không cần chạy mô hình

    python research/verify_v3.py

Mã kiểm tra đọc các vector chuỗi mười chữ số theo thứ tự BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE. Mã 0, 1, 2, 3 lần lượt là NONE, Negative, Neutral, Positive. Tránh để Excel bỏ số 0 đầu. Gold lấy từ CSV gốc. Dùng index từ 0.

## Chạy lại toàn bộ

    mkdir runs
    node research/v3/run.mjs Dev fusion > runs/Dev.jsonl
    node research/v3/run.mjs Test fusion > runs/Test.jsonl
    python research/v3/score.py runs

score.py ghi lại hai tệp JSON và các CSV trong research/v3. Đối chiếu 894 và 909 câu đúng, 131 câu sửa được, 116 câu sai mới, và khoảng bootstrap ghép cặp 2.000 lượt, seed 42. Dev.json là kết quả chạy sau khi đã khớp tham số, không dùng làm điểm kiểm định.

## Huấn luyện lại lớp kết hợp

    node research/v3/run.mjs Dev short-hybrid > runs/base.jsonl
    python research/v3/fit.py runs/base.jsonl
    python research/v3/build.py

Sau đó chạy lại phần đánh giá. fit.py dùng 1.107 review Dev sau khi loại ba câu trùng Train và hai câu đi qua nhánh ngắn. Cùng văn bản chuẩn hóa đi cùng fold. Mỗi hàng selection.csv là một cấu hình chấm ngoài fold. Tìm kiếm được mở rộng sau lượt thử đầu. So với mốc gốc, bộ chọn cuối ưu tiên các mô hình gọn tăng ít nhất hai điểm đúng trọn câu và giữ Macro-F1, sau đó tối đa Macro-F1. Kết quả trên Dev có thể lạc quan. Test không đi vào hàm fit.

build.py sinh fusion-worker.mjs từ study-worker.mjs, predict.js, fusion.json và fusion.js. Worker giữ hai nhánh ngắn, kiểm hash trọng số lexical và cung cấp nhãn gốc để đối chiếu. Mã phiên bản là SHA-256 của nội dung worker trước khi thêm dòng định danh. Sau khi thay mã, cập nhật tham số cache trong bami-client.js.

## Mốc cũ

    node research/short-reviews/evaluate.mjs

Lệnh trên cập nhật số đếm ở các câu UIT có thể đổi nhánh rồi kiểm tra các tập ngắn. Để chạy đầy đủ v2.2 riêng, tạo thư mục ../paper trống rồi chạy report-run.mjs Dev, report-run.mjs Test và paired-report.mjs bằng Node từ research/short-reviews (giữ thư mục làm việc tại gốc repo). Chép paired.py sang ../paper và chạy tại đó. Phiên bản PhoBERT chỉ có điểm làm tròn trong bảng, không đưa vào kiểm định ghép cặp.
