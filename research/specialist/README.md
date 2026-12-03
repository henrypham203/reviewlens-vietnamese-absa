# ReviewLens · BamiBERT cho FEATURES và PERFORMANCE

Bản thử nghiệm giữ encoder và đầu phân loại gốc. Mỗi khía cạnh đích có một mô-đun attention độc lập, lấy tổng có trọng số của các token rồi ghép với token đầu. Một mạng hai lớp (64 đơn vị ẩn) học phần điều chỉnh cho bốn logits NONE, Negative, Neutral, Positive. Lớp cuối bắt đầu ở zero. Hai khía cạnh có thể cùng xuất hiện. Mô hình học từ nhãn gán cho câu; trọng số attention không phải nhãn vị trí từ hay lời giải thích đã kiểm chứng. Tám khía cạnh khác giữ logits của mô hình gốc.

## Huấn luyện và kiểm tra

Dùng 1.163 bình luận Train từ lượt rà nhãn v1 và 1.112 câu Dev gốc; không dùng nhãn Test. Học 4 epoch cố định cho seed 42, 73, 101; seed 42 là checkpoint xuất. Mất mát gồm cross-entropy có trọng số lớp và một hạng giữ phân bố đầu ra gần mô hình gốc. Đối chứng là checkpoint web ban đầu. Đây là thử nghiệm đầu phân loại, chưa kiểm soát riêng tác động của từng quyết định kiến trúc.

Từ gói dataset v1, dựng thư mục label-audit với rows.json và cache/ theo hướng dẫn thử nghiệm của v1. Đối với các cache mới cần tạo, dùng encoder.onnx đi kèm ở assets/ (xác minh theo manifest.json). Cần Python 3.12, torch 2.6, safetensors, numpy và onnx 1.17. Checkpoint là selected.safetensors đã dùng trong thí nghiệm v1 hoặc baseline-head.safetensors được khôi phục từ release. Các tham số dòng lệnh là đường dẫn.

    python train.py ../label-audit ../run/selected.safetensors ../run/dev-web.json out

results.json trong out/ có F1 chung, F1 trung bình của sáu cặp đích, số lần bỏ sót, dự đoán thừa và nhầm cực tính. target_f1 có hai hàng FEATURES rồi PERFORMANCE, mỗi hàng theo thứ tự Negative, Neutral, Positive. exact_swap chỉ đếm khi nhãn thật có đúng một khía cạnh đích và mô hình chỉ dự đoán khía cạnh còn lại. changes.csv chứa tất cả quyết định Dev có thay đổi ở seed 42.

## Chạy dự đoán
Từ thư mục gốc của gói ReviewLens_Final đã giải nén, dùng Python 3:

    python -m http.server 8000 --bind 127.0.0.1 --directory local-web

Mở http://127.0.0.1:8000/#live, chọn BamiBERT Specialist, nhập “Wi-Fi bắt tốt nhưng mở nhiều ứng dụng thì máy bị đơ.” rồi bấm Phân tích. Bản phát hành kiểm tra encoder và đầu phân loại khi tải. Mã SHA-256 của bộ trọng số nằm trong local-web/assets/bami/release.json.
