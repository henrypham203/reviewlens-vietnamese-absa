# ReviewLens | Vietnamese smartphone ABSA

Dự án phân tích cảm xúc theo 10 khía cạnh của điện thoại. Mỗi khía cạnh nhận một trong bốn nhãn NONE, Negative, Neutral, Positive. Chỉ số chính là trung bình F1 của 30 cặp khía cạnh–cảm xúc, mỗi cặp có cùng trọng số. Dự án dùng bộ UIT-ViSFD.

## 1. Mở demo ngay

Giải nén toàn bộ ZIP. Vào thư mục có file này. Dùng Python 3.11 trở lên. **Windows** bấm đúp **RUN_WINDOWS.bat**. **macOS/Linux/Git Bash** chạy:

```bash
bash run.sh
```

Mở **http://127.0.0.1:8000**. Giữ cửa sổ terminal trong khi dùng. Ctrl+C để dừng. Nếu cổng bận, dùng `python server.py --port 8010` và mở cổng 8010. Bản mặc định chỉ dùng thư viện chuẩn Python, không tải thêm gói.

- **Tổng quan** đọc kết quả BamiBERT thật trên 1.112 review Dev. Donut cảm xúc chia số lượt dự đoán Positive, Negative, Neutral cho tổng lượt phát hiện. Một review có thể đóng góp nhiều lượt. Donut lỗi chia 910 quyết định sai thành dự đoán thừa, bỏ sót và sai cảm xúc. Bộ lọc khía cạnh áp dụng cho cả hai biểu đồ và bảng.
- **Tra cứu Dev** tìm theo mã hoặc nội dung, lọc lỗi và xuất toàn bộ dòng khớp ra CSV. Tỷ lệ trong donut, độ tin cậy trên từng dòng và Joint Macro-F1 đo ba đại lượng khác nhau.
- **Thử bình luận mới** nhận tối đa 32 dòng và hiển thị cả 10 quyết định cho mỗi câu. Model CPU đóng gói sẵn là TF-IDF + logistic regression được train trên Train. Khi cài checkpoint BamiBERT, menu cho chọn cả hai. API báo rõ model chưa sẵn sàng. Điểm xác suất chưa hiệu chuẩn.
- **Công cụ CSV** giữ trình nhập/xuất cũ của nhóm. Với CSV văn bản mới cần cột `review`, tùy chọn `review_id`, và checkpoint BamiBERT. Trang này còn nhận CSV dự đoán sẵn theo tên cột hiển thị trên giao diện.

## 2. Huấn luyện BamiBERT trên Google Colab

1. Tải file ZIP của dự án về máy. Giải nén để lấy **notebooks/Train_BamiBERT.ipynb**.
2. Vào https://colab.research.google.com/ → Upload notebook. Trong Runtime → Change runtime type chọn GPU. Bấm biểu tượng thư mục, upload **nguyên file ReviewLens_ABSA.zip** vào `/content`.
3. Chạy tuần tự từ đầu. Notebook cài dependencies trong runtime có sẵn PyTorch GPU. Lần đầu cần internet để tải encoder Qualcomm-AI-Research/BamiBERT. Bộ Train/Dev/Test có trong ZIP và được đối chiếu SHA-256.
4. Mặc định **extended** so sánh 3 trial với cùng seed 42: attention + weighted CE ở LR 2e-5, LR 3e-5, và LR 2e-5 thêm R-Drop 0.5. Mỗi trial tối đa 10 epoch, early stopping patience 3. Nếu thiếu GPU time, thay `extended` bằng `quick` để chạy một trial. Chọn checkpoint bằng Dev Joint Macro-F1. Test được giữ đến bước đánh giá cuối.
5. Cell cuối tải **bamibert_v1_model.zip** và **bamibert_v1_reports.zip**. Trình duyệt có thể yêu cầu cho tải nhiều file. Cũng có thể tải thủ công trong `/content/runs/<run_id>/`. Nếu Colab dễ ngắt, mount Drive và sửa biến `runs` sang thư mục Drive trước khi chạy. Dùng run ID mới khi thử lại.

**GPU riêng**: dùng Python 3.11 và một bản PyTorch hỗ trợ CUDA tương thích máy. Kiểm tra trước bằng `python -c "import torch; print(torch.cuda.is_available())"`. Kết quả phải là True để chạy chế độ GPU.

```bash
python -m venv .venv
source .venv/bin/activate
# Sau khi cài PyTorch CUDA vào môi trường này
bash scripts/train.sh --run-name bami_extended_s42 --seed 42
```

Trên Windows kích hoạt bằng `.venv\Scripts\activate`, rồi chạy `python -m pip install -r requirements-train.txt` và `python train.py --search extended --run-name bami_extended_s42`.

## 3. Cài model cho web và chấm Test

Trong terminal Python 3.11, từ thư mục dự án:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-api.txt
python install_model.py "/duong/dan/bamibert_v1_model.zip"
python server.py
```

Thay đường dẫn bằng vị trí ZIP vừa tải. Installer kiểm tra SHA-256. Nếu đã có model cũ, giữ bản sao thư mục model rồi mới nhập bản mới. Khởi động lại server và chọn **BamiBERT**. Có thể so sánh trực tiếp một câu:

```bash
python inference.py --folder model --device cpu --text "Pin tốt nhưng camera chụp tối hơi mờ."
```

Sau khi đã khóa run, cài thêm `python -m pip install pandas numpy` và chạy:

```bash
python score_test.py --model model --out runs/bami_final_test
```

Dùng tên thư mục đầu ra mới. Kết quả gồm test_metrics.json và test_predictions.npz kèm SHA của model. Script tự dùng GPU nếu có; chạy CPU chậm hơn. Mỗi lần thay đổi cấu hình dựa trên kết quả Test sẽ làm mất tính độc lập của đánh giá cuối.

**Đổi dashboard sang run mới:** giải nén reports ZIP thành một thư mục. Kiểm tra SHA trong run.json khớp model vừa cài rồi chạy:

```bash
python build_dashboard.py --reports "/duong/dan/reports"
```

Tải lại trang. Để quay về dashboard Checkpoint 3, chạy `python build_dashboard.py`. Tra cứu offline luôn dùng bản Dev đã xuất, còn trang thử bình luận dùng model đang chọn.

## 4. Kết quả và thí nghiệm đã chạy

| Phương pháp | Dev Joint Macro-F1 | Test Joint Macro-F1 |
|---|---:|---:|
| TF-IDF + logistic regression, train lại từ Train | 51,90% | Chưa chấm |
| PhoBERT trong Checkpoint 3 | 54,83% | 57,02% |
| BamiBERT gốc, tính lại từ logits | **66,65%** | Chưa có checkpoint để chạy |
| BamiBERT + offset Neutral chung | 66,54% | Chưa chấm |
| BamiBERT + điểm lexical | 66,64% | Chưa chấm |
| BamiBERT + offset theo khía cạnh có regularization | 66,65% | Chưa chấm |

Ba hàng cuối là kết quả gộp dự đoán ngoài fold trên Dev. Mỗi bước fit decoder dùng 4/5 review và dự đoán phần còn lại, cùng seed 42. Encoder gốc từng được chọn theo Dev. Đây là so sánh thăm dò, chưa có xác nhận trên Test độc lập. Cách cuối đạt 0,666528 so với 0,666481 của argmax, chênh khoảng 0,005 điểm phần trăm. Giữ argmax trên dashboard và web. R-Drop có mã huấn luyện, chưa có kết quả GPU. Mục tiêu 70% Dev còn thiếu 3,35 điểm.

**Đọc lỗi:** BamiBERT sai 910/11.120 quyết định. GENERAL có 188 lỗi (71 thừa, 86 sót, 31 sai cảm xúc), PERFORMANCE có 186 (49, 71, 66). STORAGE#Neutral chỉ có 1 mẫu Dev. Khi trình bày nên đặt F1 cạnh support. Workbook và logits cùng tái hiện 66,65%. NPZ ghi mã SHA checkpoint, ZIP dự án chưa kèm trọng số encoder đã fine-tune.

**Tái lập trên CPU** từ thư mục dự án:

```bash
python -m pip install numpy pandas scipy scikit-learn openpyxl
PRED="evidence/Checkpoint 3/30 pairs eval/BamiBERT/dev_predictions.npz"
python evaluate.py "$PRED"
python experiment.py "$PRED"
python residual.py "$PRED" --out reports/residual_cv.json
python blend.py
```

`blend.py` gọi lại huấn luyện CPU và ghi lại model_cpu.json.gz, cpu_dev.json, blend_cv.json. Có thể chạy riêng `python train_cpu.py`. Để chạy bộ test: `python -m pip install fastapi httpx numpy` rồi `python -m unittest discover -s tests -v`.

## 5. File nào dùng để làm gì?

| Đường dẫn | Nội dung |
|---|---|
| run.sh, RUN_WINDOWS.bat | Mở demo từ thư mục đã giải nén |
| web/, server.py, api.py | Dashboard, web CSV, HTTP server và API FastAPI tùy chọn |
| data/ | CSV Train, Dev và Test gốc từ UIT-ViSFD |
| evidence/Checkpoint 3/ | Bằng chứng gốc của nhóm: Excel, NPZ, PhoBERT Dev/Test, phân tích lỗi và draft |
| model_cpu.json.gz, lexical.py | Trọng số và suy luận của model CPU đóng gói sẵn |
| notebooks/, train.py, scripts/train.sh | Huấn luyện, chọn checkpoint, xuất model và báo cáo |
| model/, inference.py, install_model.py | Cài và nạp BamiBERT |
| reports/, evaluate.py, experiment.py, blend.py, residual.py | Kết quả đo và mã tái lập |
| score_test.py, build_dashboard.py | Chấm Test sau khi khóa model, cập nhật dữ liệu web |
| TRAINING_REFERENCE.md, WEB_SETUP.md | Tài liệu kỹ thuật của gói ReviewLens trước khi tổng hợp |

## 6. GitHub và nguồn

Để tạo một **repo private mới** từ bản giải nén, cần Git, GitHub CLI đã đăng nhập và git user.name/user.email đã cấu hình. Từ Git Bash:

```bash
gh auth login
bash scripts/publish.sh reviewlens-vietnamese-absa
```

Nguồn dữ liệu: https://github.com/LuongPhan/UIT-ViSFD  
Encoder: https://huggingface.co/Qualcomm-AI-Research/BamiBERT  
Giao diện: Start Bootstrap SB Admin v7.0.7, Bootstrap v5.2.3. CSS và hai giấy phép MIT nằm trong web/assets/. Dashboard sử dụng CSS tại máy, có thể chạy khi offline. https://startbootstrap.com/template/sb-admin
