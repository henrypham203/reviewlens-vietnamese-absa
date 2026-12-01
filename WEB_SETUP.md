# ReviewLens + BamiBERT — chạy web bằng PowerShell

Giao diện teal/trắng ấm, dashboard, lọc bình luận, CSV, API suy luận local.
**Code tích hợp BamiBERT đã có. Trọng số đã train CHƯA được đính kèm vì chưa được cung cấp.**
Không tải model nền thay cho checkpoint fine-tune. Khi chưa có checkpoint, giao diện mở được với dữ liệu minh họa; nút dự đoán sẽ báo thiếu model.

## 1. Chuẩn bị

- Windows, Python **3.11 64-bit** (https://www.python.org/downloads/windows/).
- Tải `bamibert_v1_model.zip` từ Colab: chạy mục 8A, kiểm tra PASS; chạy 8B; mục 8C đặt `DOWNLOAD_MODEL=True`.
- Giải nén ZIP code bằng Extract All. Mở thư mục **ReviewLens_BamiBERT** chứa `server.py`, `README.md`, `web/`.
- Đặt `bamibert_v1_model.zip` vào cùng thư mục với `server.py`.
- Có thể mở PowerShell ngay trong thư mục bằng thanh địa chỉ Explorer: gõ `powershell` rồi Enter.

## 2. Cài lần đầu — chạy từng lệnh trong PowerShell

Nếu đang ở thư mục khác, thay đường dẫn dưới bằng nơi bạn giải nén:

```powershell
cd "$env:USERPROFILE\Downloads\ReviewLens_BamiBERT"
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe install_model.py
```

Dừng nếu một lệnh báo lỗi. Không cần Activate.ps1 và không cần đổi execution policy.
Dùng CPU trước để không phụ thuộc CUDA. Bộ Transformers/tokenizer khớp notebook đã cung cấp; PyTorch 2.6.0 CPU là cấu hình local đề xuất, chưa kiểm thử với trọng số thật của bạn. Giữ `active_environment.json` để đối chiếu nếu lỗi phiên bản.

Nếu ZIP nằm nơi khác:

```powershell
.\.venv\Scripts\python.exe install_model.py "$env:USERPROFILE\Downloads\bamibert_v1_model.zip"
```

Công cụ kiểm tra tên file, thứ tự nhãn và SHA-256; không chạy `inference.py` bên trong ZIP. App dùng mã inference đã trích từ notebook V1.

## 3. Chạy web và mở link

Trong cửa sổ PowerShell thứ nhất:

```powershell
.\.venv\Scripts\python.exe server.py
```

Giữ cửa sổ này mở. Trong cửa sổ PowerShell thứ hai:

```powershell
Start-Process "http://127.0.0.1:8000"
```

Hoặc tự mở URL trên bằng Chrome/Edge. **Đây là link local trên máy bạn, không phải link công khai.**
Không mở `web/index.html` bằng double-click vì cần API Python.
Lượt dự đoán đầu tiên nạp model vào RAM; các lượt sau dùng lại. Ctrl+C để dừng. Mở lại web chỉ nạp checkpoint, không train lại.

## 4. Các lần sau chỉ chạy

```powershell
cd "$env:USERPROFILE\Downloads\ReviewLens_BamiBERT"
.\.venv\Scripts\python.exe server.py
```

Rồi mở http://127.0.0.1:8000. Không cài lại, không nhập lại ZIP model.
Nếu cổng bận: ` .\.venv\Scripts\python.exe server.py --port 8001 ` rồi mở http://127.0.0.1:8001.

## 5. Cách dùng

- Ban đầu dashboard ghi rõ **dữ liệu minh họa**.
- Vào **Nhập dữ liệu → Thử một bình luận**, nhập câu và bấm **Phân tích bằng BamiBERT**. Thành công sẽ thay dữ liệu dashboard bằng kết quả thật.
- **Phân tích CSV bình luận mới**: UTF-8, cột `review`, tùy chọn `review_id`. Tối đa 300 review/5 MB; gửi từng nhóm 8 câu, hiển thị tiến độ. Các câu trong nhóm được dự đoán tuần tự để giảm tải CPU. CSV trống hoặc trùng ID bị từ chối.
- **Nhập kết quả đã phân tích**: CSV có `review_id,review,aspect,predicted_label`; không gọi AI. Tải mẫu ngay trong giao diện.
- **Tra cứu**: tìm câu, lọc aspect/sentiment, xuất CSV đang lọc.
- Dự đoán một câu trả đủ 10 aspect. NONE được lưu nhưng loại khỏi mẫu số biểu đồ cảm xúc.
- Câu vượt 256 token sẽ bị cắt theo protocol; giao diện báo số câu bị cắt.
- Không lưu lịch sử: refresh trang sẽ trở về dữ liệu minh họa. Xuất CSV để giữ kết quả.

CSV bình luận ví dụ:

```csv
review_id,review
1,"Pin dùng lâu nhưng camera chụp đêm không đẹp."
2,"Máy có bộ nhớ trong 128 GB."
```

## 6. File trong dự án

- `server.py`: server local, `/api/status`, `/api/predict`, nạp model một lần.
- `inference.py`: kiến trúc attention/flat và Predictor từ notebook BamiBERT V1.
- `install_model.py`: nhập ZIP model, kiểm checksum; giữ dữ liệu checkpoint đã có.
- `web/index.html`: giao diện, CSV, dashboard và gọi API.
- `model/`: trọng số và tokenizer sau khi nhập ZIP.
- `tests/test_app.py`: kiểm hợp đồng API và xử lý thiếu model bằng test double; không phải kiểm độ chính xác AI.

## 7. Gỡ lỗi

- `py` không được nhận diện: cài Python 3.11 64-bit và Python Launcher, mở lại PowerShell.
- `can't open file server.py`: đang sai thư mục; dùng `Get-ChildItem` kiểm tra.
- `Chưa có model`: chạy install_model.py; notebook .ipynb không chứa trọng số.
- Sai checksum: lấy lại ZIP từ run đúng, không tự sửa checksum để bỏ qua kiểm tra.
- Thư mục model đã có checkpoint: dừng server, đổi tên thư mục model cũ để sao lưu rồi nhập model mới.
- `ModuleNotFoundError`: chắc chắn chạy bằng `.\.venv\Scripts\python.exe`, không phải Python ngoài môi trường.
- `size mismatch`: checkpoint/kiến trúc không phù hợp; dùng gói V1 đúng notebook đã cung cấp.
- Web báo mất kết nối: kiểm tra cửa sổ server còn mở và đúng cổng.
- Lỗi memory: đóng ứng dụng nặng, giảm số câu; RAM cần cho model và các tensor, không chỉ bằng kích thước ZIP.

## 8. Trạng thái kiểm thử và giới hạn

Đã kiểm cú pháp, thiếu checkpoint, xác thực request, hợp đồng phản hồi bằng predictor giả lập và ZIP traversal. Chưa chạy BamiBERT thật vì thiếu trọng số. Chưa chạy trên Windows/PowerShell trong môi trường tạo gói. Sau khi có model, đối chiếu một vài câu với Colab trước khi demo.
Server chỉ bind 127.0.0.1; dành cho demo local. Để triển khai internet cần server production, cấu hình truy cập và giới hạn tài nguyên riêng. Không đưa trọng số vào trình duyệt. Giao diện tải font từ Google Fonts, có font sans-serif dự phòng; văn bản dự đoán chỉ gửi tới API local.
Nguồn kỹ thuật: https://docs.python.org/3.11/library/venv.html ; https://pytorch.org/get-started/previous-versions/ .
