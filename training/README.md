# BamiBERT · Huấn luyện và xuất ONNX

Web đã kèm mô hình hoàn chỉnh trong dist. Các lệnh dưới đây dành cho người muốn huấn luyện lại bốn block cuối và đầu phân loại attention bằng CPU Linux. Train và Dev phải có các cột comment, label ở định dạng UIT-ViSFD gốc. Test dành cho đánh giá sau khi mô hình đã cố định.

## Chuẩn bị

Dùng Python 3.12, PyTorch 2.6.0, ONNX 1.17.0, ONNX Runtime 1.20.1, tokenizers 0.21.4, safetensors và NumPy. Đặt model.safetensors cùng tokenizer.json từ Qualcomm-AI-Research/BamiBERT, revision 57bc1340debbe4e348ec549047a763caebe4a977, vào backbone/ tại gốc dự án. Đặt Train.csv và Dev.csv vào dataset/. Dành vài GB cho bộ nhớ đệm và đồ thị xuất. Lệnh bắt đầu tại thư mục có dist và training.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 onnx==1.17.0 onnxruntime==1.20.1 tokenizers==0.21.4 safetensors numpy
mkdir -p run
cd run
python ../training/cache.py ../dataset
python ../training/train.py
python ../training/export.py selected.safetensors
```

cache.py dùng tám block đầu của encoder được đóng gói sẵn và xuất bộ nhớ đệm Train/Dev. train.py chọn epoch theo Dev Joint Macro-F1 và ghi history.json cùng selected.safetensors. export.py tạo encoder.onnx và head.onnx trong run. Đầu vào tối đa 128 token; seed 42; batch hiệu dụng 32; learning rate encoder 3e-5, head 3e-4. Điểm huấn luyện có thể thay đổi theo máy và phiên bản thư viện. Mã train_head.py cũng lưu quy trình frozen-head cũ và các hàm đọc dữ liệu, chia batch, tính F1 dùng chung.

Thay đổi checkpoint đòi hỏi đóng gói lại encoder thành các phần gzip, cập nhật danh mục và SHA-256, đánh giá lại bằng đúng tokenizer và runtime web, rồi thay số liệu hiển thị. Việc xuất ONNX riêng lẻ chưa cập nhật bản công khai. Xem dist/assets/bami/release.json và các bảng dev-pairs.csv, test-pairs.csv để đối chiếu bản hiện tại.
