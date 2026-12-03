# ReviewLens · Báo cáo phản hồi khách hàng

ReviewLens phân tích đánh giá điện thoại tiếng Việt theo 10 khía cạnh. Người làm marketing có thể tìm điểm được khen, đọc phàn nàn theo sản phẩm hoặc kênh và xuất báo cáo kèm bình luận đối chiếu.

**Dự án GitHub** · https://github.com/henrypham203/reviewlens-vietnamese-absa

## Chạy trên máy cá nhân

Giải nén toàn bộ ZIP. Mở Terminal hoặc PowerShell trong thư mục có README.md và thư mục dist. Máy cần Python 3.8+ và Chrome hoặc Edge bản gần đây. Không cần GPU, API key, Node.js, npm hay cài thư viện Python để chạy web.

Windows:

```powershell
py -3 -m http.server 8080 --bind 127.0.0.1 --directory dist
```

macOS và Linux:

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Mở http://localhost:8080/ và giữ cửa sổ terminal đang chạy. Nhấn Ctrl+C để dừng. Nếu 8080 đang bận, thay bằng 8081 trong cả lệnh và địa chỉ. Nếu thấy danh sách thư mục, kiểm tra dist/index.html và chạy lại từ đúng thư mục. Mở HTML qua file:// sẽ làm hỏng các yêu cầu tải dữ liệu và Web Worker.

## Ngôn ngữ giao diện

Chọn **VI** hoặc **EN** trên thanh điều hướng. The English interface supports the same Vietnamese review analysis, CSV filters, reference labels and TXT report export. Switching languages keeps the current batch and review text.

## Thử từ đầu đến cuối

1. Mở báo cáo. Mặc định các chỉ số và bảng đối chiếu lấy từ 1.112 bình luận Dev đã được BamiBERT Web dự đoán. Nút đọc lời khen hoặc phàn nàn mở đúng khía cạnh và sắc thái trong bảng bằng chứng.
2. Mở **Thử BamiBERT**, nhập “Pin rất trâu nhưng camera chụp đêm quá mờ.” và chọn **Phân tích**. Kết quả dự kiến có Pin tích cực và Camera tiêu cực. Có thể nhập 1–32 bình luận, mỗi dòng tối đa 10.000 ký tự. Lần đầu cần tải khoảng 97 MiB gồm mô hình và runtime. Worker xử lý trên thiết bị và cắt đầu vào dài về 128 token.
3. Trong **Nhập CSV**, chọn **Chạy 3 bình luận mẫu** hoặc chọn tệp riêng rồi bấm **Phân tích CSV**. Lọc sản phẩm, kênh và ngày để cập nhật toàn bộ báo cáo. Chọn **Đóng lô và về Dev** để trở về dữ liệu ban đầu.
4. **Tải báo cáo TXT** xuất tổng quan và bảng 10 khía cạnh trong phạm vi nguồn, sản phẩm, kênh và ngày đang xem. **Xuất kết quả CSV** xuất mọi quyết định khớp bộ lọc của bảng, kể cả các trang sau. Với CSV riêng, chỉnh cột nhãn kiểm tra rồi dùng **Tải nhãn đã kiểm tra** trước khi đóng hoặc tải lại trang.

## CSV đầu vào và cách đọc

Dùng UTF-8 với dấu phẩy phân cách, tối đa 300 bình luận và 5 MiB. Cột review bắt buộc. review_id tùy chọn, nếu có phải điền đầy đủ và duy nhất. product, channel và date là tùy chọn. Ngày theo YYYY-MM-DD. Bao nội dung có dấu phẩy hoặc xuống dòng trong nháy kép.

```csv
review_id,review,product,date,channel
r1,"Pin tốt, camera tối hơi mờ.",Máy A,2026-11-01,Website
```

Mỗi bình luận có thể đóng góp số lượt cho nhiều khía cạnh. Hai gợi ý marketing xếp theo số lượt tích cực hoặc tiêu cực trong phạm vi đang xem, bỏ mục nhận xét chung. Tỷ lệ trên thẻ dùng tổng số lượt đề cập đến chính khía cạnh làm mẫu số. Khi đồng hạng, hệ thống dùng thứ tự khía cạnh của mô hình. Dữ liệu mẫu chỉ minh họa thao tác. Xác minh bình luận trước khi rút ra kết luận về khách hàng hoặc dùng làm thông điệp quảng cáo.

## Mô hình và đánh giá

BamiBERT Web là mặc định. TF-IDF Logistic là phương án nhẹ tùy chọn. BamiBERT v1 trong danh sách nguồn Dev là dự đoán lưu từ lần trước. Nguồn và phiên bản đi kèm kết quả xuất.

| Tập UIT-ViSFD | Số bình luận | Joint Macro-F1 bản web hiện tại |
|---|---:|---:|
| Train | 7.786 | Dùng huấn luyện |
| Dev | 1.112 | 62,27% |
| Test | 2.224 | 64,82% |

Mỗi khía cạnh có bốn trạng thái. Chỉ số báo cáo là trung bình F1 của 30 cặp khía cạnh–cảm xúc, loại NONE. Checkpoint epoch 6 đạt 63,69% Dev ở định dạng huấn luyện. Các điểm trong bảng đo sau khi xuất ONNX và lượng tử hóa. Độ tin cậy của dự đoán là điểm softmax chưa hiệu chuẩn. Nhãn tự kiểm tra của CSV riêng chỉ tồn tại trong phiên và được tính riêng với Dev.

## Cấu trúc mã nguồn

- dist/index.html và dist/assets/{studio,report}.css: bố cục, giao diện báo cáo.
- dist/assets/studio.js và insights.js: biểu đồ, xếp hạng, gợi ý marketing, tra cứu và xuất báo cáo.
- dist/assets/batch.js và csv.js: kiểm tra CSV, phân tích theo lô, lọc phạm vi và ghi nhận nhãn.
- dist/assets/bami-client.js và bami/worker.mjs: giao tiếp với Web Worker, tokenizer, mã suy luận ONNX và mô hình. Mỗi phần encoder được giải nén ở trình duyệt.
- dist/assets/bami/release.json, dev-pairs.csv và test-pairs.csv: cấu hình, mã băm và thống kê cho 30 nhãn.
- dist/assets/dev-web.json và dev.json: dữ liệu đối chiếu; predict.js và weights.json: mô hình TF-IDF.
- training/: mã huấn luyện và xuất mô hình. Xem training/README.md. Mở web không cần chạy lại training.
- Các tệp LICENSE, NOTICE và model card trong dist/assets ghi nguồn thành phần bên thứ ba.

## Đưa lên máy chủ

Trong repo GitHub, chọn **Settings → Pages → Build and deployment → Source → GitHub Actions**. Workflow `.github/workflows/pages.yml` phát hành thư mục `dist` khi push vào main hoặc khi chạy thủ công từ Actions. Xem địa chỉ thực tế trong kết quả job deploy. Repo riêng tư cần gói GitHub hỗ trợ Pages cho repo riêng tư.

Có thể đưa nội dung dist lên một máy chủ HTTPS khác ở thư mục gốc hoặc thư mục con. Mở địa chỉ thư mục với dấu / ở cuối. Trang không cần backend, biến môi trường hay dịch vụ suy luận. Giữ nguyên cấu trúc thư mục và tên từng mảnh encoder.

Máy chủ phải phục vụ .mjs dưới MIME JavaScript, .wasm dưới application/wasm và các .bin đúng byte gốc (chúng chứa từng phần gzip mà worker sẽ tự giải nén). Khi cập nhật, phát hành đồng bộ release.json, encoder.json, các trọng số, dữ liệu đối chiếu và các số đo trên trang. Dùng cơ chế triển khai nguyên phiên bản để tránh trộn hai bộ trọng số.

Sau khi triển khai, mở trang trong cửa sổ riêng tư, kiểm tra số Dev, chạy câu thử và CSV mẫu. Nếu báo lỗi tải mô hình, kiểm tra Network xem /assets/bami/ có tệp 404, sai MIME hoặc thiếu mảnh .bin. Nếu trang tổng quan chạy nhưng suy luận lỗi, kiểm tra HTTPS hoặc localhost, RAM và phiên bản trình duyệt.
