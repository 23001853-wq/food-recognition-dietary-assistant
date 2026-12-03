> Hồ sơ preflight trước khi chạy Test chính thức. Kết quả giữa kỳ nằm trong [báo cáo Test V3](artifacts/reports/food101_v3/evaluation/test_20261203/REPORT.md).

# Food-101 V3 — khóa thực nghiệm và chuẩn bị tích hợp web

Ngày 03/12/2026. Đánh giá thực hiện tại clone Linh. Kiểm tra web dùng loader của repo chính trên máy host, chưa chạy HTTP hoặc truy vấn PostgreSQL.

## Artifact và lựa chọn trước Test

| Mô hình | Run | Điểm được lưu | Validation Macro-F1 tốt nhất | Macro-F1 lượt cuối | Validation Accuracy | Weight bytes | File niêm phong |
|---|---|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 | `v3-rtx3050-v1` | epoch index 13 (epoch thứ 14) | 0.7763199 | 0.7684060 | 0.7792448 | 16846859 | 12 |
| ResNet18 | `v3-rtx3050-v1` | epoch index 13 (epoch thứ 14) | 0.7181769 | 0.7124448 | 0.7232638 | 44992779 | 12 |
| HOG + SVM | `v3-hog-cpu-20261202_234536_176` | C=1.0 | 0.0365701 | 0.0365701 | 0.0433060 | 1470077 | 13 |

**PASS.** Niêm phong khớp 37/37 file được liệt kê. Cả ba run có `trained=true`, `smoke_only=false`, `dataset_version=v3`, cùng manifest SHA-256 `f135b5492bc3767a5f18268838de67a5535004f8d361c3a659ff9946d4f9f3c4` và nhãn đầy đủ, gồm cả hai bảng ánh xạ thuận/nghịch. So khớp Macro-F1 đã lưu với điểm cao nhất trong từng training history. Nạp được ba checkpoint và chạy dự đoán trong preflight.

**EfficientNet-B0 được chọn trước Test** vì Validation Macro-F1 cao nhất. Không có điểm hòa cần dùng latency. Test sẽ dùng để đo và báo cáo, không thay đổi quyết định chọn checkpoint hoặc siêu tham số.

Manifest có 68.166 train, 7.574 validation và 25.250 test. ID, đường dẫn và SHA trong bảng đều duy nhất. Test khớp `test.csv` và danh sách, thứ tự trong `meta/test.txt` chính thức của raw repo chính. Ánh xạ 101 lớp khớp cả `meta/classes.txt` và label artifact.

## Raw và kiểm tra HOG

- Cache audit raw lịch sử chứa 101.000 mục. Đường dẫn máy nguồn và chữ ký filesystem của ảnh kiểm tra khác bản raw tại máy này, dù nội dung ảnh mẫu khớp SHA lịch sử. Vì vậy **full raw revalidation vẫn chưa xác nhận**. Raw hiện dùng từ repo chính qua tham số `--raw-root`. Trong đánh giá, từng ảnh được kiểm tra SHA-256 theo manifest trước inference. Báo cáo toàn Test chỉ được xuất sau khi đủ 25.250 ảnh cho mỗi mô hình.
- HOG dùng RGB sau EXIF transpose, grayscale, resize 64×64, 9 hướng, cell 8×8, block 2×2, L2-Hys. Tổng 1.764 đặc trưng. Model chứa StandardScaler đã fit 68.166 ảnh và LinearSVC đa lớp. Model thực tế dùng C=1.0, `dual=false`, `tol=0.001`, `max_iter=2000`, hội tụ trong 12 lượt theo artifact. C=0.1 đạt 0.0362208 và cũng hội tụ.
- Đã kiểm tra định danh cache chứa **thứ tự path và SHA từng dòng**, cấu hình HOG, mã extractor và phiên bản thư viện. Đủ 267 chunk train và 30 chunk validation. Trích lại **4 ảnh train và 4 ảnh validation** từ các vị trí khác nhau, vector float32 khớp chính xác cache. So khớp các chiều scaler/SVM và thứ tự class ID 0–100.
- Chạy model đã lưu trên toàn bộ **7.574 vector validation có sẵn**, ghép nhãn đúng thứ tự manifest. Tái tạo đúng Accuracy 0.0433060 và Macro-F1 0.0365701. Model đưa ra đủ 101 lớp khác nhau trên validation. Không tìm thấy dấu hiệu sai preprocessing/thứ tự/mapping trong các kiểm tra này. Chưa kiểm lại toàn bộ vector train từ raw. Điểm thấp được giữ nguyên. Kích thước 64×64 và đặc trưng gradient cục bộ là những giới hạn có thể ảnh hưởng phân loại món ăn, chưa có ablation để quy nguyên nhân.
- Chi tiết máy đọc được nằm trong `artifacts/reports/food101_v3/evaluation/hog_audit_20261203.json`.

## Protocol và cách đọc kết quả

Đã tạo `artifacts/reports/food101_v3/evaluation/protocol_20261203.json`. SHA-256 là `9389c45ed88502ace9bc4224466f48b815e1ed292af76e331a7a0f63881fdf6b`. Protocol khóa danh sách checkpoint, checksum từng file niêm phong, manifest/labels/test CSV, mã evaluator và mã inference liên quan, phiên bản thư viện, tiêu chí chọn và cách đo. Đây là khóa bằng hash và kiểm tra lại trước mỗi lần chạy, giữ artifact ở nơi cũ.

**PASS preflight.** `scripts/evaluate_food101_v3.py` chạy bằng Python CPU của repo chính với `PYTHONPATH` của Linh. Cả ba dùng cùng 12 ảnh validation và 5 ảnh validation riêng để warm-up. Đã kiểm tra ID ảnh giống nhau giữa ba file prediction, đủ 101 hàng per-class/confusion CSV và có bảng/biểu đồ xuất ra. Ruff pass. Preflight chỉ xác minh đường chạy. Các số từ 12 ảnh không dùng để so sánh mô hình. **Full Test chưa thực hiện.**

Trong full Test, mỗi mô hình chạy CPU tuần tự, batch 1, hai thread Torch và giới hạn native thread. Latency là thời gian gọi `Release.predict` (gồm preprocessing, mô hình và Top-3), loại thời gian đọc, hash, decode ảnh và nạp model. So sánh nên dùng cùng máy và tắt tải nền nặng. Kích thước là bytes/MiB của file trọng số phục vụ inference (`model.pth` hoặc `model.joblib`).

Output từng model gồm `metrics.json`, `predictions.csv` (image ID, lớp thật, Top-3 và latency), `per_class_metrics.csv`, confusion matrix CSV/PNG và checksum hoàn tất. Root output có `comparison.csv`, `comparison.png`, `REPORT.md`. Khi gián đoạn, dùng lại thư mục output để bỏ qua các model đã hoàn tất và kiểm chứng. Model đang dở bắt đầu lại từ đầu. Ảnh lỗi hoặc lệch SHA làm dừng model đó, tránh báo cáo dưới mẫu.

## Tích hợp vào website hiện có

**PASS ở lớp loader trên host.** Dùng `Release` của repo chính nạp cứ nguyên checkpoint EfficientNet-B0 V3, xác minh seal, thấy cấu hình 101 lớp và trả Top-3 trên một ảnh validation. Việc này kiểm tra tương thích artifact/code, chưa xác nhận chất lượng nhận diện của ảnh đơn lẻ, runtime Docker hoặc toàn tuyến HTTP.

**Catalog:** đối chiếu trực tiếp label V3 với catalog seed, bảng mapping mặc định và profile đã review của repo chính. Có **10/101** key đã seed, **10/101** có dinh dưỡng và **10/101** có đủ gram S/M/L. Còn **91** key cần bổ sung vào danh mục, và 91 món cần nguồn tham khảo nếu muốn phủ dinh dưỡng/khẩu phần toàn bộ. Đây là kiểm kê file nguồn, chưa đo trạng thái database đang chạy. Các khẩu phần POC là quy ước thiết kế có ghi chú.

1. Hoàn tất Test và giữ lại protocol, prediction CSV và bảng so sánh. Chuẩn bị release cho môi trường staging bằng artifact đã kiểm tra. Registry của main dùng selector đúng hai đoạn `model/run` và catalog quét `artifacts/models/*/*/model_config.json`. Vị trí hiện tại trong Linh có thêm tầng `food101_v3` nên staging cần đặt release dưới artifact root theo `efficientnet_b0/v3-rtx3050-v1`. Giữ các file niêm phong tương ứng và xác minh checksum sau khi bàn giao.
2. Mở rộng catalog seed từ 101 nhãn V3. Khóa nối là `class_key → FoodClass.dataset_key → UUID`, không nối bằng model class ID (ID POC và V3 khác nhau). `dataset_key` unique. Dùng seed idempotent để giữ nguyên UUID của 10 món cũ và thêm 91 key. Cột `label_version` trên hàng hiện tại là thông tin catalog, còn phiên bản mô hình và dự đoán được lưu qua `ModelVersion` và `PredictionHistory`. Soát cả tên hiển thị tiếng Việt hiện có vì label V3 dùng key làm tên tiếng Việt mặc định.
3. Giữ 10 mapping dinh dưỡng đã review. Với món chưa có reference, kiểm tra UI hiển thị trạng thái chưa có dữ liệu, cho xác nhận món theo UUID và hỗ trợ luồng nhập gram/kcal nếu người dùng có số thực tế. Dinh dưỡng phục vụ 101 món đầy đủ cần mở rộng nguồn được kiểm chứng; web có thể nhận diện 101 lớp trước khi phủ đủ dinh dưỡng.
4. Chạy staging với selector V3 chỉ định, không dùng production selector vì endpoint production ghi cờ sản xuất trong database. Dùng DB test độc lập và image Docker có PyTorch. Xác nhận backend khởi động và nạp model được trong giới hạn RAM của container hiện tại.
5. Kiểm thử ảnh thật qua upload/camera, Top-3 và model metadata, case món ngoài 10 lớp được preselect đúng, case có/thiếu dinh dưỡng, lưu/sửa nhật ký, dashboard và hồi quy POC. Sau khi đạt, chốt cập nhật production và cách quay lui về pointer POC trong lần triển khai được cho phép.

Trong lần này không có training, đọc ảnh Test, chỉnh raw/manifest/checkpoint, production, DB, merge, commit hoặc push.
