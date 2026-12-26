# Thí nghiệm xử lý ảnh trên V4.3

Mọi so sánh accuracy dưới đây chỉ dùng tập val của `v4.3-r1`. Tập test không được chấm lại;
kết quả chính thức vẫn là 84,41% của EfficientNet-B0 trên ảnh gốc.

| Kỹ thuật | Quyết định |
|---|---|
| Độ sáng, Laplacian, tương phản, histogram | Đo và cảnh báo ảnh tối, không loại ảnh khỏi dữ liệu |
| Gaussian, Median | Chỉ lọc Median 3×3 khi phát hiện nhiễu |
| Grad-CAM | Hiện trên website để giải thích dự đoán |
| Grounding DINO, SAM, hình thái học, crop, xóa nền | Đã thử, không tăng accuracy nên không dùng |

## Chất lượng ảnh (7.569 ảnh val)
Nhóm 20% ảnh tối nhất đúng 83,1%, nhóm sáng nhất đúng 87,6%. Không thấy ảnh hưởng rõ của độ nét,
tương phản và entropy. Website cảnh báo khi độ sáng trung bình dưới 70.

## Khử nhiễu (2.020 ảnh val, 20 ảnh mỗi món, nhiễu nhân tạo)

| Accuracy (%) | Không lọc | Gaussian 3×3 | Gaussian 5×5 | Median 3×3 | Median 5×5 |
|---|---|---|---|---|---|
| Ảnh sạch | 85,3 | 83,1 | 81,1 | 79,8 | 64,0 |
| Nhiễu Gaussian, σ = 20 | 47,7 | 67,0 | 66,0 | 67,8 | 64,1 |
| Nhiễu muối tiêu, 5% | 49,3 | 46,1 | 48,9 | 79,4 | 65,3 |

Quy tắc được chọn trên 1.010 ảnh: lọc khi tỷ lệ điểm nhiễu xung trên 0,01 hoặc σ ước lượng trên 8.
Các mốc lân cận cho kết quả như nhau trên nhóm ảnh này. Kiểm tra trên 1.010 ảnh còn lại:

| Accuracy (%) | Không lọc | Lọc có điều kiện |
|---|---|---|
| Ảnh sạch | 85,0 | 84,9 |
| Nhiễu Gaussian | 48,4 | 66,9 |
| Nhiễu muối tiêu | 48,2 | 79,7 |

Quét 100.689 ảnh chỉ thấy 33 ảnh vượt mốc nhiễu, nên bước này không làm thay đổi kết quả test chính
thức một cách đáng kể. Nó dành cho ảnh người dùng tải lên. Chưa thử trên ảnh nhiễu thật.

## Tách vùng món ăn (10 món, 6.728 ảnh train, 750 ảnh val)
Grounding DINO tìm khung, SAM tạo mask, rồi Opening 5×5, Closing 15×15 và bỏ vùng dưới 1% ảnh.
EfficientNet-B0 được train cùng cấu hình với seed 42, 43 và 44.

| Đầu vào | Accuracy trung bình (%) | Chênh lệch, khoảng tin cậy 95% |
|---|---|---|
| Ảnh gốc | 83,5 | – |
| Crop theo món | 83,4 | −0,1 (−1,4 đến +1,2) |
| Xóa nền | 82,0 | −1,5 (−3,2 đến +0,2) |
| Chỉ còn nền | 51,0 | −32,5 (−35,7 đến −29,2) |

Khoảng tin cậy lấy mẫu lại theo ảnh val. Chưa có mask do người vẽ nên **chưa có IoU/Dice**; không được
coi mask tự động là đáp án chuẩn. Mười món được chọn thủ công, không đại diện cho cả 101 món.

## Chạy lại
```powershell
$env:PYTHONPATH = "src"
.venv-311\Scripts\python.exe scripts\experiment_quality_v43.py quality
.venv-311\Scripts\python.exe scripts\experiment_quality_v43.py filters
.venv-311\Scripts\python.exe scripts\experiment_gradcam_v43.py
.venv-311\Scripts\python.exe scripts\package_regions_v43.py   # chỉ tạo thư mục Kaggle, không upload
```
