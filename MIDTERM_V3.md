# Tái lập Project 18 với Food-101 V3

## Chuẩn bị

Chạy các lệnh từ thư mục gốc của clone. Dùng Python 3.11 và Docker Compose cho website. Bản nộp lưu manifest, 101 nhãn, cấu hình, lịch sử huấn luyện và kết quả Test trong Git.

1. Giải nén bộ ảnh vào `data/raw/food-101`, sao cho có thư mục `images/<class_key>`. Dùng liên kết do nhóm cung cấp. [Dữ liệu](data/data.md)
2. Lấy các thư mục release gốc từ liên kết của nhóm và đặt theo cây bên dưới. Giữ toàn bộ tệp được liệt kê trong `checksum.sha256`, kể cả trạng thái resume nếu seal có liệt kê. Nếu gói chia sẻ chưa có đủ release V3, liên hệ nhóm để nhận bản khớp protocol. [Model](artifacts/model.md)

```text
artifacts/models/food101_v3/
  hog_svm/v3-hog-cpu-20261202_234536_176/
  resnet18/v3-rtx3050-v1/
  efficientnet_b0/v3-rtx3050-v1/
```

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -c requirements-lock.txt -e ".[ml,dev]" nbformat nbclient ipykernel
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest tests/unit -q
```

## Xem và chạy notebook

Mở `notebooks/Project18_Food101.ipynb` trong VS Code, chọn kernel `.venv`, rồi chọn **Run All**. Có thể đặt `FOOD101_RAW` hoặc `FOOD101_MODELS` khi ảnh hay model nằm ngoài clone. Notebook dùng vài ảnh Validation thật và đọc kết quả Test đã lưu. Manifest cố định có 68.166 Train, 7.574 Validation và 25.250 Test.

## Preflight và thực nghiệm

Ví dụ kiểm tra cấu hình EfficientNet mà không khởi chạy vòng lặp training.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $py scripts/train_efficientnet_b0.py --config configs/v3/efficientnet_b0_rtx3050.yaml --manifest-dir data/splits/v3 --raw-root data/raw/food-101 --dry-run
```

Dùng trainer tương ứng trong `scripts/train_*.py` và cấu hình dưới `configs/v3`. Khi chủ động huấn luyện, bỏ `--dry-run`, chọn một `--run-id` mới và `--output-root artifacts/models/food101_v3`. HOG cần thêm `--feature-cache artifacts/feature_cache/v3`. Dùng `scripts/evaluate_food101_v3.py --help` để xem lệnh `freeze`, `preflight` và `test`. Mỗi lần chạy mới dùng protocol và đường dẫn kết quả riêng. Đối chiếu bản đã công bố tại [protocol và báo cáo Test](artifacts/reports/food101_v3/evaluation/).

Ví dụ tạo protocol tái lập cho ba checkpoint đã nộp và chạy thử trên các ảnh Validation.

```powershell
$reports = 'artifacts/reports/food101_v3/evaluation/replay'
$raw = 'data/raw/food-101'
$models = 'artifacts/models/food101_v3'
& $py scripts/evaluate_food101_v3.py freeze --raw-root $raw --protocol "$reports/protocol.json" --candidates "$models/hog_svm/v3-hog-cpu-20261202_234536_176" "$models/resnet18/v3-rtx3050-v1" "$models/efficientnet_b0/v3-rtx3050-v1"
& $py scripts/evaluate_food101_v3.py preflight --raw-root $raw --protocol "$reports/protocol.json" --output "$reports/preflight"
```

Protocol ngày 03/12/2026 ghi SHA-256 mã evaluator và phiên bản thư viện tại lúc đo. Để chạy lại bằng checkout đã tích hợp, dùng protocol mới như trên, cùng manifest và checkpoint cố định. Latency có thể thay đổi theo máy.

## Website V3

Tạo `.env` từ `.env.example` và đặt mật khẩu PostgreSQL cục bộ. Chạy các lệnh sau trên máy cần triển khai.

```powershell
& $py scripts/prepare_v3_web_release.py
docker compose build --build-arg INSTALL_ML=true backend
docker compose -f docker-compose.yml -f docker-compose.v3-production.yml up -d --no-build --wait
```

Mở `http://127.0.0.1:8501`. Dùng `scripts/start_v3_staging.ps1` cho staging ở cổng 8502. Cả hai dùng danh mục dinh dưỡng V3 và tính dinh dưỡng theo khối lượng tham chiếu hoặc số gram người dùng nhập.
