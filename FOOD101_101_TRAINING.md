# EfficientNet-B0 — Food-101 101 lớp, RTX 3050 Ti 4 GB

**Cập nhật:** EfficientNet-B0 101 lớp đã được người dùng huấn luyện xong; phần chuẩn bị
và probe bên dưới được giữ làm lịch sử. ResNet18/HOG cấu hình 101 lớp nằm ở cuối tài liệu.
Không chạy lại EfficientNet chỉ để chuẩn bị hai mô hình còn lại.

Đã chuẩn bị, **chưa huấn luyện đầy đủ**. Cấu hình:
`configs/food101_101/efficientnet_b0_rtx3050.yaml`.

- Đúng manifest `data/splits/food101-101-v2`: 60.598 train / 15.150 validation /
  25.250 test; nhãn 0–100 theo thứ tự cố định trong labels.json. Cấu hình khóa SHA256
  của manifest và labels, kiểm tra class mapping, số lượng và trùng nội dung giữa split.
- Tái sử dụng dataset RGB + EXIF và các transform đã có: training random
  resized crop 224/lật ngang; validation resize cạnh ngắn 256, center crop 224, bicubic;
  ToTensor + Normalize ImageNet. Không thêm lọc ảnh từ notebook minh họa.
- EfficientNet-B0 khởi tạo ImageNet `IMAGENET1K_V1`; classifier cuối có 101 đầu ra.
  Trọng số ImageNet đã có tại `artifacts/pretrained/checkpoints/`; checksum được kiểm
  tra, thiếu cache thì báo lỗi, không tự tải lại dữ liệu hay cài PyTorch.
- Batch 4 × gradient accumulation 4 = batch hiệu dụng 16; AMP float16; 0 worker;
  2 CPU threads. Một epoch head, tối đa 14 epoch fine-tune; AdamW, head LR 1e-3,
  fine-tune LR 1e-4, weight decay 1e-4. Early stopping patience 4 theo validation
  Macro-F1, không chọn tham số hoặc mô hình bằng tập Test.
- Dùng lại audit chuẩn bị dữ liệu: kiểm tra metadata và các SHA trong CSV ở startup,
  không đọc/hash lại toàn bộ ảnh hay giải mã Test. Train/validation dùng chung một
  hợp đồng manifest trong RAM; ảnh chỉ nạp theo batch. POC mặc định vẫn giữ audit cũ.
- Dữ liệu vẫn có 2 nhóm trùng nội dung khác nhãn, được giữ hoàn toàn trong Train;
  đây là cảnh báo chất lượng nhãn đã biết, không gây trùng nội dung giữa các split.

## Một lệnh chạy

Trong Terminal PowerShell VS Code, từ bất kỳ thư mục nào:

```powershell
& 'D:\food-recognition-dietary-assistant\food-recognition-dietary-assistant\scripts\train_food101_101.ps1'
```

Script tự chuyển về repository và dùng `.venv-cuda\Scripts\python.exe` hiện có.
Không chạy các script training khác cùng lúc. Script kiểm tra tiến trình khác và dùng
lock cho lần chạy này; không khởi chạy tác vụ nền hoặc nhiều mô hình song song.

Nếu gián đoạn, chạy lại **cùng lệnh**: tự dùng `resume.pth` trong run hiện tại.
Checkpoint ghi nguyên tử tại cuối mỗi epoch, gồm model/optimizer/scaler, best weights,
best metric, history, early-stopping counter và các RNG. Nếu dừng giữa epoch thì chạy
lại epoch đó từ checkpoint cuối epoch trước. Có checkpoint khởi tạo trước epoch đầu;
không bảo đảm khôi phục những bước chưa lưu khi máy tắt giữa epoch.

Resume kiểm tra nhãn/preprocessing/manifest và các cấu hình quan trọng. Lần chạy đã
hoàn tất sẽ không tự huấn luyện lại; muốn thí nghiệm khác dùng `-RunId <tên-mới>`.
Thư mục cũ không có checkpoint hợp lệ được giữ nguyên và báo lỗi, không tự xóa.

## Nơi lưu và dung lượng

- Model: `artifacts/models/food101_101/efficientnet_b0/food101-101-rtx3050-v1/`.
  Chỉ giữ `model.pth` tốt nhất, `resume.pth` mới nhất và file cấu hình/lịch sử nhỏ.
  Có file `.pending` tạm khi ghi nguyên tử; không nhân bản checkpoint mỗi epoch.
- Log: `artifacts/reports/food101_101/efficientnet_b0/food101-101-rtx3050-v1/training_*.log`.
  Mỗi lần chạy/resume có log riêng; cuối training sao chép metrics/history/config nhỏ
  vào cùng thư mục báo cáo. Trong lúc chạy, metrics/history cập nhật ở thư mục model.
- Thông số ImageNet cache, raw dataset, POC và production pointer không bị ghi đè.
  Model 101 lớp nằm ở namespace riêng, không tự xuất hiện trong release production.
- Không có đánh giá Test, lựa chọn production hoặc tuyên bố Accuracy cho 101 lớp ở đây.

## Kiểm chứng đã chạy

Một batch thật trên RTX 3050 Ti: 4 ảnh train → đầu ra `[4,101]`, targets
`[33,37,53,67]`, AMP float16, forward/backward và một optimizer step thành công.
Chỉ là kiểm tra kỹ thuật trên model tạm trong RAM; không xuất checkpoint hoặc đánh
giá validation/test. Peak allocated trong probe ~220.43 MiB, reserved ~246 MiB;
đây không phải bảo đảm mức VRAM tối đa của cả quá trình huấn luyện.

Báo cáo: `artifacts/reports/food101_101/efficientnet_b0/preflight_20261101T053508638078.json`.
12 test ngắn về contract/label/leakage, payload resume, accumulation và preprocessing
POC đã đạt; PowerShell parser và Ruff đạt. Không chạy food-model smoke training hay
huấn luyện toàn bộ trong Agent.

## ResNet18 và HOG + SVM — cấu hình 101 lớp

Đã thêm `configs/food101_101/resnet18_rtx3050.yaml` và
`configs/food101_101/hog_svm.yaml`. Cả ba model cùng manifest/labels/checksum,
60.598 train / 15.150 validation / 25.250 test. Chỉ validation được dùng chọn checkpoint/C.

Chạy **lần lượt**, đợi mô hình trước hoàn tất. ResNet18:

```powershell
& 'D:\food-recognition-dietary-assistant\food-recognition-dietary-assistant\scripts\train_food101_101.ps1' -Model resnet18
```

ResNet18 dùng ImageNet pretrained có sẵn, 101 đầu ra, batch4/accum4, AMP, 1 head + 14
fine-tune tối đa15 epoch, patience4. Chạy lại cùng lệnh sẽ resume cuối epoch.

Sau đó HOG + SVM:

```powershell
& 'D:\food-recognition-dietary-assistant\food-recognition-dietary-assistant\scripts\train_food101_101.ps1' -Model hog_svm
```

HOG dùng môi trường CPU `.venv`, không dùng GPU. **Profile 101 lớp này dùng resize64×64,
1764 đặc trưng**, giữ 9 hướng/cell8/block2/L2-Hys; không phải profile POC128×128/8100.
Đây là lựa chọn tài nguyên cho 60.598 ảnh, cần ghi rõ trong báo cáo so sánh. StandardScaler
chỉ fit train, thử C=0.1 và1.0, chọn Macro-F1 validation; tối đa2000 vòng bộ tối ưu mỗi fit,
không phải2000 epoch CNN. Không tạo cache ma trận hàng GB trên ổ D.

HOG yêu cầu ít nhất **5 GiB RAM trống** tại thời điểm kiểm tra sau khi đọc manifest;
thiếu RAM sẽ dừng trước cấp phát/trích xuất toàn bộ và không khởi chạy fit. Đóng bớt
ứng dụng nặng rồi chạy lại. Đây là ngưỡng bảo vệ, không phải phép đo peak RAM của full fit.
HOG không resume giữa `LinearSVC.fit`; nếu gián đoạn, giữ run cũ và chạy với
`-Model hog_svm -RunId food101-101-cpu-v2` để tạo lần mới. Không tự xóa dữ liệu cũ.

Checkpoint/log mỗi model nằm ở `artifacts/models/food101_101/<model>/<run>/` và
`artifacts/reports/food101_101/<model>/<run>/`. Completed run được giữ nguyên, không tự
train lại. File POC, EfficientNet đã xong, production pointer, database/website không đổi.

Kiểm chứng đã chạy: một batch ResNet18 thật trên RTX3050Ti, đầu ra[4,101], AMP float16,
backward/update thành công; bốn ảnh HOG cho ma trận[4,1764], xác nhận đủ ID0–100 ở
train/validation. Không xuất checkpoint hoặc huấn luyện đầy đủ. HOG preflight chỉ kiểm
tra trích xuất, không fit SVM và không chứng minh full fit đã chạy thành công.
