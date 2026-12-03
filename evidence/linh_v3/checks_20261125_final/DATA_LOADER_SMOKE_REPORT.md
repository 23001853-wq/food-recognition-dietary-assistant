# DataLoader / classifier contract smoke — 2026-11-25

**PASS: batch thật và hợp đồng kiến trúc. BLOCKED: trained V3 inference.**

- Raw đọc từ repository chính qua `--raw-root`, không sao chép hoặc ghi ảnh.
- Sample manifest riêng gồm 101 train + 101 validation, có `sample_only: true`.
  Đủ mapping 101 lớp; không có dòng Test. Checksum của 202 file được kiểm tra qua
  consumer `ManifestDataset` hiện có. Không coi sample là manifest train chính thức.
- Mỗi mô hình dùng một batch train và một batch validation, batch size 2,
  `num_workers=0`, CPU, hai thread. Hai mô hình dùng cùng mẫu.
- ResNet18 và EfficientNet-B0: `[2,3,224,224]`, float32, finite; labels `[0,1]`
  int64; validation transform lặp lại cho tensor bằng nhau.
- Chỉ 4 ID ảnh thật khác nhau được giải mã cho các batch này; các lượt lặp kiểm tra
  determinism và profile mô hình đọc lại cùng ảnh. Không phải 202 ảnh đã decode.
- Forward với model ngẫu nhiên, không pretrained/download, cho output `[2,101]`
  finite. Không backward, optimizer, training hoặc xuất checkpoint.
- Checkpoint EfficientNet 101 lớp sẵn có khai báo `food101-101-v2`, không khớp V3.
  Smoke inference trả BLOCKED trước khi load trọng số. Không relabel checkpoint,
  không sửa production pointer. Không có số accuracy mới.

Chi tiết: `integration_checks.json`. Log tests: `pytest_targeted.log`.
