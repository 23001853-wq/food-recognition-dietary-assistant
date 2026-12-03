# ELT validation — 2026-11-25

**PASS ở cấp manifest; BLOCKED ở cấp full raw revalidation.**

- V3: 101 lớp, 100.990 dòng; Train 68.166, Validation 7.574, Test 25.250.
- ID, đường dẫn và SHA ghi trong manifest duy nhất. Mapping 0–100 và đường dẫn
  root-relative được kiểm tra bằng `_check_output_rows` cùng các bảng hợp đồng.
- Tái tạo trong RAM bằng đúng hàm cleaning, stratification seed 42 và row builder:
  khớp toàn bộ manifest, 8 exclusions, 2 nhóm nhãn xung đột. Không phát hành split mới.
- Test V2/V3 Linh giữ nguyên danh sách, thứ tự, nhãn và checksum.
- Fingerprint lịch sử V3 giữ nguyên; hash config mới ổn định với LF/CRLF. Không cập
  nhật metadata lịch sử để che lỗi.
- Bundle lịch sử 38 file được đối chiếu lại với Git blob nguồn; nội dung khớp 38/38.

Chi tiết máy đọc được: `integration_checks.json`, `v2_v3_comparison.json`,
`duplicate_statistics.json`, `per_class_counts.csv`, `bundle_integrity.json`.

Không chạy full raw validator: clone chưa có raw ở đường dẫn mặc định và cache raw
lịch sử gắn absolute root/size/mtime/ctime của máy tạo cache. Không bỏ qua ràng buộc
này để tạo PASS. Không rehash/decode toàn bộ Food-101, không chạy near-duplicate scan.

Các kết quả PASS trong `historical_79d72e1/` thuộc lần thực hiện lịch sử, không phải
kết quả full raw validation của phiên này.
