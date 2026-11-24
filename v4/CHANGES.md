# CHANGES - giao hàng 2026-11-20 (sau khi có kết quả xác nhận V4.1)
File MỚI (không có trong v4.zip trước):
- `reports/v4_1_report.md` - báo cáo V4.1.
- `src/v4_1/oracle.py` - phân tích oracle (report-only, post-hoc), cần nasbench + tfrecord.
- `tests/test_oracle.py`
- `tools/verify_frozen.py`, `checkpoints/FROZEN_HASHES.txt` - kiểm tra file đóng băng còn nguyên.
- `CHANGES.md` - file này.
File THAY ĐỔI (không thuộc danh sách đóng băng):
- `checkpoints/PROGRESS.md` (viết lại cho đúng trạng thái hiện tại).
File ĐÓNG BĂNG: không đổi (14 file, xem FROZEN_HASHES.txt). Nếu `verify_frozen.py` báo khác, DỪNG và báo lại.
