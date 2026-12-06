# CHANGES - giao hàng 2026-11-27 (V4.2 code + prereg draft)
MỚI:
- `reports/06_v4_2_preregistration.md` (DRAFT), `configs/v4_2.yaml` (DRAFT).
- `src/common/selection.py` (logic chọn cuối + verification, thuần Python).
- `src/v4_2/{runner,analyze,verify,outcomes}.py`.
- `tests/test_selection.py`, `tests/test_v42.py`.
THAY ĐỔI (không thuộc danh sách đóng băng): `reports/05_v4_2_design.md` (ghi quyết định, sửa mô tả trường hợp trùng giá trị), `checkpoints/PROGRESS.md`.
KHÔNG ĐỔI: 14 file đóng băng của V4.1 (`checkpoints/FROZEN_HASHES.txt`). zip KHÔNG chứa kết quả chạy.
Đầu ra của V4.2 ghi vào `v4_runs/` (ngoài `v4/`).
Cập nhật: giải nén GỘP (`Expand-Archive -Path .\v4.zip -DestinationPath .\ -Force`), không xóa `v4\`; sau đó `python v4/tools/verify_frozen.py` và `python -W ignore -m unittest discover -s v4/tests`.
