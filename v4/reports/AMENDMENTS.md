# AMENDMENTS (chỉ thêm, không sửa mục cũ)
Ghi chú thủ tục: `03_preregistration.md` quy định ghi Amendments trong chính file đó, nhưng file này nằm trong danh sách đóng băng (hash). Để không phá hash, mọi amendment ghi ở file riêng này.

## A-1. Chạy lại lần chạy xác nhận V4.1 (thao tác, không phải thay đổi thiết kế)
- Ngày: trước 2026-11-23 (ngày chính xác do người dùng bổ sung).
- Nguyên nhân: khi thay thư mục `v4/` bằng bản mới, thư mục `v4/experiments/` và `v4/results/` bị xóa. Runner xác nhận và `analyze.py` được chạy lại một lần.
- Điều kiện: config `1.0-frozen` (sha256 `ef92ea2e…aeb4d`), 14 file đóng băng nguyên vẹn (`verify_frozen.py`: ALL IDENTICAL), cùng tfrecord (sha256 `4c39c393…5f4fd1`), cùng 75 seed, cùng môi trường (manifest).
- Tác động dự kiến: không có (kết quả là hàm tất định của seed, config và dữ liệu). CẦN KIỂM CHỨNG: so lần chạy lại với lần chạy đầu. Lần chạy đầu: `decision.json` sha256 `dc44a353a95705dfcc256ba1e954cd705de91a0411983421b8a9572afb7048f4`, `paired_stats.csv` sha256 `0cd5fcd4d8edb71f28dac6a69dd47cb900d5bde6aa7c47b8c7bcf02a2a816516`.
- Trạng thái kiểm chứng: **HOÀN TẤT (đã khớp)**. Sau khi chạy lại, người dùng đối chiếu bằng `Get-FileHash`: `decision.json` và `aggregated/paired_stats.csv` của lần chạy lại **trùng từng byte** với hai hash của lần chạy đầu ở trên. Bằng chứng bổ sung: các trung bình quan sát của oracle (`obs_selected_val`: 0,94651 / 0,94647 / 0,94284 / 0,94631 / 0,94484) trùng với `summary_by_arm.csv` của lần chạy đầu.
- Quy tắc từ nay: không thay cả thư mục `v4/`; ghi kết quả chạy ra ngoài thư mục chứa code hoặc sao lưu trước mỗi lần cập nhật.
