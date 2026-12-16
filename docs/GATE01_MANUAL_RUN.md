# Chạy lại scoring Gate01

Các archive feature và log pool D1 đã được lưu trong `v4_runs/gate01/`. Không cần load lại benchmark `.pth` hay chạy API để tái tạo kết quả so sánh. Cần môi trường Python dự án có NumPy, SciPy, scikit-learn, joblib và PyYAML.

## Chạy scoring cho cả 9 task

Từ thư mục gốc repository trong PowerShell:

```powershell
.\venv37\Scripts\python.exe .\v4\tools\gate01_run_all.py --stage compare --benchmark all
```

Hoặc chấm một task trực tiếp:

```powershell
.\venv37\Scripts\python.exe .\v4\tools\gate01_compare.py `
  --features .\v4_runs\gate01\nb101_cifar10_108\features.npz `
  --pools .\v4_runs\gate01\nb101_cifar10_108\pools.jsonl `
  --task nb101_cifar10_108 `
  --out .\v4_runs\gate01\nb101_cifar10_108\comparison `
  --call-cap 68
```

Config khóa là `v4/configs/gate01.yaml`. Không đổi split, cutoff, task, seed hoặc ngưỡng nếu mục tiêu là tái tạo đúng kết quả đã báo cáo. Các báo cáo được ghi dưới mỗi task trong `N_union_H/`, `H_only/`, `ALL/`.

## Tạo lại pool hoặc feature archive

Chỉ cần làm nếu muốn tái tạo inputs từ đầu; đây không phải điều kiện để đóng hoặc đọc kết quả Gate01 hiện tại.

```powershell
.\venv37\Scripts\python.exe .\v4\tools\gate01_run_all.py --stage pools --benchmark all
```

Tạo feature archive từ NAS-Bench-101/201 cần dữ liệu benchmark tương ứng và có thể tốn tài nguyên lớn. NAS-Bench-201 API giải tuần tự toàn bộ `.pth`; không dùng `--allow-low-memory` để vượt kiểm tra RAM nếu runtime thiếu bộ nhớ. Các archive đã tạo được kèm trong bundle.

## Diễn giải cohort

`N_union_H` là cohort chính; `H_only` là sensitivity và không đủ coverage tối thiểu 100 pool ở các task; `ALL` là mô tả do có overlap fit/tune. Đây là offline external-prior replay, không phải phép thử SAFI online. Xem `GATE01_PROTOCOL_LOCK.md`, `GATE01_RESULTS_FINAL.md` và `HANDOFF_GATE01_R0.md`.
