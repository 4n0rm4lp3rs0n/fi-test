# Gate01 (SAFI + D1) — trạng thái triển khai

Ngày cập nhật: 2026-12-17  
Trạng thái: **đã sửa lỗi NB201, tái tạo tất định & chấm lại sạch cả 9 task, hoàn tất hậu kiểm và đóng gói hoàn toàn V4/Gate01**.

## Phạm vi

Chín task: NAS-Bench-101 CIFAR-10 ở 4/12/36/108 epoch; NAS-Bench-201 CIFAR-10-valid/12, CIFAR-100/12 và /200, ImageNet16-120/12 và /200. Mỗi task có 180 seed tất định và tối đa 68 call/seed. Báo cáo sạch gồm 3 cohort `N_union_H` (headline), `H_only` (sensitivity) và `ALL` (descriptive).

## Tóm tắt kết quả sạch (sau sửa lỗi NB201 2026-12-17)

Cả 9 cohort `N_union_H` đạt tối thiểu 100 pool đủ điều kiện (`1.038–2.679` pools). Recoverable-call share đạt **0,5%–2,5%** (mẫu số `68`) hay **0,8%–3,5%** (mẫu số call trong cohort) — đều thấp hơn xa mốc NO-GO `10%`. SAFI Spearman đạt `0,391–0,618` (> 0,30), nhưng **raw-feature RF vượt trội cả Spearman (`0,617–0,711`) lẫn AUC (`0,869–0,951`) ở cả 9/9 task**. `H_only` (`1–12` pools) không đủ coverage nên chỉ mô tả. Kết luận: **NO-GO cho SAFI screen đã thử với D1 theo recoverable utility**.

## Protocol, hậu kiểm & provenance

- Đã sửa lỗi đổi đơn vị `<= 1,0%` trong `v4/tools/gate01_prepare_features.py` và khôi phục sạch 4 archive NB201 khớp `eda_results/nb201_full_accuracy_by_arch.csv` đến `≤ 2,98×10⁻⁸` (0 finalist đứt kết nối).
- Đã sửa `nb201_cross_mut` (`1..5`), khóa seed tất định NB101, chuẩn hóa `gate01_run_all.py`, xóa rác exploratory cũ ở gốc mỗi task, và xác nhận **8/8 unit test PASS** cùng `48/48` artifact đóng hồ sơ Gate 0 còn nguyên vẹn nội dung (`0` content diff).
- Protocol F/N/H dùng mẫu fit 25% từ buckets 0–7; bucket 8 tune; bucket 9 H; phần còn lại của buckets 0–7 là N. Gate01 liên quan về câu hỏi offline external prior với tùy chọn R0 trong review V4, nhưng **không phải R0 nguyên bản**.

## Artifacts và tái tạo

- Protocol & kết quả: `docs/GATE01_PROTOCOL_LOCK.md`, `docs/GATE01_RESULTS_FINAL.md`
- Closeout & handoff: `docs/GATE01_R0_CLOSEOUT.md`, `docs/HANDOFF_GATE01_R0.md`
- Hậu kiểm tự động: `v4_runs/gate01/nb201_feature_repair_audit.json`, `v4_runs/gate01/gate01_postcheck_audit.json`
- Gói đóng hồ sơ sạch: `zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip` (kèm `.manifest.json` và `.sha256.txt`)
- Đề xuất hướng nghiên cứu mới (V5): `docs/V5_PROPOSAL_3_DIRECTIONS.md`
