# Gate01 (SAFI + D1) — trạng thái triển khai

Ngày cập nhật: 2026-12-16  
Trạng thái: **đã hoàn tất chấm offline và đóng hồ sơ Gate01**.

## Phạm vi

Chín task: NAS-Bench-101 CIFAR-10 ở 4/12/36/108 epoch; NAS-Bench-201 CIFAR-10-valid/12, CIFAR-100/12 và /200, ImageNet16-120/12 và /200. Mỗi task có 180 seed và tối đa 68 call/seed. Báo cáo gồm N∪H headline, H-only sensitivity và ALL descriptive.

## Tóm tắt kết quả

Cả 9 cohort N∪H đạt tối thiểu 100 pool đủ điều kiện. Recoverable-call share đều dưới 10% (mốc NO-GO); SAFI Spearman đều trên 0.30, nhưng raw-feature RF Spearman cao hơn ở cả 9 task. H-only không đủ coverage ở mọi task. Kết luận: **NO-GO cho SAFI screen đã thử với D1 theo recoverable utility**. Đây là offline replay, không phải kiểm tra can thiệp online/counterfactual GA.

## Protocol, khác biệt và provenance

Protocol F/N/H dùng mẫu fit 25% từ buckets 0–7; bucket 8 tune; bucket 9 H; phần còn lại của buckets 0–7 là N. Cách này khác Gate 0 và các lượt Gate01 exploratory trước. Pool/features được tạo trước và tái sử dụng khi scoring lại; kết quả exploratory đã được xem, nên không mô tả đây là preregistration mù hoàn toàn.

Gate01 liên quan về câu hỏi offline external prior với tùy chọn R0 trong review V4, nhưng **không phải R0 nguyên bản**: không dùng V4.1 tune/V4.3 test, cũng không dùng thiết kế quantile-per-pool nêu trong review.

## Artifacts và tái tạo

- Protocol: `docs/GATE01_PROTOCOL_LOCK.md`
- Kết quả: `docs/GATE01_RESULTS_FINAL.md`
- Closeout/handoff: `docs/GATE01_R0_CLOSEOUT.md`, `docs/HANDOFF_GATE01_R0.md`
- Config/code: `v4/configs/gate01.yaml`, `v4/tools/gate01_*.py`, adapter `v4/src/v4_5/nb201_features.py`
- Inputs, manifests, per-cohort reports, fitted models: `v4_runs/gate01/`

Scoring lại không cần tải API hay chạy benchmark; dùng feature archives và pools đã đưa vào bundle. Chỉ tái trích xuất NB201 từ `.pth` gốc mới cần runtime RAM lớn. Xem `docs/GATE01_MANUAL_RUN.md` để chạy thủ công.
