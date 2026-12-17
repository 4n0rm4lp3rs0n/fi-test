# Gate01 SAFI + D1 — kết quả chấm cuối (bản sạch sau kiểm toán & sửa lỗi NB201)

Ngày chốt bản sạch: 2026-12-17 (thay thế bản 2026-12-16 sau khi sửa lỗi đổi đơn vị `<= 1,0%` ở 4 task NB201 và tái tạo pool tất định cho cả 9 task).  
Trạng thái: **đã sửa sạch, chạy lại đủ 9 task theo protocol F/N/H khóa và qua toàn bộ hậu kiểm**. Do lượt exploratory trước đó đã được xem trước khi khóa F/N/H, đây không phải preregistration mù hoàn toàn.

## Nhật ký sửa lỗi & tái tạo bản sạch (2026-12-17)

1. **Sửa lỗi nghiêm trọng `<= 1,0%` trên 4 task NB201 (`v4/tools/gate01_prepare_features.py`):** Bản 2026-12-16 dùng `if float(value) > 1` khiến `341–347` kiến trúc đứt kết nối/suy biến có độ chính xác `<= 1,0%` (`1,0%` trên CIFAR-100, `0,8333%` trên ImageNet16-120) không bị chia cho 100, biến thành siêu-elite giả `1,0000` / `0,8333` và chiếm 17,8%–22,2% số finalist. Code đã sửa sang chia vô điều kiện `/ 100.0`, 4 file `features.npz` NB201 đã được khôi phục chính xác từng trial và kiểm chứng độc lập với `eda_results/nb201_full_accuracy_by_arch.csv` (sai số tối đa `≤ 2,98×10⁻⁸`, 0 finalist đứt kết nối; nhật ký tại `v4_runs/gate01/nb201_feature_repair_audit.json`).
2. **Sửa lỗi sinh pool & chuẩn hóa cấu trúc đầu ra (`gate01_generate_pools.py`, `gate01_run_all.py`, `gate01_compare.py`):** Sửa lai ghép NB201 sang điểm cắt nội bộ `1..5`, khóa seed tất định `random.seed(seed)` cho NB101, thống nhất đường dẫn đầu ra `<task>/{N_union_H,H_only,ALL}/`, bổ sung thêm metric nhạy mẫu số `recoverable_call_share_in_cohort` (chia theo số call thực trong cohort) song song với `recoverable_call_share` (chia theo `call_cap = 68`), và xóa toàn bộ file exploratory cũ ở thư mục gốc từng task. Unit test đạt **8/8 PASS**.

## Phạm vi và quan hệ với V4/R0

Đây là đánh giá offline theo prior SAFI trên pool D1, không phải can thiệp SAFI trực tiếp vào GA. Nó liên quan về câu hỏi external-prior với tùy chọn R0 trong `docs/V4_BUNDLE_V2_REVIEW_AND_DIRECTION.md`, nhưng **không phải thiết kế R0 nguyên bản**: R0 trong review yêu cầu tune trên pool V4.1 rồi đánh giá trên pool V4.3, với xếp hạng/veto theo quantile trong từng pool. Gate01 dùng pool D1 riêng từng task, RF SAFI riêng từng task, global OOF q30 cutoff và split hash F/N/H. Không gộp hai thiết kế thành cùng một thử nghiệm.

## Protocol và khác biệt so với Gate 0

- Mỗi task có structural RF SAFI riêng và raw-feature RF làm baseline; chỉ dùng nhãn validation. Có 180 seed tất định (`base_seed = 20261215`), tối đa 68 D1 call/seed.
- F là mẫu tất định 25% trong hash buckets 0–7: `SHA256("gate01_fit_v2|" + canonical_hash)[:8] mod 4 == 0`. Phần còn lại của buckets 0–7 là N; bucket 8 là tune; bucket 9 là H.
- Cohort headline là `N_union_H`; `H_only` là sensitivity holdout; `ALL` chỉ mô tả. Mức coverage tối thiểu là 100 pool đủ ít nhất 4 ứng viên D1 hợp lệ.
- Ngưỡng tham chiếu Gate 0 giữ nguyên theo task: recoverable GO ≥ 15%, NO-GO < 10%; Spearman GO ≥ 0,30, NO-GO < 0,15; finalist false-veto GO ≤ 2%, NO-GO > 2%.

## Kết quả chính sạch: `N_union_H` (đã hậu kiểm 9/9 task)

| Task | Pool hợp lệ | Recoverable / 68 (95% CI) | Recoverable / cohort calls (95% CI) | SAFI Spearman (95% CI) | Raw RF Spearman | SAFI AUC | Raw RF AUC | Finalist false-veto | Diễn giải |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nb101_cifar10_4` | 2679 | 0.010 [0.007, 0.012] | 0.014 [0.011, 0.017] | 0.456 [0.431, 0.478] | 0.617 | 0.786 | 0.869 | 0/505 | recoverable NO-GO; rho đạt mốc GO |
| `nb101_cifar10_12` | 2310 | 0.009 [0.007, 0.011] | 0.013 [0.010, 0.016] | 0.587 [0.566, 0.607] | 0.632 | 0.857 | 0.881 | 0/443 | recoverable NO-GO; rho đạt mốc GO |
| `nb101_cifar10_36` | 2288 | 0.006 [0.005, 0.008] | 0.009 [0.007, 0.012] | 0.609 [0.586, 0.630] | 0.649 | 0.905 | 0.935 | 0/488 | recoverable NO-GO; rho đạt mốc GO |
| `nb101_cifar10_108` | 2354 | 0.005 [0.004, 0.007] | 0.008 [0.006, 0.010] | 0.615 [0.596, 0.633] | 0.672 | 0.912 | 0.945 | 0/476 | recoverable NO-GO; rho đạt mốc GO |
| `nb201_cifar10_valid_12` | 1145 | 0.025 [0.022, 0.030] | 0.035 [0.030, 0.041] | 0.455 [0.419, 0.489] | 0.677 | 0.864 | 0.947 | 0/570 | recoverable NO-GO; rho đạt mốc GO |
| `nb201_cifar100_12` | 1124 | 0.025 [0.021, 0.029] | 0.035 [0.029, 0.040] | 0.445 [0.410, 0.479] | 0.708 | 0.837 | 0.950 | 0/585 | recoverable NO-GO; rho đạt mốc GO |
| `nb201_imagenet16_120_12` | 1092 | 0.019 [0.016, 0.021] | 0.026 [0.022, 0.030] | 0.391 [0.357, 0.423] | 0.701 | 0.796 | 0.951 | 0/574 | recoverable NO-GO; rho đạt mốc GO |
| `nb201_cifar100_200` | 1122 | 0.010 [0.008, 0.012] | 0.013 [0.010, 0.016] | 0.607 [0.581, 0.633] | 0.692 | 0.874 | 0.910 | 0/628 | recoverable NO-GO; rho đạt mốc GO |
| `nb201_imagenet16_120_200` | 1038 | 0.015 [0.012, 0.018] | 0.021 [0.017, 0.025] | 0.618 [0.586, 0.648] | 0.711 | 0.857 | 0.943 | 0/521 | recoverable NO-GO; rho đạt mốc GO |

Sau khi làm sạch 4 task NB201, `recoverable_call_share` giảm còn thấp hơn trước (**0,5%–2,5%** trên mẫu số `68`, hay **0,8%–3,5%** trên mẫu số call thực trong cohort) — cả 9/9 task đều thấp hơn rất xa ngưỡng NO-GO `10%`. SAFI Spearman vượt `0,30` ở cả 9 task (`0,391–0,618`), nhưng **Raw RF vượt trội structural SAFI trên cả Spearman (`0,617–0,711`) lẫn AUC (`0,869–0,951`) ở cả 9/9 task**. Không quan sát elite finalist false-veto trong mẫu (`0/4.790` tổng cộng), nhưng 0 quan sát không chứng minh rủi ro tổng thể bằng 0.

## Holdout và độ phủ

Số pool đủ điều kiện ở cohort `H_only` theo đúng thứ tự bảng trên là: `7, 11, 9, 12, 4, 4, 6, 1, 2` — cả 9 đều dưới ngưỡng 100 nên chỉ mang tính mô tả. Cohort `ALL` có đủ coverage nhưng chứa overlap với tập fit/tune nên cũng chỉ dùng mô tả.

## Kết luận và giới hạn

**NO-GO dứt khoát cho việc áp dụng SAFI hard-veto (global OOF q30) cùng D1 trên cả 9 task sạch NB101 & NB201.** Kết quả này củng cố hoàn toàn kết luận Gate 0; đồng thời làm rõ rằng các thử nghiệm offline/external-prior không trả lời câu hỏi can thiệp online ở chế độ cỡ mẫu nhỏ (xem đề xuất hướng mới V5 tại `docs/V5_PROPOSAL_3_DIRECTIONS.md`).

NB201 CIFAR-100/12 và ImageNet16-120/12 có một validation trial mỗi kiến trúc nên không ước lượng được phương sai giữa trials.

## Artifacts & Hậu kiểm

- Protocol & config: `docs/GATE01_PROTOCOL_LOCK.md`, `v4/configs/gate01.yaml`
- Mã nguồn & test: `v4/tools/gate01_*.py`, `v4/src/v4_5/nb201_features.py`, `v4/tests/test_gate01_*.py`, `v4/tests/test_v45_nb201_features.py` (8/8 PASS)
- Kết quả & nhật ký hậu kiểm: `v4_runs/gate01/<task>/{N_union_H,H_only,ALL}/`, `v4_runs/gate01/nb201_feature_repair_audit.json`, `v4_runs/gate01/gate01_postcheck_audit.json`
- Gói đóng hồ sơ sạch: `zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip` (kèm `.manifest.json` và `.sha256.txt`)
