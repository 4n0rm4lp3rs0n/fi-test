# Project handoff — V4 to Gate01 (SAFI + D1)

Ngày cập nhật: 2026-12-17 (hoàn tất sửa lỗi NB201, tái tạo tất định 9/9 task, hậu kiểm và đóng gói hoàn toàn V4/Gate01)  
Phạm vi: toàn bộ chương trình nghiên cứu V4 trong workspace, từ V4.1 đến Gate 0/P1–P7 và Gate01 (bản sạch 9/9 task). Hướng nghiên cứu tiếp theo được chuyển sang **V5** (`docs/V5_PROPOSAL_3_DIRECTIONS.md`).

## 1. Mục tiêu cần đạt được

Mục tiêu nghiên cứu là đánh giá có kiểm soát các lựa chọn NAS bằng NAS-Bench-101, tách hiệu quả tìm kiếm khỏi ngân sách benchmark; kiểm tra lợi ích của việc xác minh finalist; đánh giá biểu diễn/mutation canonical; đo khả năng dự đoán offline của SAFI; rồi kiểm tra xem prior đó có hữu ích trên pool GA và đủ căn cứ để đề xuất tích hợp hay không.

Các câu hỏi được triển khai theo chuỗi V4.1–V4.4, Gate 0 và Gate01. Gate 0 kiểm tra chính sách SAFI hard-veto đã khóa trên log D1 lịch sử. Gate01 mở rộng thành replay SAFI + D1 theo task/dataset/budget trên NAS-Bench-101 full và các task NAS-Bench-201 có validation. Không dùng test accuracy để fit/chọn mô hình hoặc đặt cutoff.

Review `V4_BUNDLE_V2_REVIEW_AND_DIRECTION.md` gọi một phân tích offline theo pool là R0 tùy chọn. Gate01 có liên quan về câu hỏi external prior nhưng **không phải R0 nguyên bản V4.1-tune/V4.3-evaluate**. Handoff và báo cáo giữ rõ ranh giới này.

## 2. Tình trạng hiện tại

### V4.1–V4.4 và Gate 0

- **V4.1:** D1 tương đương Cached ở ngân sách 76 kiến trúc unique trong biên ±0.001; ở 76 call, D1 đạt validation quan sát cao hơn (+0.00347, CI 95% [+0.00282,+0.00409]). Điều kiện cùng unique có khác biệt đáng kể về số proposal/generation.
- **V4.2:** Hai nhánh xác minh finalist đạt tiêu chí đã đăng ký so với search thuần: B_distinct−C +0.000887 (CI [+0.000540,+0.001240]); B_requery−C +0.000556 (CI [+0.000184,+0.000937]). Phần tăng thêm so với C_mean chưa được xác lập trong phân tích exploratory.
- **V4.3:** canonical mutation tạo ít kiến trúc mới/proposal hơn raw D1 (−0.02828); non-inferiority về chất lượng không đạt (chênh lệch validation −0.000339, CI [−0.000745,+0.000062]). Kết luận chỉ áp dụng cho bundle operator đã thử.
- **V4.4:** structural RF qua các gate dự đoán offline toàn cục (AUC 0.9652; 0/4.290 kiến trúc high-quality bị veto trong holdout), nhưng raw RF tốt hơn structural RF trên các metric chính. Kết quả toàn cục không chứng minh hữu ích trong pool GA.
- **Gate 0:** **NO-GO cho tích hợp SAFI hard-veto theo cutoff đã khóa**. Trên V4.3, recoverable-call share là 0.261% (CI 0.139%–0.425%), thấp hơn ngưỡng NO-GO 10%. Online-only replay dừng theo stopping rule đã đăng ký và không chạy.
- **P1–P7:** audit overlap, sensitivity tiers, provenance/replay, bootstrap, diễn giải P5 hậu prefix, closeout và artifact verification đã hoàn tất. Các phân tích hậu kiểm không đổi quyết định Gate 0. Historical scorer SHA không còn trong Git/stash; replay bằng scorer hiện có khớp các summary/CI nhưng không chứng minh byte-level source identity.

### Gate01 SAFI + D1 (bản sạch sau sửa lỗi & hậu kiểm 2026-12-17)

- Đã sửa sạch 4 archive NB201 bị lỗi đổi đơn vị `<= 1,0%`, tái tạo pool tất định (180 seed, tối đa 68 call/seed) và chấm lại sạch cả 9 task: NB101 CIFAR-10 4/12/36/108 epoch; NB201 CIFAR-10-valid/12, CIFAR-100/12 và /200, ImageNet16-120/12 và /200. NB201 CIFAR-10/200 bị loại vì không có validation độc lập.
- Cả 9 cohort `N_union_H` đạt coverage (`1.038–2.679` pools ≥ 100). `recoverable_call_share` là **0,5%–2,5%** (`/68`) và **0,8%–3,5%** (`/cohort calls`) — đều thấp hơn xa mốc NO-GO `10%`. SAFI Spearman đạt `0,391–0,618` (> 0,30) nhưng **Raw RF vượt SAFI cả Spearman (`0,617–0,711`) lẫn AUC (`0,869–0,951`) ở cả 9/9 task**. Không quan sát elite finalist false-veto (`0/4.790`), nhưng 0 quan sát không chứng minh rủi ro tổng thể bằng 0. `H_only` (`1–12` pools) chỉ mô tả.
- Kết luận Gate01: **NO-GO dứt khoát cho SAFI hard-veto (global OOF q30) cùng D1 trên cả 9/9 task sạch**. Đây là offline replay, không ước lượng trajectory GA online.
- Kết quả exploratory trước đó đã được xem trước khi khóa F/N/H; vì vậy không mô tả Gate01 là preregistration mù hoàn toàn.

### Trạng thái bàn giao

Hồ sơ V4, Gate 0 và Gate01 đã **đóng gói hoàn toàn** tại `zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip` (kèm `.manifest.json` và `.sha256.txt`, xác minh 100% file khớp SHA-256). Không còn việc tồn đọng cho V4; mọi đề xuất nâng cấp hiệu năng tiếp theo được tách sang **V5** (`docs/V5_PROPOSAL_3_DIRECTIONS.md`).

## 3. Những file liên quan

### Tài liệu điều hành và handoff

- `docs/HANDOFF_GATE01_R0.md` — handoff tổng thể này.
- `docs/REPORTS_V4_CONSOLIDATED.md` — tổng hợp V4/Gate 0/P1–P7.
- `docs/FINAL_V4_REPORT.md` — kết quả V4 rút gọn.
- `docs/V4_CLOSEOUT_ASSESSMENT_AND_BUNDLE.md` — audit/closeout bundle V4.
- `docs/V4_BUNDLE_V2_REVIEW_AND_DIRECTION.md` — review người dùng cung cấp, được đưa vào workspace/bundle làm tài liệu tham chiếu.

### Protocol, báo cáo và kết quả

- `v4/reports/03_preregistration.md` và `v4/reports/v4_1_report.md` — V4.1.
- `v4/reports/06_v4_2_preregistration.md`, `v4/reports/v4_2_report.md` — V4.2.
- `v4/reports/07_v4_3_preregistration.md`, `v4/reports/v4_3_report.md` — V4.3.
- `v4/reports/08_v4_4_preregistration.md`, `v4/reports/v4_4_report.md` — V4.4.
- `v4/reports/09_gate0_preregistration.md`, `v4/reports/10_gate0_sensitivity_protocol.md`, `v4/reports/gate0_report.md` — Gate 0.
- `docs/PLAN_AFTER_GATE0.md`, `docs/HANDOFF_NEXT_STEPS_PLAN.md`, `v4/checkpoints/PROGRESS.md` — trạng thái và lịch sử công việc.
- `docs/GATE01_PROTOCOL_LOCK.md`, `docs/GATE01_RESULTS_FINAL.md`, `docs/GATE01_R0_CLOSEOUT.md`, `docs/GATE01_EXECUTION_STATUS.md`, `docs/GATE01_MANUAL_RUN.md` — protocol/kết quả/closeout Gate01.

### Code, dữ liệu và bundle

- `v4/src/v4_1/`–`v4/src/v4_5/`, `v4/src/common/`, `v4/tools/`, `v4/configs/`, `v4/tests/` — runner, scorer, adapters, verifier, configs và tests V4/Gate01.
- `v4_runs/v4_2/`, `v4_runs/v4_3/`, `v4_runs/v4_4/`, `v4_runs/gate0/`, các thư mục audit — artifacts và kết quả theo giai đoạn.
- `v4_runs/gate01/<task>/` — archive features, pool log, manifest, outputs N∪H/H-only/ALL và model files.
- `zips/GATE01_R0_BUNDLE_20261216.zip` — bundle Gate01 kèm ngữ cảnh V4, code và artifacts cần thiết.
- `zips/GATE01_R0_BUNDLE_20261216.manifest.json` và `.sha256.txt` — manifest nội dung/hash và checksum archive.

## 4. Những gì đã sửa/thay đổi

- Hoàn tất chuỗi phân tích V4.1–V4.4 và Gate 0 theo protocol/preregistration từng giai đoạn; hoàn tất P1–P7 closeout và ghi rõ kết quả exploratory/hậu kiểm tách khỏi confirmatory.
- Sửa diễn giải P5 để nêu đây là subset chọn hậu kiểm, do cờ phụ thuộc nhánh raw D1 sau prefix 68 call; P5 không thay kết quả registered 180-pair.
- Bổ sung chẩn đoán call-level Gate 0 nhưng giữ cutoff, stopping rule và quyết định NO-GO đã khóa.
- Gate01 dùng split F/N/H: mẫu fit 25% trong hash buckets 0–7; phần còn lại là N; bucket 8 tune; bucket 9 H. Cohort headline N∪H, H-only sensitivity, ALL descriptive; model/cutoff fit riêng từng task.
- Hoàn thiện adapter NB201, runner tạo feature/pool và scoring Gate01; chấm đủ chín task từ feature/pool archive hiện có.
- Sửa báo cáo Gate01 lỗi ký tự, đồng bộ trạng thái triển khai, tạo báo cáo kết quả và closeout có ghi khác biệt so với Gate 0 và R0 nguyên bản.
- Đóng gói Gate01 với protocol, tài liệu/prereg liên quan, report, code, inputs, outputs, model artifacts, tài liệu V4/Gate 0 và manifest SHA-256.

## 5. Những lỗi/sai, và lý do

- **SAFI Gate 0 không qua tiêu chí recoverable utility:** cutoff toàn cục gần như không bắt được call có thể thay thế trong pool D1; hard-veto không được tích hợp. Kết quả phân loại toàn benchmark tốt không đồng nghĩa utility trong pool tốt.
- **V4.3 canonical mutation không đạt success rule:** proposal efficiency thấp hơn raw D1 và quality non-inferiority chưa được chứng minh. Chưa thể quy lỗi riêng cho representation vì operator bundle cũng thay đổi.
- **Gate01 exploratory có split/coverage chưa đủ cho kết luận:** protocol F/N/H được dùng khi chấm lại; output cũ còn trong task folders là lịch sử exploratory.
- **Gate01 khác Gate 0:** phần non-fit của buckets 0–7 được dùng làm N để tăng coverage, nên N∪H không phải bản lặp trực tiếp của split Gate 0.
- **H-only thiếu coverage:** dưới 100 pool hợp lệ ở cả 9 task; chỉ được mô tả.
- **NB201 ở budget 12:** CIFAR-100 và ImageNet16-120 chỉ có một validation trial/kiến trúc, không thể ước lượng variance giữa trials.
- **Provenance scorer lịch sử Gate 0:** SHA nguồn scorer ban đầu không tìm lại được; replay hiện tại tái tạo summary nhưng không chứng minh code identity từng byte.
- **Preregistration Gate01 không hoàn toàn mù:** kết quả exploratory/pool trước đã được xem trước khi chấm lại theo split khóa. Không tuyên bố độc lập confirmatory tuyệt đối.
- **Tên R0 cần dùng chính xác:** review đề xuất tune V4.1, evaluate V4.3 và quantile trong pool. Gate01 hiện tại dùng pool/split khác; đây là Gate01 liên quan R0, không phải exact R0.

## 6. Bước tiếp theo cần làm

1. Dùng `docs/FINAL_V4_REPORT.md` và `docs/REPORTS_V4_CONSOLIDATED.md` làm nguồn tổng quan luận văn; dùng `docs/GATE01_RESULTS_FINAL.md` như phần mở rộng offline. Giữ nguyên NO-GO của Gate 0 và Gate01.
2. Lưu ZIP, handoff, manifest và SHA-256 cùng hồ sơ. Khi chuyển máy, xác minh archive bằng checksum sidecar trước khi giải nén.
3. Không còn bước tính toán bắt buộc để đóng V4/Gate 0/Gate01. Để chạy lại scoring Gate01, theo `docs/GATE01_MANUAL_RUN.md` và dùng `--stage compare`; không cần tái tạo benchmark inputs.
4. Nếu muốn đúng R0 theo review, mở thí nghiệm mới: preregister trước scoring, tune quy tắc quantile trên V4.1, evaluate trên V4.3, khóa call/pool metrics và stopping thresholds, rồi kiểm tra code bằng ground-truth độc lập. Không gộp kết quả đó vào Gate01 hiện tại.
5. Nếu muốn kiểm tra tác động nhân quả của SAFI lên GA, cần thiết kế can thiệp online riêng. Gate 0 và Gate01 đều là replay ngoại tuyến, không trả lời câu hỏi counterfactual.

## 7. Phụ lục kiểm toán độc lập & hoàn tất khắc phục (2026-12-16 → 2026-12-17)

Kiểm toán trực tiếp trên mã nguồn, dữ liệu và gói cũ `zips/GATE01_R0_BUNDLE_20261216.zip` đã phát hiện **1 lỗi nghiêm trọng trên 4 task NB201** và 5 vấn đề kỹ thuật khác; **toàn bộ đã được sửa triệt để, chạy lại sạch và hậu kiểm PASS ngày 2026-12-17**:

0. **[ĐÃ SỬA & XÁC MINH] Lỗi đổi đơn vị `<= 1,0%` trong `v4/tools/gate01_prepare_features.py` (dòng 84 cũ):**
   - Bản cũ dùng `if float(value) > 1` khiến `341–347` kiến trúc đứt kết nối/suy biến ở 4 task NB201 (`cifar100_12/200`, `imagenet16_120_12/200`) bị biến thành siêu-elite giả `1,0000` / `0,8333` (chiếm 17,8%–22,2% số finalist trong bản 2026-12-16).
   - **Khắc phục:** Sửa `gate01_prepare_features.py` thành chia vô điều kiện `_nb201_pct_to_frac(value) = float(value) / 100.0`, thêm test hồi quy trong `v4/tests/test_v45_nb201_features.py`, khôi phục sạch 4 file `features.npz` NB201 theo từng trial và xác minh độc lập với `eda_results/nb201_full_accuracy_by_arch.csv` đạt **`max_abs_err ≤ 2,98×10⁻⁸`** (`0` finalist đứt kết nối ở cả 5 task NB201). Nhật ký chi tiết tại `v4_runs/gate01/nb201_feature_repair_audit.json`.
1. **[ĐÃ SỬA & CHẠY LẠI] Sinh pool tất định & chuẩn hóa runner (`gate01_generate_pools.py`, `gate01_run_all.py`, `gate01_compare.py`):**
   - Sửa `nb201_cross_mut` sang điểm cắt nội bộ `1..5` (kèm unit test), thêm `random.seed(seed)` cho NB101 để sinh pool 100% tất định theo `base_seed`, tối ưu cache `raw_arr = z['raw']`, cập nhật manifest `'scored_pool_split'`.
   - Sửa `gate01_run_all.py` nhánh `--benchmark nb101/nb201` dùng `--config` + `--task` để đồng nhất đường dẫn `<task>/{N_union_H,H_only,ALL}/` và `fit_sample_fraction: 0.25`.
   - Bổ sung `recoverable_call_share_in_cohort` song song với `recoverable_call_share` (`/68`) trong `gate01_compare.py`.
   - Đã xóa sạch toàn bộ file exploratory cũ ở gốc từng task và tái tạo + chấm lại sạch đủ **9/9 task** (`dir_clean = True`, `cohorts_sha_match = True` 9/9).
2. **[ĐÃ HẬU KIỂM PASS] Unit tests, toàn vẹn V4/Gate 0 & đóng gói sạch:**
   - Bộ unit test Gate01/V4.5 (`test_gate01_compare.py`, `test_gate01_pools.py`, `test_v45_nb201_features.py`): **8/8 PASS**.
   - Kiểm tra đóng hồ sơ Gate 0 (`v4_runs/gate0/audit/final_artifact_index.json`, 48 artifacts): `42` byte-exact, `6` chỉ lệch CRLF Windows, **`0` thay đổi nội dung**; các bất biến `P1/P4/P5/NO-GO` đều **PASS**; `31/31` file markdown UTF-8 sạch. Nhật ký tại `v4_runs/gate01/gate01_postcheck_audit.json`.
   - Gói cũ `zips/GATE01_R0_BUNDLE_20261216.zip` (có lệch SHA ở `HANDOFF_GATE01_R0.md` và chứa 4 archive NB201 bị lỗi) được **thay thế hoàn toàn** bởi gói đóng hồ sơ sạch `zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip` (kèm `.manifest.json` và `.sha256.txt`), đã kiểm tra đọc lại độc lập **100% file khớp SHA-256**.
3. **Ghi chú phương pháp được giữ nguyên trung thực:** Cơ chế sinh pool Gate01 dùng steady-state $(\mu+2)$ truncation (`sorted(pop)[:5]`), `selected_final` chọn bằng oracle `target`, `nb201_features.structural_features` đếm op trên cả 6 cạnh, và Gate01 kiểm tra global OOF q30 veto chứ không phải within-pool quantile R0 nguyên bản. Mọi kết luận NO-GO trên 9/9 task sạch đều vững chắc.
