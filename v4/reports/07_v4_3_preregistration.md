# 07 – Preregistration V4.3: Canonical architecture representation (FROZEN v1.1)

Trạng thái: **DRAFT, chưa đóng băng/chưa confirmatory**. Được lập theo `V4_experiment_protocol.md` §§3, 6 và review V4.2 ngày 2026-12-09. Không dùng số confirmatory để sửa câu hỏi hay tiêu chí. V4.2 C_mean là exploratory; quy tắc chọn cuối của V4.3 đã khóa riêng là B_requery cho mọi arm.

## 1. Câu hỏi nghiên cứu

Khi dùng cùng ngân sách NAS-Bench-101, evolutionary search trực tiếp trên đồ thị đã prune/canonical có cần ít candidate proposals hơn raw-genome D1 để tạo ra các architecture được đánh giá không, đồng thời giữ chất lượng architecture được chọn trong biên không thua kém thực tiễn 0,0005 true validation?

V4.3 đánh giá **canonical-architecture GA như một bundle phương pháp**: representation trên graph active, mutation theo active operations/edges và crossover subgraph chưa bật ở phiên bản đầu. Vì vậy, kết quả không được diễn giải như causal effect thuần túy của representation tách khỏi operator.

## 2. Arms và yếu tố được so sánh

Ba arm ghép cặp theo seed, cùng common initialization và common warm-up:

1. **raw_vanilla:** raw 21-bit + 5-op genome, Vanilla GA không cache/dedup ngoài canonical logging; đối chứng mô tả.
2. **raw_d1:** raw genome với V3 D1 (`k=1,m=6`), toán tử D1/V4.1 giữ nguyên.
3. **canonical_mut:** map cùng common population sang pruned canonical graphs; tournament/elitism như V3, active-operation/active-edge mutation, graph crossover chưa bật; candidate pool screen theo canonical hash để chọn hai unique children, dùng `m=6` (12 mutated candidates mỗi selection slot), cùng cỡ pool D1.

Primary contrasts: `canonical_mut − raw_d1` cho proposal efficiency và quality non-inferiority. `raw_vanilla` là secondary context; không thay comparator chính sau khi xem dữ liệu.

## 3. Search space và correctness

- NAS-Bench-101 only108 tại epoch 108; layer limit 7, edge limit 9, 3 operations như V4.1/V4.2.
- Canonical graph gồm input/output và đúng các intermediate vertices còn trên đường input→output. Canonical labeling giữ input/output cố định, xét các hoán vị internal vertices tạo DAG và chọn encoding lexicographically nhỏ nhất. Benchmark hash NAS-Bench-101 là định danh đối chiếu độc lập.
- Active-operation mutation đổi một operation của active node. Active-edge mutation toggle một edge; proposal bị tính là invalid nếu phá input→output connectivity, vượt edge limit, hoặc không được ModelSpec chấp nhận. Vì representation chỉ giữ graph đã prune, edge mutation có thể làm node hiện tại bị prune; phiên bản này **không thể tạo lại node đã prune** và không có node-insertion operator. Đây là giới hạn có chủ đích của mutation-only bundle và phải được nêu khi diễn giải.
- Crossover subgraph không nằm trong V4.3 confirmatory này. Nếu mutation-only canonical arm không đủ đa dạng, kết quả ghi nhận như giới hạn; thiết kế có crossover là thí nghiệm mới.
- Unit/invariant checks trước dev: raw genome→pruned spec có cùng NASBench hash; mọi graph isomorphic được chuẩn hóa cùng encoding; canonical graph→ModelSpec giữ hash; mutation invalid được đếm/chặn; không còn inactive vertices sau canonicalization.

## 4. Ngân sách và quy trình

- Cùng GA size: population 5, elite 1, tournament candidates 3, survivor 1; common initialization/warm-up như V4.1/V4.2.
- Mỗi arm/seed: 68 search calls + tối đa 8 verification calls (B_requery, cùng quy tắc và 4 finalist cho mọi arm). Shared phase 9 calls giống nhau. Báo riêng 76 branch calls và 85 calls gồm shared phase.
- Search tối đa 100 generations/12.000 candidate proposals; không loại seed nếu arm không chạm 68 calls. Ghi termination reason và xử lý failure theo integrity rules trước khi phân tích.
- Proposal = mỗi candidate do crossover/mutation sinh ra và đưa tới validity/canonical-duplicate screen, bao gồm invalids và duplicates. Một search call = một architecture query/repetition. Hai ngân sách này không đồng nhất.
- Candidate proposal counts dừng tại tiền tố tạo đủ 68 search calls; proposals sau tiền tố không tính vào primary efficiency endpoint.
- Common population được tạo một lần mỗi seed, clone cho cả arms. Canonical arm nhận đúng architecture multiset từ common population sau pruning; duplicates ban đầu không bị âm thầm xóa.

## 5. Outcomes

### 5.1 Co-primary endpoints

1. **Proposal efficiency:** `unique new canonical architectures queried in 68-call search prefix / candidate proposals used for that prefix`; cao hơn là hiệu quả hơn. Contrast chính là canonical_mut−raw_d1.
2. **Selected architecture quality:** true mean validation (mean 3 stored repetitions) của architecture được chọn sau 68 search + B_requery verification (≤76 branch calls); contrast canonical_mut−raw_d1. Yêu cầu non-inferiority: cận dưới CI 95% > −0,0005.

V4.3 được xem là hỗ trợ giả thuyết khi canonical_mut cải thiện proposal efficiency (paired 95% CI loại 0 về hướng dương và Wilcoxon p Holm <0,05 trong hai endpoint chính) **và** đạt quality non-inferiority. Nếu efficiency cải thiện nhưng quality gate không qua, báo trade-off, không gọi là phương pháp tốt hơn tổng thể.

### 5.2 Secondary/report-only

- Best observed validation và true selected validation theo arm.
- Unique architectures, duplicates, invalid/pruned proposals, valid offspring rate, proposal count, generations, termination reasons, active nodes/edges, diversity, wall time.
- Raw vanilla contrasts exploratory/report-only.
- Test mean của selected architecture report-only sau khi selections đã cố định; không dùng chọn, dừng, hoặc sửa design.

## 6. Seeds, dev và confirmatory

- Dev: `ss:20261209:30` (30 seed), chỉ kiểm tra correctness/variance/feasibility.
- Confirmatory: `ss:20261210:180` (180 seed mới), không trùng dev và được đối chiếu với registry V3, V4.1, V4.2.
- Dev và confirmatory ghép cặp theo seed giữa các arms. Seed list được ghi đầy đủ trong `configs/v4_3.yaml` và manifest.
- n=180 theo amendment A-5: dev cho thấy n=75 chỉ có khoảng 51% power xấp xỉ cho quality non-inferiority với margin 0,0005; paired SD và hiệu ứng dev cho n xấp xỉ 149 để đạt 80%, nên khóa 180 để có dự phòng. Seed list được tạo từ `SeedSequence(20261210)` và kiểm tra disjoint trước freeze.

## 7. Thống kê

- Contrast chính ghép cặp theo seed: canonical_mut−raw_d1.
- Bootstrap paired CI 95% (20.000 resamples, seed 0); Wilcoxon signed-rank hai phía cho proposal efficiency, p Holm trên hai endpoint primary. Quality non-inferiority dùng cận dưới CI 95% > −0,0005; p-value hai phía vẫn báo cáo mô tả.
- Secondary comparisons gắn nhãn exploratory, hiệu chỉnh Holm riêng trong family tương ứng. Test không thuộc decision family.
- Báo mean/SD/median, CI, p điều chỉnh, effect size, wins/ties/losses và MDE80; n hiệu dụng của Wilcoxon là số cặp khác 0.

## 8. Reproducibility, leakage và integrity

- Manifest gồm config/code hashes, hash của `selfmade/nb101.py`, `selfmade/nbcore.py`, `addons/exp_runner.py`, `addons/v3_ops.py`, dataset checksum, package versions, seed list và trạng thái run.
- Mọi proposal/evaluation log có seed, arm, proposal index, call index, raw/canonical hash, validity/reason, duplicate status, validation, test field report-only và generation.
- Ground-truth isolation tests mở rộng để chỉ V4.3 `verify.py`/posthoc `outcomes.py` đọc repetitions; các module search chỉ thấy validation query. Test gate bắt buộc dùng draft config tạm và không thể chạy confirmatory.
- Output run ở `v4_runs/v4_3/`; code/config/report ở `v4/`. Frozen V4.1/V4.2 không sửa.

## 9. Quy tắc quyết định và giới hạn

- Thành công toàn diện: canonical_mut proposal efficiency cao hơn raw_d1 theo tiêu chí thống kê và true selected validation không kém hơn 0,0005.
- Nếu efficiency tăng nhưng quality non-inferiority chưa đạt: kết luận trade-off/inconclusive.
- Nếu quality tốt hơn nhưng efficiency không tăng: không hỗ trợ giả thuyết giảm proposal waste.
- Kết quả chỉ áp dụng cho NAS-Bench-101 only108, population 5, D1 raw comparator `k=1,m=6`, canonical mutation-only operators, 68 search calls + ≤8 B_requery verification.

## 10. Cổng trước khi freeze

1. Hoàn tất implementation và deterministic/invariant tests.
2. Chạy dev 30 seed với config draft; xác nhận common hashes, ngân sách, logging, selection B_requery và runtime.
3. Tính MDE/power từ dev cho cả hai endpoint và xác nhận feasibility; không đổi endpoint/biên dựa trên sign/effect direction.
4. Verify seed disjointness, V4.1/V4.2 frozen hashes, TFRecord checksum, code/environment hashes.
5. Chỉ sau khi các cổng đạt mới chuyển config/protocol sang frozen và chạy confirmatory 75 seed.
