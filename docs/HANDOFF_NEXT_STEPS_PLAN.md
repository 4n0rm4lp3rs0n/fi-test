# Kế hoạch V4 cập nhật sau V4.2 review


## Current status after Gate 0 (2026-12-13)

P1-P7 are complete. The authoritative plan is `docs/PLAN_AFTER_GATE0.md`; Gate 0 remains NO-GO for SAFI hard-veto. The online-only replay stopped at its preregistered boundary and was not run. Do not restart it under the current decision.

- P1-P3: overlap audit, three-tier sensitivity, and provenance/replay checks are complete. Historical scorer source SHA remains unavailable; current replay summaries match exactly.
- P4: all-model V4.4 bootstrap intervals are complete; see `v4_runs/v4_4/results/supplementary_bootstrap_ci_summary.md`.
- P5 is a selected post-hoc subset because its flag depends on the longer raw D1 branch after the 68-call prefix. The registered 180-pair analysis remains primary; see `P5_PREFIX_FLAG_SENSITIVITY_SUMMARY.md`.
- P1-P7 closeout is complete. Artifact index and verifier: `v4_runs/gate0/audit/final_artifact_index.json` and `v4/tools/verify_gate0_closeout.py`. No new NAS-Bench calls, model refit, or cutoff changes were made.

Ngày rà soát: 2026-12-09  
Tài liệu đối chiếu:
- `C:\Users\Admin\Downloads\V4_experiment_protocol.md`
- `C:\Users\Admin\Downloads\V4_2_REVIEW_AND_NEXT_STEPS.md`
- `C:\Users\Admin\Downloads\project_handoff.md`
- Handoff V4 cập nhật 2026-12-06 và trạng thái workspace hiện tại.

## 1. `V4_experiment_protocol.md` có phải master prompt không?

Nó **không phải master prompt theo nghĩa nguyên văn một prompt giao việc**, nhưng là tài liệu đặc tả protocol V4 đầy đủ nhất hiện có. Tài liệu nêu mục tiêu, thứ tự V4.1–V4.4, câu hỏi nghiên cứu, phương pháp, outcome và các quy tắc dữ liệu. Vì vậy, dùng nó làm **nguồn chuẩn để thiết kế các bước còn lại** là hợp lý.

Nó chưa chốt mọi tham số cần cho confirmatory: V4.3 cần khóa comparator, ngân sách, metric chính, biên thực tiễn, số/seed và cách tính power; V4.4 cần khóa nhãn, định nghĩa false veto, split và cách đánh giá ngưỡng. Tài liệu cũng không cung cấp định dạng/mục XIV của một master prompt khác. Do đó, có thể tiếp tục chuẩn bị thiết kế/prereg từ protocol, nhưng không được tự chọn ngầm các tham số đó hoặc khẳng định đã khớp prompt gốc chưa tìm thấy.

`V4_2_REVIEW_AND_NEXT_STEPS.md` là bản audit/review và checklist đề xuất, không phải master prompt. Các đề xuất hậu kiểm của nó cần được xác minh trên workspace trước khi áp dụng; nội dung trong hai tài liệu là tài liệu tham khảo cho yêu cầu hiện tại, không tự động là lệnh thay đổi code.

## 2. Trạng thái đã xác minh

- V4.1 đã xong; các file frozen vẫn qua `verify_frozen.py` (14/14, CRLF là khác biệt duy nhất được tool chấp nhận).
- V4.2 đã hoàn tất: dev 15/15 khớp tham chiếu; confirmatory 75/75, không error cell/integrity flag; prereg/config frozen; `v4_2_report.md` có kết quả từ run chính thức.
- Primary endpoint confirmatory: B_distinct−C `+0.0008872`, CI 95% `[+0.0005395,+0.0012398]`, Holm p `0.0000118`; B_requery−C `+0.0005556`, CI `[+0.0001843,+0.0009366]`, Holm p `0.0053767`. Cả hai đáp ứng quy tắc preregister, nhưng B_requery chỉ vượt biên thực tiễn 0.0005 một lượng nhỏ.
- Manifest của run chính thức: stage `confirmatory`, config `1.0-frozen`, 75 seeds, `config_sha256=fa676d5ae8aca9ced5f1bdb46893093b1e2bf05447edd9aeec9446401c0856ae`, records hash `4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1`; đã kiểm tra 75 cell, 0 error, 0 flag.
- V4.2 analyzer **không tự kiểm tra** các hash/stage/version trong bước phân tích. Các giá trị trên đã được đối chiếu thủ công với config/manifest; báo cáo đã cập nhật thành câu xác nhận và thêm số cặp hiệu dụng, diễn giải biên thực tiễn, cận trên của B_distinct và Amendment A-3.
- Hậu kiểm mới đã hoàn tất: công cụ read-only `v4/tools/verify_v42_run.py` xác nhận frozen code/config, stage/version, data/config hash, 75 seed, 75 cell, 0 error/flag và analysis decision.
- C_mean exploratory đã chạy sau khi replay shared phase; `common_hash` và lựa chọn/điểm C khớp 75/75 seed. C_mean−C true validation `+0.000156`, CI `[-0.000116,+0.000451]`, Holm p `0.329983`; C_mean đổi architecture ở 20/75 seed. B_distinct−C_mean `+0.000731`, Holm p `0.000091`; B_requery−C_mean `+0.000399`, Holm p `0.067808`. Tất cả exploratory, không đổi kết luận confirmatory.
- `FROZEN_HASHES_V4_2.txt` bao gồm hash test harness; `test_v42.py` được chỉnh sau freeze để test gate không thể vô tình dùng config frozen. Thay đổi này được ghi ở Amendment A-3. Không sửa protocol/algorithm sau confirmatory.
- Một test V3 còn fail đúng một hash cũ cho `nb101.py`, do `set_seed` hiện nằm ở `nbcore.py`; không sửa code/test V3. V4.2 dùng alias runtime và chạy thành công.
- Workspace hiện có raw logs confirmatory V4.2. Tuy nhiên, raw V4.2 eval log lưu các evaluation của nhánh D1; 9 evaluation của shared warm-up không nằm trong raw đó. Cell chỉ lưu hash chung và lựa chọn C, không lưu toàn bộ shared architectures/values.

## 3. Việc tiếp theo — hoàn tất audit hậu kiểm V4.2, không đổi kết luận chính

### 3.1 C_mean exploratory — HOÀN TẤT 2026-12-09

**Mục đích:** tách ảnh hưởng của rule chọn theo max một draw (C) khỏi ảnh hưởng của verification. C_mean chọn trong pool search theo mean validation quan sát; đối chiếu với C/B_distinct/B_requery trên cùng true validation outcome. Gắn nhãn post-hoc/exploratory và không thay quyết định B−C đã preregister.

**Cần:** raw evals, lựa chọn theo seed, NAS-Bench-101 repetition values. Raw logs hiện thiếu shared warm-up values, nên phải replay chính xác `build_common` theo seed và môi trường đã manifest; so `common_hash` tái tạo được với hash trong cell trước khi tính. Không khớp hash thì dừng, không dùng pool tái dựng.

**Kết quả/kiểm tra:** script `v4/src/v4_2/posthoc_cmean.py`; output `v4_runs/v4_2/posthoc/cmean_20261209/`. Đã giữ validation làm tiêu chí chọn, test report-only; 75/75 common hash và lựa chọn/điểm C replay khớp; hiệu ứng nêu ở §2 và báo cáo V4.2.

**Cải thiện:** nếu không thể tái lập common pool từng seed thì không suy đoán từ raw branch rows. Cổng replay đã qua nên không cần fallback.

### 3.2 Verifier run V4.2 — HOÀN TẤT 2026-12-09

**Làm:** thêm công cụ read-only mới trong `v4/tools/` kiểm tra config hash theo `FROZEN_HASHES_V4_2.txt`, config SHA trong manifest, dataset checksum với config, `stage=confirmatory`, `config_version=1.0-frozen`, seed list đủ 75 giá trị, đủ 75 cell, không error và không integrity flags. Analyzer hiện có ở hash-frozen; giữ nguyên.

**Kết quả/kiểm tra:** `v4/tools/verify_v42_run.py` trả PASS cho `v4_runs/v4_2/confirmatory/` và `confirmatory_results/`: đúng config/data hash, stage/version, 75 seed/cell, 0 error, 0 flag. Không đọc/đưa test accuracy vào selection.

### 3.3 Reproducibility metadata cho bước sau

Không sửa manifest V4.2 frozen sau khi chạy. Từ V4.3 trở đi, thêm SHA-256 của `selfmade/nb101.py`, `selfmade/nbcore.py`, `addons/exp_runner.py`, `addons/v3_ops.py`, cùng package versions và records hash vào manifest trước khi đóng băng. Công cụ verify package mới phải được tạo trước confirmatory.

## 4. V4.3 — canonical architecture representation

**Câu hỏi từ protocol:** tiến hóa trực tiếp trên đồ thị đã prune có giảm công sức bị lãng phí ở inactive/redundant genes hay không? V3 audit ghi khoảng 96,4% genome random có ít nhất một node bị prune và trung bình 2,4/5 node trung gian còn active; V4.1 cho thấy D1 đã đạt khoảng 0,88 unique/call, nên dư địa cải thiện benchmark-call efficiency có thể nhỏ. Đây là căn cứ lập thiết kế, không phải kết quả V4.3.

### Thiết kế cần khóa trước khi chạy

1. **Treatment cô lập:** primary nên so raw-genome D1 với canonical-architecture D1 tương ứng, cùng rule finalist, cùng seed/population/evaluator, để thay biểu diễn là yếu tố chính. Raw vanilla và các comparison khác có thể là secondary/exploratory theo protocol. Nếu canonical operators bắt buộc đổi semantics, mô tả rõ yếu tố đồng biến và không quy toàn bộ hiệu ứng cho representation.
2. **Operators:** bắt đầu với active-operation mutation và active-edge mutation có bảo đảm validity. Chỉ thêm subgraph crossover sau khi round-trip/canonical identity/validity tests đạt; nếu muốn đánh giá crossover thì preregister thành factor/ablation riêng.
3. **Ngân sách:** chốt riêng benchmark calls, unique architecture queries, proposals, invalid/pruned proposals và wall-clock/CPU. Không coi các đơn vị này tương đương. Xác định attempt/proposal cap và termination reasons.
4. **Outcome:** chọn một primary metric (khuyến nghị best validation theo cùng benchmark-call budget để trả lời search quality) và định nghĩa secondary efficiency metrics. Chốt biên thực tiễn, CI/test family và power từ dev data độc lập; không dùng test để chọn.
5. **Seed/protocol:** paired seed set mới, tránh toàn bộ seed đã dùng; common initial population nếu khả thi; cùng final-selection rule hai arm (C-style hoặc một rule khác được chọn trước); chia rõ dev và confirmatory.
6. **Correctness/reproducibility:** canonicalization phải gộp graph-isomorphic architecture; pruning không được xóa active path; mỗi proposal được log; ground-truth isolation test thêm mọi module V4.3 mới; manifest ghi hashes V3/V4, data và environment. Test gate phải dùng draft config tạm, không thể launch confirmatory.

**Đầu ra:** prereg/config trước code freeze; implementation/tests; dev report; package hashes; confirmatory raw data và `v4_3_report.md`.

**Cổng:** không chạy confirmatory khi comparator, budget, primary metric, seed/power và termination rules còn chưa chốt. Kết quả phải chỉ ra cả hiệu quả theo calls lẫn unique architecture/proposals.

## 5. V4.4 — Structure-Aware Feature Importance (SAFI), offline

**Mục tiêu:** so feature raw genome với 19 features từ `addons/v3_struct.struct_features` trên kiến trúc canonical/pruned. Đây là giải thích/predictive analysis; không đưa SAFI vào GA và không kết luận GA tốt hơn từ kết quả offline.

### Thiết kế cần khóa

1. Dataset một hàng/kiến trúc canonical; tất cả repetitions và genome-isomorphic instances cùng architecture phải nằm trong một fold/split để tránh leakage.
2. Huấn luyện chỉ dùng fitness observations có sẵn cho GA; true mean/repetitions chỉ dùng offline scoring sau khi dự đoán cố định. Accuracy test không điều khiển feature/model selection.
3. Chốt target/label, high-performing region/top-q, cách xử lý noise, split/grouped CV, uncertainty, ngưỡng veto và định nghĩa false veto trước khi nhìn holdout.
4. Theo protocol so additive Ridge, Random Forest, gradient boosting depth 2/3, sparse/hierarchical interaction model; so raw/pruned feature sets trên cùng splits/model budget. Dùng drop-column và grouped/conditional permutation, interaction effects, stability across resamples; có baseline ngẫu nhiên.
5. Gate giữ nguyên theo handoff: AUC ≥ 0,60 và false-veto ≤ 0,20. Định nghĩa rõ metric nào trên holdout, điểm ước lượng hay CI, và không hạ gate sau khi xem kết quả. V3 tham chiếu (Spearman 0,633; AUC 0,573; false veto 0,275) chưa được xác minh trong audit, nên cần truy nguồn/tái tính trước khi dùng làm mốc định lượng.

**Đầu ra:** split/hash, feature matrix, model report, predictive/importance metrics + CI, leakage audit và `v4_4_report.md`.

**Cổng:** đạt/không đạt hai ngưỡng được báo cáo đúng; nếu đạt cũng chỉ đề xuất nghiên cứu GA mới, không tự gắn SAFI vào V4.1–V4.3.

## 6. FINAL_V4_REPORT.md

Tổng hợp V4.1–V4.4 theo protocol: tách confirmatory, exploratory, post-hoc/oracle và dev; giải thích ngân sách, seed, data/environment hashes, amendments; báo cáo kết quả âm/inconclusive và limitations. Mọi con số phải tái tính từ raw artifact; test accuracy chỉ report-only. Không tạo claim “GA có feature importance tốt hơn” chỉ từ offline SAFI.

## 7. Thứ tự thực hiện

1. V4.2 hậu kiểm C_mean và verifier đã hoàn tất; kết luận preregister vẫn không đổi.
2. V4.3 prereg, dev, freeze/hash, confirmatory, verifier, analyzer và báo cáo đã hoàn tất.
3. V4.4 prereg, extraction, split verifier, offline analysis và báo cáo đã hoàn tất; hai gate pass.
4. Gate 0 returned NO-GO for SAFI hard-veto. See the current plan in `docs/PLAN_AFTER_GATE0.md`.

**Historical status before the post-Gate-0 audit; superseded by the current status at the start of this handoff:** Gate 0 returned NO-GO. The current plan is in `docs/PLAN_AFTER_GATE0.md`.

## 8. Nhật ký triển khai (cập nhật 2026-12-09)

- V4.3 implementation đã có `canonical.py`, `runner.py`, `analyze.py`, tests canonical/isomorphism và verifier read-only. Dev30 hoàn tất; verifier PASS 90 cell, đúng 68 search call/arm, cùng common hash, B_requery 8 verification, hashes config/data/source khớp. Cờ V4.1 `best_gen20_differs_from_event_log` xuất hiện ở 7 raw_d1 cell do so generation 20 với prefix 68; được ghi A-4 và chỉ cờ này được phép.
- Dev30 primary: proposal efficiency canonical_mut−raw_d1 = −0,01838, CI95 [−0,03660, −0,00163], Holm p 0,1453; selected true mean validation = +0,000294, CI95 [−0,000920, +0,001526], Holm p 0,7456. Chưa chứng minh efficiency advantage; quality NI margin −0,0005 chưa đạt ở dev.
- A-5 tăng confirmatory V4.3 từ n=75 lên n=180 vì power xấp xỉ NI tại n=75 ~0,512; ước lượng n≈149 cho 80%, chọn 180. Comparator/operator/budget/outcome/margin/seed entropy giữ nguyên. Bản 1.1 đã freeze; `FROZEN_HASHES_V4_3.txt` và `verify_frozen_v43.py` PASS. Confirmatory hoàn tất 180/180 seed; `verify_v43_run.py` PASS 540/540 cell. Kết quả chính: efficiency canonical_mut−raw_d1 = −0,028282, CI95 [−0,034926, −0,021923], Holm p 1,75e−12; selected true validation = −0,000339, CI95 [−0,000745, +0,000062], Holm p 0,1549. Efficiency thấp hơn và quality NI (margin −0,0005) không đạt. Báo cáo: `v4/reports/v4_3_report.md`; dữ liệu/phân tích ở `v4_runs/v4_3/confirmatory180/` và `confirmatory180_results/`.
- V4.4 đã trích xuất 423,624 hash duy nhất; 26 raw/19 structural feature; split/hash verifier PASS. Structural Random Forest được chọn bằng tune AUC; holdout AUC 0.96517 [0.96316, 0.96709], false-veto 0/4,290 positive; cả hai gate PASS. Tập cutoff veto 12,586/42,274 kiến trúc. Báo cáo ghi nhận bootstrap CI false-veto suy biến [0,0] do không có sự kiện và thiếu CI trên mọi model trong bảng theo yêu cầu prereg; không dùng các điều này để thay gate.
- `FINAL_V4_REPORT.md` đã tổng hợp V4.1–V4.4; `v4/checkpoints/PROGRESS.md` cập nhật đến 2026-12-09.

## 9. Hướng tiếp theo — Gate 0 trước khi quyết định SAFI-GA

Review mới đặt ra các vấn đề có cơ sở: V4.4 đo dự đoán trên holdout hash toàn cục chứ không phải proposal pool của GA; model dùng 100.000 nhãn mean validation offline; raw RF mạnh hơn structural RF; và veto 30% thấp trên tập toàn cục có thể không hữu ích trong quần thể GA đã được chọn lọc. Vì vậy giữ lựa chọn trước đây (ba arm Raw D1 / hard veto / soft ranking, chất lượng là endpoint chính ở cùng query budget) như **phương án dự phòng**, chưa chạy confirmatory.

### 9.1 Gate 0 — hậu kiểm trên proposal logs, không tiêu thụ query mới

Các log V4.1 nằm ở `v4/experiments/v4_1/confirmatory/raw/`; V4.3 có `props` và `evals` dưới `v4_runs/v4_3/confirmatory180/raw/`. Chỉ dùng để phân tích hậu kiểm; không đổi kết luận confirmatory, model, cutoff hay GA.

| Bước | Input | Phân tích | Output / kiểm tra |
|---|---|---|---|
| G0.1 Khóa tiêu chí | Review này, mục tiêu dự án, V4.4 frozen threshold | Đã operationalize và freeze ngưỡng go/no-go, vùng GA quan tâm, cách gộp seed/pool và nguồn thông tin model trước khi chấm proposal. | `v4/reports/09_gate0_preregistration.md`; vùng xám 10–15% recoverable-call share và 0,15–0,30 Spearman là inconclusive. |
| G0.2 External-prior upper bound | Proposal/eval logs; feature archive; NASBench labels; V4.4 structural RF/cutoff | Tái tạo RF từ đúng train sample/dependencies vì model object chưa được serialize; xác minh dự đoán tái tạo với artifact. Chấm score cho proposal theo đúng thứ tự/thời điểm; sau khi lịch sử đã cố định mới nối true validation để tính veto/rank metrics. Chạy raw RF song song làm comparator vì raw thắng structural ở bảng V4.4. | Call share dưới cutoff theo generation, unique/query/proposal, Spearman/AUC trong pool (riêng vùng true validation ≥0,93), finalist/selected false-veto. Gắn nhãn **oracle-informed/external prior, post-hoc**, không xem là hiệu quả GA khả thi. |
| G0.3 Online-only replay | Cùng thứ tự historical proposals và các fitness observations đã được evaluator trả về trước mỗi call | Tại thời điểm t chỉ fit trên các kiến trúc đã query trước t; không dùng nhãn mean 3 repetitions hoặc bất kỳ kết quả tương lai nào trong training/cutoff. Dự đoán proposal kế tiếp, rồi chấm bằng true outcome chỉ hậu kiểm. So structural và raw feature models. | Learning curve theo số quan sát có sẵn, within-pool ranking, veto/finalist errors và mức ổn định. Đây mới là chẩn đoán phù hợp với GA học từ run. |
| G0.4 Quyết định | Kết quả G0.2/G0.3 và tiêu chí đã khóa | Chỉ xem xét integration online nếu replay online có signal trong pool, veto finalist nằm dưới ngưỡng, và proposal savings đủ lớn so với query budget/overhead. Nếu chỉ external prior đạt, phải đổi framing thành NAS với prior ngoài và tính chi phí/thông tin riêng. | Gate 0 report có go/no-go hoặc inconclusive; không đọc lại/điều chỉnh V4.4 holdout. |

### 9.2 Việc hậu kiểm báo cáo V4 trước khi chốt hướng

1. **Đã bổ sung vào `docs/FINAL_V4_REPORT.md`:** raw RF > structural RF trên các metric chính; V4.4 là dự đoán offline bằng prior; không suy rộng gate toàn cục thành hiệu quả GA.
2. **Đã làm rõ trong final report:** mean validation ba repetition/100.000 nhãn thuộc phân tích offline đã đăng ký, không phải thông tin online miễn phí; đây không phải holdout leakage nội bộ, nhưng là prior ngoài nếu đem vào GA.
3. **Đã bổ sung:** exact Clopper–Pearson two-sided 95% upper bound 0,000860 cho 0/4.290, chỉ là interval bổ sung; bootstrap và gate preregister giữ nguyên.
4. **Completed:** supplementary CIs for every prespecified model are in `v4_runs/v4_4/results/supplementary_bootstrap_ci.json`; no refit/tune or frozen analyzer changes were made.
5. **Completed:** the 16-seed prefix-flag sensitivity is recorded under `v4_runs/v4_3/prefix_flag_sensitivity/`; it is post-hoc and does not replace the confirmatory result.
6. **Đã làm rõ:** C_mean−C +0,000156 (CI [−0,000116, +0,000451], p≈0,330); B_requery−C_mean +0,000399 (Holm p≈0,068), nên không khẳng định phần cải thiện riêng của B_requery so với C_mean.

**Go/no-go cuối:** Gate 0 prereg đã freeze ngày 2026-12-11 trước khi chấm dữ liệu. Chưa chạy confirmatory integration. Chỉ lập prereg integration mới sau Gate 0 và sau khi quyết định mô hình học online hay prior ngoài; nếu Gate 0 không cho thấy signal thực tế trong GA proposal stream thì dừng nhánh SAFI-GA và giữ V4.4 là kết quả phân tích offline.

## Gate 0 result (2026-12-11)

Gate 0 on historical D1 pools is complete and returns **NO-GO for integrating the V4.4 structural SAFI veto into the tested GA path**. Integrity passed: V4.4 models/cutoff reproduced; 255 streams replayed; all logged D1 selections matched; 8,383/8,383 required hashes scored (100%). V4.3 within-pool Spearman was 0.678 and elite-finalist false veto was 0/720, but recoverable-call share was only 0.261% (95% seed-bootstrap CI [0.139%, 0.425%]), below the preregistered 10% NO-GO boundary. The V4.4 model is an external offline prior. The online-only replay was not run after this prespecified stopping condition. No confirmatory SAFI-GA integration should proceed from these results. Full methods and limitations: `v4/reports/gate0_report.md`; frozen protocol: `v4/reports/09_gate0_preregistration.md`.



## Current plan after Gate 0

P1-P7 are complete. The authoritative plan and closeout status are in `docs/PLAN_AFTER_GATE0.md`; the artifact index and verifier are in `v4_runs/gate0/audit/final_artifact_index.json` and `v4/tools/verify_gate0_closeout.py`. Gate 0 remains NO-GO for the tested SAFI hard-veto path. Historical scorer byte-level provenance remains unverified.

## Closeout update — 2026-12-15

See `docs/V4_CLOSEOUT_ASSESSMENT_AND_BUNDLE.md` for corrections, feasibility, verifier status, limitations, and package contents. E1–E5 clarifications are incorporated into the consolidated report and amendment log. V4 tests now pass 64/64 using isolated per-module discovery; verifier results are recorded in the updated bundle. A ZIP snapshot and external SHA-256 are supplied. R0 remains a new optional preregistered analysis; it is not part of the completed V4 closeout.
