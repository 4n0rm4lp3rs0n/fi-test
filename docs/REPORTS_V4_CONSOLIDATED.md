# Báo cáo tổng hợp dự án V4 và Gate 0

Ngày cập nhật: 2026-12-13  
Phạm vi: audit V3, protocol/preregistration V4.1–V4.4, báo cáo kết quả, Gate 0, các sensitivity P1–P5 và đóng hồ sơ P6–P7.

## 1. Kết luận điều hành

- **V4.1:** D1 và Cached Vanilla tương đương trong điều kiện cùng 76 kiến trúc mới; ở ngân sách 76 calls, D1 đạt validation quan sát cao hơn. Lợi thế này đi cùng khả năng lấy được nhiều kiến trúc mới hơn trong mỗi call.
- **V4.2:** dành tối đa 8 calls cho kiểm chứng finalist cải thiện mean validation thật so với dùng đủ 76 calls cho search thuần trong hai so sánh đã đăng ký.
- **V4.3:** nghiên cứu không ủng hộ bundle canonical mutation được thử. Bundle này tạo ít kiến trúc mới hơn trên mỗi proposal so với raw D1; chất lượng không đạt điều kiện non-inferiority.
- **V4.4:** mô hình dự đoán offline đạt các gate toàn cục đã đăng ký. Trên Random Forest, raw features dự đoán tốt hơn structural features; kết quả toàn cục không chứng minh ích lợi trong pool GA.
- **Gate 0:** **NO-GO cho việc tích hợp SAFI hard-veto vào đường GA đã thử.** Recoverable-call share V4.3 chỉ 0,261% [95% CI 0,139%–0,425%], thấp hơn ngưỡng NO-GO 10%. Online-only replay đã dừng theo điều kiện đã đăng ký và không được chạy.
- **P1–P7:** hoàn tất. Các sensitivity hậu kiểm không đổi kết luận NO-GO hay kết quả confirmatory. Hash scorer Gate 0 lịch sử chưa tìm thấy; replay bằng scorer hiện tại khớp hoàn toàn các summary/CI ở mức số học nhưng không chứng minh được byte-level source identity.

## 2. Cách đọc các kết quả

Các kết quả dưới đây được tách thành ba loại:

1. **Confirmatory:** phép so sánh, endpoint, ngưỡng và phân tích đã khóa trước khi xem kết quả xác nhận. Chỉ các kết quả này quyết định giả thuyết chính của V4.1–V4.4.
2. **Exploratory/report-only:** phân tích bổ sung trong từng giai đoạn; hữu ích để mô tả, không thay quyết định chính.
3. **Post-hoc/audit/sensitivity:** phân tích được thực hiện sau kết quả Gate 0 hoặc để kiểm tra provenance/độ nhạy. Những kết quả này không được dùng để đổi ngưỡng, tạo GO mới hay tuyên bố hiệu quả nhân quả.

Tất cả thí nghiệm V4 dùng NAS-Bench-101 `nasbench_only108.tfrecord` (SHA-256 `4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1`) trừ khi ghi khác. Test accuracy chỉ report-only, không dùng chọn kiến trúc, model hay ngưỡng.

## 3. Cơ sở phương pháp từ audit V3

Audit code V3 xác định D1 là `v3_dedup:k=1,m=6`: mỗi slot tạo tối đa 12 con, rồi nhận hai kiến trúc đầu tiên chưa từng được đánh giá theo canonical hash. `k=1` tính cả 9 evaluation của common initialization/warm-up. Nếu pool không đủ hai kiến trúc hợp lệ, fallback có thể tái đánh giá kiến trúc cũ.

Các điểm ảnh hưởng thiết kế V4:

- NAS-Bench-101 query trả một trong ba repetition bằng cách lấy mẫu có hoàn lại. Vì vậy best-so-far validation quan sát được có nhiễu và chịu winner's curse.
- Original Vanilla có thể đánh giá lại một kiến trúc và lấy draw mới; Cached Vanilla trả draw đầu đã cache. Chênh lệch giữa chúng không chỉ là chi phí tính toán.
- `hash_spec` canonicalize sau khi prune node không nằm trên đường input-output. Genome khác nhau có thể biểu diễn cùng kiến trúc; đây là nguồn duplicate trong Vanilla.
- “Paired theo seed” nghĩa là dùng cùng common population và branch seed; các nhánh không có cùng quỹ đạo RNG sau đó.
- V4.1 phân biệt evaluation call, benchmark call, proposal và unique architecture; D1 tạo proposal pool lớn hơn số con được đánh giá.

Các số V3 từng nêu trong handoff cũ nhưng không được xác minh trong audit không được dùng làm bằng chứng định lượng của báo cáo này. Hướng nghiên cứu V4 là kiểm tra D1, noise-aware finalist selection, canonical mutation và dự đoán cấu trúc offline; không mặc định rằng kết quả offline chứng minh GA có lợi.

## 4. V4.1 — Cached Vanilla so với D1

### Thiết kế

Ba nhánh gồm Original Vanilla, Cached Vanilla và D1. Mỗi seed dùng common initialization chung; D1 dùng `k=1,m=6`. Có 75 seed. Hai điều kiện ngân sách được phân tích riêng: cùng 76 unique kiến trúc mới và cùng 76 evaluation calls. Endpoint confirmatory là best-so-far validation quan sát được. Biên tương đương/thực tiễn là ±0,001.

### Kết quả confirmatory

| So sánh | Chênh lệch D1 − Cached | 95% CI | p Holm | Kết luận |
|---|---:|---:|---:|---|
| Cùng 76 unique | −0,00004 | [−0,00057; +0,00049] | 0,94 | Tương đương trong biên ±0,001 |
| Cùng 76 calls | +0,00347 | [+0,00282; +0,00409] | 3,7×10⁻¹¹ | D1 tốt hơn theo endpoint quan sát |

Trong 76 calls, D1 đạt trung bình khoảng 66,8 kiến trúc unique mới, Cached Vanilla khoảng 18,5. Tuy nhiên, ở điều kiện 76 unique, Cached Vanilla dùng nhiều generation/proposal hơn đáng kể (trung bình khoảng 219,4 generation so với 22,6 của D1). Vì vậy kết quả tương đương ở 76 unique chỉ nói về ngân sách benchmark, không phải chi phí tìm kiếm tương đương.

### Oracle hậu kiểm

Phân tích oracle dùng mean validation ba repetition của kiến trúc đã chọn. Cùng 76 calls, chênh lệch quan sát D1−Cached là +0,0035; trong đó chênh lệch true validation khoảng +0,0023 và selection-bias khoảng +0,0012. Đây là hậu kiểm, không phải endpoint confirmatory. Cùng 76 unique, true validation của D1 và Cached không khác rõ.

## 5. V4.2 — Noise-aware finalist selection

### Thiết kế

So sánh hai phương án kiểm chứng finalist với search thuần C ở cùng tổng ngân sách tối đa 76 calls:

- `B_distinct`: lấy repetition chưa quan sát, không hoàn lại.
- `B_requery`: query có hoàn lại.
- `C`: search thuần 76 calls; `A`: nhánh tham chiếu 68 calls.

Có 75 seed. Endpoint chính là mean validation thật (trung bình ba repetition) của kiến trúc cuối. Test là report-only.

### Kết quả confirmatory

| So sánh | Δ true validation | 95% CI | p Holm | Kết luận |
|---|---:|---:|---:|---|
| B_distinct − C | +0,00089 | [+0,00054; +0,00124] | 0,0000118 | Đạt quy tắc preregistered |
| B_requery − C | +0,00056 | [+0,00018; +0,00094] | 0,00538 | Đạt quy tắc preregistered |

Cả hai đạt điều kiện đã khóa: p Holm <0,05, CI loại 0 và mức cải thiện trung bình ít nhất 0,0005. B_requery chỉ nhỉnh hơn biên thực tiễn 0,0005 một lượng nhỏ; cận dưới CI thấp hơn biên. B_distinct dùng trung bình 7,08 verification calls; B_requery dùng 8. Kết luận chỉ áp dụng cho NAS-Bench-101 only108, ba repetition và thiết kế/budget này.

### Phân tích exploratory

C_mean chọn kiến trúc có mean validation quan sát cao nhất trong pool search, không verification. C_mean−C là +0,000156 [−0,000116; +0,000451], Holm p=0,330; đây không phải kiểm định tương đương. B_distinct−C_mean là +0,000731, Holm p=0,000091; B_requery−C_mean là +0,000399, Holm p=0,0678. Các so sánh với C_mean là exploratory và không thay kết luận confirmatory B−C.

## 6. V4.3 — Canonical mutation bundle

### Thiết kế

So sánh `canonical_mut` với raw-genome D1 trên 180 seed ghép cặp. Canonical mutation kết hợp biểu diễn graph đã prune với active-operation/active-edge mutation; node insertion và subgraph crossover không bật. Primary endpoints là số kiến trúc mới trên mỗi proposal và true validation của kiến trúc được chọn. Biên quality non-inferiority là −0,0005. Mười sáu `raw_d1` cell có cờ prefix đã biết `best_gen20_differs_from_event_log`; verifier cho phép đúng cờ này theo amendment.

### Kết quả confirmatory

| Endpoint | canonical_mut | raw_d1 | Chênh lệch | 95% CI | p Holm |
|---|---:|---:|---:|---:|---:|
| Unique architecture / proposal | 0,11762 | 0,14590 | −0,028282 | [−0,034926; −0,021923] | 1,75×10⁻¹² |
| Selected true mean validation | 0,94273 | 0,94307 | −0,000339 | [−0,000745; +0,000062] | 0,1549 |

Efficiency thấp hơn rõ rệt ở canonical mutation; chất lượng không chứng minh được non-inferiority vì cận dưới CI thấp hơn −0,0005. Success rule tổng thể không đạt. Kết quả chống lại bundle/operator cụ thể này trong budget đã thử, không chứng minh mọi biểu diễn canonical hay graph-aware operator đều kém hơn.

### Sensitivity hậu kiểm P5

P5 loại cùng 16 seed có cờ raw_d1 khỏi cả hai arm, còn 164 cặp. Đây không phải sensitivity trung tính: cờ best_gen20_differs_from_event_log được tạo từ nhánh raw D1 chạy dài, so best-so-far ở generation 20 với prefix 68 event. Kết quả chính V4.3 dùng 68 event đầu ở cả hai arm và không lọc theo cờ.

| Endpoint | canonical_mut − raw_d1 | 95% CI | p Holm |
|---|---:|---:|---:|
| Proposal efficiency | −0,029083 | [−0,035973; −0,022387] | 9,97×10⁻¹² |
| Selected true validation, 164 pairs | −0,000476 | [−0,000892; −0,000049] | 0,0459 |
| Selected true validation, registered 180 pairs | −0,000339 | [−0,000745; +0,000062] | 0,1549 |

Kiểm tra đủ 180 cặp cho thấy contrast nhóm có cờ là +0,001064; nhóm không cờ là −0,000476. P5 điều kiện hóa trên biến hậu prefix chỉ được xác định ở arm raw, nên chênh lệch và p=0,0459 chỉ mang tính mô tả, không phải bằng chứng canonical_mut có hại hoặc hiệu ứng của cờ. Kết luận confirmatory chỉ dựa trên 180 cặp, không bị ảnh hưởng bởi P5. Chi tiết: prefix_flag_audit_all180.json và P5_PREFIX_FLAG_SENSITIVITY_SUMMARY.md.

## 7. V4.4 — Dự đoán SAFI offline

### Dữ liệu và protocol

V4.4 phân tích 423.624 hash kiến trúc duy nhất, với 26 raw features và 19 structural features. Chia theo hash: buckets 0–7 train, 8 tune, 9 holdout; tập train tối đa 100.000 mẫu chọn phân tầng theo target decile. Tune có 42.342 kiến trúc, holdout 42.274. Nhãn high-quality được định nghĩa từ phân vị 90% validation train: threshold 0,9332599. V4.4 là retrospective/offline; nhãn mean validation ba repetition không phải thông tin GA online miễn phí.

### Holdout model comparison

| Feature / model | AUC | Average precision | Spearman | RMSE |
|---|---:|---:|---:|---:|
| raw / ridge logistic | 0,9511 | 0,6929 | 0,7844 | 0,052845 |
| raw / random forest | 0,9827 | 0,8724 | 0,9288 | 0,040797 |
| raw / gradient boosting depth 2 | 0,9661 | 0,7739 | 0,8284 | 0,051888 |
| raw / gradient boosting depth 3 | 0,9773 | 0,8463 | 0,8703 | 0,049864 |
| raw / sparse limited interactions | 0,9741 | 0,8066 | 0,8024 | 0,052927 |
| structural / ridge logistic | 0,9375 | 0,6491 | 0,7558 | 0,053134 |
| structural / random forest | 0,9652 | 0,7902 | 0,8869 | 0,043154 |
| structural / gradient boosting depth 2 | 0,9555 | 0,7471 | 0,8449 | 0,048221 |
| structural / gradient boosting depth 3 | 0,9626 | 0,7812 | 0,8663 | 0,045687 |
| structural / sparse limited interactions | 0,9434 | 0,6819 | 0,7688 | 0,053278 |

Trên phân loại, raw tốt hơn structural ở cả 5 họ mô hình theo cả AUC và average precision. Trên hồi quy, kết quả phụ thuộc mô hình: structural Gradient Boosting depth 2 tốt hơn về Spearman (0,8449 so với 0,8284) và RMSE (0,048221 so với 0,051888); depth 3 có RMSE thấp hơn (0,045687 so với 0,049864), còn Spearman gần nhau (0,8663 so với 0,8703). Riêng Random Forest, raw tốt hơn structural ở cả bốn metric. Khoảng tin cậy bootstrap P4 bên dưới là trên prediction cố định, không bao gồm độ bất định do refit.

### Acceptance gates

Tune selected `structural/random_forest/class`. Holdout AUC was 0,9652 [0,9632; 0,9671], above gate 0,60. False-veto among 4.290 true-high-quality holdout architectures was 0/4.290, with percentile-bootstrap CI [0,0], below gate 0,20. The frozen cutoff `0.0028620205218006767` vetoed 12.586/42.274 architectures. Zero observed false vetoes do not establish a zero population rate; exact two-sided 95% Clopper–Pearson interval is [0; 0,000860]. Both registered gates passed; this only justified a separate GA feasibility study, not automatic integration.

### Supplementary bootstrap P4

Tính architecture bootstrap trên prediction có sẵn (không refit): 5 model families × 2 feature sets × 2 tasks, B=2.000, seed 0; thêm 10 paired raw−structural groups trên cùng resample indices. Tất cả 20 point estimates khớp `analysis.json` trong tolerance 1e−10; CI đều hữu hạn, mỗi metric có 2.000 replicate hợp lệ.

Ví dụ Random Forest paired raw−structural:

| Metric | Chênh lệch | 95% paired CI |
|---|---:|---:|
| Regression Spearman | +0,04188 | [+0,03958; +0,04413] |
| Regression RMSE | −0,00236 | [−0,00347; −0,00122] |
| Classification AUC | +0,01753 | [+0,01596; +0,01909] |
| Average precision | +0,08220 | [+0,07405; +0,09040] |

CI mô tả độ bất định khi resample kiến trúc cho prediction cố định; không bao gồm bất định do refit hoặc model selection. Bảng đầy đủ nằm trong `v4_runs/v4_4/results/supplementary_bootstrap_ci_summary.md` và JSON tương ứng.

## 8. Gate 0 — khả thi của SAFI trong proposal pool GA

### Protocol preregistered

Gate 0 replay lại logs D1 V4.1 và V4.3, không gọi NAS-Bench mới. Model V4.4 structural RF là external offline prior vì train bằng mean validation ba repetition từ benchmark. Raw RF chạy làm comparator. Điểm được ghi/hash trước khi nối true outcomes; cutoff structural giữ nguyên `0.0028620205218006767`, elite threshold `0.933259904384613`.

Các ngưỡng chính:

- Recoverable-call share: GO ≥15%, NO-GO <10%, 10%–<15% inconclusive.
- Mean within-pool Spearman: GO ≥0,30, NO-GO <0,15, 0,15–<0,30 inconclusive.
- Elite finalist false veto: GO ≤2%, NO-GO >2%.
- GO chỉ cho phép bước thiết kế tiếp theo nếu cả điều kiện V4.3, V4.1, coverage và online-only criteria thỏa. Gate 0 không phải hiệu quả confirmatory.

### Kết quả Gate 0 gốc

| Stream | Seeds | Calls | Below-cutoff upper bound | Recoverable-call share | Structural Spearman |
|---|---:|---:|---:|---:|---:|
| V4.1 D1 | 75 | 5.100 | 0,314% [0,157%; 0,490%] | 0,275% [0,118%; 0,451%] | 0,637 |
| V4.3 raw D1 | 180 | 12.240 | 0,319% [0,171%; 0,507%] | 0,261% [0,139%; 0,425%] | 0,678 |

Trong V4.3, raw RF Spearman trung bình 0,752 so structural 0,678; trong vùng true mean validation ≥0,93 raw Spearman 0,584 (170 seed có thể ước lượng) so structural 0,527. AUC trung bình raw 0,962 so structural 0,937 trên 3.502 pool đủ hai lớp. Đây là thống kê mô tả, không có ngưỡng gate riêng. 0/720 finalist elite V4.3 bị structural cutoff veto.

**Quyết định:** NO-GO do recoverable-call share V4.3 0,261% thấp hơn 10%, dù rank correlation và finalist false-veto đạt điều kiện. Online-only replay không chạy sau khi điều kiện early NO-GO được kích hoạt. Không được xem là đã pass.

### Chẩn đoán call-level hậu kiểm (không đổi Gate 0)

Trong 17.340 call đã quan sát, 30,7% có true validation <0,93 và 27,5% <0,9286; cutoff SAFI đóng băng chỉ chạm 55 call (0,317%), không elite nào trong số đó, với true validation tối đa 0,92555. Pooled call-level AUC của điểm structural thấp để nhận diện validation <0,9286 là 0,927 (V4.1 0,921; V4.3 0,929). Nếu chọn đúng 10% điểm thấp nhất hậu kiểm, 87,9% là call dưới 0,9286 và 109/10.691 elite call (1,02%) nằm trong nhóm này. Đây là chẩn đoán mô tả có phụ thuộc pool/seed và một phần hash in-sample; không phải gate, không hiệu chỉnh cutoff, không chứng minh trajectory GA được cải thiện. Nó giải thích rằng call thấp vẫn hiện diện trong GA, nhưng cutoff global q30 đã đóng băng gần như không bắt chúng. Xem call_level_posthoc_diagnostics.json.

## 9. Gate 0 audit và sensitivity P1–P3

### P1 — Overlap theo hash

Score file gồm 121.380 rows = 104.040 pool-candidate rows + 17.340 selected-call audit rows trên 8.670 pool. Các cohort: F = RF fit 100k hashes; T = bucket 8 tune; N = buckets 0–7 ngoài fit; H = bucket 9 holdout. Vì train fit lấy mẫu phân tầng theo target decile, expected overlap tính có điều kiện theo decile, không dùng một xác suất nền đơn giản.

Selected unique hashes nằm trong RF fit set: V4.3 930/3.932 (23,65%), so với kỳ vọng có điều kiện 934,2 [predictive interval 885–984]; V4.1 462/2.088 (22,13%), kỳ vọng 489,4 [453–525]. Không thấy enrichment rõ theo sampling design; tuy vậy các điểm của hash F là in-sample và có thể lạc quan. Overlap audit không loại bỏ bias đó.

### P2 — Ba tầng sensitivity hậu kiểm

- **ALL:** khớp Gate 0 gốc về counts và summary metrics.
- **N ∪ H:** bỏ hash dùng trực tiếp trong fit và tune. V4.3 structural Spearman 0,6653 [0,6420; 0,6885], recoverable 16/8.098 selected calls. V4.1 Spearman 0,6403 [0,5980; 0,6801], recoverable 8/3.385 calls. Raw RF ranking cao hơn structural trong paired comparisons; cutoff/veto vẫn chỉ áp cho structural.
- **H-only:** chỉ bucket 9. Spearman có coverage không đủ: V4.3 chỉ 1 eligible pool, V4.1 không pool nào đạt n≥4; không thể dùng để kết luận ranking. V4.3 có 60 finalist occurrences trong H, 0 false veto; V4.1 không có finalist occurrence H.

N ∪ H và H-only là sensitivity hậu kiểm trên pool GA đã quan sát, không thay đổi NO-GO hay tạo bằng chứng nhân quả.

### P3 — Provenance/replay

Read-only verifier PASS cho hashes prereg, features, benchmark records, score artifacts, 255 streams, model holdout reconstruction, cutoff, row counts và call counts. Current-source replay hoàn tất 255/255 streams; proposal structure và D1 choices khớp, score delta tối đa 3,34×10⁻¹⁶, và Gate 0 summaries/CIs trùng chính xác. Scorer SHA gốc `1c7b70c7...` không tìm thấy trong Git reachable/unreachable objects hoặc stash; source identity theo byte chưa xác minh.

## 10. Quyết định hiện tại, giới hạn và hướng nghiên cứu

1. Không tích hợp SAFI hard-veto vào GA đã thử; không chạy lại online-only replay theo Gate 0 stopping rule hiện tại.
2. Không tune cutoff, đổi gate hoặc mở soft-ranking như thể đó là cùng giả thuyết. Một nghiên cứu soft-ranking, online-learning hoặc external-prior integration cần câu hỏi nghiên cứu và preregistration mới.
3. V4.4 vẫn là phân tích dự đoán offline. Nhãn mean validation ba repetition là prior ngoài nếu đưa vào GA; cần nêu rõ nguồn thông tin và chi phí/điều kiện truy cập.
4. V4.3 kết luận chỉ áp dụng cho canonical mutation bundle, operators, budget và dataset đã thử; không cô lập được tác động riêng của representation.
5. NAS-Bench-201 là nghiên cứu khái quát hóa tùy chọn, không phải điều kiện để đóng V4.

P1–P7 hoàn tất. Verifier closeout PASS cho 48 artifact được index cùng kiểm tra consistency P1/P4/P5/Gate 0. Workspace có các thay đổi ngoài phạm vi nên không stage, commit hay tag trong lần đóng hồ sơ này.

## 11. Ngoại lệ và giới hạn provenance

- Manifest Gate 0 ghi scorer SHA-256 `1c7b70c7694b1d6178b0b6e9c900e549493968965850d4954093f4f5a4b77560`; source snapshot không tìm thấy. Current scorer hash là `865acfdc0d478152a83d573ab28d95e27bcf42002a73bf4de5fba8b6d48b7bb3`. Current replay tái lập summary/CI nhưng không chứng minh historical byte-level identity.
- `tests/test_guided_v2.py` còn baseline hash cũ trước khi `set_seed` được chuyển từ `nb101.py` sang `nbcore.py`: expected `nb101.py` `3006851d...`, `nbcore.py` `206f2b54...`; các file hiện tại khớp frozen V4.3/V4.4 hashes (`nb101.py` `f56a29f0...`, `nbcore.py` `70567bc0...`). Ngoại lệ được ghi nhận, không sửa code/test V3 và không chạy lại tests trong lần tổng hợp này.
- Sensitivity protocol Gate 0 là hậu kiểm, không phải prereg trước kết quả Gate 0. Các output implementation P1 ban đầu sai row unit được giữ lại cùng amendment; output canonical là `train_overlap.json/.csv`.

## 12. Danh mục tài liệu và artifact gốc

### Báo cáo nền tảng và protocol

- `v4/reports/01_v3_audit.md` — audit luồng V3, D1, cache, noise và canonical hash.
- `v4/reports/02_codebase_map.md` — bản đồ module/codebase.
- `v4/reports/03_preregistration.md` — prereg V4.1.
- `v4/reports/04_protocol_ambiguities.md` — giả định và điểm mơ hồ protocol.
- `v4/reports/05_v4_2_design.md`, `06_v4_2_preregistration.md` — thiết kế/prereg V4.2.
- `v4/reports/07_v4_3_preregistration.md`, `08_v4_4_preregistration.md` — prereg V4.3/V4.4.
- `v4/reports/09_gate0_preregistration.md`, `10_gate0_sensitivity_protocol.md` — Gate 0 và sensitivity hậu kiểm.

### Báo cáo kết quả và audit

- `v4/reports/v4_1_report.md`, `v4_2_report.md`, `v4_3_report.md`, `v4_4_report.md` — báo cáo theo giai đoạn.
- `v4/reports/gate0_report.md` — kết quả Gate 0, P1–P3 addendum.
- `v4/reports/AMENDMENTS.md` — các amendment append-only A-1–A-6.
- `docs/PLAN_AFTER_GATE0.md` — các bước P1–P7 và trạng thái hoàn thành.
- `docs/HANDOFF_NEXT_STEPS_PLAN.md` — handoff; phần đầu chứa trạng thái hiện hành, phần trước Gate 0 được giữ làm lịch sử.
- `docs/FINAL_V4_REPORT.md` — bản final report cô đọng.
- `v4_runs/gate0/audit/final_artifact_index.json` — SHA-256 index cho artifact; verifier: `v4/tools/verify_gate0_closeout.py`; kết quả: `v4_runs/gate0/audit/closeout_verification.json`.

### Kết quả máy đọc được trọng yếu

- V4.1: `v4/experiments/v4_1/confirmatory/` và `v4/results/v4_1/`.
- V4.2: `v4_runs/v4_2/confirmatory/`, `confirmatory_results/`, và exploratory `posthoc/cmean_20261209/`.
- V4.3: `v4_runs/v4_3/confirmatory180/`, `confirmatory180_results/analysis.json`, sensitivity `prefix_flag_sensitivity/`.
- V4.4: `v4_runs/v4_4/results/analysis.json`, `holdout_predictions.npz`, `supplementary_bootstrap_ci.json` và bảng Markdown.
- Gate 0: `v4_runs/gate0/gate0_results.json`, `score_manifest.json`, `audit/train_overlap.json`, `audit/tiered_sensitivity.json`, `audit/replay_comparison.json`.
