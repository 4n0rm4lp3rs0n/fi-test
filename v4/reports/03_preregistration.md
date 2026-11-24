# 03 – Preregistration V4.1: Cached Vanilla vs D1

Trạng thái: **FROZEN 2026-11-19** (config `v4_1.yaml` version `1.0-frozen`). Sau thời điểm này không sửa nội dung; mọi thay đổi ghi vào "Amendments" kèm ngày và lý do. Hash của các file đóng băng nằm trong `checkpoints/PROGRESS.md`.

## 1. Câu hỏi và giả thuyết
- **RQ1**: D1 có cải thiện chất lượng tìm kiếm so với Vanilla GA có cache, khi cùng ngân sách?
- H0: E[Δ] = 0; H1: E[Δ] ≠ 0, với Δ_s = f_D1,s − f_CachedVanilla,s (hai phía).
- Hai điều kiện ngân sách được phân tích **riêng**, mỗi điều kiện có một giả thuyết chính (xem §5).

## 2. Nhánh thí nghiệm
| Nhánh | Mô tả | Khác biệt duy nhất so với Original |
|---|---|---|
| A Original Vanilla | Code V3 nguyên trạng (`gv.evolve_with` + `vanilla_operators`, bit-identical `Population.evolve`) | — |
| B Cached Vanilla | Cùng operators và cùng cấu hình; evaluator có cache theo canonical hash (`hash_spec`) | Duplicate nhận lại kết quả **lần bốc đầu tiên**, không gọi benchmark |
| C D1 | `v3_dedup:k=1,m=6` nguyên trạng (`make_dedup_screen`) | — |

Không thay genome (21 bit + 5 op), validity (`edge_limit=9` trên ma trận thô), selection, crossover, mutation.

## 3. Biến được kiểm soát
Population 5, elite 1, tournament 3, survivors 1, mutation 0.05, 20 generation (1 chung + 19 nhánh), cùng tfrecord, cùng `query(epochs=108)`, cùng hash. Với mỗi seed: cùng quần thể chung (`build_common`, `common_hash` phải trùng giữa các nhánh), cùng branch seed `SeedSequence([seed,1])`.
Lưu ý: "paired" = cùng quần thể chung + cùng branch seed; quỹ đạo RNG sau đó **không** đồng nhất giữa nhánh (cache hit không tiêu thụ `randint`; D1 sinh pool). Đây là đặc tính đã có ở V3.

## 4. Định nghĩa accounting
- **Proposal**: genome hợp lệ sau mutation được tạo ra. Với D1 gồm cả 12 con của pool (kể cả con bị loại); với A/B là mỗi con gửi tới evaluator.
- **Evaluation call**: mỗi genome gửi tới evaluator và đi vào quần thể. Cache hit **tính là 1 call** (nhưng không là benchmark call).
- **Benchmark computation call**: lần gọi `nasbench.query` thực sự (miss, hoặc mọi call ở nhánh A).
- **Unique new architecture**: canonical hash chưa từng xuất hiện trong giai đoạn chung (9 calls) và chưa xuất hiện trước đó trong nhánh. Đếm theo thứ tự evaluation.
- Cache của B được khởi tạo từ draw đầu tiên của mỗi hash trong giai đoạn chung.

## 5. Điều kiện ngân sách (một run, hai phân tích)
Mỗi (nhánh, seed) chạy tất định; Condition 2 là **tiền tố** của run Condition 1, không chạy lại.

**Condition 1 – Matched unique budget** (B vs C)
- Mục tiêu: 76 unique new architectures. Mỗi nhánh dừng ở cuối generation đầu tiên có cộng dồn ≥ 76. Phân tích **cắt đúng tại kiến trúc unique-new thứ 76** theo thứ tự evaluation (phần thừa ≤ 3 bỏ qua nhưng vẫn được log).
- Trần (hiệu chỉnh bằng pilot, A19): D1 100 generation; Cached Vanilla 3000 generation và 12000 proposal. Chạm trần ⇒ `termination_reason` và cell đánh dấu *incomplete*.
- **Co-primary H-C1**: Δ tại đúng 76 unique new.

**Condition 2 – Original 76-call budget** (C, B, A)
- 19 generation nhánh = 76 calls (cache hit tính 1 call). Báo cáo đồng thời số calls và số unique của từng nhánh.
- **Co-primary H-C2**: Δ(C − B) của `final_best_so_far_val` sau 76 calls.
- Mô tả (không confirmatory): C − A (tái lập kết quả V3 trên seed mới), B − A (hiệu ứng mất bốc-lại-noise và cache).

Không gộp hai điều kiện thành một kết luận. Lưu ý diễn giải H-C1 (A20): Condition 1 kiểm soát số kiến trúc unique, không kiểm soát số generation hay proposal (Cached Vanilla dùng nhiều hơn khoảng 10 lần).

## 6. Endpoint
- **Primary**: final best-so-far validation = max `validation_accuracy` (draw GA quan sát) của mọi kiến trúc đã evaluate, gồm cả giai đoạn chung (định nghĩa V3 `final_best_so_far_val`). Tính từ log, đối chiếu với trường V3 ở Condition 2.
- Test và oracle (mean 3 repeats, qua `v3_report`) **chỉ để báo cáo sau khi mọi lựa chọn đã xong**; không dùng chọn phương pháp, seed hay điều kiện dừng.
- **Secondary** (mô tả): unique đạt được, duplicate proposals và tỉ lệ, invalid proposals, đường cong best-so-far theo evaluation và theo unique, wall-clock tổng và theo unique, số proposal cho mỗi unique, số fallback của D1, `termination_reason`, observed test của kiến trúc được chọn (argmax val, hòa ⇒ đầu tiên theo thứ tự evaluation), oracle test.

## 7. Seeds
- Confirmatory: `ss:20261116:75`, 75 seed (giá trị trong `v4_1.yaml`). Đối chiếu **không trùng** với 820 seed (520 seed thực dùng trong mọi manifest V3 + các set dành sẵn `ss:20261104/05/07/08:75`) và với 5 seed pilot.
- Debug: `ss:20261115:5`, chỉ để chạy thử; kết quả không dùng cho kết luận và không quyết định thiết kế.
- Seed V3 chỉ là bằng chứng lịch sử.
- Cỡ mẫu **n = 75** (chốt theo A10); cố định, **không dừng tùy chọn**, không thêm seed sau khi xem kết quả.

## 8. Phân tích thống kê
- Per-seed table; mean, SD, median; Δ theo seed; wins/ties/losses.
- CI 95% bootstrap theo cặp (20000, rng 0) và Wilcoxon signed-rank hai phía (loại Δ=0), sign test thứ cấp, d_z (dùng `exp_stats.paired_stats`).
- Family confirmatory = {H-C1, H-C2}; **Holm**, α = 0.05. Mọi so sánh khác là exploratory, gắn nhãn rõ.
- **Biên thực tiễn 0.001** (cùng giá trị `min_effect` của quy tắc V3; chọn trước khi có dữ liệu V4).
- Phân loại kết luận cho mỗi hypothesis:
  - *D1 tốt hơn*: Holm p < 0.05 **và** CI loại 0 **và** mean ≥ +0.001 (Case A).
  - *Tương đương*: toàn bộ CI 95% nằm trong [−0.001, +0.001] (Case B). Nhãn này có thể đi cùng p < 0.05 (khác biệt phát hiện được nhưng nhỏ hơn biên thực tiễn); `decision.json` có trường `detectable_nonzero` để báo cáo điều đó.
  - *Cached Vanilla tốt hơn*: mirror của Case A (Case C).
  - *Không kết luận*: các trường hợp còn lại; ghi rõ MDE80 = 2.8·SD/√n.
- Cell incomplete (chạm trần): báo cáo số lượng; phân tích chính dùng cặp seed mà cả hai nhánh hoàn thành; phân tích độ nhạy: so sánh tại min(U_B, U_C) mỗi cặp.
- Seed lỗi giữ trong log với trạng thái *failed*; chỉ chạy lại theo quy tắc: lỗi hạ tầng (không phải kết quả), chạy lại đúng một lần với cùng cấu hình.

## 9. Cổng kiểm tra trước khi chạy confirmatory
1. `tests/test_guided_v2.py`, `tests/test_v3.py` PASS trong môi trường thật; sha256 `selfmade/nb101.py`, `nbcore.py` khớp `BASELINE_SHA`.
2. Hồi quy: trên ≥3 seed V3 đã có kết quả, nhánh A và C của V4 cho kết quả **bit-identical** với cell V3 (`vanilla`, `v3_dedup:k=1,m=6`).
3. Unit test V4: cache (hit/miss, seed từ giai đoạn chung, không đổi fitness), canonical hash (hai genome isomorphic ⇒ cùng hash), budget accounting (calls/unique/benchmark), cắt tại unique thứ 76.
4. Pilot debug (`ss:20261115:5`) chạy hết, log đủ trường, resume không ghi đè.
5. Kiểm tra `common_hash` bằng nhau giữa các nhánh theo seed.

## 10. Artifact dự kiến
`experiments/v4_1/` (cells, common, manifest, progress.jsonl), `results/v4_1/` (raw JSONL, aggregated CSV, figures), `reports/v4_1_report.md`.

## 11. Cần xác nhận trước khi đóng băng
- (a) ĐÃ XONG: đối chiếu seed (A12); sha256 hai file baseline khớp `BASELINE_SHA`; 53 test V3 PASS trên máy người dùng (Python 3.7.9, numpy 1.21.6, TF 1.15.0).
- (b) ĐÃ CHỐT n = 75. Cơ sở: SD(D1 − vanilla) ở V3 ≈ 0.0028–0.0030 ⇒ n = 30 cho CI nửa-rộng ≈ 0.0010 (không đủ cho kết luận "tương đương" ±0.001); đề xuất n = 75 (A10). 
- (c) ĐÃ XONG: hiệu chỉnh trần bằng pilot (A19). Cổng hồi quy PASS với `nasbench_full` (3 seed, A và C bit-identical với V3).
- (e) ĐÃ XONG: tfrecord = `nasbench_only108` (A21); hồi quy PASS với cả hai file.
- (f) ĐÃ XONG 2026-11-19: sha256 `nasbench_only108.tfrecord` trên máy người dùng khớp config; 38 test V4 pass; đóng băng.
- (d) Cổng hồi quy §9.2 (A/C bit-identical với cell V3 trên máy thật, dùng tfrecord only108).

## Amendments
(chưa có)
