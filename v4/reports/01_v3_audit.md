# 01 – V3 Audit (Phase 0)

Phương pháp: đọc code (chưa chạy; không có tfrecord/TF trong sandbox). Mọi mục "XÁC NHẬN" đều có dẫn chứng file/hàm; mục "CẦN XÁC MINH" cần người dùng chạy.

## 0. Đính chính so với bản nháp trước
- 76 calls = **chỉ giai đoạn nhánh**: 19 generation (gen 2..20) × 4 evaluations. Giai đoạn chung (init 5 + warm-up gen 1: 4) = 9 calls, **không** tính vào 76. Tổng thực tế mỗi cell = 85 calls.
  - Dẫn chứng: `exp_runner.POP_SIZE=5, TOTAL_GENS=20, WARMUP=1`; `run_cell*` đo `n_evals = cev.n - evals0` sau khi `common.copy()`; test `n_evals == 76`; `common_counts` tổng = 9.
- 4 evals/generation vì pop=5, elite=1 → cần 4 con → 2 cặp × 2 con, cả 2 con của mỗi cặp luôn được evaluate (`evolve_with`).
- Bug "logger=None" ở `Population.evolve` đã được V3 né bằng `addons/null_logger.NullLogger` (không sửa nbcore).

## 1. Luồng dữ liệu (Genome → … → New Population)
1. `NASBench101Space.random_genome()` → code 21 bit (rebuild thành "0-10-001-…") + 5 op (+input/output). Hợp lệ theo `valid_architecture(mat, edge_limit=9)` trên **ma trận thô**.
2. `decode()` → `string_to_matrix` (transpose) + ops.
3. Canonicalize: `v3_ops.arch_key` = `api.ModelSpec(matrix, ops).hash_spec(AVAILABLE_OPS)`; `ModelSpec` **prune** node không nằm trên đường input→output, rồi WL-hash bất biến isomorphism.
4. Evaluate: `NASBench101Evaluator.evaluate` → `nasbench.query(spec)` (1 trong 3 repeats ngẫu nhiên, 108 epoch) → `fitness = validation_accuracy` của lần bốc đó.
5. Selection: tournament (k=3), `random.sample`, hai cha mẹ phải khác object.
6. Crossover: `vanilla_crossover` (1 điểm cắt trên 21 bit, retry ≤1000 tới khi cả 2 con hợp lệ; ops cắt riêng).
7. Mutation: `vanilla_mutation` (flip bit p=0.05, retry tới hợp lệ; op đổi p=0.05).
8. Evaluate con → `nxt` (elite 1 + 4 con) → `pop.record(gen)`.

## 2. D1 = `v3_dedup:k=1,m=6` (XÁC NHẬN)
Code: `v3_runner.run_cell_v3` → `v3_ops.dedup_operators` → `evolve_with` + `make_dedup_screen`.
- **m = số lần gọi crossover cho mỗi cặp cha mẹ (slot)**. Mỗi lần cho 2 con, mỗi con qua mutation riêng ⇒ pool = 2m = **12 con** (ít hơn nếu crossover trả `None`; nếu pool < 2 thì chọn lại cha mẹ).
- **k = trần số lần một kiến trúc (theo hash) được evaluate**, đếm cả giai đoạn chung (`ArchCounter` khởi tạo bằng `common_counts`). k=1 ⇒ chỉ nhận kiến trúc **chưa từng được evaluate**.
- Screen: duyệt pool theo thứ tự sinh, nhận 2 con đầu tiên có `counts[h] + virt[h] < k` (virt chặn trùng trong cùng cặp). Không dùng fitness hay surrogate.
- **Fallback**: nếu < 2 con đủ điều kiện, lấp bằng con ít được evaluate nhất (tie: thứ tự pool) và đếm `fallback`. Khi đó D1 **có** re-evaluate ⇒ unique < 76. Không có điều kiện dừng riêng; ngân sách luôn 4 evals/gen.
- Duplicate bị loại ở **giai đoạn chọn ứng viên, trước khi evaluate**. Đây không phải cache: không có kết quả nào được lưu hay tái sử dụng.
- Chi phí ẩn: D1 gọi crossover+mutation ~6× và hash ~12×/slot (tốn CPU, không tốn benchmark call).

## 3. Cache / duplicate detection hiện có (XÁC NHẬN)
- **Không có cache kết quả.** `CountingEvaluator` chỉ đếm; `ArchCounter` chỉ đếm theo hash; `diag_runner.Recorder` chỉ ghi `seen_before` (log, không tái dùng).
- Original Vanilla: duplicate bị evaluate lại và **bốc lại noise** (mỗi query là 1 draw mới trong 3 repeats).
- ⇒ V4 phải **viết mới** `CachedEvaluator` (không sửa V3).

## 4. Noise và RNG (XÁC NHẬN từ `nasbench/api.py`)
- `query()` dùng `random.randint(0, num_repeats-1)` của **RNG toàn cục**, lấy **có hoàn lại** (hai lần query có thể ra cùng repeat).
- `NASBench.__init__` gọi `random.seed(seed)` (seed=None ⇒ reseed ngẫu nhiên lúc load); V3 gọi `set_seed` sau đó nên không ảnh hưởng.
- Hệ quả: (a) Original Vanilla hưởng lợi từ re-sampling (best-so-far là max của nhiều draw nhiễu); Cached Vanilla thì không. Chênh lệch Original–Cached = (mất re-sampling) + (khác quỹ đạo), không chỉ "tiết kiệm compute". (b) Cache hit không gọi `randint` ⇒ dòng RNG của các nhánh lệch nhau. "Paired" thực chất = cùng common population + cùng branch seed, **không** cùng quỹ đạo (V3 cũng vậy).
- Với V4.2: re-query là draw có hoàn lại, **không** đảm bảo "independent repetitions"; muốn 3 repeat riêng biệt phải dùng `get_metrics_from_spec` (đường ground-truth mà test V3 cấm trong search). Cần quyết định thiết kế.

## 5. Canonical hash (XÁC NHẬN, còn 1 điều kiện)
- `hash_spec` bất biến isomorphism; `generate_graphs.py` ghi đã kiểm chứng không có false-positive tới 7 đỉnh/9 cạnh; test `test_counterexample_bipartite` chỉ ra giới hạn ở đồ thị 10 đỉnh (ngoài phạm vi).
- `descriptor`/`arch_key` trả `"invalid:…"` nếu spec invalid, nhưng `valid_architecture` đảm bảo input→output nên thực tế không xảy ra khi evaluate.
- `edge_limit=9` kiểm trên ma trận thô (trước prune) ⇒ chặt hơn NASBench gốc. Giữ nguyên, ghi vào preregistration.
- Genome 21 bit cho phép bit 1 (node 1 cô lập) và node chết ⇒ nhiều genome → cùng hash. Đây là nguồn duplicate chính của Vanilla.

## 6. Nguồn duplicate trong Vanilla (suy luận từ code, cần đo)
- Xác suất cả 21 bit và 5 op không đổi sau mutation ≈ 0.95^26 ≈ 26%; cộng crossover giữa cha mẹ giống nhau trong quần thể 5 cá thể hội tụ ⇒ tỉ lệ duplicate cao. Đây là giả thuyết, V4.1 sẽ đo trực tiếp (duplicate proposals).

## 7. Điểm rủi ro cho thiết kế V4.1
| # | Vấn đề | Xử lý đề xuất |
|---|---|---|
| R1 | Matched unique budget với D1: D1 có fallback nên unique thực tế ≤ 76 | Cần quyết định: ngân sách cố định N unique, hay lấy theo unique thực tế của D1 từng seed |
| R2 | Cached Vanilla có thể kẹt (quần thể hội tụ, không sinh được kiến trúc mới) | Cần proposal limit + điều kiện dừng đã preregister, ghi `termination_reason` |
| R3 | Primary metric nhiễu (1 draw) | Cần chốt: validation của draw đầu tiên (đúng thông tin GA thấy) hay mean 3 repeats (oracle, chỉ để báo cáo) |
| R4 | V3 không log từng proposal (chỉ `pool_total/pool_unique` gộp và các candidate được evaluate) | V4 phải thêm hook ghi mọi proposal (cả 12 con của D1) |
| R5 | `vanilla_mutation` khi hết 1000 retry gán `new_code = pre_code` (list) | Cực hiếm; V4 bắt và log, không sửa V3 |
| R6 | Seed `ss:<entropy>:<n>` đã dùng ở V3 không nằm trong registry của code | Cần người dùng liệt kê để kiểm tra không trùng seed V4 |
| R7 | Hash sha256 của `selfmade/nb101.py`, `nbcore.py` phải khớp `BASELINE_SHA` | Người dùng chạy `python -m unittest tests.test_guided_v2.TestBaselineUntouched` |

## 8. Chưa thể kiểm chứng (thiếu dữ liệu)
- Các số V3 trích trong master prompt: winner's curse +0.0027, selection loss 0.00136, 96.4% pruned, 2.4/5 node active, Spearman 0.633, AUC 0.573, false veto 0.275, kết quả D1 vs vanilla.
- Phiên bản môi trường thật và tfrecord (`only108` hay `full`).
