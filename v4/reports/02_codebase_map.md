# 02 – Codebase Map (Phase 0)

Ghi chú: `selfmade/nb101.py`, `selfmade/nbcore.py` trùng nội dung với bản `nb101.py`, `nbcore.py` ở gốc project (cần xác nhận bằng sha256). V4 chỉ import, **không sửa** các file này.

| Module (path) | Class/hàm chính | Vai trò | Tái sử dụng cho V4 | Cần mở rộng / lưu ý |
|---|---|---|---|---|
| `selfmade/nb101.py` | `GenomeNB101`, `NASBench101Space`, `NASBench101Evaluator`, `valid_architecture`, `string_to_matrix`, `rebuild_code`, `set_seed` | Genome 21 bit + 5 op, validity, vanilla crossover/mutation, evaluator | Toàn bộ (Original Vanilla = đúng code này) | `vanilla_mutation` fallback trả list; `edge_limit` kiểm trên ma trận thô |
| `selfmade/nbcore.py` | `Population` (`initialize`, `evolve`, `selection`, `elitism`, `record`, `copy`), `FeatureImportance`, `Guidance` | GA loop, ghi `data`/`best_history` | `Population`, `selection`, `elitism`, `record` | `evolve` cần `NullLogger`; default elite=2/tournament=4 ≠ protocol, phải truyền tường minh; `record` ghi lặp elite mỗi generation |
| `selfmade/abstract.py` | `Genome`, `SearchSpace`, `Evaluator` | Interface | Có | — |
| `addons/null_logger.py` | `NullLogger` | Né bug logger=None | Có | — |
| `addons/exp_runner.py` | `build_common`, `run_cell`, `CountingEvaluator`, `seed_list`, `branch_seed`, `common_hash`, `atomic_write_json`, `cmd_run` | Runner checkpoint theo (arm, seed); common population + branch seed | Mẫu checkpoint/resume, pairing, seed sets | Hằng số POP_SIZE=5, TOTAL_GENS=20, WARMUP=1, POP_KW hardcode ⇒ V4 đưa vào YAML |
| `addons/guided_v2.py` | `evolve_with`, `Operators`, `vanilla_operators`, `pop_diversity`, `n_unique`, `count_validity` | Vòng evolve tổng quát (bit-identical với `Population.evolve` khi dùng vanilla ops) | **Lõi để dựng cả 3 nhánh** | Chỉ có `immigrant/screen` hook; không có hook proposal logging |
| `addons/v3_ops.py` | `arch_key`, `ArchCounter`, `common_counts`, `make_dedup_screen`, `dedup_operators`, `descriptor` | **D1** và hash canonical | `arch_key`, `make_dedup_screen` (D1 giữ nguyên) | `ArchCounter` chỉ đếm, không cache kết quả |
| `addons/v3_runner.py` | `parse_arm`, `run_cell_v3`, `V3Arm`, `parametric_seeds`, `known_seed_sets` | Chạy arm V3; seed `ss:entropy:n` chống trùng | Mẫu dispatch + seed registry | V4 có runner riêng để không đổi V3 |
| `addons/diag_runner.py` | `Recorder`, `LoggingEvaluator`, `arch_hash`, monkeypatch `install` | Log từng evaluation (code, ops, val, test, hash, seen_before) | Schema log | Không log proposal bị loại; cơ chế monkeypatch → V4 dùng wrapper tường minh |
| `addons/v3_report.py` | `cell_table`, `_oracle` | Offline oracle (mean 3 repeats) – duy nhất được đọc ground truth | Dùng để báo cáo, không dùng trong search | Giữ cách ly (test `test_ground_truth_never_reaches_the_search`) |
| `addons/exp_stats.py` | `paired_stats`, `holm`, `load_cells`, `compare` | Bootstrap CI, Wilcoxon, sign test, d_z, Holm | Tái dùng cho V4.1 | Cần thêm báo cáo theo unique-budget |
| `addons/v3_decide.py`, `v3_decide_variants.py` | `integrity`, quy tắc quyết định | Quy tắc preregister V3 | Mẫu cho V4 | V4 có quy tắc riêng |
| `addons/synthetic_eval.py` | `SyntheticNB101Evaluator` | Evaluator giả (dùng `random` toàn cục như thật) | Chỉ cho smoke/unit test | Không dùng làm kết quả |
| `addons/v3_struct.py` | `struct_features` | 19 feature theo pruned structure | V4.4 | — |
| `tests/test_guided_v2.py`, `tests/test_v3.py`, `tests/_env.py` | unittest | Kiểm tra baseline hash, tính tái lập, ngân sách 76, cách ly ground truth | Chạy làm regression trước V4 | `test_v3` cần nasbench thật (hash_spec) |
| `nasbench/api.py`, `lib/model_spec.py`, `lib/graph_util.py` | `NASBench.query`, `ModelSpec`, `hash_module` | Benchmark API, pruning, WL hash | Có | `query` dùng `random` toàn cục, có hoàn lại |
| `selfmade/genome.py`, `fi.py`, `imp_test.py`, `van_test.py`, `nb201.py` | — | Pipeline V1 cũ (code dạng bảng) và NB201 dở dang | Không | Lỗi (vd. `nb201.py` dùng `api`/`self.nasbench` chưa định nghĩa) – ngoài phạm vi |
| `viewer.py`, `viewer2cp1.py`, `evallog.py`, `evolution_trace.json` | Streamlit viewer, `EvolutionLogger` | Trực quan hóa | Không | — |

## Kế hoạch tái sử dụng V4.1
- **Original Vanilla**: `gv.evolve_with(pop, gv.vanilla_operators(pop))` (tương đương `Population.evolve`, đã có test bit-identical).
- **Cached Vanilla**: cùng operators nhưng evaluator = `CachedEvaluator(arch_key)` mới; log hit/miss/proposal.
- **D1**: `v3_ops.dedup_operators(pop, space, counter, k=1, m=6, stats)` nguyên trạng.
- **Hạ tầng**: tái dùng `build_common`, `branch_seed`, `atomic_write_json`, `exp_stats.paired_stats/holm`.
