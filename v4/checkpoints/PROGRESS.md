# PROGRESS (cập nhật 2026-12-09)

## Trạng thái
| Phase | Trạng thái |
|---|---|
| 0 Audit V3 | XONG (`reports/01`, `02`) |
| 1 Preregistration V4.1 | **FROZEN 2026-11-19** (`reports/03`, `04`, `configs/v4_1.yaml`) |
| 2 V4.1 chạy xác nhận | **XONG**: 225/225 cell (75 seed x 3 nhánh), 0 lỗi, 0 integrity flag |
| 2 V4.1 báo cáo | `reports/v4_1_report.md` (viết từ decision.json, paired_stats.csv, summary_by_arm.csv, per_seed.csv, 4 hình) |
| V4.1 oracle (report-only) | XONG 2026-11-23 (375 cell); tóm tắt ở `v4_1_report.md` mục 10 |
| V4.2 dev | **XONG 2026-12-08**: 15/15 seed; khớp toàn bộ số tham chiếu (06, mục 9); artifacts `v4_runs/v4_2/dev15_recheck_20261208/` và `_results/` |
| V4.2 prereg/config | **FROZEN 2026-12-08**: config `1.0-frozen`; hashes tại `checkpoints/FROZEN_HASHES_V4_2.txt` |
| V4.2 confirmatory | **XONG 2026-12-08**: 75/75 seed, không lỗi/integrity flag; `v4_runs/v4_2/confirmatory/` và `confirmatory_results/` |
| V4.2 report | **XONG**: `reports/v4_2_report.md`; B_distinct−C và B_requery−C đều B_better theo tiêu chí preregister |
| V4.2 post-hoc audit | **XONG 2026-12-09**: C_mean exploratory, 75/75 common_hash replay khớp; read-only run verifier PASS |
| V4.3 design/prereg | **FROZEN v1.1 2026-12-09**: `reports/07_v4_3_preregistration.md`, `configs/v4_3.yaml`, `checkpoints/FROZEN_HASHES_V4_3.txt`; n=180 confirmatory sau A-5 feasibility amendment |
| V4.3 code/dev | implementation + canonical/isomorphism tests xong; dev 30/30 verifier PASS; confirmatory 180/180, verifier PASS 540/540; primary efficiency canonical_mut−raw_d1 −0,028282 (CI95 [−0,034926, −0,021923], Holm p 1,75e−12), quality −0,000339 (CI95 [−0,000745, +0,000062], Holm p 0,1549); efficiency và quality NI gate đều không đạt; báo cáo `reports/v4_3_report.md` |
| V4.4 SAFI | FROZEN v1.0; real data 423,624 unique hashes, feature/split verifier PASS; analysis complete, selected structural RF holdout AUC 0.9652 [0.9632,0.9671], false-veto 0/4,290; both gates PASS; `reports/v4_4_report.md`; reporting gap: bootstrap CIs not emitted for every model |

## Kết quả chính V4.1 (xác nhận, n=75)
- H-C1 (76 unique): D1 - Cached = -0.00004, CI [-0.00057, +0.00049], Holm p 0.94 -> equivalent (biên +/-0.001).
- H-C2 (76 calls): D1 - Cached = +0.00347, CI [+0.00282, +0.00409], Holm p 3.7e-11 -> D1_better.
- Lưu ý A20: Condition 1 không đồng bộ số generation/proposal (Cached ~219 gen, D1 ~23).

## Nguồn gốc
- Manifest xác nhận đã đối chiếu: config_sha256 = hash đóng băng, 75 seed, trần, records_sha256, môi trường khớp. 14 file đóng băng nguyên vẹn.
- Lần chạy xác nhận đã chạy lại 1 lần (xóa nhầm thư mục kết quả); xem `reports/AMENDMENTS.md` A-1. Đã đối chiếu: `decision.json` và `paired_stats.csv` của lần 2 trùng từng byte với lần 1.

## Đóng băng V4.1 (2026-11-19)
Config: `version: 1.0-frozen`, n = 75 (`ss:20261116:75`), trần cached_vanilla 3000 generation / 12000 proposal, D1 100 generation, mục tiêu 76 unique mới, tfrecord `nasbench_only108` sha256 `4c39c393...5f4fd1`.
Các file dưới đây KHÔNG được sửa. Bản gốc của bảng này nằm ở `checkpoints/FROZEN_HASHES.txt`; kiểm tra bằng `python v4/tools/verify_frozen.py`.

| File | sha256 |
|---|---|
| `configs/v4_1.yaml` | `ef92ea2e85773b1c8d21b010cf28db9b814d40bec07d7ada6d64ce319a2aeb4d` |
| `reports/03_preregistration.md` | `27352e2767dc7ce4b97d44aef339e27e568b624f51614dde7e496492579b582b` |
| `reports/04_protocol_ambiguities.md` | `5d2a80d0cd931f1eee49c5ce11b5f22133d5d2941d4e4c173e69f53bf7f2e29b` |
| `reports/01_v3_audit.md` | `2c34f373eda68b767de5dc9a222ba346b492613be794aa42b7e28761076f626e` |
| `reports/02_codebase_map.md` | `f4e3861d3c5646f32ad4a0a2ebba349c0d5c300cffd883e463328c7e361b9143` |
| `src/v4_1/runner.py` | `9c8a2127f358a49c6c9ac4a0351649f17c3e284fe199c5792385d1174dc1f2a8` |
| `src/v4_1/analyze.py` | `377b5d216ea7408176a75ca299bf065e4c9f631e51f2b79f04cf591622ef6cdd` |
| `src/common/canon.py` | `9ad413dd1189465b658e4bfd3a6bd4b08c0c368710e752a0adccbf1830b33771` |
| `src/common/jsonl.py` | `ce010163a8e05cd088e124f00fc8208a96848adb9bb42dfe6c2b8877ddbae390` |
| `src/common/metrics.py` | `5878e8a02e8e69ff47f326c9cc7da405caedcae8d44a42bd4cab6015601681e9` |
| `src/common/proposals.py` | `603dad34f6aa719e56ac98cacd64b5a741fffe2c509aa324768b4c230b75d21f` |
| `src/common/protocol.py` | `e69cd7df6b2f2dab688e446257845ec2e3d3addfbb5fb598fee6fed1369b2227` |
| `src/common/stats.py` | `c510d7c83a4730c31dca9c7cddef94dd520548515dee6fa2d55a8bea4476babc` |
| `src/common/tracking.py` | `5b9a048886025f56d4da46fe5dd274ed52d310f3ee2281ac01a5391167d743d9` |

## Quy tắc
- Không sửa file đóng băng; không thêm/bớt seed; lỗi hạ tầng chỉ chạy lại một lần cùng cấu hình; mọi bất thường ghi vào Amendments (03).
- File mới của V4 chỉ được THÊM; giao hàng mới không được ghi đè file đóng băng (xem `CHANGES.md`).



## Gate 0 (cập nhật 2026-12-11)
- **XONG — NO-GO cho SAFI hard-veto trong GA đã thử:** đã replay 255 stream V4.1/V4.3 D1, 17.340 call search được ghi nhận, 121.380 proposal rows, 8.383/8.383 hash phủ 100%; tái dựng lựa chọn D1 khớp toàn bộ log và mô hình/cutoff V4.4 khớp trong sai số preregister.
- V4.3: within-pool Spearman 0,678 (đạt ngưỡng GO), false veto elite finalist 0/720 (đạt), nhưng recoverable-call share 0,261%, CI bootstrap 95% [0,139%, 0,425%] (dưới NO-GO 10%). Vì vậy overall NO-GO theo quy tắc preregister.
- Đây là replay hậu kiểm bằng external offline prior, không phải causal experiment. Online-only replay dừng theo điều kiện NO-GO đã đóng băng; không được diễn giải là đã pass hoặc đã được đánh giá.
- Báo cáo `v4/reports/gate0_report.md`; prereg `v4/reports/09_gate0_preregistration.md`; raw score artifacts `v4_runs/gate0/`.



## 2026-12-13 - Gate 0 post-hoc audit progress

- P1 overlap audit completed: 121,380 score rows = 104,040 pool candidate rows + 17,340 selected-call audit rows; 8,670 pools. Row-unit corrections and prior outputs are preserved in the audit folder.
- P2 three-tier sensitivity completed. The ALL tier reproduces Gate 0 summaries and counts. N union H is the cleanest available sensitivity; strict H-only has 1 eligible Spearman pool in V4.3 and 0 in V4.1, so ranking performance is not estimable with useful coverage.
- P3 verifier passed the artifact and integrity checks. Current-source replay completed 255/255 streams; proposal structure and D1 choices match, maximum score difference is 3.34e-16, and Gate 0 summary estimates/CIs match exactly. Historical scorer source SHA remains unavailable; this provenance limit is documented.
- P4 completed: 20 V4.4 model/feature/task groups and 10 paired raw-minus-structural groups, n=42,274, B=2,000, seed 0. Point estimates match `analysis.json` within 1e-10; all intervals finite and have 2,000 valid replicates.
- P5 completed on 164 paired seeds after removing the same 16 prefix-flag seeds from both arms. Efficiency contrast = -0.02908 [-0.03597, -0.02239], Holm p=9.97e-12; quality = -0.000476 [-0.000892, -0.000049], Holm p=0.0459. The post-hoc sensitivity does not establish efficiency improvement or quality non-inferiority; registered 180-seed conclusion is unchanged.
- P6 report/handoff synchronization and P7 closeout are complete. Index: `v4_runs/gate0/audit/final_artifact_index.json`; verifier PASS. No new NAS-Bench calls, model refit, or cutoff changes were made.

## 2026-12-13 - V4 dossier closeout P6-P7

- P6 synchronized the final report, Gate 0 report, V4.3/V4.4 reports, handoff, and append-only Amendment A-6. Current decision remains Gate 0 NO-GO.
- P7 generated an initial SHA-256 index for 42 V4/Gate 0 artifacts. This 2026-12-13 count is a historical snapshot; the review follow-up index now includes 48 artifacts.
- Known legacy V3 baseline-hash expectations are documented; no legacy code/test or frozen V4 artifact was changed. Historical Gate 0 scorer byte-level provenance remains unverified.
- Git status reviewed. No files staged and no commit/tag created because unrelated modified/deleted/untracked workspace items remain.

## Initial closeout snapshot — 2026-12-13

Reviewed E1–E8/N1–N6 in `docs/V4_CLOSEOUT_ASSESSMENT_AND_BUNDLE.md`. Corrected consolidated/final report; P5 remains post-hoc and does not establish non-inferiority. Read-only verifiers passed. At that point the full test suite had not been rerun. No commit/tag was created; a ZIP snapshot was prepared. R0 remains optional and requires a separately frozen protocol; no new NAS-Bench calls or model refit.


## Review follow-up — 2026-12-15

- Corrected P5 interpretation: the flag is derived from the longer raw D1 branch after the 68-call analysis prefix. P5 is a selected post-hoc subset, not a neutral sensitivity; the registered 180-pair estimate remains primary.
- Recomputed descriptive call-level Gate 0 diagnostics; the frozen NO-GO and cutoff remain unchanged. Details: `v4_runs/gate0/audit/call_level_posthoc_diagnostics.json`.
- Recreated corrupted Vietnamese files as UTF-8; updated reports and amendment A-8.
- V4 unit tests: 64/64 pass when each of 9 test modules is discovered in a separate process.
- V4.2, V4.3, V4.4 frozen/run verifiers and Gate 0 verifier pass. The V4.3 doc ledger was updated for the post-hoc amendment only; old/new hashes are recorded in `docs/V4_3_FROZEN_DOC_HASH_AMENDMENT.md`.
- No NAS-Bench calls, model refit, cutoff change, or change to Gate 0 NO-GO. R0 remains optional and requires separate preregistration.
