# Gate01 / R0-related closeout (Clean Final Pass)

Date: 2026-12-17 (updated after post-audit NB201 scaling fix and deterministic 9-task regeneration)

## Closeout status

Gate01 scoring is complete, clean, and post-checked across all nine task cells, with three separately reported cohorts (`N_union_H`, `H_only`, `ALL`). Gate01 is an offline external-prior replay related to review option R0. It is **not an execution of the exact R0 proposal in `V4_BUNDLE_V2_REVIEW_AND_DIRECTION.md`**: the review's R0 proposal specifies within-pool quantile ranking/veto on V4.1/V4.3 pools, tuning on V4.1 and evaluation on V4.3; this Gate01 run uses task-specific D1 pools, task-specific RFs, global OOF q30 veto cutoffs, and the locked F/N/H split. Keep this distinction in future citations and summaries.

## Post-audit fixes applied before final packaging (2026-12-17)

1. **NB201 `<= 1.0%` scaling bug fixed:** `v4/tools/gate01_prepare_features.py` now divides NB201 percent accuracy unconditionally by `100.0` (`_nb201_pct_to_frac`). The four affected NB201 archives (`cifar100_12`, `cifar100_200`, `imagenet16_120_12`, `imagenet16_120_200`) were repaired trial-by-trial and independently verified against `eda_results/nb201_full_accuracy_by_arch.csv` to float32 precision (`max_abs_err <= 2.98e-8`, `0` disconnected finalists/selected_final). See `v4_runs/gate01/nb201_feature_repair_audit.json`.
2. **Pool generation & scoring consistency fixes:** `gate01_generate_pools.py` now uses strict interior NB201 crossover (`1..5`), deterministic per-seed NB101 seeding (`random.seed(seed)`), cached `raw` array lookup, and updated manifest metadata. `gate01_run_all.py` passes `--config` + `--task` in single-benchmark compare mode so output paths and `fit_sample_fraction: 0.25` stay identical across all CLI modes. `gate01_compare.py` additionally reports `recoverable_call_share_in_cohort` alongside the locked `recoverable_call_share` (`/68`).
3. **Directory hygiene, unit tests & V4 frozen checks:** Stale exploratory root files and legacy `comparison/` folders were removed from all 9 task directories; Gate01/V4.5 unit tests pass **8/8**; all 48 Gate 0 closeout artifacts pass content verification (`42` byte-exact, `6` Windows CRLF-only, `0` content diffs) with `P1/P4/P5/NO-GO` invariants intact; all 31 markdown docs pass UTF-8 validation.

## Final clean Gate01 result

All nine task-specific `N_union_H` cohorts pass the predeclared minimum coverage (`1,038–2,679` qualifying pools ≥ 100). Recoverable-call share is **`0.5%–2.5%`** under the locked `call_cap = 68` denominator (and **`0.8%–3.5%`** under cohort-call denominator) — well below the Gate 0 10% NO-GO reference in every task. Within-pool SAFI Spearman (`0.391–0.618`) exceeds 0.30 in every task, but **raw-feature RF beats structural SAFI on both Spearman (`0.617–0.711`) and AUC (`0.869–0.951`) in all 9/9 tasks**. Zero elite finalist false-vetoes were observed (`0/4,790`), which is not proof of zero population risk. `H_only` (`1–12` pools) has insufficient coverage in all nine tasks and is descriptive only; `ALL` includes fit/tune overlap and is descriptive only.

Therefore the Gate01 result is **NO-GO for adopting the tested global-q30 SAFI screen with D1 based on recoverable-call utility**. This confirms and closes the V4/Gate 0/Gate01 line of inquiry.

## Artifact map

- `docs/GATE01_PROTOCOL_LOCK.md`: locked Gate01 protocol.
- `docs/GATE01_RESULTS_FINAL.md`: clean verified 9-task summary and interpretation.
- `docs/HANDOFF_GATE01_R0.md`: full V4–Gate01 handoff and post-audit record.
- `v4/configs/gate01.yaml`: task matrix, split, model, thresholds, seeds.
- `v4/tools/gate01_*.py`, `v4/src/v4_5/nb201_features.py`, `v4/tests/test_gate01_*.py`, `v4/tests/test_v45_nb201_features.py`: audited code and tests (8/8 PASS).
- `v4_runs/gate01/`: clean 9-task archives, deterministic pools, 3-cohort outputs, `nb201_feature_repair_audit.json`, and `gate01_postcheck_audit.json`.
- `zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip` (+ `.manifest.json`, `.sha256.txt`): clean SHA-256 verified V4/Gate01 closeout package.
