# Gate01 / R0-related closeout

Date: 2026-12-16

## Closeout status

Gate01 scoring is complete for nine task cells, with three separately reported cohorts (N∪H, H-only, ALL). Gate01 is an offline external-prior replay related to review option R0. It is **not an execution of the exact R0 proposal in `V4_BUNDLE_V2_REVIEW_AND_DIRECTION.md`**: the review's R0 proposal specifies within-pool quantile ranking/veto on V4.1/V4.3 pools, tuning on V4.1 and evaluation on V4.3; this Gate01 run uses newly generated task-specific D1 pools, task-specific RFs and the locked F/N/H split. Keep this distinction in future citations and summaries.

## Final Gate01 result

The nine task-specific N∪H cohorts all pass the predeclared minimum coverage (at least 100 qualifying pools). Recoverable-call share is below the Gate0 10% NO-GO reference in every task. Within-pool Spearman exceeds the 0.30 reference in every task, but raw-feature RF is higher in each task. No elite finalist false-veto was observed; the zero point estimates are not proof of zero population risk. H-only has fewer than 100 qualifying pools in all nine tasks and is descriptive only. ALL is descriptive because it includes fit/tune overlap.

Therefore the Gate01 result is **NO-GO for adopting the tested SAFI screen with D1 based on recoverable-call utility**. This does not alter the original Gate0 decision. It does not test a live SAFI intervention or establish causal GA improvement.

## Method difference from Gate0 and R0 proposal

Gate01 fits each task model on a deterministic 25% sample of hash buckets 0–7 (F), uses bucket 8 for tune, and bucket 9 for H; the remainder of buckets 0–7 is N. N∪H is the primary cohort, H-only the strict sensitivity, and ALL a descriptive reference. This differs from Gate0's split-specific replay and the review's proposed V4.1-tune/V4.3-test R0 design. Metrics are task-specific; thresholds are Gate0 reference values, not evidence of exact replication.

No new NAS-Bench calls were used for scoring. Existing feature archives and D1 pool logs were reused. NB201 12-epoch CIFAR-100 and ImageNet16-120 contain one validation trial per architecture, so trial variance cannot be estimated for those task labels.

## Artifact map

- `docs/GATE01_PROTOCOL_LOCK.md`: locked Gate01 protocol.
- `docs/GATE01_RESULTS_FINAL.md`: task-level summary and interpretation.
- `v4/configs/gate01.yaml`: task matrix, split, model, thresholds, seeds.
- `v4/tools/gate01_prepare_features.py`, `gate01_generate_pools.py`, `gate01_compare.py`, `gate01_run_all.py`: preparation, D1 pool generation, scoring, launcher.
- `v4/src/v4_5/nb201_features.py`: NB201 feature adapter.
- `v4_runs/gate01/<task>/`: input archives/logs/manifests and all cohort reports/models.

No additional compute or manual data upload is required to reproduce scoring from the bundled feature archives and pool logs. Re-extracting NB201 from the original `.pth` would require the high-RAM runtime used for preparation, but is not part of this closeout.
