# Gate01 SAFI + D1 protocol lock

Status: locked for the next Gate01 scoring pass. The preceding Gate01 outputs are exploratory and are not confirmatory because they were inspected before this lock.

## Scope

- Fit an independent SAFI structural Random Forest for each benchmark, dataset, and budget.
- Keep raw-feature Random Forest as baseline.
- Use validation labels only; never use test labels.
- Run 180 seeds per task with at most 68 D1 calls per seed.
- NB101: CIFAR-10 validation at 4, 12, 36, and 108 epochs.
- NB201: only tasks with validation labels in the official archive: CIFAR-10-valid/12, CIFAR-100/12 and /200, ImageNet16-120/12 and /200. CIFAR-10/200 is excluded.

## Split and cohorts

The existing 10-way hash bucket remains `SHA256(canonical_hash)[:8] mod 10`.

- Bucket 8 is tune; bucket 9 is the independent holdout H.
- From buckets 0–7, select a deterministic 25% fit sample: `SHA256("gate01_fit_v2|" + canonical_hash)[:8] mod 4 == 0`. This is fit set F.
- The remaining hashes in buckets 0–7 form N (non-fit, non-tune, non-holdout).
- Primary ranking and recoverable-call cohort is N∪H. Report H-only separately as the strict holdout sensitivity. Report ALL only as a descriptive reference.
- Report cohort counts, eligible-pool coverage and excluded rows for every cohort. Do not claim a cohort metric when fewer than 100 pools have at least four unique eligible members; mark it `insufficient coverage`.

The analysis writes separate outputs under each task's `N_union_H`, `H_only`, and `ALL` directories (`v4_runs/gate01/<task>/{N_union_H,H_only,ALL}/`). Models and cutoffs are fit once per task using F and reused across cohorts.

This split intentionally changes Gate01 relative to the prior draft/current exploratory run: Gate0's fit/tune/holdout implementation is not reproduced exactly. The smaller fit sample creates a non-fit pool cohort N so N∪H can be evaluated while keeping a hash-disjoint tune bucket and holdout bucket. Report this difference in every summary and do not compare Gate01 N∪H values as if they were directly identical to Gate0 metrics.

## Model and decision rules

- RF: 200 trees, max depth 12, minimum leaf 5, random seed 0.
- Elite threshold: training-target q90 on F.
- Veto cutoff: q30 of five-fold out-of-fold positive-class probabilities on F.
- Bootstrap: 2,000 seed-level resamples, seed 0.
- Preserve Gate0 reference thresholds per task: recoverable GO ≥15%, NO-GO <10%; Spearman GO ≥0.30, NO-GO <0.15; elite finalist false-veto GO ≤2%, NO-GO >2%. Between thresholds is inconclusive. Point estimates drive the registered rule; intervals and coverage are reported alongside them.
- No pooling across tasks and no causal claim: this is external-prior replay, not an online SAFI intervention.

## Required artifacts and gates

Before scoring, verify feature hashes, validation-only targets, repeat counts, exact task identity, 180 seeds, 68-call cap, D1 first-unseen logs, cohort membership, and feature/pool SHA256. Fit/cutoff definitions and source/config hashes must be stored in each task manifest. Scoring stops if any check fails. No new benchmark extraction is expected; the existing feature archives and pool logs are inputs, subject to audit.
