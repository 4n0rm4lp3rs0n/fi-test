# 08 — V4.4 SAFI preregistration (FROZEN v1.0)

Status: **FROZEN v1.0, 2026-12-09**. Final config/source hashes are recorded in `v4/checkpoints/FROZEN_HASHES_V4_4.txt`. The holdout benchmark has not been inspected. This is an offline predictive and explanatory analysis. SAFI will not enter the V4.1–V4.3 search loops, and an offline gate pass will only motivate a separately preregistered GA experiment.

## Question and benchmark

On NAS-Bench-101 only108, do the 19 structural features in `addons/v3_struct.struct_features` predict architecture-level mean validation accuracy or identify high-quality architectures more reliably than the raw 21 edge bits plus five operation genes?

The dataset has one row per unique NASBench module hash. The three stored epoch-108 validation repetitions are averaged to form the offline target. All three repetitions stay attached to the same architecture row, so no architecture or repetition can cross a split. Test accuracy is excluded from table construction, model selection, and all gates.

## Frozen feature sets

- Raw: 21 binary adjacency bits, in `nb101.flatten_code` order; five operation-category fields, one-hot encoded within the training fold.
- SAFI: exactly the 19 values from `addons/v3_struct.struct_features`, with their existing names/order. Feature construction is label-free. Both sets use the same architecture hashes, rows, splits, models, labels, and evaluation code.

The dataset's stored genome is the single raw representative supplied by NASBench for its module hash. The analysis makes no claim about all possible isomorphic raw genomes.

## Targets and split

1. Regression target: mean `final_validation_accuracy` across the three epoch-108 repetitions.
2. High-quality target: `mean validation >= 90th percentile of training-split means`. Compute the threshold from the train partition only and apply that fixed threshold to tune and holdout rows. This is a high-quality-region proxy; it is not a claim about beating an online GA's current best.
3. Assign architecture hashes deterministically: SHA-256 of the NASBench hash, modulo 10; buckets 0–7 train, 8 tune, 9 final holdout. No row is moved after outcomes are inspected. Grouping is by module hash before any resampling.
4. Use a deterministic stratified-by-target-decile sample of at most 100,000 train architectures for computationally bounded model fitting; tuning and holdout use all rows in their partitions. Record sampled hashes. If train has at most 100,000 rows, use all of it.

## Models

Run each model on both feature sets with fixed parameters and the same splits:

- Additive Ridge regression and logistic regression baseline.
- Random Forest (200 trees, max depth 12, minimum leaf 5).
- Gradient Boosting (200 estimators, learning rate 0.05, max depth 2 or 3).
- Sparse interaction model: L1 logistic regression / Lasso over a fixed, limited interaction list: active operation indicators × edges into output; direct input-output skip × alternative-path indicator; and adjacent edge pairs. Do not form all pairwise products.

Use the tune partition only for selecting the model family used by the SAFI acceptance gate. Report every model on tune and holdout; do not tune on holdout.

## Primary predictive metrics and acceptance gates

- Report heldout Spearman correlation and RMSE for regression, and ROC AUC plus average precision for high-quality classification, each with 95% architecture-bootstrap intervals (2,000 resamples, seed 0).
- The SAFI acceptance gate uses the selected structure-feature classifier's holdout ROC AUC point estimate, which must be **at least 0.60**.
- Emulate a conservative D3-style veto threshold using five-fold stratified out-of-fold predictions inside train: veto scores below the 30th percentile of train OOF scores. Freeze this score cutoff before scoring tune/holdout.
- False-veto rate is the fraction of true high-quality architectures in the evaluated partition whose predicted score falls below that frozen cutoff (false-negative rate among high-quality architectures). The holdout point estimate must be **at most 0.20**. Also report the share of vetoed architectures that are high quality, but do not use it for the gate.
- Both gates must pass on the untouched holdout for the offline model to be eligible for a new, separately preregistered GA integration study. They do not establish that a GA improves.

The V3 AUC 0.573 and reported false-veto 0.275 are context only; they are not directly comparable until their exact labels/splits/false-veto denominator are recovered.

## Importance and conditional effects

For the structure-feature model selected on tune, report heldout grouped permutation importance over three prespecified blocks covering all 19 features (active nodes/operations, graph size/depth, input/output connectivity), drop-group refits on the training sample, and a limited interaction analysis from the preregistered list. Report rank stability over 200 architecture-bootstrap resamples of the heldout set. Describe direction only when the resampled interval supports it. Importance results are explanatory; they do not change the gate or select a GA operator.

## Integrity and artifacts

Write the dataset checksum, feature-code checksum, Python/dependency versions, split hash assignments, train sample hashes, target thresholds, model parameters, fitted predictions, per-architecture outcomes, and analysis code hash. A leakage audit must confirm disjoint hash partitions and that the feature builder never reads labels. Store artifacts under `v4_runs/v4_4/`; write results to `v4/reports/v4_4_report.md` only after the heldout evaluation is complete.

## Limitations

This is a large retrospective benchmark analysis. Mean validation labels use stored repetitions unavailable to an online search, and the fixed representative genome does not represent the full equivalence class of raw encodings. Results cannot establish causal feature effects or improve a GA without a new experiment.
