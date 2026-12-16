# V4.4 — SAFI offline results

This is a retrospective offline analysis; it did not participate in V4.1–V4.3 search or model decisions.

## Dataset and integrity

- Architectures: 423624 unique NASBench hashes; feature rows: raw 26 and structural 19.
- Split counts (hash-bucket grouped): `{'0': 42514, '1': 42451, '2': 42319, '3': 42305, '4': 42163, '5': 42430, '6': 42305, '7': 42521, '8': 42342, '9': 42274}`.
- Training sample: 100000; tune: 42342; holdout: 42274.
- Training-only high-quality threshold: 0.933260 mean validation.
- Records SHA-256: `4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1`; feature archive SHA-256: `59e55f591fedf9fab5d389d068745e6925ec0b0d8461f6a8313b8d1432d06968`.
- Test accuracy was not used in features, labels, model selection, veto threshold, or gates.

## Heldout model comparison

| Feature set / model | ROC AUC | Average precision | Spearman | RMSE |
|---|---:|---:|---:|---:|
| raw / ridge_logistic | 0.9511 | 0.6929 | 0.7844 | 0.052845 |
| raw / random_forest | 0.9827 | 0.8724 | 0.9288 | 0.040797 |
| raw / gradient_boosting_depth2 | 0.9661 | 0.7739 | 0.8284 | 0.051888 |
| raw / gradient_boosting_depth3 | 0.9773 | 0.8463 | 0.8703 | 0.049864 |
| raw / sparse_limited_interactions | 0.9741 | 0.8066 | 0.8024 | 0.052927 |
| structural / ridge_logistic | 0.9375 | 0.6491 | 0.7558 | 0.053134 |
| structural / random_forest | 0.9652 | 0.7902 | 0.8869 | 0.043154 |
| structural / gradient_boosting_depth2 | 0.9555 | 0.7471 | 0.8449 | 0.048221 |
| structural / gradient_boosting_depth3 | 0.9626 | 0.7812 | 0.8663 | 0.045687 |
| structural / sparse_limited_interactions | 0.9434 | 0.6819 | 0.7688 | 0.053278 |

## Acceptance gates

Selected using tune AUC only: `structural/random_forest/class`.
- Holdout AUC 0.9652, 95% CI [0.9632, 0.9671], gate ≥0.60: **PASS**.
- False-veto rate among true high-quality holdout architectures 0.0000, 95% CI [0.0000, 0.0000], gate ≤0.20: **PASS**.
- The frozen score cutoff vetoed 12,586 of 42,274 holdout architectures; none of the 4,290 true high-quality holdout architectures were vetoed. Thus the share of vetoed architectures that were high quality was 0/12,586. The percentile bootstrap interval is degenerate at zero because the observed false-veto count is zero; it should not be read as proof that the population false-veto rate is exactly zero.
- Both gates: **PASS**. A pass would only justify a separate GA integration study.
- Veto cutoff: 0.002862, fixed from the 30th percentile of train OOF scores.

## Feature importance and interactions

Grouped permutation AUC drops and rank stability (200 architecture bootstrap resamples):

| Feature group | Mean AUC drop | 95% interval | Top-ranked fraction |
|---|---:|---:|---:|
| active_nodes_and_operations | 0.270801 | [0.261123, 0.279113] | 1.000 |
| graph_size_and_depth | 0.003743 | [0.003187, 0.004409] | 0.000 |
| input_output_connectivity | 0.167171 | [0.161511, 0.172850] | 0.000 |

Drop-group refit holdout AUC changes:

- active_nodes_and_operations: 0.851059 (change -0.114108).
- graph_size_and_depth: 0.964635 (change -0.000532).
- input_output_connectivity: 0.866003 (change -0.099164).

Sparse interaction model retained 32 nonzero coefficients; see `analysis.json` for named coefficients and bootstrap importance details.

## Limitations

- One stored raw representative is used per NASBench module hash; other isomorphic raw genomes may have different raw features.
- The high-quality label is a training-only top-decile proxy, not an online search’s current-best target.
- Validation means across three stored repetitions are offline labels and are unavailable as a GA observation at search time.
- Predictive and importance results do not establish causal feature effects or prove that a feature-guided GA improves.
- The supplementary analysis now provides 95% architecture-bootstrap intervals for every prespecified model, feature set, and task, plus paired raw-minus-structural intervals. See `v4_runs/v4_4/results/supplementary_bootstrap_ci_summary.md`. The intervals are descriptive; acceptance gates still use preregistered point estimates.
- Selected heldout predictions and per-architecture hashes are stored in `holdout_predictions.npz`; run/config/feature hashes are in `analysis_manifest.json`.



## Supplementary bootstrap intervals for all models

After the registered analysis, architecture-bootstrap 95% intervals were computed for every model/feature/task prediction array (5 model families x 2 feature sets x 2 tasks; 2,000 resamples, seed 0). Paired raw-minus-structural intervals use identical resample indices. All point estimates match `analysis.json` within 1e-10; every interval is finite with 2,000 valid replicates. These intervals add descriptive uncertainty only and do not alter model selection or acceptance gates.

Full results: `v4_runs/v4_4/results/supplementary_bootstrap_ci_summary.md` and `supplementary_bootstrap_ci.json`.
