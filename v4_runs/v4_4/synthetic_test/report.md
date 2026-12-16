# V4.4 — SAFI offline results

This is a retrospective offline analysis; it did not participate in V4.1–V4.3 search or model decisions.

## Dataset and integrity

- Architectures: 700 unique NASBench hashes; feature rows: raw 26 and structural 19.
- Split counts (hash-bucket grouped): `{'0': 70, '1': 70, '2': 70, '3': 70, '4': 70, '5': 70, '6': 70, '7': 70, '8': 70, '9': 70}`.
- Training sample: 560; tune: 70; holdout: 70.
- Training-only high-quality threshold: 1.673328 mean validation.
- Records SHA-256: `synthetic`; feature archive SHA-256: `synthetic`.
- Test accuracy was not used in features, labels, model selection, veto threshold, or gates.

## Heldout model comparison

| Feature set / model | ROC AUC | Average precision | Spearman | RMSE |
|---|---:|---:|---:|---:|
| raw / ridge_logistic | 0.3741 | 0.0950 | 0.0871 | 0.932875 |
| raw / random_forest | 0.3991 | 0.0980 | 0.1322 | 0.929444 |
| raw / gradient_boosting_depth2 | 0.3764 | 0.0890 | 0.0576 | 0.940707 |
| raw / gradient_boosting_depth3 | 0.4399 | 0.1241 | 0.0739 | 0.961246 |
| raw / sparse_limited_interactions | 0.3095 | 0.1000 | 0.1678 | 0.946515 |
| structural / ridge_logistic | 0.3175 | 0.0811 | -0.0829 | 1.026539 |
| structural / random_forest | 0.3832 | 0.0880 | 0.0506 | 0.986531 |
| structural / gradient_boosting_depth2 | 0.5193 | 0.1179 | -0.1039 | 1.051617 |
| structural / gradient_boosting_depth3 | 0.4989 | 0.1093 | -0.1257 | 1.094366 |
| structural / sparse_limited_interactions | 0.5000 | 0.1000 | -0.0806 | 1.050624 |

## Acceptance gates

Selected using tune AUC only: `structural/ridge_logistic/class`.
- Holdout AUC 0.3175, 95% CI [0.1094, 0.5570], gate ≥0.60: **FAIL**.
- False-veto rate among true high-quality holdout architectures 0.5714, 95% CI [0.1429, 0.8571], gate ≤0.20: **FAIL**.
- Both gates: **FAIL**. A pass would only justify a separate GA integration study.
- Veto cutoff: 0.041105, fixed from the 30th percentile of train OOF scores.

## Feature importance and interactions

Grouped permutation AUC drops and rank stability (200 architecture bootstrap resamples):

| Feature group | Mean AUC drop | 95% interval | Top-ranked fraction |
|---|---:|---:|---:|
| active_nodes_and_operations | -0.145043 | [-0.403154, 0.101796] | 0.080 |
| graph_size_and_depth | 0.012938 | [-0.128876, 0.160356] | 0.600 |
| input_output_connectivity | -0.020963 | [-0.089290, 0.026054] | 0.320 |

Drop-group refit holdout AUC changes:

- active_nodes_and_operations: 0.414966 (change +0.097506).
- graph_size_and_depth: 0.317460 (change +0.000000).
- input_output_connectivity: 0.317460 (change +0.000000).

Sparse interaction model retained 0 nonzero coefficients; see `analysis.json` for named coefficients and bootstrap importance details.

## Limitations

- One stored raw representative is used per NASBench module hash; other isomorphic raw genomes may have different raw features.
- The high-quality label is a training-only top-decile proxy, not an online search’s current-best target.
- Validation means across three stored repetitions are offline labels and are unavailable as a GA observation at search time.
- Predictive and importance results do not establish causal feature effects or prove that a feature-guided GA improves.
- Selected heldout predictions and per-architecture hashes are stored in `holdout_predictions.npz`; run/config/feature hashes are in `analysis_manifest.json`.
