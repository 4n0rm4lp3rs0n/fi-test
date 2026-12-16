# V4.3 — Canonical mutation bundle confirmatory results

## Summary

The confirmatory comparison does **not** support the preregistered hypothesis that the canonical mutation bundle improves proposal efficiency while preserving selected architecture quality versus raw-genome D1. The canonical arm produced fewer new canonical architectures per proposal, and its quality non-inferiority gate was not established.

## Integrity and design

- Confirmatory set: 180 paired seeds, three arms (540 cells); all cells completed with status `ok`.
- The read-only run verifier passed config, data and source hashes, paired common initialization, budgets, logs and selections.
- Each arm used 68 search calls; raw D1 and canonical mutation used 408 proposals. B_requery used up to eight verification calls under the frozen selection rule.
- Sixteen raw D1 cells carry the known `best_gen20_differs_from_event_log` prefix flag from the V4.1 runtime. The frozen verifier permits only this documented flag; all other integrity checks passed.
- Primary contrast: `canonical_mut − raw_d1`; paired bootstrap intervals use 20,000 resamples and seed 0. Wilcoxon p values are Holm-adjusted across the two primary endpoints.

## Primary outcomes

| Endpoint | Canonical mutation | Raw D1 | Paired difference | 95% CI | Holm p |
|---|---:|---:|---:|---:|---:|
| New unique architectures / proposals | 0.11762 | 0.14590 | −0.02828 | [−0.03493, −0.02192] | 1.75e−12 |
| Selected true mean validation | 0.94273 | 0.94307 | −0.000339 | [−0.000745, +0.000062] | 0.1549 |

Proposal efficiency was significantly lower for canonical mutation (57 wins, 8 ties, 115 losses across paired seeds). The preregistered quality non-inferiority margin was −0.0005; the 95% CI lower bound was −0.000745, so non-inferiority was **not established**. The point estimate is close to the margin, but the uncertainty crosses it.

Therefore, the overall preregistered success rule fails: efficiency did not improve and quality non-inferiority did not pass. This is evidence against this specific canonical mutation bundle under this budget and setup, not a general conclusion that every canonical representation or graph-aware operator will perform worse.

## Context and limitations

- Raw vanilla had mean proposal efficiency 0.27688 and mean selected true validation 0.94153; this is secondary context and does not replace the preregistered raw D1 comparator.
- Canonical mutation combines a pruned-graph representation with active-operation/active-edge mutation. The study cannot isolate the causal effect of representation from operator effects.
- This version has no node-insertion operator, so a node pruned from a graph cannot be recreated by mutation. Subgraph crossover was not enabled.
- The quality interval remains too wide to conclude equivalence or non-inferiority. At the observed effect and variance, projected NI power is low even at n=180; a future study should first improve the design or reconsider the practical margin with substantive justification, rather than simply reuse this configuration.
- Test-set results are not part of the primary decision. The confirmatory cells store selected true validation outcomes, not selected test means, so no confirmatory test summary is inferred from them.

## Reproducibility

- Frozen preregistration: `v4/reports/07_v4_3_preregistration.md` (v1.1).
- Frozen config and hashes: `v4/configs/v4_3.yaml`, `v4/checkpoints/FROZEN_HASHES_V4_3.txt`.
- Run: `v4_runs/v4_3/confirmatory180/`.
- Verifier output: `v4/tools/verify_v43_run.py`.
- Machine-readable analysis: `v4_runs/v4_3/confirmatory180_results/analysis.json`; rendered table: `analysis.md`.


## Post-hoc prefix-flag sensitivity

The 16 `raw_d1` seeds with the documented `best_gen20_differs_from_event_log` flag were removed together with the same seeds from `canonical_mut`, leaving 164 paired seeds. This sensitivity does not replace the registered 180-seed primary analysis.

| Endpoint | canonical_mut minus raw_d1 | 95% paired CI | Holm p |
|---|---:|---:|---:|
| Proposal efficiency | -0.029083 | [-0.035973, -0.022387] | 9.97e-12 |
| Selected true validation | -0.000476 | [-0.000892, -0.000049] | 0.0459 |

Efficiency did not improve and quality non-inferiority at margin -0.0005 was not established in this post-hoc subset. See `v4_runs/v4_3/prefix_flag_sensitivity/P5_PREFIX_FLAG_SENSITIVITY_SUMMARY.md` and its JSON artifact.
