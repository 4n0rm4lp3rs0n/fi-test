# Gate 0 — retrospective SAFI feasibility (FROZEN before scoring)

Date: 2026-12-11  
Status: frozen before Gate 0 outcome analysis. This is a post-hoc diagnostic on existing search logs; it consumes no new NAS-Bench query and cannot establish a causal improvement in a counterfactual GA run.

## Purpose and two information regimes

Determine whether the V4.4 structural score contains useful information inside historical D1 proposal pools, and distinguish an offline external-prior upper bound from a model that can be trained using only information observed by a running GA.

1. **External-prior replay:** reconstruct the V4.4 tune-selected structural Random Forest and the tune-selected raw-feature Random Forest from the exact V4.4 100,000-row training sample, fixed source/config, and pinned environment. The structural model uses mean validation over three stored repetitions for training and therefore represents an external, retrospective prior. It is an upper-bound diagnostic only.
2. **Online-only replay:** use the 30 preselected V4.3 dev seeds in `dev30_fixed` only. At a proposal-pool point, fit only from unique architecture-level single validation observations returned before that point (including common initialization/warm-up). Do not use three-repetition mean labels, future observations, or any holdout-fitted parameter. Define the positive class as the top 10% of the prior observed single-validation values, require at least 30 prior unique observations, use the same fixed Random Forest parameters, calibrate the veto cutoff as the 30th percentile of three-fold stratified OOF probabilities (`shuffle=True`, seed `20261209`) from that prior history, then score the current pool. Before 30 prior unique observations, the pool is baseline-only and has no SAFI score. Because the historical trajectory was generated without SAFI, this is a predictive replay, not a causal estimate of the trajectory a SAFI-enabled GA would have followed.

Neither regime may change V4.1–V4.4 results, the V4.4 model/cutoff, or prior seed-level decisions. Test accuracy is never used.

## Frozen data and scoring procedure

- Historical streams: V4.1 D1 confirmatory raw logs (`v4/experiments/v4_1/confirmatory/raw/`) and V4.3 `raw_d1` confirmatory logs (`v4_runs/v4_3/confirmatory180/raw/`). Use the first 68 branch evaluation calls per seed in each stream; exclude shared warm-up and finalist verification calls from call-share and pool metrics.
- Reconstruct D1 proposal pools from ordered proposal events: one pool corresponds to six crossover attempts (`m=6`), with up to twelve mutated offspring. Reconstruct D1 uniqueness/query eligibility from common initialization and prior evaluation hashes. Validate the reconstructed selected hashes against the chronological evaluation logs before calculating any predictive metric.
- Join candidate hashes to the frozen V4.4 feature archive. Produce scores first, without reading target labels into the scoring procedure; only after prediction files and score hashes are written may true mean validation be joined for post-hoc scoring.
- Freeze the V4.4 structural cutoff at `0.0028620205218006767`. Use `mean validation >= 0.933259904384613` as the V4.4 elite label. Also report numeric rank association among proposals with true mean validation `>=0.93` as a diagnostic region. Do not compute ROC AUC on a subset containing only one label.
- Recreate structural and raw Random Forest models from the exact saved training sample and parameters; compare reproduced scores with saved holdout predictions as an integrity check only. If score reproduction fails beyond absolute tolerance `1e-12`, stop and investigate source/config/environment before scoring proposals.
- Aggregate equally by seed, then report the mean and a 95% bootstrap interval over seeds (2,000 resamples, seed 0). The go/no-go thresholds below apply to the point estimates; intervals are descriptive because this is a feasibility screen, not a confirmatory efficacy test.

## Metrics and decision rules

### A. Call-share upper bound

For each historical D1 stream, calculate (i) the fraction of its first 68 evaluated search candidates with structural score below the frozen cutoff, an upper bound on potentially vetoed calls, and (ii) the **recoverable-call share**: among those below-cutoff selected candidates, the fraction for which the same D1 proposal pool contained an unused, D1-eligible candidate above cutoff. The second measure is the primary efficiency Gate 0 metric; it is still a replay proxy, not realized savings in a counterfactual run.

- GO threshold: mean recoverable-call share `>=15%`.
- NO-GO threshold: `<10%`.
- `10%` to `<15%`: INCONCLUSIVE.
- Report the raw below-cutoff call-share upper bound separately; it cannot by itself trigger GO.

### B. Within-pool ranking

For each reconstructed D1 pool, retain valid candidates eligible under D1's `k=1` rule and collapse repeated hashes, keeping first proposal order. Calculate Spearman correlation between model score and numeric true mean validation for pools with at least four eligible unique candidates. Report the equal-weight mean of eligible pool correlations by seed. Separately report conditional Spearman among candidates with true mean validation `>=0.93` when enough candidates exist; this is descriptive and has no separately frozen cutoff. Compute pooled within-pool AUC against the frozen V4.4 elite label only where both classes occur.

- GO threshold for the primary all-pool Spearman: `>=0.30`.
- NO-GO threshold: `<0.15`.
- `0.15` to `<0.30`: INCONCLUSIVE.

### C. Finalist false veto

Across actual D1 finalists that are V4.4-elite, calculate the fraction whose structural score is below the frozen cutoff. Report selected-architecture vetoes separately. The denominator must be stated; if there are no elite finalists, this metric is not estimable and Gate 0 cannot be GO.

- GO threshold: false-veto fraction `<=2%`.
- NO-GO threshold: `>2%`.

### Overall rule

- **GO to design-only** only if V4.3 structural external-prior metrics meet all three GO thresholds, the V4.1 stream shows no NO-GO result, pool/hash reconstruction coverage is at least 95%, and the online-only replay meets the same recoverable-call, within-pool Spearman, and finalist false-veto GO thresholds on its scoreable pools with at least 50% call coverage. A GO does not authorize or validate a confirmatory search claim; the information source must still be resolved.
- **NO-GO for this SAFI integration** if V4.3 fails any NO-GO threshold, or the online-only replay has no usable within-pool signal. Retain the results as offline diagnostics.
- Otherwise report **INCONCLUSIVE**. Do not alter thresholds after viewing results.

The numerical call-share/rank/finalist cutoffs originate as recommendations in `V4_RESULTS_REVIEW_AND_NEXT_DIRECTION.md`; this document operationalizes them before scoring, including the previously unspecified gray zones. They are feasibility thresholds only, not proof of research significance.

## Artifacts and integrity checks

Write to `v4_runs/gate0/`: frozen input manifest, model reconstruction manifest, predictions/scores keyed by stream/seed/pool/proposal/hash, post-hoc joined outcomes, metric tables, coverage/reconstruction audit, and a report. Include hashes for source logs, V4.4 feature archive, training sample hashes, code/config/model, and Python/package versions.

Required integrity gates before interpretation:

1. At least 95% of in-budget eligible candidate hashes join uniquely to the V4.4 feature archive.
2. Reconstructed D1 screen choices match all included chronological D1 evaluation hashes; any mismatch stops pool-level analysis.
3. Score files are written and hashed before outcome labels are joined.
4. Online replay training rows at every timestamp are a subset of earlier observed query hashes only.
5. No V4.4 holdout outcome is used for model fitting, cutoff selection, or decision-rule adjustment.
