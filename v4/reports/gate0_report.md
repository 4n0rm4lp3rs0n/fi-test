# Gate 0 report — SAFI feasibility on historical D1 pools

Date: 2026-12-11  
Protocol: `v4/reports/09_gate0_preregistration.md` (frozen before scoring)  
Decision: **NO-GO for integrating the V4.4 SAFI veto into the tested GA path**.

## Scope

This is a post-hoc replay of existing V4.1 and V4.3 D1 proposal logs. It consumed no new NAS-Bench queries and does not estimate a causal counterfactual in which SAFI changes the GA trajectory. The V4.4 structural Random Forest is an external-prior upper bound: its training target used three-repetition mean validation from the full NAS-Bench archive and is unavailable to a live GA. The raw-feature Random Forest was also reconstructed and scored as a comparator. The frozen decision rules apply to the structural model.

## Integrity and coverage

- Reconstructed both V4.4 RF models from the frozen training hashes. Structural and raw holdout predictions matched the saved arrays within the preregistered absolute tolerance (`1e-12`); the structural OOF q30 cutoff reproduced as `0.0028620205218006767`.
- Replayed the D1 common initialization and counters for 255 streams (75 V4.1 and 180 V4.3). Each reconstructed selected hash matched both the persisted `d1_pool` choice and chronological evaluation log for every included call.
- Scored 121,380 proposal rows across 8,670 reconstructed pools; the eligible-pool ranking analysis retained 7,023 pools with at least two unique D1-eligible candidates. All 8,383 unique proposal/finalist hashes required for scoring joined to the V4.4 feature archive (100%; 0 missing). Prediction artifacts were hashed before outcome labels were joined.
- Included calls: 5,100/5,100 possible in V4.1 and 12,240/12,240 in V4.3. Seeds with fewer than 68 recorded search calls contribute only their recorded calls; the recoverable-call share denominator remains the preregistered 68 per seed.

## Frozen Gate 0 metrics

| Stream | Seeds | Calls | Below-cutoff call-share upper bound (mean; 95% seed bootstrap CI) | Recoverable-call share (mean; 95% seed bootstrap CI) | Within-pool Spearman (mean across seed means) |
|---|---:|---:|---:|---:|---:|
| V4.1 D1 | 75 | 5,100 | 0.314% [0.157%, 0.490%] | 0.275% [0.118%, 0.451%] | 0.637 |
| V4.3 raw D1 | 180 | 12,240 | 0.319% [0.171%, 0.507%] | 0.261% [0.139%, 0.425%] | 0.678 |

Within eligible pools, the raw-feature comparator ranked better than the structural model in V4.3: mean within-pool Spearman across seed means was 0.752 (structural 0.678). In the validation>=0.93 region, raw Spearman was 0.584 (170 seeds with estimable pools) versus structural 0.527 (all 180). Mean within-pool AUC across seed means was 0.962 for raw and 0.937 for structural; both were estimable in 3,502 V4.3 pools with both elite classes. These are descriptive and have no separate frozen cutoff. Across the 720 true-elite V4.3 D1 finalists (mean validation at least `0.933259904384613`), the structural cutoff falsely vetoed 0 (0%). V4.1 and V4.3 each exceeded the frozen within-pool Spearman GO threshold of 0.30, and both met the finalist false-veto threshold. However, V4.3 recoverable-call share is 0.261%, below the frozen NO-GO boundary of 10%. The raw below-cutoff call share is only an upper bound and cannot replace the recoverable-call measure.

## Decision and implication

The preregistered overall rule therefore returns **NO-GO**: the external-prior replay fails the V4.3 recoverable-call threshold. The frozen cutoff almost never activates in the observed GA pools (0.3% of calls), even though about 30.7% of calls have true validation below 0.93 and 27.5% are below 0.9286. The structural score distinguishes low calls descriptively (pooled call-level AUC 0.927 for validation below 0.9286), but the frozen global cutoff does not target that part of the GA call distribution. The registered recoverable-call metric remains the decision criterion; few calls are both vetoed and recoverable from unused eligible candidates in their pool. Do not proceed to SAFI hard-veto integration or a confirmatory SAFI-GA run on the basis of V4.4.

The online-only replay was not run after the preregistered early NO-GO condition was met. This leaves no evidence that an online-trained model can rescue the approach; it is not a pass. A future study could explore a separately preregistered soft-ranking or different budget objective, but must treat that as a new hypothesis and not tune it against these Gate 0 results.

## Artifacts

- Score/replay code: `v4/src/v4_4/gate0.py`
- Frozen protocol: `v4/reports/09_gate0_preregistration.md`
- Prediction-only artifacts and manifest: `v4_runs/gate0/predictions.jsonl`, `proposal_scores.jsonl`, `score_manifest.json`
- Joined outcomes and summary metrics: `v4_runs/gate0/gate0_results.json`
- Score manifest SHA-256: `b5c5dce447edcbcb3f7d1d6e6f0b5175312b99ea476597050fe4bbf1edd87aee`

No V4.1–V4.4 confirmatory artifacts, seeds, cutoffs, or conclusions were changed.





## Post-hoc sensitivity addendum (2026-12-13)

The frozen NO-GO conclusion above is unchanged. Follow-up audits were explicitly post-hoc and used the saved scores; they did not refit the model or change the cutoff.

- The score file contains 121,380 rows: 104,040 candidate rows and 17,340 selected-call audit rows, forming 8,670 scored pools. P1 classified fit/tune/non-fit/holdout membership by hash. Selected-hash fit overlap was near expectation under the V4.4 decile-stratified sampling design, but fit-overlap predictions remain in-sample.
- P2 reports H-only, N union H, and ALL tiers. ALL reproduces the frozen results. N union H structural Spearman was 0.6653 [0.6420, 0.6885] for V4.3 and 0.6403 [0.5980, 0.6801] for V4.1. Recoverable calls were 16/8,098 selected calls in V4.3 and 8/3,385 in V4.1. Strict H-only Spearman had only 1 eligible pool in V4.3 and 0 in V4.1; it is not a useful ranking estimate. Full results: `v4_runs/gate0/audit/P2_TIERED_SENSITIVITY_SUMMARY.md`.
- P3 read-only checks passed. A current-source replay matched all 255 streams and D1 choices; score differences were <=3.34e-16 and Gate 0 summaries/CIs matched exactly. The scorer source SHA in the original manifest was not found in Git objects or stash, so byte-level historical source provenance remains unverified.
- P4 and P5 concern separate V4.4 and V4.3 supplementary sensitivities; see `docs/FINAL_V4_REPORT.md` and the artifact index for exact outputs.


## Post-hoc call-level distribution diagnostic (2026-12-15)

The following additional figures were recomputed from the already joined 17,340 call rows and the V4.4 holdout prediction archive. They are descriptive only: calls are clustered within seeds/pools, some architecture hashes belong to RF fit data, and the score does not alter the GA trajectory in this replay.

- 30.7% of calls had true validation <0.93; 27.5% were <0.9286. The frozen structural cutoff flagged 55/17,340 calls (0.317%), with zero elite calls among the 55 and maximum true validation 0.92555.
- Pooled call-level AUC using low structural score to identify true validation <0.9286 was 0.927 (V4.1 0.921; V4.3 0.929).
- Selecting the lowest-scored exact 10% of calls after observing these outcomes would capture 87.9% calls below 0.9286; 109 of 10,691 elite calls (1.02%) would also be in that group. This is a post-hoc illustration, not a selected policy or new cutoff.
- The share of calls below 0.9286 declined from 41.1% at calls 1–8 to 23.9% at calls 41–68.
- In V4.4 holdout, the frozen cutoff vetoed 12,586/42,274 architectures; their maximum true validation was 0.92855. Within true validation ≥0.94 (n=624), RF regression Spearman was 0.283 structural and 0.286 raw.

These observations motivate a separately preregistered future hypothesis about pool-relative ranking or veto. They do not change the frozen Gate 0 NO-GO, justify tuning on these data, or demonstrate a causal GA benefit. Machine-readable values: `v4_runs/gate0/audit/call_level_posthoc_diagnostics.json`.
