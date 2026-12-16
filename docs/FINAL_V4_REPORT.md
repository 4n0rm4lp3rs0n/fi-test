# V4 final report - NAS-Bench-101 search and SAFI evaluation

## Final status

The registered V4.1 and V4.2 comparisons met their decision rules. V4.3 did not support the tested canonical mutation bundle: it produced fewer new architectures per proposal than raw D1, and quality non-inferiority was not established. V4.4 passed its global offline prediction gates. Gate 0 returned NO-GO for the tested SAFI hard-veto path because the recoverable-call share was far below the registered 10% boundary. The later overlap and tiered sensitivity analyses do not change that decision. Do not integrate SAFI hard-veto or run the stopped online-only replay under the current Gate 0 rule.

## Confirmatory results by phase

| Phase | Confirmatory result | Interpretation |
|---|---|---|
| V4.1 | At 76 unique architectures, D1 minus Cached true validation was -0.00004 (95% CI [-0.00057, +0.00049], Holm p=0.94), meeting the +/-0.001 equivalence criterion. At 76 calls, D1 minus Cached was +0.00347 (95% CI [+0.00282, +0.00409], Holm p=3.7e-11). | D1 matched cached search at the unique-architecture budget and selected better architectures at the fixed-call budget. The unique-budget comparison had unequal generation/proposal counts (A20). |
| V4.2 | B_distinct minus C was +0.000887 (95% CI [+0.000540, +0.001240], Holm p=0.0000118). B_requery minus C was +0.000556 (95% CI [+0.000184, +0.000937], Holm p=0.00538). | Both met the preregistered rule. Exploratory C_mean minus C was +0.000156 (CI [-0.000116, +0.000451], Holm p=0.330); B_requery minus C_mean was +0.000399 (Holm p=0.068), so a separate verification increment over C_mean was not established. |
| V4.3 | On 180 paired seeds, canonical_mut minus raw_d1 proposal efficiency was -0.028282 (95% CI [-0.034926, -0.021923], Holm p=1.75e-12). Selected true validation difference was -0.000339 (95% CI [-0.000745, +0.000062], Holm p=0.1549); NI margin was -0.0005. | The efficiency disadvantage is clear for this tested operator bundle. Quality is inconclusive: neither inferiority nor non-inferiority is established. The design does not isolate representation from operator effects. |
| V4.4 | The selected structural Random Forest had holdout AUC 0.9652 (95% CI [0.9632, 0.9671]) and 0/4,290 true-high-quality holdout architectures vetoed; both registered gates passed. | This supports global retrospective prediction, not performance on GA candidate pools. Raw features outperformed structural features on the selected Random Forest metrics: AUC 0.9827 vs 0.9652, AP 0.8724 vs 0.7902, Spearman 0.9288 vs 0.8869, RMSE 0.04080 vs 0.04315. |

## Gate 0 decision

Gate 0 is a post-hoc replay of existing V4.1 and V4.3 D1 logs using V4.4 as an external offline prior. It consumed no new NAS-Bench calls and does not estimate the counterfactual GA trajectory after SAFI changes a selection. On V4.3, within-pool structural Spearman was 0.678 and elite-finalist false veto was 0/720, but recoverable-call share was 0.261% (95% seed-bootstrap CI [0.139%, 0.425%]), below the frozen 10% NO-GO boundary. The online-only replay was not run after the prespecified stopping condition. This result does not support a confirmatory SAFI-GA run. A post-hoc call-level diagnostic found 30.7% of observed calls below validation 0.93 and 27.5% below 0.9286, while the frozen cutoff flagged 0.317%. The pooled call-level AUC for identifying calls below 0.9286 was 0.927. These exploratory figures describe the mismatch between GA call distribution and the frozen global cutoff; they do not change NO-GO or validate a new policy.

## Post-hoc sensitivity and reproducibility findings

- P1 overlap audit classified 100,000 RF fit hashes, bucket 8 tune hashes, buckets 0-7 non-fit hashes, and bucket 9 holdout hashes. The selected unique GA hash fit overlap was 930/3,932 for V4.3 and 462/2,088 for V4.1. Conditional on the decile-stratified fit sampling, these counts were near expectation. Fit-overlap scores are still in-sample; the overlap check does not remove their possible optimism.
- P2 used H-only, N union H, and ALL tiers. ALL reproduced the original Gate 0 counts and metrics. In N union H, V4.3 structural Spearman was 0.6653 [0.6420, 0.6885], with 16 recoverable calls among 8,098 selected calls; V4.1 structural Spearman was 0.6403 [0.5980, 0.6801], with 8/3,385 recoverable calls. H-only Spearman coverage was inadequate: 1 eligible pool in V4.3 and 0 in V4.1. These post-hoc pool sensitivities do not override the registered Gate 0 decision.
- P3 read-only verification passed for preregistration, feature archive, benchmark records, prediction/proposal scores, 255 streams, model score reconstruction, cutoff, row counts, and call counts. Current-source replay matched all D1 choices and proposal structure; score deltas were at most 3.34e-16 and Gate 0 summaries/CIs matched exactly. The scorer source SHA recorded by the original manifest was not found in reachable or unreachable Git objects or stash. Byte-level historical source provenance therefore remains unverified.
- P4 computed architecture-bootstrap CIs (B=2,000, seed 0) for all 5 models, both feature sets, and both tasks, plus paired raw-minus-structural CIs on the same bootstrap indices. All point estimates match `analysis.json` within 1e-10; all intervals are finite with 2,000 valid replicates. Full tables: `v4_runs/v4_4/results/supplementary_bootstrap_ci_summary.md` and JSON beside it.
- P5 is a post-hoc descriptive subset selected by a raw-arm event after the 68-call prefix. The 180-pair registered result is unchanged; the 164-pair p=0.0459 is not evidence that canonical_mut is harmful. Full 180-cell audit: `v4_runs/v4_3/prefix_flag_sensitivity/prefix_flag_audit_all180.json`.
- V4.4's false-veto percentile-bootstrap interval is [0, 0] because there were no observed false vetoes. For 0/4,290 true-high-quality holdout architectures vetoed, the supplementary two-sided exact 95% Clopper-Pearson interval is [0, 0.000860]. Neither interval proves a zero population rate.
- V4.4 uses three-repetition mean validation labels from the full benchmark as an offline prior. This is not holdout leakage within V4.4, but those labels are unavailable to a live GA unless treated as an explicit information resource. Test accuracy was not used in features, fitting, model selection, thresholding, or gates.

## Current next steps

P1–P7 are complete. The 16 prefix flags describe a raw D1 branch event after the analysis prefix; they correlate with outcomes but do not alter the 68-call selection rule. P5 is therefore a selected post-hoc subset, while the registered 180-pair result remains primary. The artifact index and read-only verifier are below. The Gate 0 NO-GO remains in force.

## Main artifacts

- Frozen Gate 0 protocol: `v4/reports/09_gate0_preregistration.md`.
- Sensitivity protocol: `v4/reports/10_gate0_sensitivity_protocol.md`.
- Gate 0 report: `v4/reports/gate0_report.md`.
- Post-Gate-0 plan: `docs/PLAN_AFTER_GATE0.md`.
- V4.4 supplementary CI table and machine-readable output: `v4_runs/v4_4/results/supplementary_bootstrap_ci_summary.md` and `supplementary_bootstrap_ci.json`.
- P5 prefix sensitivity: `v4_runs/v4_3/prefix_flag_sensitivity/P5_PREFIX_FLAG_SENSITIVITY_SUMMARY.md`.


SAFI scores candidates; D1 performs canonical-hash deduplication before the veto. The Gate 0 recoverable-call rate is measured after D1 dedup. SAFI reranking is a distinct, untested hypothesis.

## Dossier closeout

The artifact index is `v4_runs/gate0/audit/final_artifact_index.json`; its read-only verification result is `v4_runs/gate0/audit/closeout_verification.json`. Historical scorer source SHA is unavailable, so byte-level identity to that historical script is not claimed. Git status was reviewed; no files were staged and no commit/tag was created because the workspace contains unrelated changes. The V4/Gate 0 artifact set is indexed separately.
