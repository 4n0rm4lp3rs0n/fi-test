"""Render a concise V4.4 final report from frozen feature/model result artifacts."""
import argparse,json,os

def main():
    p=argparse.ArgumentParser();p.add_argument("--results",default="v4_runs/v4_4/results");p.add_argument("--features",default="v4_runs/v4_4/manifest.json")
    p.add_argument("--out",default="v4/reports/v4_4_report.md");a=p.parse_args()
    r=json.load(open(os.path.join(a.results,"analysis.json"),encoding="utf-8"));m=json.load(open(a.features,encoding="utf-8"))
    am=json.load(open(os.path.join(a.results,"analysis_manifest.json"),encoding="utf-8"));s=r["selected"]
    lines=["# V4.4 — SAFI offline results","",
      "This is a retrospective offline analysis; it did not participate in V4.1–V4.3 search or model decisions.","",
      "## Dataset and integrity","",
      "- Architectures: %d unique NASBench hashes; feature rows: raw 26 and structural 19."%(m["n_unique_hashes"]),
      "- Split counts (hash-bucket grouped): `%s`."%m["split_counts"],
      "- Training sample: %d; tune: %d; holdout: %d."%(r["n"]["train_fit"],r["n"]["tune"],r["n"]["holdout"]),
      "- Training-only high-quality threshold: %.6f mean validation."%r["elite_threshold"],
      "- Records SHA-256: `%s`; feature archive SHA-256: `%s`."%(m["records_sha256"],m["features_sha256"]),
      "- Test accuracy was not used in features, labels, model selection, veto threshold, or gates.","",
      "## Heldout model comparison","",
      "| Feature set / model | ROC AUC | Average precision | Spearman | RMSE |","|---|---:|---:|---:|---:|"]
    for kind in ("raw","structural"):
        for model in ("ridge_logistic","random_forest","gradient_boosting_depth2","gradient_boosting_depth3","sparse_limited_interactions"):
            c=r["models"][kind+"/"+model+"/class"];q=r["models"][kind+"/"+model+"/reg"]
            lines.append("| %s / %s | %.4f | %.4f | %.4f | %.6f |"%(kind,model,c["holdout_auc"],c["holdout_average_precision"],q["holdout_spearman"],q["holdout_rmse"]))
    ci=r["models"][s["gate_model"]]["holdout_auc_ci95"]
    lines += ["","## Acceptance gates","",
      "Selected using tune AUC only: `%s`."%s["gate_model"],
      "- Holdout AUC %.4f, 95%% CI [%.4f, %.4f], gate ≥0.60: **%s**."%(s["auc_gate"],ci[0],ci[1],"PASS" if s["auc_gate_pass"] else "FAIL"),
      "- False-veto rate among true high-quality holdout architectures %.4f, 95%% CI [%.4f, %.4f], gate ≤0.20: **%s**."%(s["holdout_false_veto_rate"],s["holdout_false_veto_rate_ci95"][0],s["holdout_false_veto_rate_ci95"][1],"PASS" if s["false_veto_gate_pass"] else "FAIL"),
      "- Both gates: **%s**. A pass would only justify a separate GA integration study."%("PASS" if s["both_gates_pass"] else "FAIL"),
      "- Veto cutoff: %.6f, fixed from the 30th percentile of train OOF scores."%s["oof_score_cutoff_q30"],"",
      "## Feature importance and interactions","",
      "Grouped permutation AUC drops and rank stability (200 architecture bootstrap resamples):","",
      "| Feature group | Mean AUC drop | 95% interval | Top-ranked fraction |","|---|---:|---:|---:|"]
    for group,v in r["importance"].items():lines.append("| %s | %.6f | [%.6f, %.6f] | %.3f |"%(group,v["mean_auc_drop"],v["ci95"][0],v["ci95"][1],v["rank1_fraction"]))
    lines += ["","Drop-group refit holdout AUC changes:",""]
    for group,v in r["drop_group_refit"].items():lines.append("- %s: %.6f (change %+.6f)."%(group,v["holdout_auc"],v["holdout_auc_change_vs_full"]))
    lines += ["","Sparse interaction model retained %d nonzero coefficients; see `analysis.json` for named coefficients and bootstrap importance details."%r["interaction_model"]["nonzero_coefficients"],
      "","## Limitations","",
      "- One stored raw representative is used per NASBench module hash; other isomorphic raw genomes may have different raw features.",
      "- The high-quality label is a training-only top-decile proxy, not an online search’s current-best target.",
      "- Validation means across three stored repetitions are offline labels and are unavailable as a GA observation at search time.",
      "- Predictive and importance results do not establish causal feature effects or prove that a feature-guided GA improves.",
      "- Selected heldout predictions and per-architecture hashes are stored in `holdout_predictions.npz`; run/config/feature hashes are in `analysis_manifest.json`.",""]
    os.makedirs(os.path.dirname(a.out),exist_ok=True)
    with open(a.out,"w",encoding="utf-8",newline="\n") as f:f.write("\n".join(lines))
    print(a.out)
if __name__=="__main__":main()
