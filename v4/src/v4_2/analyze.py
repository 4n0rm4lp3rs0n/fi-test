"""V4.2 analysis (preregistration 06). Reads <exp>/cells and manifest.json, looks up the TRUE quality of every selected
architecture (outcomes.py, post-hoc), and compares final selections.

  python v4/src/v4_2/analyze.py --exp v4_runs/v4_2/dev15 --records ./datas/nasbench_only108.tfrecord --results-dir v4_runs/v4_2/dev15_results

Primary endpoint: true mean VALIDATION (3 repetitions) of the selected architecture. Confirmatory family: {B_distinct - C,
B_requery - C}, Holm over the two Wilcoxon p-values, practical margin from the config. Test accuracy is REPORT-ONLY and is
never used for a decision. A dev-stage or draft manifest is labelled NOT confirmatory. Python 3.7.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT / "v4" / "src"), str(ROOT / "v4" / "src" / "v4_2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.stats import classify, holm, paired_stats    # noqa: E402

ARMS = ("A", "C", "B_distinct", "B_requery")
RENAME = {"D1_better": "B_better", "cached_better": "C_better"}


def load_cells(exp):
    cells, errors = [], 0
    d = os.path.join(exp, "cells")
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".error.json"):
            errors += 1
        elif fn.endswith(".json"):
            with open(os.path.join(d, fn), encoding="utf-8") as f:
                cells.append(json.load(f))
    return cells, errors


def first_error_message(exp):
    d = os.path.join(exp, "cells")
    if not os.path.isdir(d):
        return "cells directory is missing: %s" % d
    names = sorted(fn for fn in os.listdir(d) if fn.endswith(".error.json"))
    if not names:
        return None
    path = os.path.join(d, names[0])
    try:
        with open(path, encoding="utf-8") as f:
            item = json.load(f)
        detail = item.get("error", "unknown error")
        trace = item.get("traceback", "")
        return "%s: %s%s" % (path, detail, ("\n" + trace[-1200:]) if trace else "")
    except Exception as e:
        return "%s: could not read error record: %r" % (path, e)


def outcomes_table(cells, truth, search_calls_b=68):
    rows = []
    for c in cells:
        sel = c["selections"]
        a_chosen = sel["A"]["chosen"]
        for arm in ARMS:
            s = sel[arm]
            h = s["chosen"]
            tv, tt = truth(h)
            if arm in ("A", "C"):
                est, est0, calls_used, rank_changes = s["observed_best"], np.nan, 0, np.nan
                calls = s["calls"]
            else:
                est, est0, calls_used, rank_changes = s["chosen_final_estimate"], s["chosen_est0"], s["calls_used"], s["rank_changes"]
                calls = search_calls_b + calls_used
            rows.append({"seed": c["seed"], "arm": arm, "chosen": h, "true_val": tv, "true_test": tt, "estimate": est,
                         "estimate_minus_true": est - tv, "initial_estimate_minus_true": (est0 - tv) if est0 == est0 else np.nan,
                         "calls": calls, "verification_calls_used": calls_used, "rank_changes": rank_changes,
                         "differs_from_A": h != a_chosen, "n_flags": len(c["integrity_flags"])})
    return pd.DataFrame(rows)


def pair(df, metric, a, b):
    x = df[df.arm == a].set_index("seed")[metric].astype(float)
    y = df[df.arm == b].set_index("seed")[metric].astype(float)
    both = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
    return both.a.values, both.b.values


def run_stats(df, margin, alpha, n_boot):
    prim = []
    for arm in ("B_distinct", "B_requery"):
        a, b = pair(df, "true_val", arm, "C")
        st = paired_stats(a, b, n_boot=n_boot)
        st.update(family="confirmatory", contrast="%s - C" % arm, metric="true_val")
        prim.append(st)
    for st, h in zip(prim, holm([p["wilcoxon_p"] for p in prim])):
        st["wilcoxon_p_holm"] = float(h)
        lab = classify(st, h, margin, alpha)
        st["decision"] = RENAME.get(lab, lab)
    expl = []
    for metric, contrasts in (("true_val", [("B_distinct", "B_requery"), ("B_distinct", "A"), ("B_requery", "A"), ("C", "A")]),
                              ("true_test", [("B_distinct", "C"), ("B_requery", "C"), ("B_distinct", "A"), ("C", "A")]),
                              ("estimate_minus_true", [("B_distinct", "C"), ("B_requery", "C")])):
        for x, y in contrasts:
            a, b = pair(df, metric, x, y)
            if len(a) < 3:
                continue
            st = paired_stats(a, b, n_boot=n_boot)
            st.update(family="exploratory" if metric != "true_test" else "report-only (test)", contrast="%s - %s" % (x, y), metric=metric)
            expl.append(st)
    for st, h in zip(expl, holm([e["wilcoxon_p"] for e in expl])):
        st["wilcoxon_p_holm"] = float(h)
        st["decision"] = "-"
    return prim, expl


def integrity(df, errors, manifest):
    probs = []
    if errors:
        probs.append("%d error cells present" % errors)
    if (df.n_flags > 0).any():
        probs.append("cells with integrity flags: %s" % sorted(set(df[df.n_flags > 0].seed))[:5])
    want = len(manifest.get("seeds", []))
    if want and df.seed.nunique() != want:
        probs.append("expected %d seeds, found %d" % (want, df.seed.nunique()))
    return probs


def figure(df, prim, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, p in enumerate(prim):
        arm = p["contrast"].split(" - ")[0]
        a, b = pair(df, "true_val", arm, "C")
        d = a - b
        ax[i].axhline(0, color="k", lw=.8)
        ax[i].scatter(np.random.default_rng(0).normal(0, .03, len(d)), d, s=14, alpha=.6)
        ax[i].errorbar([0], [d.mean()], yerr=[[d.mean() - p["ci_lo"]], [p["ci_hi"] - d.mean()]], fmt="o", color="k", capsize=6)
        ax[i].set_title("%s\nmean %+.5f, CI [%+.5f, %+.5f]" % (p["contrast"], p["mean_diff"], p["ci_lo"], p["ci_hi"]), fontsize=9)
        ax[i].set_xticks([]); ax[i].set_ylabel("paired difference of TRUE mean validation of the selected architecture")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None, truth=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--records")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--margin", type=float, default=0.0005)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    with open(os.path.join(a.exp, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    cells, errors = load_cells(a.exp)
    if not cells:
        print("ANALYSIS ABORTED: no successful seed cells; no result files were written.")
        detail = first_error_message(a.exp)
        if detail:
            print("FIRST ERROR:\n%s" % detail)
        return 1
    expected = set(int(s) for s in manifest.get("seeds", []))
    actual = set(int(c["seed"]) for c in cells)
    missing = sorted(expected - actual)
    if errors or missing:
        print("ANALYSIS ABORTED: run is incomplete (%d error file(s), %d missing seed cell(s)); "
              "no result files were written." % (errors, len(missing)))
        if missing:
            print("MISSING SEEDS: %s" % missing[:10])
        detail = first_error_message(a.exp)
        if detail:
            print("FIRST ERROR:\n%s" % detail)
        return 1
    if truth is None:
        from outcomes import Outcomes
        truth = Outcomes(a.records).val_test_means
    df = outcomes_table(cells, truth)
    os.makedirs(a.results_dir, exist_ok=True)
    confirmatory = manifest.get("stage") == "confirmatory" and str(manifest.get("config_version", "")).endswith("-frozen")
    print("stage=%s config=%s -> %s" % (manifest.get("stage"), manifest.get("config_version"),
          "CONFIRMATORY analysis" if confirmatory else "NOT confirmatory (dev/draft): descriptive only"))
    probs = integrity(df, errors, manifest)
    for p in probs:
        print("INTEGRITY PROBLEM:", p)
    df.to_csv(os.path.join(a.results_dir, "per_seed_outcomes.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    summ = df.groupby("arm").agg(seeds=("seed", "count"), true_val=("true_val", "mean"), true_val_sd=("true_val", "std"),
                                 true_test=("true_test", "mean"), estimate_minus_true=("estimate_minus_true", "mean"),
                                 calls=("calls", "mean"), verification_calls=("verification_calls_used", "mean"),
                                 rank_changes=("rank_changes", "mean"), differs_from_A=("differs_from_A", "mean")).reindex(list(ARMS))
    summ.to_csv(os.path.join(a.results_dir, "summary_by_arm.csv"))
    print("\n== per arm (means over seeds) ==\n" + summ.round(5).to_string())
    prim, expl = run_stats(df, a.margin, a.alpha, a.n_boot)
    cols = ["family", "contrast", "metric", "n", "mean_diff", "sd_diff", "ci_lo", "ci_hi", "wins", "ties", "losses", "wilcoxon_p",
            "wilcoxon_p_holm", "d_z", "mde80", "decision"]
    allst = pd.DataFrame(prim + expl)[cols]
    allst.to_csv(os.path.join(a.results_dir, "paired_stats.csv"), index=False)
    print("\n== PRIMARY family (Holm over 2; margin +/-%.4f) ==\n" % a.margin + allst[allst.family == "confirmatory"].round(5).to_string(index=False))
    print("\n== exploratory / report-only ==\n" + allst[allst.family != "confirmatory"].round(5).to_string(index=False))
    dec = {"stage": manifest.get("stage"), "config_version": manifest.get("config_version"), "confirmatory": confirmatory,
           "n_seeds": int(df.seed.nunique()), "integrity_problems": probs, "margin": a.margin, "alpha": a.alpha,
           "decisions": {p["contrast"]: {"decision": p["decision"], "mean_diff": p["mean_diff"], "ci": [p["ci_lo"], p["ci_hi"]],
                                         "p_holm": p["wilcoxon_p_holm"], "n": p["n"],
                                         "detectable_nonzero": bool(p["wilcoxon_p_holm"] < a.alpha and (p["ci_lo"] > 0 or p["ci_hi"] < 0))}
                         for p in prim}}
    with open(os.path.join(a.results_dir, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=1)
    if not a.no_figures:
        figure(df, prim, os.path.join(a.results_dir, "paired_differences.png"))
    print("\nREMINDER: test values are report-only; 'true' = mean of the 3 stored repetitions; for B the primary metric is the very"
          " criterion B selects on (see 06, section 5).")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
