"""V4.1 analysis (preregistration 03, sections 6-8). Reads <exp>/cells, <exp>/raw, <exp>/manifest.json; writes tables,
decision.json and figures under --results-dir. Needs only numpy/pandas/scipy (+matplotlib for figures); no nasbench.

  python v4/src/v4_1/analyze.py --exp v4/experiments/v4_1/confirmatory --results-dir v4/results/v4_1

Confirmatory family = {H-C1, H-C2}, Holm over the two Wilcoxon p-values. Everything else is exploratory and labelled so.
Test accuracy and oracle values are REPORT-ONLY (never used for a decision). Python 3.7.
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
sys.path.insert(0, str(ROOT / "v4" / "src"))

from common import metrics as M                      # noqa: E402
from common.jsonl import read_jsonl                  # noqa: E402
from common.stats import classify, holm, paired_stats   # noqa: E402

ARMS = ("original_vanilla", "cached_vanilla", "d1")
TAGS = {"c1": "c1_unique76", "c2": "c2_calls76"}
METRICS = ["best_val", "unique_new", "dup_fraction", "selected_val", "selected_test", "n_calls"]


def load_cells(exp):
    rows, errors = [], 0
    d = os.path.join(exp, "cells")
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".error.json"):
            errors += 1
        elif fn.endswith(".json"):
            with open(os.path.join(d, fn), encoding="utf-8") as f:
                rows.append(json.load(f))
    return rows, errors


def per_seed_table(cells):
    out = []
    for c in cells:
        hist = {h["generation"]: h["best_so_far"] for h in c["history"]}
        r = {"arm": c["method_id"], "seed": c["seed"], "common_hash": c["common_hash"], "termination": c["termination_reason"],
             "branch_generations": c["branch_generations"], "calls_total": c["summary"]["calls"],
             "benchmark_calls_total": c["summary"]["benchmark_calls"], "cache_hits_total": c["summary"]["cache_hits"],
             "unique_new_total": c["summary"]["unique_new"], "d1_fallbacks": c["d1_fallbacks"],
             "valid_rate": c["valid_rate"], "wall_time_s": c["wall_time_s"], "n_flags": len(c["integrity_flags"]),
             "shared_best_val": hist.get(1)}
        for short, tag in TAGS.items():
            e = c[tag]
            r[short + "_reached"] = e is not None
            for m in METRICS:
                r["%s_%s" % (short, m)] = np.nan if e is None else (np.nan if e[m] is None else e[m])
        out.append(r)
    return pd.DataFrame(out)


def integrity(df, errors, manifest):
    problems = []
    if errors:
        problems.append("%d error cells present" % errors)
    if (df.n_flags > 0).any():
        problems.append("cells with integrity flags: %s" % df[df.n_flags > 0][["arm", "seed"]].values.tolist()[:5])
    per_arm = df.groupby("arm")["seed"].nunique()
    if per_arm.nunique() != 1:
        problems.append("different number of seeds per arm: %s" % per_arm.to_dict())
    bad = df.groupby("seed")["common_hash"].nunique()
    if (bad > 1).any():
        problems.append("seeds with inconsistent common population: %s" % bad[bad > 1].index.tolist()[:5])
    want = len(manifest.get("seeds", []))
    if want and per_arm.min() != want:
        problems.append("expected %d seeds per arm, found %s" % (want, per_arm.to_dict()))
    return problems


def pair(df, short, metric, arm_a, arm_b):
    col = "%s_%s" % (short, metric)
    a = df[df.arm == arm_a].set_index("seed")[col].astype(float)
    b = df[df.arm == arm_b].set_index("seed")[col].astype(float)
    both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    return both.a.values, both.b.values, int(len(a) - len(both))


def run_stats(df, margin, alpha, n_boot):
    prim = []
    for short, hyp in (("c1", "H-C1"), ("c2", "H-C2")):
        a, b, dropped = pair(df, short, "best_val", "d1", "cached_vanilla")
        st = paired_stats(a, b, n_boot=n_boot)
        st.update(hypothesis=hyp, condition=short, contrast="d1 - cached_vanilla", metric="best_val",
                  incomplete_pairs_dropped=dropped, family="confirmatory")
        prim.append(st)
    ph = holm([p["wilcoxon_p"] for p in prim])
    for p, h in zip(prim, ph):
        p["wilcoxon_p_holm"] = float(h)
        p["decision"] = classify(p, h, margin, alpha)
    expl = []
    for short in ("c2", "c1"):
        for arm_a, arm_b in (("d1", "cached_vanilla"), ("d1", "original_vanilla"), ("cached_vanilla", "original_vanilla")):
            if short == "c1" and "original_vanilla" in (arm_a, arm_b):
                continue                                           # Condition 1 is defined for cached_vanilla and d1 only
            for m in ("best_val", "unique_new", "dup_fraction", "selected_test"):
                if (short, m, arm_a, arm_b) == ("c1", "best_val", "d1", "cached_vanilla") or \
                        (short, m, arm_a, arm_b) == ("c2", "best_val", "d1", "cached_vanilla"):
                    continue                                       # already in the confirmatory family
                a, b, dropped = pair(df, short, m, arm_a, arm_b)
                if len(a) < 3:
                    continue
                st = paired_stats(a, b, n_boot=n_boot)
                st.update(hypothesis="-", condition=short, contrast="%s - %s" % (arm_a, arm_b), metric=m,
                          incomplete_pairs_dropped=dropped, family="exploratory")
                expl.append(st)
    if expl:
        for st, h in zip(expl, holm([e["wilcoxon_p"] for e in expl])):
            st["wilcoxon_p_holm"] = float(h)
            st["decision"] = "exploratory"
    return prim, expl


def arm_summary(df):
    g = df.groupby("arm")
    cols = {"seeds": ("seed", "count"), "gens_mean": ("branch_generations", "mean"), "calls_mean": ("calls_total", "mean"),
            "benchmark_calls_mean": ("benchmark_calls_total", "mean"), "unique_new_mean": ("unique_new_total", "mean"),
            "fallbacks_mean": ("d1_fallbacks", "mean"), "valid_rate_mean": ("valid_rate", "mean"),
            "wall_s_mean": ("wall_time_s", "mean"), "c1_best_mean": ("c1_best_val", "mean"), "c1_best_sd": ("c1_best_val", "std"),
            "c2_best_mean": ("c2_best_val", "mean"), "c2_best_sd": ("c2_best_val", "std"),
            "c2_unique_mean": ("c2_unique_new", "mean"), "c2_dup_frac_mean": ("c2_dup_fraction", "mean")}
    out = g.agg(**cols)
    out["termination"] = g["termination"].agg(lambda s: json.dumps(s.value_counts().to_dict()))
    out["wall_s_per_unique"] = out["wall_s_mean"] / out["unique_new_mean"]
    return out.reset_index()


def curves(exp, df):
    """Mean best-so-far vs unique-new (<=76) and vs calls (<=76), and unique-new vs calls, per arm."""
    res = {a: {"unique": [], "calls": [], "uniq_calls": []} for a in ARMS}
    for r in df.itertuples():
        p = os.path.join(exp, "raw", "%s__%d.evals.jsonl" % (r.arm, r.seed))
        if not os.path.exists(p):
            continue
        ev = read_jsonl(p)
        sh = r.shared_best_val
        if r.arm != "original_vanilla":
            kept, ok = M.truncate_at_unique(ev, 76)
            if ok:
                res[r.arm]["unique"].append([v for _, v in M.best_curve(sh, kept, "unique")])
        kept, ok = M.prefix_calls(ev, 76)
        if ok:
            res[r.arm]["calls"].append([v for _, v in M.best_curve(sh, kept, "calls")])
            res[r.arm]["uniq_calls"].append([e["unique_new_count"] for e in kept])
    return res


def figures(exp, df, prim, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cv = curves(exp, df)
    col = {"original_vanilla": "tab:gray", "cached_vanilla": "tab:blue", "d1": "tab:red"}

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, p in enumerate(prim):
        short = p["condition"]
        a, b, _ = pair(df, short, "best_val", "d1", "cached_vanilla")
        d = a - b
        ax[i].axhline(0, color="k", lw=.8)
        ax[i].scatter(np.random.default_rng(0).normal(0, .03, len(d)), d, s=14, alpha=.6)
        ax[i].errorbar([0], [d.mean()], yerr=[[d.mean() - p["ci_lo"]], [p["ci_hi"] - d.mean()]], fmt="o", color="k", capsize=6)
        ax[i].set_title("%s: D1 - Cached Vanilla (%s)\nmean %+.5f, CI [%+.5f, %+.5f]" % (
            p["hypothesis"], "76 unique" if short == "c1" else "76 calls", p["mean_diff"], p["ci_lo"], p["ci_hi"]), fontsize=9)
        ax[i].set_xticks([]); ax[i].set_ylabel("paired difference of final best-so-far validation")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "paired_differences.png"), dpi=150); plt.close(fig)

    for key, xlabel, fname, arms, title in (
            ("unique", "unique-new architectures evaluated", "best_vs_unique.png", ("cached_vanilla", "d1"),
             "Condition 1: best-so-far validation vs unique architectures"),
            ("calls", "evaluation calls", "best_vs_calls.png", ARMS, "Condition 2: best-so-far validation vs evaluation calls")):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for arm in arms:
            arrs = [c for c in cv[arm][key] if len(c) == 76 or key == "calls"]
            if not arrs:
                continue
            L = min(len(c) for c in arrs)
            m = np.array([c[:L] for c in arrs])
            mu, se = m.mean(0), m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.zeros(L)
            ax.plot(range(1, L + 1), mu, color=col[arm], label="%s (n=%d)" % (arm, len(m)))
            ax.fill_between(range(1, L + 1), mu - se, mu + se, color=col[arm], alpha=.15)
        ax.set_xlabel(xlabel); ax.set_ylabel("mean best-so-far validation (+/- SE)"); ax.set_title(title, fontsize=9)
        ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(outdir, fname), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for arm in ARMS:
        arrs = cv[arm]["uniq_calls"]
        if arrs:
            m = np.array(arrs)
            ax.plot(range(1, m.shape[1] + 1), m.mean(0), color=col[arm], label="%s (n=%d)" % (arm, len(m)))
    ax.set_xlabel("evaluation calls"); ax.set_ylabel("mean unique-new architectures")
    ax.set_title("Unique architectures obtained within the 76-call budget", fontsize=9)
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(outdir, "unique_vs_calls.png"), dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--results-dir", default="v4/results/v4_1")
    ap.add_argument("--margin", type=float, default=0.001)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    with open(os.path.join(a.exp, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    cells, errors = load_cells(a.exp)
    df = per_seed_table(cells)
    agg, figd = os.path.join(a.results_dir, "aggregated"), os.path.join(a.results_dir, "figures")
    os.makedirs(agg, exist_ok=True); os.makedirs(figd, exist_ok=True)
    confirmatory = str(manifest.get("config_version", "")).endswith("-frozen")
    print("config version: %s -> %s" % (manifest.get("config_version"),
          "CONFIRMATORY analysis" if confirmatory else "NOT confirmatory (draft/pilot): descriptive only"))
    probs = integrity(df, errors, manifest)
    for p in probs:
        print("INTEGRITY PROBLEM:", p)
    df.to_csv(os.path.join(agg, "per_seed.csv"), index=False)
    summ = arm_summary(df)
    summ.to_csv(os.path.join(agg, "summary_by_arm.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n== per-arm summary (means over seeds) ==\n" + summ.round(5).to_string(index=False))
    prim, expl = run_stats(df, a.margin, a.alpha, a.n_boot)
    cols = ["family", "hypothesis", "condition", "contrast", "metric", "n", "incomplete_pairs_dropped", "mean_diff", "sd_diff",
            "ci_lo", "ci_hi", "wins", "ties", "losses", "wilcoxon_p", "wilcoxon_p_holm", "sign_p", "d_z", "mde80", "decision"]
    allst = pd.DataFrame(prim + expl)[cols]
    allst.to_csv(os.path.join(agg, "paired_stats.csv"), index=False)
    print("\n== CONFIRMATORY (Holm over H-C1, H-C2; margin +/-%.4f) ==" % a.margin)
    print(allst[allst.family == "confirmatory"].round(5).to_string(index=False))
    if len(expl):
        print("\n== EXPLORATORY (descriptive; Holm within this list, not confirmatory) ==")
        print(allst[allst.family == "exploratory"].round(5).to_string(index=False))
    dec = {"config_version": manifest.get("config_version"), "confirmatory": confirmatory, "n_seeds": int(df.seed.nunique()),
           "integrity_problems": probs, "margin": a.margin, "alpha": a.alpha,
           "decisions": {p["hypothesis"]: {"decision": p["decision"], "mean_diff": p["mean_diff"], "ci": [p["ci_lo"], p["ci_hi"]],
                                           "p_holm": p["wilcoxon_p_holm"], "n": p["n"],
                                           "detectable_nonzero": bool(p["wilcoxon_p_holm"] < a.alpha and (p["ci_lo"] > 0 or p["ci_hi"] < 0))}
                         for p in prim}}
    with open(os.path.join(a.results_dir, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=1)
    if not a.no_figures:
        figures(a.exp, df, prim, figd)
        print("\nfigures written to", figd)
    print("\nREMINDER: test/oracle values are report-only; H-C1 does not match generations/proposals (A20).")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
