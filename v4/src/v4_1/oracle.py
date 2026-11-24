"""V4.1 OFFLINE oracle analysis (REPORT-ONLY, post-hoc / exploratory). Run AFTER the confirmatory run and analyze.py.

  python v4/src/v4_1/oracle.py --exp v4/experiments/v4_1/confirmatory --records ./datas/nasbench_only108.tfrecord \
         --results-dir v4/results/v4_1

It is the ONLY V4 module that reads benchmark ground truth (true mean over the 3 repeats at 108 epochs). Nothing in
runner.py / analyze.py imports it, and it never feeds a decision of the preregistered analysis (checked by a test).
Per (arm, seed, condition) it reports, for the architecture the GA SELECTED by observed validation:
  oracle_selected_val_mean / _test_mean   true mean validation / test of that architecture
  selection_bias                           observed validation of the selected draw - true mean validation (winner's curse)
and, over the architectures visited in the BRANCH phase of that condition (shared-phase architectures are not logged
individually): oracle_discovery_val_mean, the true mean val of the best-true-val architecture and its true mean test.
Post-hoc extra (NOT preregistered, labelled as such): auc_unique76 = mean over k=1..76 of the observed best-so-far after the
k-th unique-new architecture (Condition 1 only). Everything here is exploratory; confirmatory conclusions stay as in analyze.py.
Needs the real nasbench + TF (like the runner). Python 3.7.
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

from common import metrics as M                         # noqa: E402
from common.jsonl import read_jsonl                     # noqa: E402
from common.stats import holm, paired_stats             # noqa: E402

TAGS = {"c1": "c1_unique76", "c2": "c2_calls76"}
CONTRASTS = [("c1", "d1", "cached_vanilla"), ("c2", "d1", "cached_vanilla"),
             ("c2", "d1", "original_vanilla"), ("c2", "cached_vanilla", "original_vanilla")]
PAIR_METRICS = ["oracle_selected_test_mean", "oracle_selected_val_mean", "oracle_discovery_val_mean", "selection_bias"]


def make_lookup(records):
    """hash -> (true mean validation, true mean test) at 108 epochs over the repeats (same as addons/v3_report)."""
    from nasbench import api
    nb = api.NASBench(records)
    cache = {}

    def lookup(h):
        if h not in cache:
            runs = nb.computed_statistics[h][108]
            cache[h] = (float(np.mean([r["final_validation_accuracy"] for r in runs])),
                        float(np.mean([r["final_test_accuracy"] for r in runs])))
        return cache[h]
    return lookup


def compute_table(exp, lookup):
    rows = []
    cdir = os.path.join(exp, "cells")
    for fn in sorted(os.listdir(cdir)):
        if not fn.endswith(".json") or fn.endswith(".error.json"):
            continue
        with open(os.path.join(cdir, fn), encoding="utf-8") as f:
            c = json.load(f)
        arm, seed = c["method_id"], c["seed"]
        raw = os.path.join(exp, "raw", "%s__%d.evals.jsonl" % (arm, seed))
        ev = read_jsonl(raw) if os.path.exists(raw) else []
        shared_max = [h["best_so_far"] for h in c["history"] if h["generation"] == 1][0]
        for short, tag in TAGS.items():
            e = c[tag]
            if e is None:
                continue
            if short == "c1":
                kept, _ = M.truncate_at_unique(ev, 76)
            else:
                kept, _ = M.prefix_calls(ev, 76)
            sel_v, sel_t = lookup(e["selected_hash"])
            visited = {x["canonical_hash"] for x in kept}
            true = {h: lookup(h) for h in visited}
            best_h = max(true, key=lambda h: true[h][0]) if true else None
            curve = [v for _, v in M.best_curve(shared_max, kept, "unique")] if short == "c1" else []
            rows.append({"arm": arm, "seed": seed, "cond": short, "obs_best_val": e["best_val"],
                         "obs_selected_val": e["selected_val"], "obs_selected_test": e["selected_test"],
                         "oracle_selected_val_mean": sel_v, "oracle_selected_test_mean": sel_t,
                         "selection_bias": e["selected_val"] - sel_v,
                         "oracle_discovery_val_mean": true[best_h][0] if best_h else np.nan,
                         "oracle_discovery_test_of_best_val_mean": true[best_h][1] if best_h else np.nan,
                         "n_visited_branch": len(visited),
                         "auc_unique76": float(np.mean(curve)) if len(curve) == 76 else np.nan})
    return pd.DataFrame(rows)


def paired_table(df, n_boot=20000):
    out = []
    for cond, a, b in CONTRASTS:
        metrics = PAIR_METRICS + (["auc_unique76"] if cond == "c1" else [])
        for m in metrics:
            x = df[(df.arm == a) & (df.cond == cond)].set_index("seed")[m].astype(float)
            y = df[(df.arm == b) & (df.cond == cond)].set_index("seed")[m].astype(float)
            both = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
            if len(both) < 3:
                continue
            st = paired_stats(both.a.values, both.b.values, n_boot=n_boot)
            st.update(cond=cond, contrast="%s - %s" % (a, b), metric=m,
                      status="post-hoc (not preregistered)" if m == "auc_unique76" else "exploratory, report-only")
            out.append(st)
    res = pd.DataFrame(out)
    if len(res):
        res["wilcoxon_p_holm"] = holm(res["wilcoxon_p"].to_numpy())
    return res


def run(exp, lookup, results_dir, n_boot=20000):
    agg = os.path.join(results_dir, "aggregated")
    os.makedirs(agg, exist_ok=True)
    df = compute_table(exp, lookup)
    df.to_csv(os.path.join(agg, "oracle_cells.csv"), index=False)
    by_arm = df.groupby(["cond", "arm"])[["obs_selected_val", "oracle_selected_val_mean", "selection_bias",
                                          "obs_selected_test", "oracle_selected_test_mean", "oracle_discovery_val_mean",
                                          "oracle_discovery_test_of_best_val_mean", "n_visited_branch"]].mean().reset_index()
    by_arm.to_csv(os.path.join(agg, "oracle_by_arm.csv"), index=False)
    res = paired_table(df, n_boot)
    res.to_csv(os.path.join(agg, "oracle_paired_stats.csv"), index=False)
    return df, by_arm, res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--results-dir", default="v4/results/v4_1")
    ap.add_argument("--n-boot", type=int, default=20000)
    a = ap.parse_args(argv)
    df, by_arm, res = run(a.exp, make_lookup(a.records), a.results_dir, a.n_boot)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("cells analysed:", len(df))
    print("\n== per condition and arm (means over seeds) ==\n" + by_arm.round(5).to_string(index=False))
    cols = ["cond", "contrast", "metric", "n", "mean_diff", "ci_lo", "ci_hi", "wins", "ties", "losses",
            "wilcoxon_p", "wilcoxon_p_holm", "d_z", "status"]
    print("\n== paired differences (EXPLORATORY / post-hoc; Holm within this list only) ==\n" + res[cols].round(5).to_string(index=False))
    print("\nREPORT-ONLY: these numbers do not change the preregistered conclusions of v4_1_report.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
