"""Exploratory V4.2 C_mean analysis; never changes the preregistered B-C conclusions.

The V4.2 raw branch logs omit the shared warm-up observations. This script replays
the exact shared phase for each seed and requires the stored common_hash to match
before it computes any post-hoc selection comparisons.
"""
from __future__ import print_function

import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V4_SRC = os.path.join(ROOT, "v4", "src")
for path in (ROOT, V4_SRC, os.path.join(V4_SRC, "v4_2")):
    if path not in sys.path:
        sys.path.insert(0, path)

from selfmade import nb101  # noqa: E402
from addons import exp_runner as R  # noqa: E402
from common.canon import make_key_fn  # noqa: E402
from common.selection import argmax_observed, build_by_arch, initial_estimates  # noqa: E402
from common.stats import holm, paired_stats  # noqa: E402
from common.tracking import seeded_from_common  # noqa: E402


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_events(path):
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    return events


def true_means(nasbench, arch_hash, epochs=108):
    runs = nasbench.computed_statistics[arch_hash][epochs]
    return (float(np.mean([x["final_validation_accuracy"] for x in runs])),
            float(np.mean([x["final_test_accuracy"] for x in runs])))


def replay_and_select(exp, records, config_path=None):
    config_path = config_path or os.path.join(ROOT, "v4", "configs", "v4_2.yaml")
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(exp, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("stage") != "confirmatory" or manifest.get("config_version") != "1.0-frozen":
        raise ValueError("C_mean requires the frozen confirmatory V4.2 run")
    seeds = [int(s) for s in manifest.get("seeds", [])]
    if seeds != [int(s) for s in cfg["seeds"]["confirmatory"]["values"]]:
        raise ValueError("manifest seed list does not match the frozen V4.2 config")

    space = nb101.NASBench101Space()
    evaluator = nb101.NASBench101Evaluator(records, space)
    key_fn = make_key_fn(space)
    rows, replay_hashes = [], []
    by_seed = {}
    for seed in seeds:
        stem = "seed__%d" % seed
        cell = load_json(os.path.join(exp, "cells", stem + ".json"))
        events = load_events(os.path.join(exp, "raw", stem + ".evals.jsonl"))
        if len(events) < int(cfg["selection"]["search_calls_c"]):
            raise ValueError("seed %d has only %d branch evaluations" % (seed, len(events)))

        common = R.build_common(seed, space, evaluator)
        replay_hash = R.common_hash(common)
        if replay_hash != cell.get("common_hash"):
            raise ValueError("seed %d common_hash mismatch: replay=%s stored=%s" %
                             (seed, replay_hash, cell.get("common_hash")))
        shared = [(key, float(result["validation_accuracy"]))
                  for key, result in seeded_from_common(common, key_fn, nb101.GenomeNB101)]
        by = build_by_arch(shared, events, int(cfg["selection"]["search_calls_c"]))

        selected_c = argmax_observed(by)
        recorded_c = cell["selections"]["C"]["chosen"]
        if selected_c != recorded_c:
            raise ValueError("seed %d replayed pool does not reproduce recorded C selection" % seed)
        c_best = max(by[selected_c])
        if abs(c_best - float(cell["selections"]["C"]["observed_best"])) > 1e-12:
            raise ValueError("seed %d replayed C score does not match recorded score" % seed)

        estimates = initial_estimates(by)
        # Dict insertion order is first-seen architecture order (Python 3.7); max keeps the first on ties,
        # matching the stable tie convention used by the selection module.
        chosen_mean = max(estimates, key=estimates.get)
        choices = {
            "C": (recorded_c, float(cell["selections"]["C"]["observed_best"])),
            "C_mean": (chosen_mean, estimates[chosen_mean]),
            "B_distinct": (cell["selections"]["B_distinct"]["chosen"],
                           float(cell["selections"]["B_distinct"]["chosen_final_estimate"])),
            "B_requery": (cell["selections"]["B_requery"]["chosen"],
                          float(cell["selections"]["B_requery"]["chosen_final_estimate"])),
        }
        by_seed[seed] = choices
        replay_hashes.append({"seed": seed, "stored_common_hash": cell["common_hash"], "replay_common_hash": replay_hash})

    # All selections are fixed and replay hashes checked before true benchmark values are read.
    for seed in seeds:
        for arm, (arch_hash, estimate) in by_seed[seed].items():
            val, test = true_means(evaluator.nasbench, arch_hash)
            rows.append({"seed": seed, "arm": arm, "architecture_hash": arch_hash,
                         "observed_estimate": estimate, "true_val": val, "true_test_report_only": test,
                         "changed_from_C": arch_hash != by_seed[seed]["C"][0],
                         "calls": int(cfg["selection"]["search_calls_c"])})
    return pd.DataFrame(rows), replay_hashes


def statistics(df, n_boot=20000):
    pairs = [("C_mean", "C", "true_val", "C_mean - C"),
             ("B_distinct", "C_mean", "true_val", "B_distinct - C_mean"),
             ("B_requery", "C_mean", "true_val", "B_requery - C_mean")]
    results = []
    for arm_a, arm_b, metric, contrast in pairs:
        a = df[df.arm == arm_a].set_index("seed")[metric].sort_index()
        b = df[df.arm == arm_b].set_index("seed")[metric].sort_index()
        both = pd.concat([a, b], axis=1, join="inner").dropna()
        st = paired_stats(both.iloc[:, 0].values, both.iloc[:, 1].values, n_boot=n_boot, seed=0)
        st.update({"family": "exploratory (post-hoc)", "contrast": contrast, "metric": metric})
        results.append(st)
    adjusted = holm([x["wilcoxon_p"] for x in results])
    for item, p_adj in zip(results, adjusted):
        item["wilcoxon_p_holm_exploratory"] = float(p_adj)
    return pd.DataFrame(results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-boot", type=int, default=20000)
    args = parser.parse_args(argv)
    df, replays = replay_and_select(args.exp, args.records)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "per_seed_cmean.csv"), index=False)
    stats_df = statistics(df, n_boot=args.n_boot)
    stats_df.to_csv(os.path.join(args.out, "paired_stats_cmean.csv"), index=False)
    with open(os.path.join(args.out, "common_replay_hashes.json"), "w", encoding="utf-8") as f:
        json.dump(replays, f, indent=2)
    c = df[df.arm == "C"].set_index("seed")
    cm = df[df.arm == "C_mean"].set_index("seed")
    summary = {"stage": "post-hoc exploratory", "seeds": int(df.seed.nunique()),
               "c_mean_changed_architecture_fraction": float((cm.architecture_hash != c.architecture_hash).mean()),
               "true_val_means": df.groupby("arm").true_val.mean().to_dict(),
               "true_test_means_report_only": df.groupby("arm").true_test_report_only.mean().to_dict(),
               "verified_common_replays": len(replays), "all_common_hashes_matched": True,
               "primary_v4_2_decision_unchanged": True}
    with open(os.path.join(args.out, "summary_cmean.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(stats_df[["contrast", "n", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "wilcoxon_p_holm_exploratory"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
