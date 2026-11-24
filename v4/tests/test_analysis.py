"""Tests for common/stats.py and v4_1/analyze.py on FABRICATED cells (code-correctness only; says nothing about V4 results)."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "src", "v4_1"))

from common import metrics as M                          # noqa: E402
from common.jsonl import write_jsonl_atomic              # noqa: E402
from common.stats import classify, holm, paired_stats    # noqa: E402
import analyze as A                                      # noqa: E402


class TestStats(unittest.TestCase):
    def test_holm_and_paired_match_exp_stats_conventions(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        r = paired_stats([1, 2, 3, 4, 5, 6.0], [0, 0, 0, 0, 0, 0.0], n_boot=2000)
        self.assertEqual((r["wins"], r["ties"], r["losses"]), (6, 0, 0))
        r = paired_stats([1.0, 2.0], [1.0, 2.0], n_boot=500)
        self.assertEqual(r["wilcoxon_p"], 1.0)

    def test_classify(self):
        base = {"mean_diff": 0.002, "ci_lo": 0.001, "ci_hi": 0.003}
        self.assertEqual(classify(base, 0.01), "D1_better")
        self.assertEqual(classify(dict(base, mean_diff=-0.002, ci_lo=-0.003, ci_hi=-0.001), 0.01), "cached_better")
        self.assertEqual(classify({"mean_diff": 0.0001, "ci_lo": -0.0004, "ci_hi": 0.0005}, 0.9), "equivalent")
        self.assertEqual(classify(base, 0.2), "inconclusive")                             # not significant after Holm
        self.assertEqual(classify({"mean_diff": 0.0004, "ci_lo": 0.0001, "ci_hi": 0.0007}, 0.01), "equivalent")
        self.assertEqual(classify({"mean_diff": 0.0006, "ci_lo": 0.0001, "ci_hi": 0.002}, 0.01), "inconclusive")  # below margin, CI wide


def make_events(rng, n_calls, dup_rate, base, effect, shared_keys):
    seen, ev, cnt = set(shared_keys), [], 0
    pool = list(seen)
    for i in range(1, n_calls + 1):
        if pool and rng.random() < dup_rate:
            k = pool[rng.integers(len(pool))]
        else:
            k = "h%d_%d" % (len(seen), rng.integers(1 << 30))
        new = k not in seen
        if new:
            seen.add(k); pool.append(k); cnt += 1
        ev.append({"call_idx": i, "canonical_hash": k, "cache_hit": False, "benchmark_call": True, "new_unique": new,
                   "unique_new_count": cnt, "validation": float(base + effect + rng.normal(0, 3e-4) + 2e-5 * cnt),
                   "test": float(base + effect - 0.002 + rng.normal(0, 3e-4)), "generation": 2 + (i - 1) // 4, "slot": None})
    return ev


def fabricate(root, n_seeds=12, effect_d1=0.0015, seeds=None):
    rng = np.random.default_rng(5)
    seeds = seeds or [1000 + s for s in range(n_seeds)]
    for sub in ("cells", "raw", "common"):
        os.makedirs(os.path.join(root, sub))
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"config_sha256": "x", "config_version": "1.0-frozen", "seeds": seeds, "evaluator": "synthetic", "caps": {}}, f)
    spec = {"original_vanilla": (0.7, 0.0, 76), "cached_vanilla": (0.7, 0.0, 400), "d1": (0.05, effect_d1, 84)}
    for s in seeds:
        shared = ["s%d_%d" % (s, i) for i in range(6)]
        shared_max = 0.94 + rng.normal(0, 1e-4)
        for arm, (dup, eff, n_calls) in spec.items():
            ev = make_events(rng, n_calls, dup, 0.94, eff, shared)
            ev1, ok1 = M.truncate_at_unique(ev, 76) if arm != "original_vanilla" else ([], False)
            ev2, ok2 = M.prefix_calls(ev, 76)

            def endpoint(evs, ok):
                if not ok:
                    return None
                sel = M.selected(evs)
                return {"best_val": M.best_so_far(shared_max, evs), "n_calls": len(evs),
                        "unique_new": sum(1 for e in evs if e["new_unique"]), "dup_fraction": M.duplicate_fraction(evs),
                        "selected_val": sel["validation"], "selected_test": sel["test"], "selected_hash": sel["canonical_hash"]}
            cell = {"experiment_id": "v4_1", "method_id": arm, "seed": s, "status": "ok", "termination_reason": "x",
                    "branch_generations": n_calls // 4, "common_hash": "ch%d" % s,
                    "summary": {"calls": len(ev), "benchmark_calls": len(ev), "cache_hits": 0, "unique_new": ev[-1]["unique_new_count"]},
                    "c1_unique76": endpoint(ev1, ok1), "c2_calls76": endpoint(ev2, ok2), "c1_reached": ok1, "c2_reached": ok2,
                    "history": [{"generation": 0, "best_so_far": shared_max - 1e-3}, {"generation": 1, "best_so_far": shared_max}],
                    "d1_fallbacks": 0, "valid_rate": 0.9, "wall_time_s": 1.0, "integrity_flags": []}
            with open(os.path.join(root, "cells", "%s__%d.json" % (arm, s)), "w", encoding="utf-8") as f:
                json.dump(cell, f)
            write_jsonl_atomic(os.path.join(root, "raw", "%s__%d.evals.jsonl" % (arm, s)), ev)
    return seeds


class TestAnalyze(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.exp, self.res = os.path.join(self.d, "exp"), os.path.join(self.d, "res")

    def tearDown(self):
        shutil.rmtree(self.d, True)

    def load_decision(self):
        with open(os.path.join(self.res, "decision.json"), encoding="utf-8") as f:
            return json.load(f)

    def run_analysis(self, figures=False):
        args = ["--exp", self.exp, "--results-dir", self.res, "--n-boot", "2000"] + ([] if figures else ["--no-figures"])
        with contextlib.redirect_stdout(io.StringIO()):                       # keep the test log short
            return A.main(args)

    def test_detects_planted_advantage_and_writes_outputs(self):
        fabricate(self.exp, n_seeds=30, effect_d1=0.0015)
        self.assertEqual(self.run_analysis(), 0)
        dec = self.load_decision()
        self.assertTrue(dec["confirmatory"])
        self.assertEqual(dec["decisions"]["H-C2"]["decision"], "D1_better")
        self.assertEqual(dec["decisions"]["H-C1"]["decision"], "D1_better")
        for f in ("per_seed.csv", "summary_by_arm.csv", "paired_stats.csv"):
            self.assertTrue(os.path.exists(os.path.join(self.res, "aggregated", f)), f)

    def test_no_effect_is_not_called_better(self):
        fabricate(self.exp, n_seeds=30, effect_d1=0.0)
        self.run_analysis()
        dec = self.load_decision()
        for h in ("H-C1", "H-C2"):
            self.assertNotEqual(dec["decisions"][h]["decision"], "D1_better")

    def test_integrity_problem_detected(self):
        seeds = fabricate(self.exp, n_seeds=8)
        os.remove(os.path.join(self.exp, "cells", "d1__%d.json" % seeds[0]))        # an arm missing a seed
        self.assertEqual(self.run_analysis(), 1)

    def test_figures_are_produced(self):
        fabricate(self.exp, n_seeds=10)
        self.assertEqual(self.run_analysis(figures=True), 0)
        for f in ("paired_differences.png", "best_vs_unique.png", "best_vs_calls.png", "unique_vs_calls.png"):
            self.assertTrue(os.path.getsize(os.path.join(self.res, "figures", f)) > 1000, f)


if __name__ == "__main__":
    unittest.main(verbosity=2)
