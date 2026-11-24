import hashlib
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src", "v4_1"))

import oracle as O                                   # noqa: E402
from test_analysis import fabricate                  # noqa: E402


def fake_lookup(h):
    """Deterministic fake ground truth: depends only on the hash string."""
    d = int(hashlib.sha256(h.encode()).hexdigest()[:8], 16) / float(16 ** 8)
    return 0.93 + 0.02 * d, 0.925 + 0.02 * d


class TestOracle(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.exp, self.res = os.path.join(self.d, "exp"), os.path.join(self.d, "res")
        fabricate(self.exp, n_seeds=8)

    def tearDown(self):
        shutil.rmtree(self.d, True)

    def test_table_columns_and_consistency(self):
        df, by_arm, res = O.run(self.exp, fake_lookup, self.res, n_boot=500)
        self.assertEqual(len(df), 8 * (3 + 2))                     # c2 for 3 arms + c1 for 2 arms, per seed
        r = df[(df.arm == "d1") & (df.cond == "c2")].iloc[0]
        import json
        with open(os.path.join(self.exp, "cells", "d1__%d.json" % r.seed), encoding="utf-8") as f:
            c = json.load(f)
        want_v, want_t = fake_lookup(c["c2_calls76"]["selected_hash"])
        self.assertAlmostEqual(r.oracle_selected_val_mean, want_v)
        self.assertAlmostEqual(r.oracle_selected_test_mean, want_t)
        self.assertAlmostEqual(r.selection_bias, c["c2_calls76"]["selected_val"] - want_v)
        self.assertTrue(df[df.cond == "c1"].auc_unique76.notna().all())
        self.assertTrue(df[df.cond == "c2"].auc_unique76.isna().all())
        self.assertTrue((df.oracle_discovery_val_mean >= df.groupby(["arm", "seed", "cond"]).oracle_selected_val_mean.transform("min") - 1).all())
        for f in ("oracle_cells.csv", "oracle_by_arm.csv", "oracle_paired_stats.csv"):
            self.assertTrue(os.path.exists(os.path.join(self.res, "aggregated", f)), f)
        self.assertIn("status", res.columns)
        self.assertEqual(set(res.status), {"exploratory, report-only", "post-hoc (not preregistered)"})

    def test_ground_truth_is_isolated(self):
        """Only oracle.py may touch benchmark ground truth; runner/analyze/common must not."""
        banned = re.compile(r"computed_statistics|get_metrics_from|fixed_statistics|^\s*(import|from)\s+\S*oracle", re.I | re.M)
        base = os.path.join(HERE, "..", "src")
        for rel in ("v4_1/runner.py", "v4_1/analyze.py", "common/tracking.py", "common/metrics.py", "common/proposals.py",
                    "common/protocol.py", "common/canon.py", "common/stats.py", "common/jsonl.py"):
            with open(os.path.join(base, rel), encoding="utf-8") as f:
                self.assertIsNone(banned.search(f.read()), rel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
