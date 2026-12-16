import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)


def _load(name, rel):
    """Load a v4_2 module under a UNIQUE name: v4_1 and v4_2 both have an `analyze.py`, so a plain `import analyze` is ambiguous."""
    import importlib.util
    path = os.path.join(SRC, rel)
    sys.path.insert(0, os.path.dirname(path))               # v4_2 siblings (outcomes, verify) must be importable by analyze.py
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("v42_analyze", os.path.join("v4_2", "analyze.py"))
V = _load("v42_verify", os.path.join("v4_2", "verify.py"))


def fake_cells(n=30, effect_b=0.0012, effect_r=0.0, noise=0.0008):
    import numpy as np
    rng = np.random.default_rng(3)
    cells, truth = [], {}
    for s in range(n):
        base = 0.940 + rng.normal(0, 0.001)
        sel = {}
        for arm, eff in (("A", -0.0003), ("C", 0.0), ("B_distinct", effect_b), ("B_requery", effect_r)):
            h = "%s_%d" % (arm, s)
            truth[h] = (base + eff + rng.normal(0, noise), 0.935 + rng.normal(0, 0.001))
            if arm in ("A", "C"):
                sel[arm] = {"chosen": h, "calls": 68 if arm == "A" else 76, "observed_best": truth[h][0] + 0.003}
            else:
                sel[arm] = {"chosen": h, "calls_used": 8, "ambiguous_matches": 0, "chosen_rank0": 1, "chosen_est0": truth[h][0] + 0.003,
                            "chosen_final_estimate": truth[h][0], "rank_changes": 2, "finalists": []}
        cells.append({"seed": s, "selections": sel, "integrity_flags": []})
    return cells, truth


class TestAnalysisLogic(unittest.TestCase):
    def test_decisions_and_columns(self):
        cells, truth = fake_cells(n=60, effect_b=0.0015, effect_r=0.0)
        df = A.outcomes_table(cells, lambda h: truth[h])
        self.assertEqual(set(df.arm), set(A.ARMS))
        prim, expl = A.run_stats(df, 0.0005, 0.05, 2000)
        d = {p["contrast"]: p for p in prim}
        self.assertEqual(d["B_distinct - C"]["decision"], "B_better")
        self.assertNotEqual(d["B_requery - C"]["decision"], "B_better")
        self.assertEqual({e["family"] for e in expl}, {"exploratory", "report-only (test)"})
        b = df[df.arm == "B_distinct"].iloc[0]
        self.assertAlmostEqual(b.estimate_minus_true, 0.0)
        self.assertEqual(b.calls, 68 + 8)

    def test_end_to_end_files_and_labels(self):
        d = tempfile.mkdtemp()
        try:
            exp, res = os.path.join(d, "exp"), os.path.join(d, "res")
            os.makedirs(os.path.join(exp, "cells"))
            cells, truth = fake_cells(n=12)
            for c in cells:
                with open(os.path.join(exp, "cells", "seed__%d.json" % c["seed"]), "w", encoding="utf-8") as f:
                    json.dump(c, f)
            with open(os.path.join(exp, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"stage": "dev", "config_version": "1.0-draft", "seeds": list(range(12))}, f)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = A.main(["--exp", exp, "--results-dir", res, "--n-boot", "500"], truth=lambda h: truth[h])
            self.assertEqual(rc, 0)
            with open(os.path.join(res, "decision.json"), encoding="utf-8") as f:
                dec = json.load(f)
            self.assertFalse(dec["confirmatory"])                           # dev + draft is never labelled confirmatory
            for f in ("per_seed_outcomes.csv", "summary_by_arm.csv", "paired_stats.csv", "paired_differences.png"):
                self.assertTrue(os.path.exists(os.path.join(res, f)), f)
        finally:
            shutil.rmtree(d, True)

    def test_analyze_aborts_cleanly_when_no_seed_succeeded(self):
        d = tempfile.mkdtemp()
        try:
            exp, res = os.path.join(d, "exp"), os.path.join(d, "res")
            os.makedirs(os.path.join(exp, "cells"))
            with open(os.path.join(exp, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"stage": "dev", "config_version": "1.0-draft", "seeds": [7]}, f)
            with open(os.path.join(exp, "cells", "seed__7.error.json"), "w", encoding="utf-8") as f:
                json.dump({"seed": 7, "error": "synthetic failure", "traceback": "trace details"}, f)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                rc = A.main(["--exp", exp, "--results-dir", res], truth=lambda _h: self.fail("truth must not be read"))
            self.assertEqual(rc, 1)
            self.assertIn("no successful seed cells", output.getvalue())
            self.assertIn("synthetic failure", output.getvalue())
            self.assertFalse(os.path.exists(res))
        finally:
            shutil.rmtree(d, True)

    def test_analyze_aborts_on_partial_seed_set_before_reading_truth(self):
        d = tempfile.mkdtemp()
        try:
            exp, res = os.path.join(d, "exp"), os.path.join(d, "res")
            os.makedirs(os.path.join(exp, "cells"))
            cells, _ = fake_cells(n=1)
            with open(os.path.join(exp, "cells", "seed__0.json"), "w", encoding="utf-8") as f:
                json.dump(cells[0], f)
            with open(os.path.join(exp, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"stage": "dev", "config_version": "1.0-draft", "seeds": [0, 1]}, f)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                rc = A.main(["--exp", exp, "--results-dir", res], truth=lambda _h: self.fail("truth must not be read"))
            self.assertEqual(rc, 1)
            self.assertIn("MISSING SEEDS: [1]", output.getvalue())
            self.assertFalse(os.path.exists(res))
        finally:
            shutil.rmtree(d, True)


class TestGroundTruthIsolation(unittest.TestCase):
    def test_verify_exposes_validation_only(self):
        class NB(object):
            computed_statistics = {"h": {108: [{"final_validation_accuracy": 0.94, "final_test_accuracy": 0.93},
                                               {"final_validation_accuracy": 0.95, "final_test_accuracy": 0.92}]}}
        b = V.BenchmarkRepeats(NB())
        self.assertEqual(b.validation("h"), [0.94, 0.95])
        self.assertEqual([m for m in dir(b) if not m.startswith("_")], ["validation"])

    def test_only_verify_and_outcomes_read_the_benchmark(self):
        banned = re.compile(r"computed_statistics|get_metrics_from|fixed_statistics")
        for rel in ("v4_2/runner.py", "v4_2/analyze.py", "common/selection.py", "common/tracking.py", "common/metrics.py",
                    "common/stats.py", "common/proposals.py", "common/protocol.py", "common/canon.py", "common/jsonl.py"):
            with open(os.path.join(SRC, rel), encoding="utf-8") as f:
                self.assertIsNone(banned.search(f.read()), rel)
        with open(os.path.join(SRC, "v4_2", "verify.py"), encoding="utf-8") as f:
            self.assertNotIn("test_accuracy", f.read().replace("test accuracy is deliberately not exposed", ""))


class TestRunnerGates(unittest.TestCase):
    """Needs the repo modules (selfmade, addons) and nasbench: skipped elsewhere, runs on the user's machine."""
    @classmethod
    def setUpClass(cls):
        try:
            sys.path.insert(0, os.path.join(HERE, "..", ".."))
            import importlib.util
            spec = importlib.util.spec_from_file_location("v42_runner", os.path.join(SRC, "v4_2", "runner.py"))
            cls.mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.mod)
        except Exception as e:
            raise unittest.SkipTest("runner not importable here: %r" % (e,))

    def test_confirmatory_refused_on_draft_config(self):
        d = tempfile.mkdtemp()
        try:
            frozen_cfg = os.path.join(HERE, "..", "configs", "v4_2.yaml")
            cfg = os.path.join(d, "v4_2_draft.yaml")
            with open(frozen_cfg, encoding="utf-8") as f:
                config_text = f.read()
            self.assertIn('version: "1.0-frozen"', config_text)
            with open(cfg, "w", encoding="utf-8") as f:
                f.write(config_text.replace('version: "1.0-frozen"', 'version: "1.0-draft"', 1))
            with self.assertRaises(SystemExit) as cm:
                self.mod.main(["run", "--config", cfg, "--stage", "confirmatory", "--out", os.path.join(d, "x")])
            self.assertIn("REFUSED", str(cm.exception))
            with self.assertRaises(SystemExit) as cm:
                self.mod.main(["run", "--config", cfg, "--stage", "dev", "--out", os.path.join(d, "y")])     # dev without --allow-draft
            self.assertIn("draft", str(cm.exception))
        finally:
            shutil.rmtree(d, True)

    def test_frozen_v41_seed_call_is_aliased_without_editing_v3(self):
        from selfmade import nbcore
        self.assertTrue(hasattr(self.mod.nb101, "set_seed"))
        self.assertIs(self.mod.nb101.set_seed, nbcore.set_seed)

    def test_stale_error_removed_only_for_successful_cells(self):
        d = tempfile.mkdtemp()
        try:
            cells = os.path.join(d, "cells")
            os.makedirs(cells)
            with open(os.path.join(cells, "seed__1.json"), "w", encoding="utf-8") as f:
                json.dump({"seed": 1, "status": "ok"}, f)
            with open(os.path.join(cells, "seed__1.error.json"), "w", encoding="utf-8") as f:
                json.dump({"seed": 1, "error": "stale"}, f)
            with open(os.path.join(cells, "seed__2.error.json"), "w", encoding="utf-8") as f:
                json.dump({"seed": 2, "error": "current"}, f)
            self.mod.clear_stale_errors(d, [1, 2])
            self.assertFalse(os.path.exists(os.path.join(cells, "seed__1.error.json")))
            self.assertTrue(os.path.exists(os.path.join(cells, "seed__2.error.json")))
            self.assertEqual(self.mod.incomplete_seeds(d, [1, 2]), [2])
        finally:
            shutil.rmtree(d, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
