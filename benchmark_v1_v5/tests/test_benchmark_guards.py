"""Unit and audit guard tests for the V1 -> V5 Unified Benchmark suite."""
import ast
from dataclasses import replace
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_v1_v5.src.unified_stats import (
    NA_NO_SURROGATE,
    SURROGATE_BRANCHES,
    compute_unified_run_diagnostics,
)
from benchmark_v1_v5.src.v1_adapter import V1Config
from benchmark_v1_v5.src.v2_adapter import V2Config
from benchmark_v1_v5.src.v3_v4_v5_runners import UNIFIED_BRANCHES, V4Config, run_unified_branch
from benchmark_v1_v5.tools.generate_seeds import DEFAULT_MANIFEST_PATH, verify_seed_manifest
from v5.src import data, features_v5
from v5.src.algorithms import AlgorithmConfig
from v5.src.data import SearchSpaceData
from v5.tools.run_confirmatory import verify_preregistration_lock

ROOT = Path(__file__).resolve().parents[2]
SEARCH_MODULES = (
    ROOT / "benchmark_v1_v5" / "src" / "v1_adapter.py",
    ROOT / "benchmark_v1_v5" / "src" / "v2_adapter.py",
    ROOT / "benchmark_v1_v5" / "src" / "v3_v4_v5_runners.py",
    ROOT / "benchmark_v1_v5" / "tools" / "run_benchmark.py",
)
BANNED_TEST_TOKENS = (
    "load_report_only_test",
    "ReportOnlyTestData",
    "nb101_report_only_test",
    "nb201_full_accuracy_by_arch",
    "ori-test",
    "x-test",
    "ori_test",
    "x_test",
    "test_accuracy",
    "final_test_accuracy",
    "test_true",
    "test_36_mean",
    "test_108_mean",
    "test_108_trials",
)
BANNED_HEAVY_PTH_TOKENS = (
    "torch",
    "NASBench201API",
    "nas_201_api",
    "NAS-Bench-201-v1_1-096897.pth",
)
FROZEN_PREFIXES = (
    "selfmade/",
    "addons/",
    "v4/",
    "v5/",
    "v4_runs/",
    "v5_runs/",
    "eda_results/",
    "datas/",
)


def _make_synthetic_nb201_space(n_archs: int = 180, seed: int = 13) -> SearchSpaceData:
    rng = np.random.RandomState(seed)
    hashes = []
    raw_rows = []
    struct_rows = []
    seen = set()
    while len(hashes) < n_archs:
        ops = tuple(int(x) for x in rng.randint(0, 5, size=6))
        h = features_v5.nb201_arch_string(ops)
        if h in seen:
            continue
        seen.add(h)
        hashes.append(h)
        raw_rows.append(features_v5.nb201_raw_onehot(ops))
        struct_rows.append(features_v5.nb201_structural_active_features(ops))

    hashes_arr = np.array(hashes, dtype="<U128")
    raw_arr = np.array(raw_rows, dtype=np.int16)
    struct_arr = np.array(struct_rows, dtype=np.float32)

    base = 0.25 + 0.08 * struct_arr[:, 3] - 0.03 * struct_arr[:, 0]
    val_true_low = np.clip(base * 0.7 + rng.normal(0.0, 0.03, size=n_archs), 0.05, 0.95).astype(np.float32)
    val_trials_low = val_true_low[:, None]
    noise = rng.normal(0.0, 0.015, size=(n_archs, 3)).astype(np.float32)
    val_trials_high = np.clip(base[:, None] + noise, 0.05, 0.99).astype(np.float32)
    val_true_high = val_trials_high.mean(axis=1).astype(np.float32)
    train_time_low = np.full((n_archs, 1), 15.0, dtype=np.float32)
    train_time_high = np.full((n_archs, 3), 250.0, dtype=np.float32)

    for arr in (
        hashes_arr,
        raw_arr,
        struct_arr,
        val_true_low,
        val_true_high,
        val_trials_low,
        val_trials_high,
        train_time_low,
        train_time_high,
    ):
        arr.setflags(write=False)

    dedup_keys = tuple(hashes)
    return SearchSpaceData(
        task_id="nb201_cifar100",
        benchmark="nb201",
        e_low=12,
        e_high=200,
        n_archs=n_archs,
        hashes=hashes_arr,
        hash_to_idx={h: i for i, h in enumerate(dedup_keys)},
        dedup_keys=dedup_keys,
        raw=raw_arr,
        struct=struct_arr,
        raw_names=tuple("edge%d_op%d" % (e, o) for e in range(6) for o in range(5)),
        struct_names=features_v5.NB201_STRUCTURAL_NAMES,
        val_true_low=val_true_low,
        val_true_high=val_true_high,
        val_trials_low=val_trials_low,
        val_trials_high=val_trials_high,
        train_time_low=train_time_low,
        train_time_high=train_time_high,
    )


class UnifiedBenchmarkGuardTests(unittest.TestCase):
    def test_ast_test_and_pth_isolation(self):
        for path in SEARCH_MODULES:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in BANNED_HEAVY_PTH_TOKENS + BANNED_TEST_TOKENS:
                            self.assertNotIn(bad, alias.name, msg="%s imports %s" % (path.name, alias.name))
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in BANNED_HEAVY_PTH_TOKENS + BANNED_TEST_TOKENS:
                        self.assertNotIn(bad, mod, msg="%s imports from %s" % (path.name, mod))
                    for alias in node.names:
                        for bad in BANNED_HEAVY_PTH_TOKENS + BANNED_TEST_TOKENS:
                            self.assertNotIn(bad, alias.name, msg="%s imports %s" % (path.name, alias.name))
                elif isinstance(node, ast.Name):
                    for bad in BANNED_TEST_TOKENS:
                        self.assertNotEqual(node.id, bad, msg="%s references %s" % (path.name, bad))
                elif isinstance(node, ast.Attribute):
                    for bad in BANNED_TEST_TOKENS:
                        self.assertNotEqual(node.attr, bad, msg="%s accesses .%s" % (path.name, bad))
                elif isinstance(node, ast.Str):
                    for bad in BANNED_TEST_TOKENS + BANNED_HEAVY_PTH_TOKENS:
                        self.assertNotIn(bad, node.s, msg="%s literal contains %s" % (path.name, bad))
                elif hasattr(ast, "Constant") and isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for bad in BANNED_TEST_TOKENS + BANNED_HEAVY_PTH_TOKENS:
                        self.assertNotIn(bad, node.value, msg="%s literal contains %s" % (path.name, bad))

    def test_n_jobs_one_enforced_in_adapters(self):
        for path in (
            ROOT / "benchmark_v1_v5" / "src" / "v1_adapter.py",
            ROOT / "benchmark_v1_v5" / "src" / "v2_adapter.py",
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            found = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "n_jobs":
                            if isinstance(kw.value, ast.Num):
                                found.append(kw.value.n)
                            elif hasattr(ast, "Constant") and isinstance(kw.value, ast.Constant):
                                found.append(kw.value.value)
                            else:
                                found.append("NON_CONST")
            self.assertTrue(found, msg="No n_jobs=1 found in %s" % path.name)
            self.assertTrue(all(v == 1 for v in found), msg="Non-1 n_jobs in %s: %s" % (path.name, found))

    def test_all_six_branches_shared_init_budget_determinism_and_firewall(self):
        space = _make_synthetic_nb201_space(n_archs=180, seed=17)
        cfg = AlgorithmConfig(
            max_epochs=6000,
            n_init=8,
            pop_size=8,
            pool_size=12,
            n_warmup=10,
            n_estimators=20,
            l_low_nb201=6,
            k_prom=2,
        )
        v1_cfg = V1Config(n_warmup=10, refit_batches=4, n_estimators=20, diag_pool_size=12)
        v2_cfg = V2Config(min_n=8, cv_folds=3, rf_trees=20, refit_batches=2)
        v4_cfg = V4Config(search_calls=22, finalists=4, verif_repeats_per_finalist=2)

        def _forbid(*args, **kwargs):
            raise AssertionError("load_report_only_test must NEVER be called during search")

        ref_init = None
        with patch.object(data, "load_report_only_test", side_effect=_forbid):
            for branch in UNIFIED_BRANCHES:
                r1 = run_unified_branch(space, branch, seed=888001, algo_cfg=cfg, v1_cfg=v1_cfg, v2_cfg=v2_cfg, v4_cfg=v4_cfg)
                r2 = run_unified_branch(space, branch, seed=888001, algo_cfg=cfg, v1_cfg=v1_cfg, v2_cfg=v2_cfg, v4_cfg=v4_cfg)
                self.assertEqual(r1.branch, branch)
                self.assertLessEqual(r1.budget_epochs_used, r1.budget_epochs_cap)
                self.assertEqual(len(r1.init_hashes), cfg.n_init)
                if ref_init is None:
                    ref_init = r1.init_hashes
                else:
                    self.assertEqual(r1.init_hashes, ref_init, msg="init_hashes mismatch for %s" % branch)

                # Bit-exact determinism
                self.assertEqual(r1.selected_hash, r2.selected_hash, msg="Non-deterministic selected_hash for %s" % branch)
                t1 = [(e.step, e.hash, e.fidelity, e.cum_epochs, e.val_obs) for e in r1.events]
                t2 = [(e.step, e.hash, e.fidelity, e.cum_epochs, e.val_obs) for e in r2.events]
                self.assertEqual(t1, t2, msg="Non-deterministic trace for %s" % branch)

                # Diagnostics & non-surrogate Spearman label guard
                diag = compute_unified_run_diagnostics(r1, space=space)
                self.assertEqual(diag["n_trials_high"], 3)
                self.assertEqual(len(diag["val_trials_high"]), 3)
                self.assertIsNotNone(diag["found_at_cum_epochs"])
                if branch not in SURROGATE_BRANCHES:
                    self.assertIsNone(diag["online_pool_spearman_mean"])
                    self.assertEqual(diag["online_pool_spearman_label"], NA_NO_SURROGATE)

    def test_val_true_high_mutation_invariance_all_six_branches(self):
        space_orig = _make_synthetic_nb201_space(n_archs=160, seed=29)
        inverted = (1.0 - space_orig.val_true_high).astype(np.float32)
        inverted.setflags(write=False)
        space_mut = replace(space_orig, val_true_high=inverted)

        cfg = AlgorithmConfig(
            max_epochs=5200,
            n_init=8,
            pop_size=8,
            pool_size=12,
            n_warmup=10,
            n_estimators=20,
            l_low_nb201=6,
            k_prom=2,
        )
        v1_cfg = V1Config(n_warmup=10, refit_batches=4, n_estimators=20, diag_pool_size=12)
        v2_cfg = V2Config(min_n=8, cv_folds=3, rf_trees=20, refit_batches=2)
        v4_cfg = V4Config(search_calls=18, finalists=4, verif_repeats_per_finalist=2)

        for branch in UNIFIED_BRANCHES:
            r1 = run_unified_branch(space_orig, branch, seed=888002, algo_cfg=cfg, v1_cfg=v1_cfg, v2_cfg=v2_cfg, v4_cfg=v4_cfg)
            r2 = run_unified_branch(space_mut, branch, seed=888002, algo_cfg=cfg, v1_cfg=v1_cfg, v2_cfg=v2_cfg, v4_cfg=v4_cfg)
            self.assertEqual(r1.selected_hash, r2.selected_hash, msg="selected_hash leaked val_true_high in %s" % branch)
            t1 = [(e.step, e.hash, e.fidelity, e.cum_epochs, e.val_obs) for e in r1.events]
            t2 = [(e.step, e.hash, e.fidelity, e.cum_epochs, e.val_obs) for e in r2.events]
            self.assertEqual(t1, t2, msg="Search trace leaked val_true_high in %s" % branch)

    def test_v4_verif_exact_68_plus_8_structure(self):
        space = _make_synthetic_nb201_space(n_archs=180, seed=41)
        cfg = AlgorithmConfig(budget_multiplier=76, n_init=10, pop_size=10, pool_size=24)
        v4_cfg = V4Config(search_calls=68, finalists=4, verif_repeats_per_finalist=2)
        res = run_unified_branch(space, "v4_verif", seed=888001, algo_cfg=cfg, v4_cfg=v4_cfg)
        self.assertEqual(len(res.events), 76)
        self.assertEqual(res.budget_epochs_used, 76 * 200)
        # First 68 events are unique D1 high evaluations
        search_hashes = [e.hash for e in res.events[:68]]
        self.assertEqual(len(set(search_hashes)), 68)
        # Last 8 events are 4 distinct finalists evaluated twice each
        verif_hashes = [e.hash for e in res.events[68:]]
        self.assertEqual(len(verif_hashes), 8)
        self.assertEqual(len(set(verif_hashes)), 4)
        for h in set(verif_hashes):
            self.assertEqual(verif_hashes.count(h), 2)
            self.assertIn(h, set(search_hashes))

    def test_seed_manifest_v5_lock_and_frozen_git_clean(self):
        man = verify_seed_manifest(DEFAULT_MANIFEST_PATH)
        self.assertEqual(man["status"], "PASS")
        self.assertEqual(man["total_seeds"], 302)
        self.assertEqual(man["overlap_count"], 0)

        lock = verify_preregistration_lock()
        self.assertEqual(lock["status"], "PASS")
        self.assertEqual(lock["checked_files"], 21)

        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            rel = line[3:].strip().replace("\\", "/")
            for prefix in FROZEN_PREFIXES:
                self.assertFalse(
                    rel.startswith(prefix),
                    msg="Frozen V1-V5/data path modified in git status: %s" % rel,
                )


if __name__ == "__main__":
    unittest.main()
