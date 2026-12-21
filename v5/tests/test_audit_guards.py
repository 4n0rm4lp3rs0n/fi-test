"""Independent Stage 1 audit guards for V5 isolation, test-label safety, and determinism."""
import ast
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from v5.src import algorithms, budget, data, features_v5, operators, surrogate
from v5.src.algorithms import AlgorithmConfig, BRANCHES, run_algorithm
from v5.src.data import SearchSpaceData, load_search_space

ROOT = Path(__file__).resolve().parents[2]
SEARCH_MODULES = (
    ROOT / "v5" / "src" / "features_v5.py",
    ROOT / "v5" / "src" / "budget.py",
    ROOT / "v5" / "src" / "operators.py",
    ROOT / "v5" / "src" / "surrogate.py",
    ROOT / "v5" / "src" / "algorithms.py",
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
FROZEN_V1_V4_PREFIXES = (
    "selfmade/",
    "addons/",
    "v4/",
    "v4_runs/",
    "eda_results/",
    "datas/",
)


def _make_synthetic_nb201_space(n_archs: int = 160, seed: int = 7) -> SearchSpaceData:
    """Create a small deterministic NB201-shaped SearchSpaceData for fast audit checks."""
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
    val_true_high = np.clip(base + rng.normal(0.0, 0.02, size=n_archs), 0.05, 0.95).astype(np.float32)
    val_trials_low = val_true_low[:, None]
    noise = rng.normal(0.0, 0.01, size=(n_archs, 3)).astype(np.float32)
    val_trials_high = np.clip(val_true_high[:, None] + noise, 0.05, 0.99).astype(np.float32)
    val_true_high = val_trials_high.mean(axis=1).astype(np.float32)

    for arr in (hashes_arr, raw_arr, struct_arr, val_true_low, val_true_high, val_trials_low, val_trials_high):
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
        train_time_low=None,
        train_time_high=None,
    )


class AuditGuardTests(unittest.TestCase):
    def test_ast_and_literal_test_isolation_in_search_modules(self):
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

    def test_no_torch_or_pth_and_no_test_fields_on_search_space_data(self):
        data_src = (ROOT / "v5" / "src" / "data.py").read_text(encoding="utf-8")
        data_tree = ast.parse(data_src, filename="data.py")
        for node in ast.walk(data_tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for tok in BANNED_HEAVY_PTH_TOKENS:
                    self.assertNotIn(tok, mod)
                    for n in names:
                        self.assertNotIn(tok, n)
            elif isinstance(node, ast.Attribute) and node.attr == "load":
                if isinstance(node.value, ast.Name):
                    self.assertNotEqual(node.value.id, "torch")
        for field_name in SearchSpaceData.__dataclass_fields__.keys():
            for bad in BANNED_TEST_TOKENS:
                self.assertNotIn(bad, field_name)

    def test_n_jobs_one_enforced_in_surrogate(self):
        surr_src = (ROOT / "v5" / "src" / "surrogate.py").read_text(encoding="utf-8")
        tree = ast.parse(surr_src, filename="surrogate.py")
        n_jobs_values = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "n_jobs":
                        if isinstance(kw.value, ast.Num):
                            n_jobs_values.append(kw.value.n)
                        elif hasattr(ast, "Constant") and isinstance(kw.value, ast.Constant):
                            n_jobs_values.append(kw.value.value)
                        else:
                            n_jobs_values.append("NON_CONSTANT")
        self.assertTrue(n_jobs_values)
        self.assertTrue(all(v == 1 for v in n_jobs_values), msg="Found non-1 n_jobs: %s" % n_jobs_values)

    def test_dynamic_load_report_only_test_forbidden_during_search(self):
        space = _make_synthetic_nb201_space(n_archs=120, seed=11)
        cfg = AlgorithmConfig(
            max_epochs=5000,
            n_init=8,
            pop_size=8,
            pool_size=12,
            n_warmup=10,
            n_min_cf=6,
            oof_folds=3,
            n_estimators=20,
            l_low_nb201=6,
            k_prom=2,
        )

        def _forbid(*args, **kwargs):
            raise AssertionError("load_report_only_test must NEVER be called during search")

        with patch.object(data, "load_report_only_test", side_effect=_forbid):
            for branch in BRANCHES:
                res = run_algorithm(space, branch, seed=50001, config=cfg)
                self.assertLessEqual(res.budget_epochs_used, res.budget_epochs_cap)
                self.assertEqual(len(res.init_hashes), cfg.n_init)

    def test_dynamic_val_true_high_mutation_invariance_all_branches(self):
        space_orig = _make_synthetic_nb201_space(n_archs=160, seed=23)
        inverted = (1.0 - space_orig.val_true_high).astype(np.float32)
        inverted.setflags(write=False)
        space_mut = replace(space_orig, val_true_high=inverted)

        cfg = AlgorithmConfig(
            max_epochs=5600,
            n_init=8,
            pop_size=8,
            pool_size=14,
            n_warmup=10,
            n_min_cf=6,
            oof_folds=3,
            n_estimators=25,
            l_low_nb201=6,
            k_prom=2,
        )
        for branch in BRANCHES:
            r1 = run_algorithm(space_orig, branch, seed=50002, config=cfg)
            r2 = run_algorithm(space_mut, branch, seed=50002, config=cfg)
            self.assertEqual(r1.selected_hash, r2.selected_hash, msg="selected_hash changed for %s" % branch)
            self.assertEqual(r1.init_hashes, r2.init_hashes, msg="init_hashes changed for %s" % branch)
            self.assertEqual(r1.budget_epochs_used, r2.budget_epochs_used)
            trace1 = [(e.step, e.hash, e.fidelity, e.cum_epochs, e.val_obs, e.is_new_unique) for e in r1.events]
            trace2 = [(e.step, e.hash, e.fidelity, e.cum_epochs, e.val_obs, e.is_new_unique) for e in r2.events]
            self.assertEqual(trace1, trace2, msg="Search trace depended on val_true_high for %s" % branch)

    def test_v5b_struct_low_branch_and_no_cf_or_high_prom(self):
        self.assertIn("v5b_struct_low", BRANCHES)
        self.assertIn("v5b_2stage", BRANCHES)
        space = _make_synthetic_nb201_space(n_archs=140, seed=31)
        cfg = AlgorithmConfig(
            max_epochs=5000,
            n_init=8,
            pop_size=8,
            pool_size=12,
            n_warmup=10,
            n_min_cf=6,
            oof_folds=3,
            n_estimators=20,
            l_low_nb201=6,
            k_prom=2,
        )
        res = run_algorithm(space, "v5b_struct_low", seed=99001, config=cfg)
        self.assertLessEqual(res.budget_epochs_used, res.budget_epochs_cap)
        self.assertTrue(len(res.pool_diagnostics) > 0)
        self.assertTrue(all(d.get("stage") == "low" for d in res.pool_diagnostics))
        self.assertFalse(any(d.get("stage") == "high_prom" for d in res.pool_diagnostics))
        self.assertFalse(any(bool(d.get("cf_used")) for d in res.pool_diagnostics))

    def test_ast_scan_extract_nb201_train_times_and_run_confirmatory(self):
        banned_torch = ("torch", "NASBench201API", "nas_201_api")
        banned_runner_str = banned_torch + (
            "NAS-Bench-201-v1_1-096897.pth",
            "load_report_only_test",
            "ReportOnlyTestData",
            "ori-test",
            "x-test",
            "ori_test",
            "x_test",
            "test_accuracy",
            "final_test_accuracy",
            "test_true",
        )
        tools_to_scan = (
            (ROOT / "v5" / "tools" / "extract_nb201_train_times.py", banned_torch + BANNED_TEST_TOKENS),
            (ROOT / "v5" / "tools" / "run_confirmatory.py", banned_runner_str),
        )
        for path, banned_str_tokens in tools_to_scan:
            self.assertTrue(path.exists(), msg="Missing tool: %s" % path)
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in banned_torch + BANNED_TEST_TOKENS:
                            self.assertNotIn(bad, alias.name, msg="%s imports %s" % (path.name, alias.name))
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in banned_torch + BANNED_TEST_TOKENS:
                        self.assertNotIn(bad, mod, msg="%s imports from %s" % (path.name, mod))
                    for alias in node.names:
                        for bad in banned_torch + BANNED_TEST_TOKENS:
                            self.assertNotIn(bad, alias.name, msg="%s imports %s" % (path.name, alias.name))
                elif isinstance(node, ast.Name):
                    for bad in BANNED_TEST_TOKENS:
                        self.assertNotEqual(node.id, bad, msg="%s references %s" % (path.name, bad))
                elif isinstance(node, ast.Attribute):
                    for bad in BANNED_TEST_TOKENS:
                        self.assertNotEqual(node.attr, bad, msg="%s accesses .%s" % (path.name, bad))
                elif isinstance(node, ast.Str):
                    for bad in banned_str_tokens:
                        self.assertNotIn(bad, node.s, msg="%s literal contains %s" % (path.name, bad))
                elif hasattr(ast, "Constant") and isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for bad in banned_str_tokens:
                        self.assertNotIn(bad, node.value, msg="%s literal contains %s" % (path.name, bad))

    def test_nb201_train_times_npz_search_safe_keys(self):
        npz_path = ROOT / "v5_runs" / "cache" / "nb201_train_times.npz"
        self.assertTrue(npz_path.exists(), msg="Missing %s" % npz_path)
        expected_keys = {
            "hashes",
            "cifar100_12_trials",
            "cifar100_200_trials",
            "imagenet16_120_12_trials",
            "imagenet16_120_200_trials",
        }
        with np.load(str(npz_path), allow_pickle=False) as z:
            keys = set(z.files)
        self.assertEqual(keys, expected_keys)
        for k in keys:
            self.assertNotIn("test", k.lower())
            self.assertNotIn("valid", k.lower())

    def test_confirmatory_config_seed_disjointness(self):
        cfg_path = ROOT / "v5" / "configs" / "confirmatory_v5.json"
        self.assertTrue(cfg_path.exists(), msg="Missing %s" % cfg_path)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertTrue(cfg.get("confirmatory") is True)
        sr = cfg["seed_range"]
        self.assertEqual((sr["start"], sr["end"], sr["count"]), (20265001, 20265180, 180))
        conf_set = set(range(sr["start"], sr["end"] + 1))
        pilot_set = set(range(50001, 50021))
        self.assertEqual(len(conf_set & pilot_set), 0)
        self.assertIn("v5b_struct_low", cfg["algos"])

    def test_real_load_search_space_has_no_test_attrs_and_v1_v4_git_clean(self):
        space = load_search_space("nb201_cifar100")
        for bad in BANNED_TEST_TOKENS:
            self.assertFalse(hasattr(space, bad))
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
            for prefix in FROZEN_V1_V4_PREFIXES:
                self.assertFalse(
                    rel.startswith(prefix),
                    msg="Frozen V1-V4/data path modified in git status: %s" % rel,
                )


if __name__ == "__main__":
    unittest.main()
