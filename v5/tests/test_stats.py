"""Unit tests for v5/src/stats.py (metrics, AUAC fairness, Speedup-to-Target, stats, and test isolation)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v5.src.stats import (
    apply_holm_to_contrasts,
    attach_report_only_test,
    build_incumbent_trajectory,
    compute_auac,
    compute_hitting_budget,
    compute_pilot_targets,
    compute_run_diagnostics,
    compute_speedup_summary,
    holm_bonferroni,
    paired_bootstrap_ci,
    summarize_experiment_runs,
    summarize_paired_contrast,
    wilcoxon_signed_rank,
)
from v5.tools.run_confirmatory import (
    compute_file_sha256,
    load_json,
    run_confirmatory,
    verify_preregistration_lock,
)
from v5.tools.run_pilot import (
    build_algo_config,
    parse_budgets,
    parse_seeds,
    summarize_task_runs,
)


def _ev(step, h, fid, ep_cost, cum_ep, v_obs, v_true, time_cost=None, cum_time=None, new_u=True):
    return {
        "step": step,
        "hash": h,
        "dedup_key": h,
        "fidelity": fid,
        "epochs_cost": ep_cost,
        "cum_epochs": cum_ep,
        "time_cost": time_cost,
        "cum_time": cum_time,
        "val_obs": v_obs,
        "val_true_high": v_true,
        "is_new_unique": new_u,
    }


class TestStatsMetrics(unittest.TestCase):
    def test_observed_only_incumbent_selection_never_uses_oracle(self):
        # Arch A has lower true val (0.60) but higher observed val (0.75) than B (true 0.70, obs 0.65).
        events = [
            _ev(0, "A", "high", 10, 10, 0.75, 0.60),
            _ev(1, "B", "high", 10, 20, 0.65, 0.70),
        ]
        traj = build_incumbent_trajectory(events, budget_cap=20)
        self.assertEqual(traj["final_hash"], "A")
        self.assertAlmostEqual(traj["final_true_val"], 0.60, places=9)

    def test_auac_primary_vs_confirmed_high_2stage_fairness(self):
        # Stage 1: [0, 20) low evals (A at b=10, true=0.60; B at b=20, obs_low=0.80, true=0.70)
        # Stage 2: [20, 40] high eval of B at b=40 (obs=0.72, true=0.70)
        # Exact primary AUAC over [0, 40]:
        #   [0, 10): 0.0 -> 0
        #   [10, 20): 0.60 * 10 = 6.0
        #   [20, 40]: 0.70 * 20 = 14.0
        #   Total = 20.0 / 40 = 0.50
        # Exact confirmed_high_auac over [0, 40]:
        #   [0, 40): 0.0
        #   [40, 40]: 0
        #   Total = 0.0
        events = [
            _ev(0, "A", "low", 10, 10, 0.50, 0.60),
            _ev(1, "B", "low", 10, 20, 0.80, 0.70),
            _ev(2, "B", "high", 20, 40, 0.72, 0.70),
        ]
        auac = compute_auac(events, budget_cap=40, confirmed_high_only=False)
        conf_auac = compute_auac(events, budget_cap=40, confirmed_high_only=True)
        self.assertAlmostEqual(auac, 0.50, places=9)
        self.assertAlmostEqual(conf_auac, 0.0, places=9)

        # Now add an earlier high eval at b=30, ending at 50
        events2 = [
            _ev(0, "A", "low", 10, 10, 0.50, 0.60),
            _ev(1, "B", "low", 10, 20, 0.80, 0.70),
            _ev(2, "B", "high", 10, 30, 0.72, 0.70),
            _ev(3, "C", "high", 20, 50, 0.85, 0.80),
        ]
        # confirmed_high_auac: [0,30)=0, [30,50)=0.70*20=14.0 -> 14/50 = 0.28
        conf2 = compute_auac(events2, budget_cap=50, confirmed_high_only=True)
        self.assertAlmostEqual(conf2, 0.28, places=9)

    def test_speedup_to_target_requires_confirmed_high_and_censors(self):
        # B has val_true_high=0.75 at low eval b=10, but isn't confirmed at high until b=30.
        events = [
            _ev(0, "B", "low", 10, 10, 0.80, 0.75),
            _ev(1, "B", "high", 20, 30, 0.74, 0.75),
        ]
        hit_conf = compute_hitting_budget(events, budget_cap=40, tau=0.72, confirmed_high_only=True)
        self.assertTrue(hit_conf["hit"])
        self.assertFalse(hit_conf["censored"])
        self.assertAlmostEqual(hit_conf["b_hit"], 30.0, places=9)

        # Unreached target -> right-censored at budget_cap=40
        miss = compute_hitting_budget(events, budget_cap=40, tau=0.90, confirmed_high_only=True)
        self.assertFalse(miss["hit"])
        self.assertTrue(miss["censored"])
        self.assertAlmostEqual(miss["b_hit"], 40.0, places=9)

        # Speedup summary
        d1_hits = [
            {"hit": True, "b_hit": 30.0, "censored": False},
            {"hit": True, "b_hit": 40.0, "censored": False},
            {"hit": False, "b_hit": 40.0, "censored": True},
        ]
        al_hits = [
            {"hit": True, "b_hit": 15.0, "censored": False},
            {"hit": True, "b_hit": 20.0, "censored": False},
            {"hit": True, "b_hit": 25.0, "censored": False},
        ]
        sp = compute_speedup_summary(d1_hits, al_hits)
        self.assertEqual(sp["median_status"], "uncensored")
        self.assertAlmostEqual(sp["speedup_median"], 40.0 / 20.0, places=9)
        self.assertEqual(sp["wins_faster"], 3)

    def test_holm_bonferroni_and_paired_stats(self):
        adj = holm_bonferroni([0.001, 0.04, 0.03, 0.50])
        self.assertAlmostEqual(adj[0], 0.004, places=9)
        self.assertAlmostEqual(adj[2], 0.09, places=9)
        self.assertAlmostEqual(adj[1], 0.09, places=9)  # max(0.09, 2*0.04=0.08) -> 0.09
        self.assertAlmostEqual(adj[3], 0.50, places=9)

        a = [0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78]
        b = [0.69, 0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76]
        ci1 = paired_bootstrap_ci([x - y for x, y in zip(a, b)], n_boot=500, seed=0)
        ci2 = paired_bootstrap_ci([x - y for x, y in zip(a, b)], n_boot=500, seed=0)
        self.assertEqual(ci1, ci2)
        self.assertAlmostEqual(ci1[0], 0.02, places=9)
        self.assertLess(wilcoxon_signed_rank([x - y for x, y in zip(a, b)]), 0.02)

        c = summarize_paired_contrast(a, b, n_boot=500, boot_seed=0)
        self.assertEqual(c["wins"], 8)
        self.assertEqual(c["losses"], 0)
        res_holm = apply_holm_to_contrasts([c, dict(c, wilcoxon_p=0.20)])
        self.assertAlmostEqual(res_holm[1]["holm_p"], 0.20, places=9)

    def test_run_diagnostics_and_report_only_test(self):
        events = [
            _ev(0, "H1", "low", 12, 12, 0.40, 0.60, time_cost=5.0, cum_time=5.0),
            _ev(1, "H2", "low", 12, 24, 0.55, 0.72, time_cost=6.0, cum_time=11.0),
            _ev(2, "H3", "low", 12, 36, 0.50, 0.68, time_cost=5.5, cum_time=16.5),
            _ev(3, "H2", "high", 200, 236, 0.73, 0.72, time_cost=100.0, cum_time=116.5),
        ]
        run_res = {
            "seed": 50001,
            "task_id": "nb201_cifar100",
            "branch": "v5c",
            "budget_epochs_cap": 236,
            "budget_epochs_used": 236,
            "budget_time_used": 116.5,
            "events": events,
            "pool_diagnostics": [{"n_archive": 20, "pool_hashes": [], "pred_mu": [], "cf_used": True}],
            "selected_hash": "H2",
            "cpu_search_sec": 0.25,
            "cpu_surrogate_sec": 0.75,
        }
        diag = compute_run_diagnostics(run_res, space=None, budget_time_cap=120.0)
        self.assertEqual(diag["unique_low"], 3)
        self.assertEqual(diag["unique_high"], 1)
        self.assertAlmostEqual(diag["promotion_recall_10"], 1.0, places=9)
        self.assertAlmostEqual(diag["winners_curse_gap"], 0.01, places=9)
        self.assertAlmostEqual(diag["final_true_val_time"], 0.72, places=9)
        self.assertAlmostEqual(diag["cf_active_frac"], 1.0, places=9)
        self.assertAlmostEqual(diag["cpu_sec_per_seed"], 0.25, places=9)

        targets = compute_pilot_targets([0.70, 0.72, 0.74])
        self.assertAlmostEqual(targets["tau_med"], 0.72, places=9)

        class _FakeTest:
            def get(self, h):
                return {"ori_test": 0.715 if h == "H2" else 0.5, "x_test": 0.718}

        enriched = attach_report_only_test([diag], "nb201_cifar100", test_loader=lambda _t: _FakeTest())
        self.assertAlmostEqual(enriched[0]["test_ori_true"], 0.715, places=9)
        self.assertAlmostEqual(enriched[0]["test_x_true"], 0.718, places=9)

    def test_pilot_parsers_and_summarize_task_runs(self):
        self.assertEqual(parse_seeds("50001..50003"), [50001, 50002, 50003])
        self.assertEqual(parse_budgets("base,ext"), [("base_76x", 76), ("ext_150x", 150)])
        cfg201 = build_algo_config("nb201_cifar100", e_high=200, e_low=12, mult=76)
        cfg101 = build_algo_config("nb101_cifar10", e_high=108, e_low=36, mult=150)
        self.assertEqual(cfg201.budget_multiplier, 76)
        self.assertAlmostEqual(cfg201.r_low_nb201, 0.30)
        self.assertEqual(cfg101.budget_multiplier, 150)
        self.assertAlmostEqual(cfg101.r_low_nb101, 0.50)

        # Synthetic 3-seed, 2-branch paired summary with wall-clock time
        raw_runs = []
        for s_idx, s in enumerate([50001, 50002, 50003]):
            raw_runs.append({
                "seed": s, "task_id": "nb101_cifar10", "branch": "d1",
                "budget_epochs_cap": 216, "budget_epochs_used": 216, "budget_time_used": 100.0 + s_idx,
                "events": [_ev(0, "A", "high", 108, 108, 0.90, 0.90, 50.0, 50.0),
                           _ev(1, "B", "high", 108, 216, 0.91, 0.91, 50.0 + s_idx, 100.0 + s_idx)],
                "pool_diagnostics": [], "selected_hash": "B", "cpu_search_sec": 0.1, "cpu_surrogate_sec": 0.0,
            })
            raw_runs.append({
                "seed": s, "task_id": "nb101_cifar10", "branch": "v5c",
                "budget_epochs_cap": 216, "budget_epochs_used": 216, "budget_time_used": 80.0 + s_idx,
                "events": [_ev(0, "C", "low", 36, 36, 0.85, 0.92, 15.0, 15.0),
                           _ev(1, "C", "high", 108, 144, 0.93, 0.925, 45.0, 60.0)],
                "pool_diagnostics": [], "selected_hash": "C", "cpu_search_sec": 0.2, "cpu_surrogate_sec": 0.3,
            })

        class _FakeTest:
            def get(self, h):
                return {"ori_test": 0.92 if h == "C" else 0.905, "x_test": None}

        summ, rows = summarize_task_runs(
            task_id="nb101_cifar10",
            budget_label="test",
            budget_epochs_cap=216,
            raw_runs=raw_runs,
            seeds=[50001, 50002, 50003],
            algos=["d1", "v5c"],
            space=None,
            n_boot=200,
            boot_seed=0,
            test_loader=lambda _t: _FakeTest(),
        )
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(summ["contrasts_vs_d1"]["v5c"]["final_true_val"]["mean_diff"], 0.015, places=9)
        self.assertIsNotNone(summ["speedup_to_target_time"])
        self.assertAlmostEqual(summ["branches"]["v5c"]["report_only_test_ori_mean"], 0.92, places=9)

    def test_end_to_end_pilot_dry_run_2_seeds(self):
        from v5.tools.run_pilot import run_pilot

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pilot_dry"
            report = run_pilot(
                tasks=["nb201_cifar100"],
                seeds=[50001, 50002],
                budgets=[("base_76x", 76)],
                algos=["d1", "v5a_struct", "v5b_2stage", "v5c"],
                out_dir=out_dir,
                n_boot=200,
                boot_seed=0,
            )
            self.assertEqual(report["phase"], "exploratory_pilot")
            self.assertFalse(report["confirmatory"])
            self.assertTrue((out_dir / "pilot_summary.json").exists())
            self.assertTrue((out_dir / "pilot_manifest.json").exists())
            self.assertTrue((out_dir / "per_seed_metrics.csv").exists())
            self.assertTrue((out_dir / "raw_runs" / "nb201_cifar100_base_76x_runs.jsonl").exists())
            res_key = "nb201_cifar100__base_76x"
            summ = report["results"][res_key]
            self.assertEqual(summ["n_seeds"], 2)
            self.assertIsNotNone(summ["branches"]["v5c"]["report_only_test_ori_mean"])
            self.assertIsNotNone(summ["branches"]["v5c"]["online_pool_spearman_mean"])
            self.assertIsNotNone(summ["speedup_to_target_time"])

    def test_confirmatory_locked_targets_and_mechanism_family(self):
        cfg = load_json(ROOT / "v5" / "configs" / "confirmatory_v5.json")
        self.assertEqual(cfg["phase"], "confirmatory")
        self.assertTrue(cfg["confirmatory"])
        self.assertEqual(cfg["seed_range"]["count"], 180)
        self.assertIn("v5b_struct_low", cfg["algos"])
        self.assertNotIn("v5b_2stage", cfg["algos"])

        algos = ["d1", "random_mf", "v5a_raw", "v5a_struct", "v5b_interleaved", "v5b_struct_low", "v5c"]
        raw_runs = []
        for s_idx, s in enumerate([99001, 99002, 99003]):
            for b_idx, b in enumerate(algos):
                v_high = 0.70 + 0.002 * b_idx + 0.001 * s_idx
                raw_runs.append({
                    "seed": s,
                    "task_id": "nb201_cifar100",
                    "branch": b,
                    "budget_epochs_cap": 212,
                    "budget_epochs_used": 212,
                    "budget_time_used": 100.0 + s_idx + (0.0 if b == "d1" else -10.0),
                    "init_hashes": ["H0"],
                    "events": [
                        _ev(0, "H0", "low" if "mf" in b or "v5b" in b or b == "v5c" else "high", 12, 12, 0.50, 0.65, 5.0, 5.0),
                        _ev(1, "H1_" + b, "high", 200, 212, v_high, v_high, 80.0, 85.0),
                    ],
                    "pool_diagnostics": [],
                    "selected_hash": "H1_" + b,
                    "cpu_search_sec": 0.1,
                    "cpu_surrogate_sec": 0.05,
                })

        class _FakeTest:
            def get(self, h):
                return {"ori_test": 0.71, "x_test": 0.712}

        locked = {"tau_med": 0.701, "tau_q25": 0.699, "tau_99pct": 0.694}
        summ, rows = summarize_experiment_runs(
            task_id="nb201_cifar100",
            budget_label="conf_76x",
            budget_epochs_cap=212,
            raw_runs=raw_runs,
            seeds=[99001, 99002, 99003],
            algos=algos,
            space=None,
            locked_targets=locked,
            primary_family_pairs=cfg["primary_family_2x2"],
            mechanism_family_pairs=cfg["mechanism_family_decomp"],
            n_boot=200,
            boot_seed=0,
            test_loader=lambda _t: _FakeTest(),
        )
        self.assertEqual(len(rows), len(algos) * 3)
        self.assertEqual(summ["target_source"], "locked_from_pilot")
        self.assertAlmostEqual(summ["targets"]["tau_med"], 0.701, places=9)
        self.assertEqual(len(summ["primary_family_2x2_holm"]), 4)
        self.assertEqual(len(summ["mechanism_family_decomp_holm"]), 4)
        self.assertIsNotNone(summ["primary_family_2x2_time_holm"])
        self.assertIsNotNone(summ["speedup_to_target_time"])

    def test_confirmatory_lock_and_blindness_guards(self):
        cfg_path = ROOT / "v5" / "configs" / "confirmatory_v5.json"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Missing lock must fail closed
            with self.assertRaises(RuntimeError):
                verify_preregistration_lock(lock_path=tmp_path / "missing.json", root_dir=ROOT)

            # Valid mini-lock passes, tampered file fails
            target_f = tmp_path / "dummy.txt"
            target_f.write_text("hello", encoding="utf-8")
            mini_lock = tmp_path / "lock.json"
            mini_lock.write_text(
                json.dumps({
                    "code_and_config_sha256": {"dummy.txt": compute_file_sha256(target_f)},
                    "data_and_cache_sha256": {},
                }),
                encoding="utf-8",
            )
            info = verify_preregistration_lock(lock_path=mini_lock, root_dir=tmp_path)
            self.assertEqual(info["status"], "PASS")
            target_f.write_text("tampered", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_preregistration_lock(lock_path=mini_lock, root_dir=tmp_path)

            # Smoke test guards forbid confirmatory seeds, pilot seeds, and v5_runs/confirmatory out_dir
            with self.assertRaises(ValueError):
                run_confirmatory(
                    config_path=cfg_path,
                    out_dir=tmp_path / "out",
                    seeds_override=[20265001],
                    allow_unlocked_smoke=True,
                )
            with self.assertRaises(ValueError):
                run_confirmatory(
                    config_path=cfg_path,
                    out_dir=tmp_path / "out",
                    seeds_override=[50001],
                    allow_unlocked_smoke=True,
                )
            with self.assertRaises(ValueError):
                run_confirmatory(
                    config_path=cfg_path,
                    out_dir=ROOT / "v5_runs" / "confirmatory",
                    seeds_override=[99001],
                    allow_unlocked_smoke=True,
                )

    def test_confirmatory_smoke_and_resume_idempotency_scratch_99001_99002(self):
        cfg_path = ROOT / "v5" / "configs" / "confirmatory_v5.json"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_conf"
            r1 = run_confirmatory(
                config_path=cfg_path,
                out_dir=out_dir,
                tasks_override=["nb201_cifar100"],
                seeds_override=[99001, 99002],
                algos_override=["d1", "v5b_interleaved", "v5b_struct_low", "v5c"],
                allow_unlocked_smoke=True,
                require_train_times=True,
            )
            self.assertEqual(r1["phase"], "smoke_test_unlocked")
            self.assertFalse(r1["confirmatory"])
            self.assertEqual(r1["executed_seed_cells"], 2)
            self.assertEqual(r1["resumed_seed_cells"], 0)
            s1 = r1["results"]["nb201_cifar100"]
            self.assertEqual(s1["target_source"], "locked_from_pilot")
            self.assertIsNotNone(s1["budget_time_cap"])
            self.assertIsNotNone(s1["speedup_to_target_time"])
            self.assertIsNotNone(s1["branches"]["v5b_struct_low"]["final_true_val_time_mean"])
            self.assertIsNotNone(s1["branches"]["v5c"]["report_only_test_ori_mean"])

            # Resume into the exact same directory must skip execution and yield identical means
            r2 = run_confirmatory(
                config_path=cfg_path,
                out_dir=out_dir,
                tasks_override=["nb201_cifar100"],
                seeds_override=[99001, 99002],
                algos_override=["d1", "v5b_interleaved", "v5b_struct_low", "v5c"],
                allow_unlocked_smoke=True,
                require_train_times=True,
            )
            self.assertEqual(r2["executed_seed_cells"], 0)
            self.assertEqual(r2["resumed_seed_cells"], 2)
            s2 = r2["results"]["nb201_cifar100"]
            for b in ("d1", "v5b_interleaved", "v5b_struct_low", "v5c"):
                self.assertAlmostEqual(
                    s1["branches"][b]["final_true_val_mean"],
                    s2["branches"][b]["final_true_val_mean"],
                    places=12,
                )
                self.assertAlmostEqual(
                    s1["branches"][b]["auac_mean"],
                    s2["branches"][b]["auac_mean"],
                    places=12,
                )

            # Verify Equal Simulated Wall-Clock Time works on the remaining 2 tasks too
            for extra_task in ("nb201_imagenet16_120", "nb101_cifar10"):
                r_ext = run_confirmatory(
                    config_path=cfg_path,
                    out_dir=Path(tmp) / ("smoke_" + extra_task),
                    tasks_override=[extra_task],
                    seeds_override=[99001, 99002],
                    algos_override=["d1", "v5b_struct_low"],
                    allow_unlocked_smoke=True,
                    require_train_times=True,
                )
                sx = r_ext["results"][extra_task]
                self.assertIsNotNone(sx["budget_time_cap"])
                self.assertIsNotNone(sx["speedup_to_target_time"])
                self.assertIsNotNone(sx["branches"]["v5b_struct_low"]["final_true_val_time_mean"])
                print(
                    "[smoke-cpu] %s v5b_struct_low cpu_sec_per_seed=%.3fs"
                    % (extra_task, sx["branches"]["v5b_struct_low"]["cpu_sec_per_seed_mean"])
                )
            print(
                "[smoke-cpu] nb201_cifar100 v5b_struct_low cpu_sec_per_seed=%.3fs"
                % s1["branches"]["v5b_struct_low"]["cpu_sec_per_seed_mean"]
            )


if __name__ == "__main__":
    unittest.main()
