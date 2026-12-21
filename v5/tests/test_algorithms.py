"""Unit and integration tests for V5 budget, operators, surrogates, and algorithms."""
from __future__ import annotations

import hashlib
import random
import unittest
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from v5.src.budget import BudgetAccountant, BudgetExhaustedError
from v5.src.operators import NB201_OPS, nb201_arch_string
from v5.src.surrogate import CrossFidelityResidualSurrogate, OnlineEnsembleSurrogate
from v5.src.algorithms import BRANCHES, AlgorithmConfig, run_algorithm


@dataclass(frozen=True)
class _MockNB201Space:
    task_id: str
    benchmark: str
    e_low: int
    e_high: int
    n_archs: int
    hashes: np.ndarray
    hash_to_idx: Dict[str, int]
    dedup_keys: Tuple[str, ...]
    raw: np.ndarray
    struct: np.ndarray
    val_true_low: np.ndarray
    val_true_high: np.ndarray
    val_trials_low: np.ndarray
    val_trials_high: np.ndarray
    train_time_low: Optional[np.ndarray] = None
    train_time_high: Optional[np.ndarray] = None

    def observe(
        self,
        idx: int,
        fidelity: str,
        seed: int,
        visit_idx: int = 0,
    ) -> Tuple[float, Optional[float]]:
        trials = self.val_trials_low if fidelity == "low" else self.val_trials_high
        row = trials[int(idx)]
        valid = row[np.isfinite(row)]
        token = f"{seed}|{self.hashes[int(idx)]}|{fidelity}|{visit_idx}".encode("ascii")
        k = int(hashlib.sha256(token).hexdigest()[:8], 16) % len(valid)
        return float(valid[k]), None

    def val_true(self, idx: int, fidelity: str) -> float:
        arr = self.val_true_low if fidelity == "low" else self.val_true_high
        return float(arr[int(idx)])


def _make_mock_nb201(n_archs: int = 500, invert_high: bool = False) -> _MockNB201Space:
    rng = np.random.RandomState(123)
    hashes = []
    raw_list = []
    struct_list = []
    seen = set()
    while len(hashes) < n_archs:
        ops = tuple(int(x) for x in rng.randint(0, 5, size=6))
        h = nb201_arch_string(ops)
        if h in seen:
            continue
        seen.add(h)
        hashes.append(h)
        oh = np.zeros(30, dtype=np.int16)
        for e, op in enumerate(ops):
            oh[e * 5 + op] = 1
        raw_list.append(oh)
        counts = [float(ops.count(i)) for i in range(5)]
        feat = np.array(counts + [0.0] * 14, dtype=np.float32)
        struct_list.append(feat)

    raw = np.stack(raw_list, axis=0)
    struct = np.stack(struct_list, axis=0)
    # Construct smooth low/high signals from conv3 vs skip counts
    v_low = np.clip(0.35 + 0.05 * struct[:, 3] - 0.03 * struct[:, 0] + rng.normal(0, 0.01, n_archs), 0.05, 0.95)
    if invert_high:
        v_high = np.clip(0.55 - 0.06 * struct[:, 1] + 0.08 * struct[:, 3] + rng.normal(0, 0.005, n_archs), 0.05, 0.98)
    else:
        v_high = np.clip(v_low + 0.20 + 0.02 * struct[:, 3] + rng.normal(0, 0.005, n_archs), 0.05, 0.98)
    t_low = v_low[:, None].astype(np.float32)
    t_high = np.stack([v_high, v_high + 0.003, v_high - 0.003], axis=1).astype(np.float32)

    h_arr = np.asarray(hashes, dtype="<U128")
    return _MockNB201Space(
        task_id="nb201_mock",
        benchmark="nb201",
        e_low=12,
        e_high=200,
        n_archs=n_archs,
        hashes=h_arr,
        hash_to_idx={h: i for i, h in enumerate(hashes)},
        dedup_keys=tuple(hashes),
        raw=raw,
        struct=struct,
        val_true_low=v_low.astype(np.float32),
        val_true_high=v_high.astype(np.float32),
        val_trials_low=t_low,
        val_trials_high=t_high,
    )


class BudgetTests(unittest.TestCase):
    def test_budget_hard_cap(self) -> None:
        b = BudgetAccountant(max_epochs=224)
        self.assertTrue(b.can_afford(200))
        b.consume("high", 200, 10.5)
        self.assertEqual(b.remaining_epochs, 24)
        self.assertTrue(b.can_afford(12))
        b.consume("low", 12, 1.0)
        b.consume("low", 12, 1.0)
        self.assertEqual(b.used_epochs, 224)
        self.assertAlmostEqual(b.used_time_sec, 12.5)
        with self.assertRaises(BudgetExhaustedError):
            b.consume("low", 12)


class SurrogateTests(unittest.TestCase):
    def test_online_ensemble_and_oof_gate(self) -> None:
        rng = np.random.RandomState(0)
        X = rng.randn(40, 6).astype(np.float32)
        y = X[:, 0] * 0.2 + 0.5
        mdl = OnlineEnsembleSurrogate("et", n_estimators=20, random_state=0).fit(X, y)
        mu, std, ucb = mdl.score_ucb(X[:5], beta=0.5)
        self.assertEqual(mu.shape, (5,))
        self.assertEqual(std.shape, (5,))
        self.assertTrue(np.allclose(ucb, mu + 0.5 * std))

        # Case 1: Strong residual structure -> CF gate activates
        v_low = rng.uniform(0.4, 0.6, 32)
        v_high = v_low + 0.25 * X[:32, 0] + 0.2
        cf_on = CrossFidelityResidualSurrogate(n_estimators=30, n_min_cf=16, random_state=0).fit(X[:32], v_low, v_high)
        self.assertTrue(cf_on.cf_active)
        _, _, _, used = cf_on.score_candidates(X[32:], rng.uniform(0.4, 0.6, 8), beta=0.5)
        self.assertTrue(used)

        # Case 2: val_low is essentially exact -> CF gate falls back to val_low
        v_high_clean = v_low * 1.1 + 0.05
        cf_off = CrossFidelityResidualSurrogate(n_estimators=30, n_min_cf=16, random_state=0).fit(X[:32], v_low, v_high_clean)
        self.assertFalse(cf_off.cf_active)
        cand_low = rng.uniform(0.4, 0.6, 8)
        mu_fb, std_fb, ucb_fb, used_fb = cf_off.score_candidates(X[32:], cand_low, beta=0.5)
        self.assertFalse(used_fb)
        self.assertTrue(np.allclose(ucb_fb, cand_low))
        self.assertTrue(np.all(std_fb == 0.0))


class AlgorithmContractTests(unittest.TestCase):
    def test_all_8_branches_contracts_and_determinism(self) -> None:
        space = _make_mock_nb201(n_archs=600)
        cfg = AlgorithmConfig(
            max_epochs=6000,
            n_init=10,
            pop_size=10,
            n_estimators=20,
            n_warmup=12,
            l_low_nb201=14,
            k_prom=2,
        )
        results = {b: run_algorithm(space, b, seed=50001, config=cfg) for b in BRANCHES}

        init_ref = results["d1"].init_hashes
        self.assertEqual(len(init_ref), 10)
        for b, res in results.items():
            self.assertEqual(res.init_hashes, init_ref, msg=f"init_common mismatch on {b}")
            self.assertLessEqual(res.budget_epochs_used, res.budget_epochs_cap)
            self.assertEqual(res.budget_epochs_used, sum(e.epochs_cost for e in res.events))
            self.assertTrue(res.selected_hash in {e.hash for e in res.events})

        # D1 / V5-A deduplication: every evaluation in High must be unique
        for b in ("d1", "v5a_raw", "v5a_struct"):
            self.assertTrue(all(e.is_new_unique for e in results[b].events), msg=f"dup in {b}")

        # v5b_interleaved, v5b_struct_low, and v5c share identical low/high counts and schedule
        low_b = [e for e in results["v5b_interleaved"].events if e.fidelity == "low"]
        low_sl = [e for e in results["v5b_struct_low"].events if e.fidelity == "low"]
        low_c = [e for e in results["v5c"].events if e.fidelity == "low"]
        high_b = [e for e in results["v5b_interleaved"].events if e.fidelity == "high"]
        high_sl = [e for e in results["v5b_struct_low"].events if e.fidelity == "high"]
        high_c = [e for e in results["v5c"].events if e.fidelity == "high"]
        self.assertEqual(len(low_b), len(low_c))
        self.assertEqual(len(low_sl), len(low_c))
        self.assertEqual(len(high_b), len(high_c))
        self.assertEqual(len(high_sl), len(high_c))

        # Pool diagnostics populated for surrogate branches
        self.assertGreater(len(results["v5a_struct"].pool_diagnostics), 0)
        self.assertGreater(len(results["v5a_raw"].pool_diagnostics), 0)
        self.assertGreater(len(results["v5b_struct_low"].pool_diagnostics), 0)
        self.assertGreater(len(results["v5c"].pool_diagnostics), 0)

        # Bit-exact determinism check
        res_repeat = run_algorithm(space, "v5c", seed=50001, config=cfg)
        self.assertEqual(results["v5c"].selected_hash, res_repeat.selected_hash)
        self.assertEqual(
            [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in results["v5c"].events],
            [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in res_repeat.events],
        )

    def test_v5b_struct_low_isolation_and_v5c_identity_when_cf_disabled(self) -> None:
        space = _make_mock_nb201(n_archs=600)
        cfg_sl = AlgorithmConfig(
            max_epochs=6000,
            n_init=10,
            pop_size=10,
            n_estimators=20,
            n_warmup=12,
            l_low_nb201=14,
            k_prom=2,
        )
        cfg_v5c_nocf = AlgorithmConfig(
            max_epochs=6000,
            n_init=10,
            pop_size=10,
            n_estimators=20,
            n_warmup=12,
            l_low_nb201=14,
            k_prom=2,
            n_min_cf=9999,
        )
        r_sl_1 = run_algorithm(space, "v5b_struct_low", seed=99001, config=cfg_sl)
        r_sl_2 = run_algorithm(space, "v5b_struct_low", seed=99001, config=cfg_sl)
        r_v5c_nocf = run_algorithm(space, "v5c", seed=99001, config=cfg_v5c_nocf)

        # Bit-exact determinism & budget cap
        self.assertLessEqual(r_sl_1.budget_epochs_used, r_sl_1.budget_epochs_cap)
        self.assertEqual(r_sl_1.selected_hash, r_sl_2.selected_hash)
        self.assertEqual(
            [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in r_sl_1.events],
            [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in r_sl_2.events],
        )

        # v5b_struct_low logs stage=='low' only, never stage=='high_prom' or cf_used==True
        self.assertGreater(len(r_sl_1.pool_diagnostics), 0)
        self.assertTrue(all(d["stage"] == "low" for d in r_sl_1.pool_diagnostics))
        self.assertFalse(any(d.get("cf_used") for d in r_sl_1.pool_diagnostics))

        # Step-by-step identity with v5c when n_min_cf=9999
        self.assertEqual(r_sl_1.init_hashes, r_v5c_nocf.init_hashes)
        self.assertEqual(r_sl_1.selected_hash, r_v5c_nocf.selected_hash)
        self.assertEqual(r_sl_1.budget_epochs_used, r_v5c_nocf.budget_epochs_used)
        self.assertEqual(
            [(e.step, e.hash, e.dedup_key, e.fidelity, e.epochs_cost, e.cum_epochs, e.val_obs) for e in r_sl_1.events],
            [(e.step, e.hash, e.dedup_key, e.fidelity, e.epochs_cost, e.cum_epochs, e.val_obs) for e in r_v5c_nocf.events],
        )
        v5c_low_diags = [d for d in r_v5c_nocf.pool_diagnostics if d["stage"] == "low"]
        self.assertEqual(r_sl_1.pool_diagnostics, v5c_low_diags)

    def test_zero_val_true_high_search_dependence(self) -> None:
        space = _make_mock_nb201(n_archs=400)
        mutated = _MockNB201Space(
            task_id=space.task_id,
            benchmark=space.benchmark,
            e_low=space.e_low,
            e_high=space.e_high,
            n_archs=space.n_archs,
            hashes=space.hashes,
            hash_to_idx=space.hash_to_idx,
            dedup_keys=space.dedup_keys,
            raw=space.raw,
            struct=space.struct,
            val_true_low=space.val_true_low,
            val_true_high=1.0 - space.val_true_high,
            val_trials_low=space.val_trials_low,
            val_trials_high=space.val_trials_high,
        )
        cfg = AlgorithmConfig(max_epochs=4000, n_estimators=20, n_warmup=12)
        for b in ("v5a_struct", "v5b_struct_low", "v5c"):
            r1 = run_algorithm(space, b, seed=50002, config=cfg)
            r2 = run_algorithm(mutated, b, seed=50002, config=cfg)
            self.assertEqual(r1.selected_hash, r2.selected_hash)
            self.assertEqual(
                [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in r1.events],
                [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in r2.events],
            )

    def test_real_archives_if_data_ready(self) -> None:
        try:
            from v5.src.data import load_search_space
        except ImportError:
            self.skipTest("v5.src.data not yet created")

        # 1. NB201 exact budget splits
        nb201 = load_search_space("nb201_cifar100")
        cfg = AlgorithmConfig()
        r_2s = run_algorithm(nb201, "v5b_2stage", seed=50001, config=cfg)
        self.assertEqual(sum(e.fidelity == "low" for e in r_2s.events), 380)
        self.assertEqual(sum(e.fidelity == "high" for e in r_2s.events), 53)
        self.assertEqual(r_2s.budget_epochs_used, 15160)

        r_int = run_algorithm(nb201, "v5b_interleaved", seed=50001, config=cfg)
        r_sl = run_algorithm(nb201, "v5b_struct_low", seed=50001, config=cfg)
        r_v5c = run_algorithm(nb201, "v5c", seed=50001, config=cfg)
        self.assertEqual(sum(e.fidelity == "low" for e in r_int.events), 360)
        self.assertEqual(sum(e.fidelity == "high" for e in r_int.events), 54)
        self.assertEqual(sum(e.fidelity == "low" for e in r_sl.events), 360)
        self.assertEqual(sum(e.fidelity == "high" for e in r_sl.events), 54)
        self.assertEqual(r_sl.budget_epochs_used, 15120)
        self.assertEqual(sum(e.fidelity == "low" for e in r_v5c.events), 360)
        self.assertEqual(sum(e.fidelity == "high" for e in r_v5c.events), 54)
        self.assertEqual(r_v5c.budget_epochs_used, 15120)

        # 2. NB101 exact budget splits + global random non-pollution + determinism
        nb101 = load_search_space("nb101_cifar10")
        random.seed(999)
        expected_global = random.random()
        random.seed(999)
        r_101_a = run_algorithm(nb101, "v5c", seed=50001, config=cfg)
        after_global = random.random()
        self.assertEqual(expected_global, after_global)
        self.assertEqual(sum(e.fidelity == "low" for e in r_101_a.events), 112)
        self.assertEqual(sum(e.fidelity == "high" for e in r_101_a.events), 38)
        self.assertEqual(r_101_a.budget_epochs_used, 8136)
        self.assertGreater(r_101_a.budget_time_used, 0.0)

        r_101_b = run_algorithm(nb101, "v5c", seed=50001, config=cfg)
        self.assertEqual(r_101_a.selected_hash, r_101_b.selected_hash)
        self.assertEqual(
            [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in r_101_a.events],
            [(e.hash, e.fidelity, e.val_obs, e.cum_epochs) for e in r_101_b.events],
        )


if __name__ == "__main__":
    unittest.main()
