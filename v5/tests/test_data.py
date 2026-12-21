"""Unit tests for v5.src.features_v5 and v5.src.data."""
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "v4" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "v4" / "src"))

from addons import v3_struct
from selfmade import nb101
from v4_5 import nb201_features as v4_nb201
from v5.src.data import (
    DEFAULT_CACHE_DIR,
    SearchSpaceData,
    load_report_only_test,
    load_search_space,
    sha256_u32,
)
from v5.src.features_v5 import (
    NB101_INVARIANT_NAMES,
    NB201_STRUCTURAL_NAMES,
    nb101_invariant_struct_features,
    nb101_invariant_struct_from_matrix_ops,
    nb201_active_pruned_ops,
    nb201_arch_string,
    nb201_op_ids_from_arch,
    nb201_raw_onehot,
    nb201_structural_active_features,
    nb201_structural_active_from_arch,
)


class TestFeaturesV5(unittest.TestCase):
    def test_nb201_struct_active_matches_pruned_reference(self):
        rng = random.Random(12345)
        for _ in range(300):
            ops = tuple(rng.randint(0, 4) for _ in range(6))
            arch = nb201_arch_string(ops)
            self.assertEqual(arch, v4_nb201.arch_string(ops))
            self.assertEqual(nb201_op_ids_from_arch(arch), ops)
            self.assertEqual(nb201_raw_onehot(ops), v4_nb201.raw_onehot(ops))
            pruned = nb201_active_pruned_ops(ops)
            expected = v4_nb201.structural_features(pruned)
            actual = nb201_structural_active_features(ops)
            self.assertEqual(actual, expected)
            self.assertEqual(nb201_structural_active_from_arch(arch), expected)
            self.assertEqual(len(actual), len(NB201_STRUCTURAL_NAMES))

    def test_nb201_dead_edge_pruned_in_op_counts(self):
        # Edge 0->1 is conv3x3 (3), but node 1 has no outgoing active path (1->2=0, 1->3=0).
        # Edge 0->3 is skip_connect (1). Active op counts should count only 1 skip + 5 none.
        ops = (3, 0, 0, 1, 0, 0)
        feats = nb201_structural_active_features(ops)
        self.assertEqual(feats[:5], (5.0, 1.0, 0.0, 0.0, 0.0))

    def test_nb101_invariant_matches_addons_slice_and_is_permutation_invariant(self):
        state = random.getstate()
        try:
            random.seed(999)
            space = nb101.NASBench101Space()
            total_perms_tested = 0
            for _ in range(100):
                g = space.random_genome()
                ref_19 = v3_struct.struct_features(space, g)
                inv_9 = nb101_invariant_struct_features(space, g)
                self.assertEqual(inv_9.shape, (len(NB101_INVARIANT_NAMES),))
                np.testing.assert_allclose(inv_9, ref_19[10:], atol=1e-6)

                # Test every topological-order-preserving inner-node permutation (upper-triangular DAGs)
                import itertools
                d = space.decode(g)
                mat = np.array(d["matrix"], dtype=np.int64)
                ops = list(d["operations"])
                for p_inner in itertools.permutations([1, 2, 3, 4, 5]):
                    perm = [0] + list(p_inner) + [6]
                    if perm == [0, 1, 2, 3, 4, 5, 6]:
                        continue
                    mat_p = mat[np.ix_(perm, perm)]
                    if np.any(np.tril(mat_p) != 0):
                        continue
                    ops_p = [ops[i] for i in perm]
                    inv_perm = nb101_invariant_struct_from_matrix_ops(mat_p, ops_p)
                    np.testing.assert_allclose(inv_perm, inv_9, atol=1e-6)
                    total_perms_tested += 1
        finally:
            random.setstate(state)
        self.assertGreater(total_perms_tested, 0)


class TestDataLoaders(unittest.TestCase):
    def test_nb201_tasks_schema_crn_and_test_isolation(self):
        with np.load(str(DEFAULT_CACHE_DIR / "nb201_train_times.npz"), allow_pickle=False) as z:
            self.assertEqual(
                set(z.files),
                {
                    "hashes",
                    "cifar100_12_trials",
                    "cifar100_200_trials",
                    "imagenet16_120_12_trials",
                    "imagenet16_120_200_trials",
                },
            )
            for k in z.files:
                self.assertNotIn("test", k.lower())

        for tid in ("nb201_cifar100", "nb201_imagenet16_120"):
            sp = load_search_space(tid, require_train_times=True)
            self.assertIsInstance(sp, SearchSpaceData)
            self.assertEqual(sp.benchmark, "nb201")
            self.assertEqual(sp.e_low, 12)
            self.assertEqual(sp.e_high, 200)
            self.assertEqual(sp.n_archs, 15625)
            self.assertEqual(sp.raw.shape, (15625, 30))
            self.assertEqual(sp.struct.shape, (15625, 19))
            self.assertEqual(len(sp.dedup_keys), 15625)
            self.assertEqual(len(set(sp.dedup_keys)), 15625)
            self.assertIsNotNone(sp.train_time_low)
            self.assertIsNotNone(sp.train_time_high)
            self.assertEqual(sp.train_time_low.shape, (15625, 1))
            self.assertEqual(sp.train_time_high.shape, (15625, 3))
            np.testing.assert_array_equal(np.isnan(sp.train_time_low), np.isnan(sp.val_trials_low))
            np.testing.assert_array_equal(np.isnan(sp.train_time_high), np.isnan(sp.val_trials_high))
            self.assertTrue(np.all(sp.train_time_low[np.isfinite(sp.train_time_low)] > 0.0))
            self.assertTrue(np.all(sp.train_time_high[np.isfinite(sp.train_time_high)] > 0.0))

            self.assertFalse(np.isnan(sp.val_true_low).any())
            self.assertFalse(np.isnan(sp.val_true_high).any())
            self.assertTrue(np.all(sp.val_true_low > 0.0) and np.all(sp.val_true_low <= 1.0))
            self.assertTrue(np.all(sp.val_true_high > 0.0) and np.all(sp.val_true_high <= 1.0))

            # Verify no test attributes exist on SearchSpaceData
            for attr in dir(sp):
                self.assertNotIn("test", attr.lower())

            # Verify CRN determinism, same-trial val/time pairing & zero perturbation of global RNG
            g_state = random.getstate()
            np_state = np.random.get_state()
            v1, t1 = sp.observe(42, "high", seed=99001, visit_idx=0)
            v2, t2 = sp.observe(42, "high", seed=99001, visit_idx=0)
            self.assertEqual(v1, v2)
            self.assertEqual(t1, t2)
            self.assertIsNotNone(t1)
            self.assertGreater(t1, 0.0)
            valid_cols = [j for j in range(3) if np.isfinite(sp.val_trials_high[42, j])]
            col = valid_cols[sha256_u32("%d|%s|%s|%d" % (99001, sp.dedup_keys[42], "high", 0)) % len(valid_cols)]
            self.assertAlmostEqual(v1, float(sp.val_trials_high[42, col]), places=6)
            self.assertAlmostEqual(t1, float(sp.train_time_high[42, col]), places=4)
            self.assertEqual(random.getstate(), g_state)
            np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])

            # Verify report-only test loader aligns 100%
            ro = load_report_only_test(tid)
            np.testing.assert_array_equal(ro.hashes, sp.hashes)
            self.assertIsNotNone(ro.x_test)
            self.assertTrue(np.all(ro.ori_test > 0.0) and np.all(ro.ori_test <= 1.0))
            self.assertTrue(np.all(ro.x_test > 0.0) and np.all(ro.x_test <= 1.0))
            sample = ro.get(str(sp.hashes[0]))
            self.assertIn("ori_test", sample)
            self.assertIn("x_test", sample)

    def test_nb201_require_train_times_missing_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sp_opt = load_search_space("nb201_cifar100", cache_dir=Path(tmpdir), require_train_times=False)
            self.assertIsNone(sp_opt.train_time_low)
            self.assertIsNone(sp_opt.train_time_high)
            with self.assertRaises(FileNotFoundError):
                load_search_space("nb201_cifar100", cache_dir=Path(tmpdir), require_train_times=True)

    def test_nb101_schema_cache_and_crn_pairing(self):
        sp = load_search_space("nb101_cifar10")
        self.assertEqual(sp.benchmark, "nb101")
        self.assertEqual(sp.e_low, 36)
        self.assertEqual(sp.e_high, 108)
        self.assertEqual(sp.n_archs, 423624)
        self.assertEqual(sp.raw.shape, (423624, 26))
        self.assertEqual(sp.struct.shape, (423624, 9))
        self.assertEqual(sp.struct_names, NB101_INVARIANT_NAMES)
        self.assertEqual(sp.val_trials_low.shape, (423624, 3))
        self.assertEqual(sp.val_trials_high.shape, (423624, 3))
        self.assertIsNotNone(sp.train_time_low)
        self.assertIsNotNone(sp.train_time_high)
        self.assertEqual(sp.train_time_low.shape, (423624, 3))
        self.assertEqual(sp.train_time_high.shape, (423624, 3))
        self.assertTrue(np.all(sp.train_time_low > 0.0))
        self.assertTrue(np.all(sp.train_time_high > 0.0))

        # Verify train_times cache contains no test keys
        with np.load(str(DEFAULT_CACHE_DIR / "nb101_train_times.npz"), allow_pickle=False) as z:
            for k in z.files:
                self.assertNotIn("test", k.lower())

        # Verify CRN picks val_obs and time_obs from the SAME trial column
        idx = 100
        h = sp.dedup_keys[idx]
        col = sha256_u32("%d|%s|%s|%d" % (50001, h, "high", 0)) % 3
        v_obs, t_obs = sp.observe(idx, "high", seed=50001, visit_idx=0)
        self.assertAlmostEqual(v_obs, float(sp.val_trials_high[idx, col]), places=6)
        self.assertAlmostEqual(t_obs, float(sp.train_time_high[idx, col]), places=5)

        ro = load_report_only_test("nb101_cifar10")
        np.testing.assert_array_equal(ro.hashes, sp.hashes)
        self.assertIsNone(ro.x_test)
        self.assertTrue(np.all(ro.ori_test > 0.0) and np.all(ro.ori_test <= 1.0))


if __name__ == "__main__":
    unittest.main()
