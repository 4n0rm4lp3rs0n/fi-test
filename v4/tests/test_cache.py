"""Pure-Python tests (no nasbench / TensorFlow). Run:  python -m unittest discover -s v4/tests -v"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from common.tracking import TrackedEvaluator, seeded_from_common   # noqa: E402
from common.jsonl import write_jsonl_atomic, read_jsonl            # noqa: E402


class G(object):
    """Fake genome: `arch` is the canonical identity; `raw` differs between isomorphic/equivalent genomes."""
    def __init__(self, arch, raw=None):
        self.arch, self.raw = arch, raw
        self.code, self.operations = "c%s" % arch, ["input", "output"]


class NoisyInner(object):
    """Mimics nasbench.query: every call is a NEW noisy draw; counts inner calls."""
    def __init__(self, seed=0):
        self.rng, self.n = random.Random(seed), 0

    def evaluate(self, g):
        self.n += 1
        v = 0.90 + 0.01 * g.arch + self.rng.uniform(-0.003, 0.003)
        return {"fitness": v, "validation_accuracy": v, "test_accuracy": v - 0.002, "training_time": 1.0}


key = lambda g: g.arch


class TestCachedMode(unittest.TestCase):
    def test_hit_returns_first_draw_and_skips_inner(self):
        inner = NoisyInner()
        t = TrackedEvaluator(inner, key, use_cache=True)
        r1 = t.evaluate(G(3)); r2 = t.evaluate(G(3)); r3 = t.evaluate(G(3))
        self.assertEqual((r1["fitness"], r1["validation_accuracy"]), (r2["fitness"], r2["validation_accuracy"]))
        self.assertEqual(r3["fitness"], r1["fitness"])
        self.assertEqual(inner.n, 1)
        self.assertEqual(t.summary(), {"calls": 3, "benchmark_calls": 1, "cache_hits": 2, "unique_new": 1,
                                       "shared_keys": 0, "duplicate_calls": 2})

    def test_equivalent_genomes_share_one_entry(self):
        inner = NoisyInner()
        t = TrackedEvaluator(inner, key, use_cache=True)
        t.evaluate(G(5, raw="a")); t.evaluate(G(5, raw="b"))           # different raw genome, same canonical key
        self.assertEqual((inner.n, t.n_unique_new, t.n_hits), (1, 1, 1))

    def test_returned_result_is_a_copy(self):
        t = TrackedEvaluator(NoisyInner(), key, use_cache=True)
        r1 = t.evaluate(G(1)); r1["fitness"] = -1.0                    # caller mutates its result
        r2 = t.evaluate(G(1))
        self.assertNotEqual(r2["fitness"], -1.0)

    def test_distinct_archs_all_miss(self):
        inner = NoisyInner()
        t = TrackedEvaluator(inner, key, use_cache=True)
        for a in range(10):
            t.evaluate(G(a))
        self.assertEqual((inner.n, t.n_hits, t.n_unique_new), (10, 0, 10))

    def test_seeding_first_occurrence_wins_and_is_not_unique_new(self):
        inner = NoisyInner()
        seeded = [(1, {"fitness": .91, "validation_accuracy": .91, "test_accuracy": .90}),
                  (1, {"fitness": .50, "validation_accuracy": .50, "test_accuracy": .50}),   # later draw ignored
                  (2, {"fitness": .92, "validation_accuracy": .92, "test_accuracy": .91})]
        t = TrackedEvaluator(inner, key, use_cache=True, seeded=seeded)
        self.assertEqual(t.n_shared_keys, 2)
        r = t.evaluate(G(1))
        self.assertEqual(r["fitness"], .91)
        self.assertEqual((inner.n, t.n_hits, t.n_unique_new, t.n_calls), (0, 1, 0, 1))   # a hit is a call, not new
        t.evaluate(G(9))
        self.assertEqual((inner.n, t.n_unique_new), (1, 1))

    def test_proposal_limit(self):
        t = TrackedEvaluator(NoisyInner(), key, use_cache=True, proposal_limit=3)
        for _ in range(2):
            t.evaluate(G(1))
        self.assertFalse(t.limit_reached())
        t.evaluate(G(1))
        self.assertTrue(t.limit_reached())


class TestUncachedMode(unittest.TestCase):
    def test_every_call_reaches_inner_and_redraws_noise(self):
        inner = NoisyInner(1)
        t = TrackedEvaluator(inner, key, use_cache=False)
        vals = [t.evaluate(G(2))["fitness"] for _ in range(5)]
        self.assertEqual(inner.n, 5)
        self.assertGreater(len(set(vals)), 1)                          # re-sampling noise, as in V3
        self.assertEqual((t.n_calls, t.n_benchmark_calls, t.n_hits, t.n_unique_new), (5, 5, 0, 1))

    def test_unique_tracking_with_shared_seed(self):
        t = TrackedEvaluator(NoisyInner(), key, use_cache=False,
                             seeded=[(7, {"fitness": .9, "validation_accuracy": .9, "test_accuracy": .9})])
        t.evaluate(G(7)); t.evaluate(G(8)); t.evaluate(G(8))
        self.assertEqual(t.n_unique_new, 1)
        flags = [e["new_unique"] for e in t.events]
        self.assertEqual(flags, [False, True, False])

    def test_passthrough_does_not_break_pickling_style_access(self):
        t = TrackedEvaluator(NoisyInner(), key)
        with self.assertRaises(AttributeError):
            getattr(t, "no_such_attribute")


class TestEventsAndContext(unittest.TestCase):
    def test_event_fields_and_context(self):
        t = TrackedEvaluator(NoisyInner(), key, use_cache=True)
        t.set_context(generation=4, slot=1)
        t.evaluate(G(0)); t.evaluate(G(0))
        e0, e1 = t.events
        for f in ("call_idx", "generation", "slot", "canonical_hash", "cache_hit", "benchmark_call", "new_unique",
                  "unique_new_count", "validation", "test"):
            self.assertIn(f, e0)
        self.assertEqual((e0["generation"], e0["slot"], e0["call_idx"]), (4, 1, 1))
        self.assertEqual((e0["cache_hit"], e0["benchmark_call"], e1["cache_hit"], e1["benchmark_call"]),
                         (False, True, True, False))

    def test_jsonl_roundtrip_and_no_overwrite(self):
        import tempfile
        d = tempfile.mkdtemp()
        p = os.path.join(d, "raw.jsonl")
        t = TrackedEvaluator(NoisyInner(), key)
        t.evaluate(G(1))
        write_jsonl_atomic(p, t.events)
        self.assertEqual(read_jsonl(p), t.events)
        with self.assertRaises(FileExistsError):
            write_jsonl_atomic(p, t.events)
        self.assertEqual([f for f in os.listdir(d) if ".tmp." in f], [])


class FakePop(object):
    def __init__(self):
        self.elite_size = 1
        self.data = {
            "generation": [0, 0, 0, 1, 1, 1],                          # gen 1: first row is the elite (not re-evaluated)
            "representation": [{"code": "c%d" % a, "operations": ["input", "output"]} for a in (1, 2, 3, 1, 4, 4)],
            "validation_accuracy": [.91, .92, .93, .91, .94, .95],
            "test_accuracy": [.90, .91, .92, .90, .93, .94],
        }


class TestSeededFromCommon(unittest.TestCase):
    def test_elite_rows_skipped_and_first_draw_kept(self):
        mk = lambda code, ops: G(int(code[1:]))
        pairs = seeded_from_common(FakePop(), key, mk)
        self.assertEqual([k for k, _ in pairs], [1, 2, 3, 4, 4])          # 6 rows minus 1 elite = 5 calls (init 3 + 2)
        t = TrackedEvaluator(NoisyInner(), key, use_cache=True, seeded=pairs)
        self.assertEqual(t.n_shared_keys, 4)
        self.assertEqual(t.evaluate(G(4))["validation_accuracy"], .94)   # first draw of arch 4, not the later .95


if __name__ == "__main__":
    unittest.main(verbosity=2)
