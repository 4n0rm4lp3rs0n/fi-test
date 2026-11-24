import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from common import metrics as M                      # noqa: E402
from common.tracking import TrackedEvaluator         # noqa: E402


def ev(i, key, val, new, cnt):
    return {"call_idx": i, "canonical_hash": key, "validation": val, "test": val - .002,
            "new_unique": new, "unique_new_count": cnt}


def build(keys_vals):
    """events from [(key, val)], tracking uniqueness like TrackedEvaluator."""
    seen, out, cnt = set(), [], 0
    for i, (k, v) in enumerate(keys_vals, 1):
        new = k not in seen
        if new:
            seen.add(k); cnt += 1
        out.append(ev(i, k, v, new, cnt))
    return out


class TestTruncation(unittest.TestCase):
    def test_truncate_exactly_at_nth_unique(self):
        e = build([(1, .91), (1, .92), (2, .90), (3, .93), (3, .94), (4, .95)])
        kept, ok = M.truncate_at_unique(e, 3)
        self.assertTrue(ok)
        self.assertEqual([x["call_idx"] for x in kept], [1, 2, 3, 4])      # stops at the 3rd NEW arch (call 4)
        self.assertEqual(M.best_so_far(0.0, kept), .93)                    # .94/.95 after the cut are ignored

    def test_not_reached(self):
        e = build([(1, .9), (1, .9), (2, .9)])
        kept, ok = M.truncate_at_unique(e, 5)
        self.assertFalse(ok)
        self.assertEqual(len(kept), 3)

    def test_overshoot_ignored(self):
        e = build([(i, .9 + i * .001) for i in range(1, 8)])               # 7 unique; target 5 (overshoot 2)
        kept, ok = M.truncate_at_unique(e, 5)
        self.assertEqual((len(kept), ok), (5, True))
        self.assertAlmostEqual(M.best_so_far(0.0, kept), .905)

    def test_prefix_calls_condition2(self):
        e = build([(i % 4, .9 + i * .0001) for i in range(100)])
        kept, ok = M.prefix_calls(e, 76)
        self.assertEqual((len(kept), ok), (76, True))
        _, ok2 = M.prefix_calls(e[:50], 76)
        self.assertFalse(ok2)


class TestEndpoints(unittest.TestCase):
    def test_best_includes_shared_phase(self):
        e = build([(1, .90), (2, .91)])
        self.assertEqual(M.best_so_far(.95, e), .95)                       # V3 definition includes shared phase
        self.assertEqual(M.best_so_far(.80, e), .91)

    def test_curves(self):
        e = build([(1, .90), (1, .93), (2, .92)])
        self.assertEqual(M.best_curve(.0, e, "calls"), [(1, .90), (2, .93), (3, .93)])
        self.assertEqual(M.best_curve(.0, e, "unique"), [(1, .90), (2, .93)])

    def test_selected_ties_first(self):
        e = build([(1, .90), (2, .93), (3, .93)])
        self.assertEqual(M.selected(e)["canonical_hash"], 2)
        self.assertIsNone(M.selected([]))

    def test_duplicate_fraction(self):
        e = build([(1, .9), (1, .9), (2, .9), (2, .9)])
        self.assertEqual(M.duplicate_fraction(e), .5)
        self.assertEqual(M.duplicate_fraction([]), 0.0)


class TestStopRuleAndReason(unittest.TestCase):
    class Inner(object):
        def evaluate(self, g):
            return {"fitness": .9, "validation_accuracy": .9, "test_accuracy": .9}

    class G(object):
        def __init__(self, a):
            self.a = a

    def test_reason_priority(self):
        t = TrackedEvaluator(self.Inner(), lambda g: g.a, use_cache=True, proposal_limit=5)
        for a in (1, 1, 1, 1):
            t.evaluate(self.G(a))
        self.assertEqual(M.termination_reason(t, 3, 10, 100), "running")
        t.evaluate(self.G(1))
        self.assertEqual(M.termination_reason(t, 3, 10, 100), "proposal_limit")
        self.assertEqual(M.termination_reason(t, 3, 100, 100), "proposal_limit")   # limit beats generation cap
        t2 = TrackedEvaluator(self.Inner(), lambda g: g.a, use_cache=True)
        for a in (1, 2, 3):
            t2.evaluate(self.G(a))
        self.assertEqual(M.termination_reason(t2, 3, 1, 100), "unique_target_reached")
        self.assertEqual(M.termination_reason(TrackedEvaluator(self.Inner(), lambda g: g.a), 3, 100, 100),
                         "generation_cap")

    def test_v3_budget_arithmetic(self):
        """pop 5, elite 1 -> 4 children/generation; 19 branch generations = 76 calls; shared phase 5 + 4 = 9."""
        pop, elite, gens_branch, warm = 5, 1, 19, 1
        per_gen = pop - elite
        self.assertEqual(per_gen * gens_branch, 76)
        self.assertEqual(pop + per_gen * warm, 9)


class TestCanonicalKeyIntegration(unittest.TestCase):
    """Needs the real nasbench package; skipped in the sandbox, MUST run on the user's machine."""
    @classmethod
    def setUpClass(cls):
        try:
            from nasbench import api
            import numpy as np
            if not hasattr(api.ModelSpec(matrix=np.array([[0, 1], [0, 0]]), ops=["input", "output"]), "hash_spec"):
                raise ImportError
        except Exception:
            raise unittest.SkipTest("real nasbench not available")

    def test_pruned_and_isomorphic_genomes_share_key(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        from selfmade import nb101
        from common.canon import make_key_fn
        space = nb101.NASBench101Space()
        key = make_key_fn(space)
        C, P = "conv3x3-bn-relu", "maxpool3x3"
        mk = lambda code, ops: nb101.GenomeNB101(code, ["input"] + ops + ["output"])
        # (1) chain 0->2->3->4->5->6; node 1 is isolated (pruned), so its operation must not matter
        chain = "0-10-001-0001-00001-000001"
        self.assertTrue(space.validate(chain)[0])
        g1, g2 = mk(chain, [C, C, C, C, C]), mk(chain, [P, C, C, C, C])        # only the pruned node's op differs
        g3 = mk(chain, [C, C, C, C, P])                                         # a LIVE node's op differs
        self.assertFalse(key(g1).startswith("invalid"))
        self.assertEqual(key(g1), key(g2))
        self.assertNotEqual(key(g1), key(g3))
        # (2) isomorphism: two parallel branches 0->2->6 and 0->3->6 with their operations swapped; nodes 4,5 dead ends
        par = "0-10-100-1000-10000-001100"
        self.assertTrue(space.validate(par)[0])
        a, b = mk(par, [C, P, C, C, C]), mk(par, [C, C, P, C, C])               # ops list index 0 = node 1; swap nodes 2 and 3
        self.assertNotEqual(a.operations, b.operations)
        self.assertEqual(key(a), key(b))
        self.assertNotEqual(key(a), key(mk(par, [C, C, C, C, C])))              # a genuinely different architecture


if __name__ == "__main__":
    unittest.main(verbosity=2)
