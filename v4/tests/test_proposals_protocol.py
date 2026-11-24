import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from common.proposals import ProposalRecorder          # noqa: E402
from common import protocol as P                       # noqa: E402


class Gen(object):
    def __init__(self, code, ops=None, arch=None):
        self.code = code
        self.operations = ops or ["input", "a", "b", "c", "d", "e", "output"]
        self.arch = arch if arch is not None else code


class Ops(object):
    pass


def make_ops():
    """Fake operators that DO consume the global RNG, to prove the recorder neither adds nor removes draws."""
    o = Ops()
    o.cross = lambda a, b: (Gen(a.code[:3] + b.code[3:]), Gen(b.code[:3] + a.code[3:]))
    o.mutate = lambda g: Gen(g.code[:-1] + random.choice("01"), g.operations)
    o.screen = None
    return o


key = lambda g: g.arch


class TestRecorderIsInvisible(unittest.TestCase):
    def run_pipeline(self, wrap):
        random.seed(123)
        ops = make_ops()
        rec = ProposalRecorder(key)
        if wrap:
            rec.attach(ops)
        p1, p2 = Gen("0-10-001"), Gen("1-01-110")
        out = []
        for _ in range(5):
            c1, c2 = ops.cross(p1, p2)
            out += [ops.mutate(c1).code, ops.mutate(c2).code]
        return out, random.getstate(), rec

    def test_same_outputs_and_same_rng_state(self):
        o1, s1, _ = self.run_pipeline(False)
        o2, s2, rec = self.run_pipeline(True)
        self.assertEqual(o1, o2)
        self.assertEqual(s1, s2)                                     # no RNG consumed by logging
        self.assertEqual(sum(1 for r in rec.rows if r["type"] == "crossover"), 5)
        self.assertEqual(sum(1 for r in rec.rows if r["type"] == "mutation"), 10)

    def test_mutation_row_counts_changes(self):
        ops = make_ops()
        ops.mutate = lambda g: Gen("1" + g.code[1:], ["input", "x", "b", "c", "d", "e", "output"])
        rec = ProposalRecorder(key); rec.attach(ops)
        ops.mutate(Gen("0-10-001"))
        r = rec.rows[0]
        self.assertEqual((r["bits_flipped"], r["ops_changed"]), (1, 1))

    def test_crossover_failure_logged(self):
        ops = make_ops(); ops.cross = lambda a, b: (None, None)
        rec = ProposalRecorder(key); rec.attach(ops)
        self.assertEqual(ops.cross(Gen("a"), Gen("b")), (None, None))
        self.assertTrue(rec.rows[0]["failed"])


class TestD1PoolLog(unittest.TestCase):
    class Counter(object):
        counts = {"seen1": 1}

    def make(self):
        ops = make_ops()

        def screen0(pool):                                          # mimics make_dedup_screen for k=1
            keys = [g.arch for g in pool]; chosen, virt = [], set()
            for i, k in enumerate(keys):
                if self.Counter.counts.get(k, 0) + (k in virt) < 1:
                    chosen.append(i); virt.add(k)
                    if len(chosen) == 2:
                        break
            return pool[chosen[0]], pool[chosen[1]]
        ops.screen = screen0
        rec = ProposalRecorder(key, k=1); rec.set_generation(7); rec.attach(ops, self.Counter)
        return ops, rec

    def test_eligibility_choice_and_no_change_of_result(self):
        ops, rec = self.make()
        pool = [Gen("a1", arch="seen1"), Gen("a2", arch="x"), Gen("a3", arch="x"), Gen("a4", arch="y"), Gen("a5", arch="z")]
        c = ops.screen(pool)
        self.assertEqual([g.code for g in c], ["a2", "a4"])         # first unseen, deduped inside the pool
        r = rec.rows[0]
        self.assertEqual(r["type"], "d1_pool")
        self.assertEqual([p["eligible"] for p in r["pool"]], [False, True, False, True, True])
        self.assertEqual(r["chosen"], [1, 3])
        self.assertEqual((r["n_eligible"], r["fallback"], r["gen"], r["pool_size"]), (3, False, 7, 5))

    def test_fallback_flag(self):
        ops, rec = self.make()
        pool = [Gen("a1", arch="seen1"), Gen("a2", arch="x"), Gen("a3", arch="x")]
        ops.screen = lambda p: (p[0], p[1])                          # whatever V3 does in the fallback case
        rec2 = ProposalRecorder(key, k=1); rec2.attach(ops, self.Counter)
        ops.screen(pool)
        self.assertTrue(rec2.rows[0]["fallback"])                    # only 1 eligible architecture


class TestProtocol(unittest.TestCase):
    def cfg(self, **over):
        c = {"version": "1.0-frozen",
             "conditions": {"c1_matched_unique": {"unique_target_new": 76, "max_generations": {"d1": 100, "cached_vanilla": 500},
                                                  "cached_vanilla_proposal_limit": 2000},
                            "c2_original_76_calls": {"branch_calls": 76}}}
        c.update(over)
        return c

    def test_find_tbd_and_freeze(self):
        c = self.cfg()
        self.assertEqual(P.freeze_problems(c), [])
        c["conditions"]["c1_matched_unique"]["max_generations"]["cached_vanilla"] = "TBD_FROM_PILOT"
        self.assertIn("/conditions/c1_matched_unique/max_generations/cached_vanilla", P.find_tbd(c))
        self.assertTrue(P.freeze_problems(c))
        self.assertTrue(P.freeze_problems(self.cfg(version="1.0-draft")))

    def test_resolve_caps(self):
        caps = P.resolve_caps(self.cfg())
        self.assertEqual(caps, {"target": 76, "d1_max_generations": 100, "cached_max_generations": 500,
                                "cached_proposal_limit": 2000, "c2_calls": 76})
        c = self.cfg(); c["conditions"]["c1_matched_unique"]["max_generations"]["cached_vanilla"] = "TBD_X"
        c["conditions"]["c1_matched_unique"]["cached_vanilla_proposal_limit"] = "TBD_X"
        with self.assertRaises(ValueError):
            P.resolve_caps(c)
        self.assertEqual(P.resolve_caps(c, 3000, 12000)["cached_proposal_limit"], 12000)   # pilot override

    def test_compare_histories_exact(self):
        a = [{"generation": g, "best_so_far": .9 + g * 1e-4} for g in range(0, 25)]
        b = [dict(h) for h in a]
        self.assertEqual(P.compare_histories(a, b, 20), [])
        b[5]["best_so_far"] += 1e-15                                 # one-ulp style difference must be caught
        self.assertEqual([m[0] for m in P.compare_histories(a, b, 20)], [5])
        self.assertEqual(P.compare_histories(a, [dict(h) for h in a][:10], 20)[0][0], 10)  # missing generations are mismatches
        b2 = [dict(h) for h in a]; b2[22]["best_so_far"] = 0.0        # beyond max_gen is ignored
        self.assertEqual(P.compare_histories(a, b2, 20), [])

    def test_cell_name(self):
        self.assertEqual(P.cell_name("d1", 42), "d1__42")


if __name__ == "__main__":
    unittest.main(verbosity=2)
