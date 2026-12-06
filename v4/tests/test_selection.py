import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from common import selection as S                      # noqa: E402

# 3 stored repetitions per architecture (validation). 'w' is a winner's-curse architecture: one lucky repetition.
REP = {"a": [0.940, 0.941, 0.942], "b": [0.945, 0.930, 0.931], "c": [0.9425, 0.9426, 0.9424], "d": [0.939, 0.9395, 0.940],
       "e": [0.930, 0.931, 0.932], "x": [0.900, 0.901, 0.902]}
repeats = lambda h: REP[h]


def ev(h, v):
    return {"canonical_hash": h, "validation": v}


class TestPoolAndFinalists(unittest.TestCase):
    def test_pool_order_and_argmax(self):
        shared = [("x", 0.900)]
        events = [ev("a", 0.942), ev("b", 0.945), ev("c", 0.9425), ev("b", 0.930)]
        by = S.build_by_arch(shared, events, 3)
        self.assertEqual(list(by), ["x", "a", "b", "c"])                   # only the first 3 events; first-appearance order
        self.assertEqual(S.argmax_observed(by), "b")
        self.assertEqual(S.build_by_arch(shared, events, 4)["b"], [0.945, 0.930])
        by_tie = S.build_by_arch([], [ev("a", 0.94), ev("c", 0.94)], 2)
        self.assertEqual(S.argmax_observed(by_tie), "a")                   # ties -> first appearance

    def test_finalists_by_mean_of_draws(self):
        by = {"a": [0.942], "b": [0.945, 0.930], "c": [0.9425], "d": [0.9395], "e": [0.93]}
        self.assertEqual(S.rank_finalists(by, 4), ["c", "a", "d", "b"])   # b: mean 0.9375 < d 0.9395; e dropped

    def test_match_repeats_exact_and_ambiguous(self):
        self.assertEqual(S.match_repeats([0.941, 0.941], REP["a"]), ({1}, 0))
        k, amb = S.match_repeats([0.9], [0.9, 0.9, 0.91])
        self.assertEqual((k, amb), ({0}, 1))
        with self.assertRaises(KeyError):
            S.match_repeats([0.5], REP["a"])


class TestVerifyDistinct(unittest.TestCase):
    def by(self):
        # search saw ONE repetition each: b was a lucky 0.945 (R1) of a mediocre architecture; c is truly best
        return {"b": [0.945], "c": [0.9425], "a": [0.942], "d": [0.940]}

    def test_full_verification_corrects_winners_curse(self):
        by = self.by()
        fin = S.rank_finalists(by, 4)
        self.assertEqual(fin[0], "b")
        r = S.verify_distinct(by, fin, repeats, 8, "k")
        self.assertEqual(r["calls_used"], 8)                               # 4 finalists x 2 unknown repetitions
        self.assertEqual(r["chosen"], "c")                                 # b's mean (0.9353) is below c's (0.9425)
        self.assertEqual(r["chosen_rank0"], 2)
        self.assertGreaterEqual(r["rank_changes"], 1)
        for f in r["finalists"]:                                           # never reveals an observed or repeated repetition
            self.assertEqual(len(set(f["revealed"])), len(f["revealed"]))
            self.assertFalse(set(f["revealed"]) & set(f["known_before"]))
            self.assertAlmostEqual(f["final_estimate"], sum(REP[f["hash"]]) / 3.0)

    def test_budget_is_respected_and_leftover_forfeited(self):
        by = self.by()
        fin = S.rank_finalists(by, 4)
        self.assertEqual(S.verify_distinct(by, fin, repeats, 4, "k")["calls_used"], 4)
        by2 = {"b": [0.945, 0.930], "c": [0.9425, 0.9426], "a": [0.942], "d": [0.940]}     # b, c already have 2 repetitions
        r = S.verify_distinct(by2, S.rank_finalists(by2, 4), repeats, 8, "k")
        self.assertEqual(r["calls_used"], 6)                               # 1 + 1 + 2 + 2 needed; 2 calls forfeited
        self.assertEqual(S.verify_distinct(by, fin, repeats, 0, "k")["chosen"], "b")   # no calls: keeps the initial leader

    def test_partial_budget_gives_one_new_repetition_each(self):
        by = self.by()
        r = S.verify_distinct(by, S.rank_finalists(by, 4), repeats, 4, "k")
        self.assertEqual([len(f["revealed"]) for f in r["finalists"]], [1, 1, 1, 1])

    def test_deterministic_and_key_dependent_choice_of_repetition(self):
        by = self.by(); fin = S.rank_finalists(by, 4)
        a = S.verify_distinct(by, fin, repeats, 4, "k1"); b = S.verify_distinct(by, fin, repeats, 4, "k1")
        self.assertEqual(a, b)
        revealed = set(tuple(tuple(f["revealed"]) for f in S.verify_distinct(by, fin, repeats, 4, "k%d" % i)["finalists"]) for i in range(30))
        self.assertGreater(len(revealed), 1)                               # different keys reveal different repetitions

    def test_ambiguity_is_reported(self):
        rep = {"p": [0.9, 0.9, 0.91], "q": [0.89, 0.891, 0.892]}
        r = S.verify_distinct({"p": [0.9], "q": [0.89]}, ["p", "q"], lambda h: rep[h], 2, "k")
        self.assertEqual(r["ambiguous_matches"], 1)


class TestVerifyRequery(unittest.TestCase):
    def test_draws_with_replacement_can_repeat_and_use_exact_budget(self):
        by = {"b": [0.945], "c": [0.9425], "a": [0.942], "d": [0.940]}
        fin = S.rank_finalists(by, 4)
        dup = 0
        for i in range(60):
            r = S.verify_requery(by, fin, repeats, 8, "k%d" % i)
            self.assertEqual(r["calls_used"], 8)
            self.assertEqual([len(f["revealed"]) for f in r["finalists"]], [2, 2, 2, 2])
            dup += sum(1 for f in r["finalists"] if len(set(f["revealed"])) < 2)
        self.assertGreater(dup, 0)                                         # repetition drawn twice happens (about 1/3 of the time)
        self.assertEqual(S.verify_requery(by, fin, repeats, 8, "z"), S.verify_requery(by, fin, repeats, 8, "z"))


class TestSelectAll(unittest.TestCase):
    def test_arms_and_prefix_property(self):
        shared = [("x", 0.900)]
        events = [ev("a", 0.942)] * 1 + [ev("b", 0.945)] + [ev("d", 0.940)] * 66 + [ev("c", 0.9425)] * 8
        out = S.select_all(shared, events, repeats, key="s")
        self.assertEqual(out["A"]["calls"], 68)
        self.assertEqual(out["A"]["chosen"], "b")                          # c appears only after call 68
        self.assertEqual(out["C"]["chosen"], "b")
        self.assertEqual(set(out), {"A", "C", "B_distinct", "B_requery"})
        self.assertIn("calls_used", out["B_distinct"])


class TestGroundTruthIsolation(unittest.TestCase):
    def test_selection_module_never_touches_the_benchmark(self):
        import re
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "common", "selection.py"), encoding="utf-8") as f:
            self.assertIsNone(re.search(r"computed_statistics|get_metrics_from|fixed_statistics|nasbench|test_accuracy", f.read()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
