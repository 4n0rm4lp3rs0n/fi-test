"""V4 evaluator wrapper: accounting (calls / benchmark calls / unique-new) and an OPTIONAL result cache.

Definitions (preregistration 03, section 4):
  evaluation call      every genome passed to evaluate(), cache hit or not
  benchmark call       a call that actually reached the inner evaluator
  unique new           canonical key not in the shared phase and not seen earlier in this branch
Modes:
  use_cache=False  Original Vanilla and D1: every call reaches the inner evaluator (V3 behaviour);
                   uniqueness is only *tracked*.
  use_cache=True   Cached Vanilla: a repeated key returns a copy of the FIRST draw, the inner evaluator is not called.
Python 3.7 compatible. No dependency on nasbench: key_fn is injected (see canon.py).
"""
from __future__ import annotations

import copy


class TrackedEvaluator(object):
    def __init__(self, inner, key_fn, use_cache=False, seeded=None, proposal_limit=None):
        """seeded: ordered iterable of (key, result_dict) from the shared phase. The first occurrence of a key wins.
        They count as 'seen' (never unique-new in the branch) and, if use_cache, are returned on a hit."""
        self.inner, self.key_fn, self.use_cache = inner, key_fn, bool(use_cache)
        self.proposal_limit = proposal_limit
        self.cache = {}
        self.seen = set()
        self.n_shared_keys = 0
        for key, res in (seeded or []):
            if key not in self.seen:
                self.seen.add(key)
                self.n_shared_keys += 1
                if self.use_cache:
                    self.cache[key] = _slim(res)
        self.n_calls = 0
        self.n_benchmark_calls = 0
        self.n_hits = 0
        self.n_unique_new = 0
        self.events = []
        self.context = {"generation": None, "slot": None}

    # --- Population.evaluator interface -------------------------------------------------------------------------
    def evaluate(self, genome):
        key = self.key_fn(genome)
        self.n_calls += 1
        hit = self.use_cache and key in self.cache
        if hit:
            res = dict(self.cache[key])
            self.n_hits += 1
        else:
            res = self.inner.evaluate(genome)
            self.n_benchmark_calls += 1
            if self.use_cache:
                self.cache[key] = _slim(res)
        new_unique = key not in self.seen
        if new_unique:
            self.seen.add(key)
            self.n_unique_new += 1
        self.events.append({
            "call_idx": self.n_calls, "generation": self.context.get("generation"), "slot": self.context.get("slot"),
            "canonical_hash": key, "cache_hit": bool(hit), "benchmark_call": not hit, "new_unique": new_unique,
            "unique_new_count": self.n_unique_new,
            "validation": float(res["validation_accuracy"]),
            "test": None if res.get("test_accuracy") is None else float(res["test_accuracy"]),
        })
        return res

    # --- helpers for the runner ------------------------------------------------------------------------------------
    def set_context(self, generation=None, slot=None):
        self.context = {"generation": generation, "slot": slot}

    def limit_reached(self):
        return self.proposal_limit is not None and self.n_calls >= self.proposal_limit

    def summary(self):
        return {"calls": self.n_calls, "benchmark_calls": self.n_benchmark_calls, "cache_hits": self.n_hits,
                "unique_new": self.n_unique_new, "shared_keys": self.n_shared_keys,
                "duplicate_calls": self.n_calls - self.n_unique_new}

    def __getattr__(self, name):          # pass-through (like V3 ArchCounter); only reached for unknown attributes
        if name in ("inner", "__setstate__"):
            raise AttributeError(name)
        return getattr(self.inner, name)


def _slim(res):
    """Result kept in the cache: only what the GA/record() read; a copy, never aliased to the caller's dict."""
    out = {"fitness": float(res["fitness"]), "validation_accuracy": float(res["validation_accuracy"]),
           "test_accuracy": None if res.get("test_accuracy") is None else float(res["test_accuracy"])}
    for k in ("training_time", "train_accuracy", "parameters"):
        if k in res:
            out[k] = copy.copy(res[k])
    return out


def seeded_from_common(common_pop, key_fn, genome_cls):
    """Ordered (key, result) pairs from the shared phase, rebuilt from Population.data (public rows).
    Rows: generation 0 = all members; generation g>0 = elite(s) first (NOT re-evaluated) then new children - the same
    rule as addons.v3_ops.common_counts. genome_cls(code, ops) builds a genome for key_fn."""
    reps, gens = common_pop.data["representation"], common_pop.data["generation"]
    vals, tests = common_pop.data["validation_accuracy"], common_pop.data["test_accuracy"]
    elite, seen_gen, out = common_pop.elite_size, {}, []
    for r, g, v, t in zip(reps, gens, vals, tests):
        j = seen_gen.get(g, 0)
        seen_gen[g] = j + 1
        if g > 0 and j < elite:
            continue
        out.append((key_fn(genome_cls(r["code"], r["operations"])),
                    {"fitness": v, "validation_accuracy": v, "test_accuracy": t}))
    return out
