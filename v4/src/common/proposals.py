"""Per-proposal logging for V4 (spec VII: every proposed genome, crossover/mutation events, D1 candidate pool).

Wrappers around the V3 operator bundle (addons.guided_v2.Operators). They only OBSERVE: they never change a return
value and never touch any RNG, so a run with the recorder is bit-identical to one without (tested).
Python 3.7; pure Python (key_fn injected).
"""
from __future__ import annotations


class ProposalRecorder(object):
    def __init__(self, key_fn, k=1):
        self.key_fn, self.k = key_fn, k
        self.rows = []
        self.gen = None
        self.n_pools = 0

    def set_generation(self, gen):
        self.gen = gen

    def attach(self, ops, counter=None):
        """Wrap ops.cross / ops.mutate / ops.screen in place. `counter` (v3_ops.ArchCounter) is needed for the D1 pool log."""
        cross0, mut0, screen0 = ops.cross, ops.mutate, getattr(ops, "screen", None)

        def cross(a, b):
            c1, c2 = cross0(a, b)
            self.rows.append({"type": "crossover", "gen": self.gen, "parent1": self.key_fn(a),
                              "parent2": self.key_fn(b), "failed": c1 is None and c2 is None,
                              "child1_code": None if c1 is None else c1.code,
                              "child2_code": None if c2 is None else c2.code})
            return c1, c2

        def mutate(g):
            out = mut0(g)
            before, after = _flat(g.code), _flat(out.code)
            self.rows.append({"type": "mutation", "gen": self.gen, "before_code": g.code, "after_code": out.code,
                              "bits_flipped": sum(1 for x, y in zip(before, after) if x != y),
                              "ops_changed": sum(1 for x, y in zip(g.operations, out.operations) if x != y),
                              "after_hash": self.key_fn(out)})
            return out

        ops.cross, ops.mutate = cross, mutate

        if screen0 is not None:
            def screen(pool):
                keys = [self.key_fn(g) for g in pool]
                counts = getattr(counter, "counts", {}) if counter is not None else {}
                seen, elig = set(), []
                for key in keys:                                  # k=1 semantics of make_dedup_screen (preregistered)
                    ok = key not in seen and counts.get(key, 0) < self.k
                    elig.append(ok)
                    seen.add(key)
                chosen = screen0(pool)
                idx = [next(i for i, g in enumerate(pool) if g is c) for c in chosen]
                self.n_pools += 1
                self.rows.append({"type": "d1_pool", "gen": self.gen, "pool_size": len(pool),
                                  "n_eligible": sum(elig), "fallback": sum(elig) < 2, "chosen": idx,
                                  "pool": [{"idx": i, "code": g.code, "ops": list(g.operations), "hash": keys[i],
                                            "eligible": elig[i], "chosen": i in idx} for i, g in enumerate(pool)]})
                return chosen
            ops.screen = screen


def _flat(code):
    return [ch for ch in code if ch in "01"]
