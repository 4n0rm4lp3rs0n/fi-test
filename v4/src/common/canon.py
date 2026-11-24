"""Canonical architecture key = V3's key, unchanged (addons.v3_ops.arch_key -> nasbench ModelSpec.hash_spec on the
PRUNED spec). Imported lazily so that the pure-Python parts of V4 (tracking, metrics) can be unit-tested without
TensorFlow / nasbench. The memo is keyed by the raw genome (code, operations) and touches no RNG. Python 3.7."""
from __future__ import annotations


def make_key_fn(space):
    from addons import v3_ops          # needs the real `nasbench` package (ModelSpec.hash_spec)
    memo = {}

    def key_fn(genome):
        raw = (genome.code, tuple(genome.operations))
        k = memo.get(raw)
        if k is None:
            k = memo[raw] = v3_ops.arch_key(space, genome)
        return k
    key_fn.memo = memo
    return key_fn
