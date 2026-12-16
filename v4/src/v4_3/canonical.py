"""Canonical active-graph encoding and mutation for V4.3 (Python 3.7)."""
from __future__ import annotations

import itertools
import random

import numpy as np
from nasbench import api
from selfmade import nb101

HASH_OPS = ["conv3x3-bn-relu", "conv1x1-bn-relu", "maxpool3x3"]


def spec_of(space, genome):
    d = space.decode(genome)
    return api.ModelSpec(matrix=np.asarray(d["matrix"]), ops=list(d["operations"]))


def canonical_genome(space, genome):
    """Return a compact, lexicographically canonical topological labeling of the pruned graph."""
    spec = spec_of(space, genome)
    if not getattr(spec, "valid_spec", True):
        raise ValueError("invalid source architecture")
    mat, ops = np.asarray(spec.matrix, dtype=int), list(spec.ops)
    n_inner = len(ops) - 2
    best = None
    for order in itertools.permutations(range(1, n_inner + 1)):
        old = (0,) + order + (n_inner + 1,)
        remap = {v: i for i, v in enumerate(old)}
        # A NAS-Bench ModelSpec must remain topologically ordered.
        if any(mat[a, b] and remap[a] >= remap[b] for a in range(len(ops)) for b in range(len(ops))):
            continue
        bits = tuple(int(mat[old[i], old[j]]) for j in range(1, len(old)) for i in range(j))
        op_ids = tuple(HASH_OPS.index(ops[v]) for v in order)
        candidate = (bits, op_ids, old)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        raise ValueError("no topological canonical labeling")
    bits, op_ids, old = best
    # Keep input at 0 and output at the final index; place inactive slots between active nodes and output.
    nmax = space.layer_limit
    compact = np.zeros((len(old), len(old)), dtype=int)
    p = 0
    for dst in range(1, len(old)):
        for src in range(dst):
            compact[src, dst] = bits[p]; p += 1
    code = _encode_matrix(_embed_compact(compact, nmax), nmax)
    active_ops = [HASH_OPS[x] for x in op_ids]
    padded = ["input"] + active_ops + [space.operations[0]] * (nmax - len(active_ops) - 2) + ["output"]
    return nb101.GenomeNB101(code, padded)


def canonical_key(space, genome):
    c = canonical_genome(space, genome)
    return (c.code, tuple(c.operations))


def active_mutation(space, genome, stats=None):
    """One uniformly sampled active op/edge proposal; invalid edits return the parent and are counted."""
    parent = canonical_genome(space, genome)
    spec = spec_of(space, parent)
    mat, ops = np.asarray(spec.matrix, dtype=int), list(spec.ops)
    n = len(ops)
    edits = []
    for j in range(1, n):
        for i in range(j):
            edits.append(("edge", i, j))
    for i in range(1, n - 1):
        edits.append(("op", i, 0))
    kind, i, j = random.choice(edits)
    m, o = mat.copy(), list(ops)
    if kind == "edge":
        m[i, j] = 1 - m[i, j]
    else:
        choices = [x for x in space.operations if x != o[i]]
        o[i] = random.choice(choices)
    try:
        cand = nb101.GenomeNB101(_encode_matrix(_embed_compact(m, space.layer_limit), space.layer_limit), _pad_ops(o, space))
        cand_spec = spec_of(space, cand)
        valid = bool(getattr(cand_spec, "valid_spec", True)) and len(cand_spec.ops) <= space.layer_limit \
                and int(np.asarray(cand_spec.matrix).sum()) <= space.edge_limit
        if valid:
            out = canonical_genome(space, cand)
            if stats is not None: stats["invalid"] = 0
            return out
    except (ValueError, IndexError):
        pass
    if stats is not None: stats["invalid"] = 1
    return parent


def _encode_matrix(mat, layer_limit):
    padded = np.zeros((layer_limit, layer_limit), dtype=int)
    n = min(layer_limit, mat.shape[0])
    padded[:n, :n] = mat[:n, :n]
    rows = []
    for dst in range(1, layer_limit):
        rows.append("".join(str(int(padded[src, dst])) for src in range(dst)))
    return "-".join(rows)


def _embed_compact(mat, layer_limit):
    """Map compact graph nodes into fixed raw slots, always reserving the last slot for output."""
    full = np.zeros((layer_limit, layer_limit), dtype=int)
    last = mat.shape[0] - 1
    mapping = {0: 0, last: layer_limit - 1}
    for i in range(1, last): mapping[i] = i
    for src in range(mat.shape[0]):
        for dst in range(mat.shape[0]):
            if mat[src, dst]: full[mapping[src], mapping[dst]] = 1
    return full


def _pad_ops(ops, space):
    active = list(ops[1:-1])
    return ["input"] + active + [space.operations[0]] * (space.layer_limit - len(active) - 2) + ["output"]
