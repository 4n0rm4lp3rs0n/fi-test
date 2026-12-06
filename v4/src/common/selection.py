"""V4.2 final-selection logic (pure Python; no benchmark access). Python 3.7.

Unit of budget: one CALL = one training repetition = one validation value (preregistration 06, section 2).
`repeats(h)` is injected by the caller and returns the stored validation values of the repetitions of architecture h
(the ONLY ground-truth access of the selection stage; provided by v4_2/verify.py, validation only, never test).

Variants of the final choice (all start from the same pool of observed validation values):
  argmax_observed     : architecture holding the best single observed validation value (A and C)
  verify_distinct (B) : each call reveals a not-yet-observed repetition of a finalist (no replacement)
  verify_requery  (A18-A): each call draws a repetition WITH replacement (what repeating `query()` does)
No RNG object is used: every pick is a deterministic function of a hash of (key, call index, architecture), so results
are reproducible and independent of the GA's RNG and of the Python version.
"""
from __future__ import annotations

import hashlib

import numpy as np


def build_by_arch(shared, events, n_calls):
    """Ordered {hash: [validation draws]} over the shared phase + the first n_calls branch events (order of first appearance)."""
    by = {}
    for h, v in shared:
        by.setdefault(h, []).append(float(v))
    for e in events[:n_calls]:
        by.setdefault(e["canonical_hash"], []).append(float(e["validation"]))
    return by


def argmax_observed(by):
    """Architecture with the best single observed validation value (ties -> first appearance)."""
    return max(by, key=lambda h: max(by[h]))


def initial_estimates(by):
    return {h: float(np.mean(v)) for h, v in by.items()}


def rank_finalists(by, k):
    """Top-k unique architectures by initial estimate (mean of observed draws); ties -> first appearance (stable sort)."""
    est = initial_estimates(by)
    return sorted(by, key=lambda h: -est[h])[:k]


def _pick(key, call_idx, h, n):
    """Deterministic index in range(n) from (key, call index, architecture)."""
    d = hashlib.sha256(("%s|%d|%s" % (key, call_idx, h)).encode()).hexdigest()
    return int(d[:8], 16) % n


def match_repeats(observed, values):
    """Indices of the stored repetitions that the observed draws correspond to, matched by exact value.
    Returns (set_of_indices, n_ambiguous) where ambiguous = a draw equal to more than one stored repetition."""
    known, amb = set(), 0
    for v in observed:
        idx = [i for i, x in enumerate(values) if x == v]
        if not idx:
            raise KeyError("observed validation %r matches no stored repetition" % (v,))
        if len(idx) > 1:
            amb += 1
        known.add(idx[0])
    return known, amb


def verify_distinct(by, finalists, repeats, n_calls, key):
    """B: spend up to n_calls on distinct, not-yet-observed repetitions. Round r gives one new repetition to every finalist
    that still has unknown ones, ordered by current mean (desc; ties by initial rank). Unused calls are forfeited."""
    vals = {h: [float(x) for x in repeats(h)] for h in finalists}
    est0 = initial_estimates(by)
    state, amb_total = {}, 0
    for rank, h in enumerate(finalists, 1):
        known, amb = match_repeats(by[h], vals[h])
        amb_total += amb
        state[h] = {"rank0": rank, "est0": est0[h], "known0": sorted(known), "known": set(known), "revealed": []}
    left, call = n_calls, 0
    while left > 0:
        cand = [h for h in finalists if len(state[h]["known"]) < len(vals[h])]
        if not cand:
            break
        order = {h: i for i, h in enumerate(finalists)}
        cand.sort(key=lambda h: (-float(np.mean([vals[h][i] for i in state[h]["known"]])), order[h]))
        for h in cand:
            if left == 0:
                break
            unknown = [i for i in range(len(vals[h])) if i not in state[h]["known"]]
            i = unknown[_pick(key, call, h, len(unknown))]
            state[h]["known"].add(i)
            state[h]["revealed"].append(i)
            left -= 1
            call += 1
    final = {h: float(np.mean([vals[h][i] for i in state[h]["known"]])) for h in finalists}
    chosen = max(finalists, key=lambda h: (final[h], -state[h]["rank0"]))
    return _result(chosen, finalists, state, final, call, amb_total)


def verify_requery(by, finalists, repeats, n_calls, key):
    """A18 option A: n_calls draws WITH replacement, round-robin over finalists in initial-rank order; the estimate is the
    mean of ALL draws (search draws + new draws), as repeating `query()` would give. The same repetition can be drawn twice."""
    vals = {h: [float(x) for x in repeats(h)] for h in finalists}
    est0 = initial_estimates(by)
    draws = {h: list(by[h]) for h in finalists}
    state = {h: {"rank0": r, "est0": est0[h], "known0": [], "known": set(), "revealed": []} for r, h in enumerate(finalists, 1)}
    for call in range(n_calls):
        h = finalists[call % len(finalists)]
        i = _pick(key, call, h, len(vals[h]))
        draws[h].append(vals[h][i])
        state[h]["revealed"].append(i)
    final = {h: float(np.mean(draws[h])) for h in finalists}
    chosen = max(finalists, key=lambda h: (final[h], -state[h]["rank0"]))
    return _result(chosen, finalists, state, final, n_calls, 0)


def _result(chosen, finalists, state, final, calls_used, amb):
    order_after = sorted(finalists, key=lambda h: (-final[h], state[h]["rank0"]))
    return {"chosen": chosen, "calls_used": int(calls_used), "ambiguous_matches": int(amb),
            "chosen_rank0": state[chosen]["rank0"], "chosen_est0": state[chosen]["est0"], "chosen_final_estimate": final[chosen],
            "rank_changes": int(sum(1 for r, h in enumerate(order_after, 1) if r != state[h]["rank0"])),
            "finalists": [{"hash": h, "rank0": state[h]["rank0"], "est0": state[h]["est0"], "known_before": state[h]["known0"],
                           "revealed": state[h]["revealed"], "final_estimate": final[h], "rank_after": order_after.index(h) + 1}
                          for h in finalists]}


def select_all(shared, events, repeats, finalists_k=4, search_calls_b=68, search_calls_c=76, verify_calls=8, key="seed"):
    """The four selections of one seed. A and C are tiles of the same D1 run (prefix property)."""
    by_a = build_by_arch(shared, events, search_calls_b)
    by_c = build_by_arch(shared, events, search_calls_c)
    fin = rank_finalists(by_a, finalists_k)
    return {"A": {"chosen": argmax_observed(by_a), "calls": search_calls_b, "observed_best": max(by_a[argmax_observed(by_a)])},
            "C": {"chosen": argmax_observed(by_c), "calls": search_calls_c, "observed_best": max(by_c[argmax_observed(by_c)])},
            "B_distinct": verify_distinct(by_a, fin, repeats, verify_calls, "%s|distinct" % key),
            "B_requery": verify_requery(by_a, fin, repeats, verify_calls, "%s|requery" % key)}
