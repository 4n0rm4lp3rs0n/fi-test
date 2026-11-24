"""Endpoint computation from evaluation-event logs (preregistration 03, sections 5-6). Pure functions; Python 3.7.

shared_val_max : max validation over the shared phase (init + warm-up), identical for every branch of a seed.
events         : TrackedEvaluator.events of the branch phase, in evaluation order.
Only OBSERVED validation is used; `test` is returned for reporting after the selection is fixed.
"""
from __future__ import annotations


def truncate_at_unique(events, n_unique):
    """Events up to and including the n_unique-th unique-new architecture. Returns (events_kept, reached).
    Evaluations after that point (overshoot at generation end) are ignored by the analysis."""
    for i, e in enumerate(events):
        if e["new_unique"] and e["unique_new_count"] == n_unique:
            return events[:i + 1], True
    return list(events), False


def prefix_calls(events, n_calls):
    """First n_calls evaluation calls (Condition 2: 76 calls = 19 generations x 4)."""
    return events[:n_calls], len(events) >= n_calls


def best_so_far(shared_val_max, events):
    """Final best-so-far observed validation (V3 definition: includes the shared phase)."""
    best = shared_val_max
    for e in events:
        if e["validation"] > best:
            best = e["validation"]
    return best


def best_curve(shared_val_max, events, x="calls"):
    """Best-so-far after each call (x='calls') or after each unique-new architecture (x='unique')."""
    best, curve = shared_val_max, []
    for e in events:
        if e["validation"] > best:
            best = e["validation"]
        if x == "calls":
            curve.append((e["call_idx"], best))
        elif e["new_unique"]:
            curve.append((e["unique_new_count"], best))
    return curve


def selected(events):
    """Architecture selected by OBSERVED validation (argmax; ties -> first in evaluation order). Returns the event."""
    if not events:
        return None
    best = events[0]
    for e in events[1:]:
        if e["validation"] > best["validation"]:
            best = e
    return best


def duplicate_fraction(events):
    n = len(events)
    return 0.0 if n == 0 else sum(1 for e in events if not e["new_unique"]) / float(n)


def unique_target_reached(tracker, target):
    """Stop rule checked at the END of each generation (cumulative unique-new >= target)."""
    return tracker.n_unique_new >= target


def termination_reason(tracker, target, generation, max_generations):
    """Reason string stored in the cell. Priority: target reached > proposal limit > generation cap."""
    if unique_target_reached(tracker, target):
        return "unique_target_reached"
    if tracker.limit_reached():
        return "proposal_limit"
    if generation >= max_generations:
        return "generation_cap"
    return "running"
