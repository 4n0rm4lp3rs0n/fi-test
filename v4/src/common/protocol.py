"""Pure helpers for the V4.1 runner: freeze gate, caps, V3 regression comparison. Python 3.7."""
from __future__ import annotations


def find_tbd(obj, path=""):
    """Paths of every string value that starts with 'TBD' (unresolved preregistration values)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += find_tbd(v, "%s/%s" % (path, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += find_tbd(v, "%s[%d]" % (path, i))
    elif isinstance(obj, str) and obj.startswith("TBD"):
        out.append(path)
    return out


def freeze_problems(cfg):
    """Reasons why the config may NOT be used for confirmatory runs (empty list = frozen and complete)."""
    problems = []
    if not str(cfg.get("version", "")).endswith("-frozen"):
        problems.append("version=%r does not end with '-frozen'" % cfg.get("version"))
    tbd = find_tbd(cfg)
    if tbd:
        problems.append("unresolved TBD values: %s" % ", ".join(tbd))
    return problems


def _as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    return None            # 'TBD...' or anything non-numeric


def resolve_caps(cfg, cached_max_generations=None, cached_proposal_limit=None):
    """Numeric caps. CLI overrides (pilot) replace TBD placeholders. Raises ValueError listing what is still unresolved."""
    c1 = cfg["conditions"]["c1_matched_unique"]
    mg = c1["max_generations"]
    caps = {
        "target": _as_int(c1["unique_target_new"]),
        "d1_max_generations": _as_int(mg["d1"]),
        "cached_max_generations": cached_max_generations if cached_max_generations is not None else _as_int(mg["cached_vanilla"]),
        "cached_proposal_limit": cached_proposal_limit if cached_proposal_limit is not None else _as_int(c1["cached_vanilla_proposal_limit"]),
        "c2_calls": _as_int(cfg["conditions"]["c2_original_76_calls"]["branch_calls"]),
    }
    missing = sorted(k for k, v in caps.items() if v is None)
    if missing:
        raise ValueError("unresolved caps: %s (pilot: pass --cached-max-generations / --cached-proposal-limit)" % missing)
    return caps


def compare_histories(v3_hist, v4_hist, max_gen=20):
    """Exact (bit-identical) comparison of best_so_far per generation up to max_gen.
    Each history is a list of dicts with 'generation' and 'best_so_far'. Returns a list of mismatches (empty = identical)."""
    a = {h["generation"]: h["best_so_far"] for h in v3_hist if h["generation"] <= max_gen}
    b = {h["generation"]: h["best_so_far"] for h in v4_hist if h["generation"] <= max_gen}
    bad = []
    for g in sorted(set(a) | set(b)):
        if g not in a or g not in b:
            bad.append((g, a.get(g), b.get(g)))
        elif a[g] != b[g]:
            bad.append((g, a[g], b[g]))
    return bad


def cell_name(arm, seed):
    return "%s__%d" % (arm, int(seed))
