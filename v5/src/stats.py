"""Evaluation metrics, statistical tests, mechanism diagnostics, and report-only test attachment for V5.

Strictly Python 3.7 compatible (numpy 1.21.6, scipy 1.7.3).
Search/surrogate modules must NEVER import this module's report-only test attachment.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read an attribute or dict key uniformly from RunResult or dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_event_dict(ev: Any) -> Dict[str, Any]:
    """Convert EvalEvent dataclass or dict into a plain dict."""
    if isinstance(ev, dict):
        return ev
    if hasattr(ev, "to_dict"):
        return ev.to_dict()
    return {
        "step": getattr(ev, "step"),
        "hash": getattr(ev, "hash"),
        "dedup_key": getattr(ev, "dedup_key"),
        "fidelity": getattr(ev, "fidelity"),
        "epochs_cost": getattr(ev, "epochs_cost"),
        "cum_epochs": getattr(ev, "cum_epochs"),
        "time_cost": getattr(ev, "time_cost"),
        "cum_time": getattr(ev, "cum_time"),
        "val_obs": getattr(ev, "val_obs"),
        "val_true_high": getattr(ev, "val_true_high"),
        "is_new_unique": getattr(ev, "is_new_unique"),
    }


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Compute Spearman correlation safely, returning None for constant/short inputs."""
    if len(x) < 3 or len(y) < 3:
        return None
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if np.all(xa == xa[0]) or np.all(ya == ya[0]):
        return None
    res = scipy_stats.spearmanr(xa, ya)
    rho = float(res[0])
    return None if math.isnan(rho) else rho


def build_incumbent_trajectory(
    events: Sequence[Dict[str, Any]],
    budget_cap: float,
    axis: str = "epochs",
    confirmed_high_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """Reconstruct observed-only incumbent trajectory and true-high scores up to budget_cap.

    Incumbent selection NEVER inspects val_true_high:
      - If High-Archive is non-empty: argmax mean(val_obs_high(h)), tie-break by earliest high eval.
      - Else (Stage 1 of 2-Stage MF):
          * if confirmed_high_only=False: argmax mean(val_obs_low(h)), tie-break by earliest low eval.
          * if confirmed_high_only=True: incumbent is None (score 0.0) until first E_high eval.
    Returns None if axis=='time' and time costs are unavailable (None).
    """
    if budget_cap <= 0:
        raise ValueError("budget_cap must be positive")
    if axis not in ("epochs", "time"):
        raise ValueError("axis must be 'epochs' or 'time'")

    cost_key = "cum_epochs" if axis == "epochs" else "cum_time"
    high_sum: Dict[str, float] = {}
    high_cnt: Dict[str, int] = {}
    high_first: Dict[str, int] = {}
    low_sum: Dict[str, float] = {}
    low_cnt: Dict[str, int] = {}
    low_first: Dict[str, int] = {}
    val_true_map: Dict[str, float] = {}

    steps: List[Tuple[float, Optional[str], float, Optional[float]]] = []
    final_obs_val: Optional[float] = None
    final_incumbent: Optional[str] = None

    for idx, raw_ev in enumerate(events):
        ev = _as_event_dict(raw_ev)
        if axis == "time" and ev.get("time_cost") is None:
            return None
        b_raw = ev.get(cost_key)
        if b_raw is None:
            if axis == "time":
                return None
            raise ValueError("Event missing cum_epochs")
        b_val = float(b_raw)
        if b_val > float(budget_cap) + 1e-9:
            break

        h = str(ev["hash"])
        fid = str(ev["fidelity"])
        v_obs = float(ev["val_obs"])
        v_true_high = float(ev["val_true_high"])
        val_true_map[h] = v_true_high

        if fid == "high":
            high_sum[h] = high_sum.get(h, 0.0) + v_obs
            high_cnt[h] = high_cnt.get(h, 0) + 1
            if h not in high_first:
                high_first[h] = idx
        elif fid == "low":
            low_sum[h] = low_sum.get(h, 0.0) + v_obs
            low_cnt[h] = low_cnt.get(h, 0) + 1
            if h not in low_first:
                low_first[h] = idx
        else:
            raise ValueError("Unknown fidelity: %s" % fid)

        if high_cnt:
            inc = max(
                high_cnt.keys(),
                key=lambda k: (high_sum[k] / high_cnt[k], -high_first[k]),
            )
            obs_score: Optional[float] = high_sum[inc] / high_cnt[inc]
            y_val = val_true_map[inc]
        elif not confirmed_high_only and low_cnt:
            inc = max(
                low_cnt.keys(),
                key=lambda k: (low_sum[k] / low_cnt[k], -low_first[k]),
            )
            obs_score = low_sum[inc] / low_cnt[inc]
            y_val = val_true_map[inc]
        else:
            inc = None
            obs_score = None
            y_val = 0.0

        steps.append((b_val, inc, y_val, obs_score))
        final_incumbent = inc
        final_obs_val = obs_score

    return {
        "steps": steps,
        "final_hash": final_incumbent,
        "final_obs_val": final_obs_val,
        "final_true_val": val_true_map[final_incumbent] if final_incumbent is not None else 0.0,
        "budget_cap": float(budget_cap),
    }


def compute_auac(
    events: Sequence[Dict[str, Any]],
    budget_cap: float,
    axis: str = "epochs",
    confirmed_high_only: bool = False,
) -> Optional[float]:
    """Exact step-function integral of val_true_high(incumbent(b)) over [0, B_total] / B_total."""
    traj = build_incumbent_trajectory(
        events, budget_cap=budget_cap, axis=axis, confirmed_high_only=confirmed_high_only
    )
    if traj is None:
        return None
    b_prev = 0.0
    y_prev = 0.0
    area = 0.0
    for b_k, _inc, y_k, _obs in traj["steps"]:
        if b_k > b_prev:
            area += y_prev * (b_k - b_prev)
            b_prev = b_k
        y_prev = y_k
    if float(budget_cap) > b_prev:
        area += y_prev * (float(budget_cap) - b_prev)
    return float(area / float(budget_cap))


def compute_hitting_budget(
    events: Sequence[Dict[str, Any]],
    budget_cap: float,
    tau: float,
    axis: str = "epochs",
    confirmed_high_only: bool = True,
) -> Optional[Dict[str, Any]]:
    """Earliest budget b_k <= B_total where incumbent achieves val_true_high >= tau.

    Uses confirmed_high_only=True by default so 2-Stage MF is never credited
    before its first E_high confirmation. Right-censors non-hits at budget_cap.
    """
    traj = build_incumbent_trajectory(
        events, budget_cap=budget_cap, axis=axis, confirmed_high_only=confirmed_high_only
    )
    if traj is None:
        return None
    for b_k, inc, y_k, _obs in traj["steps"]:
        if inc is not None and y_k >= float(tau):
            return {"hit": True, "b_hit": float(b_k), "censored": False}
    return {"hit": False, "b_hit": float(budget_cap), "censored": True}


def compute_speedup_summary(
    d1_hits: Sequence[Dict[str, Any]],
    algo_hits: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize Speedup-to-Target with explicit hit rates and right-censoring handling."""
    if len(d1_hits) != len(algo_hits) or not d1_hits:
        raise ValueError("Aligned non-empty hit lists required")
    d1_b = np.asarray([float(x["b_hit"]) for x in d1_hits], dtype=float)
    al_b = np.asarray([float(x["b_hit"]) for x in algo_hits], dtype=float)
    d1_h = np.asarray([bool(x["hit"]) for x in d1_hits], dtype=bool)
    al_h = np.asarray([bool(x["hit"]) for x in algo_hits], dtype=bool)

    hr_d1 = float(np.mean(d1_h))
    hr_al = float(np.mean(al_h))
    med_d1 = float(np.median(d1_b))
    med_al = float(np.median(al_b))
    mean_d1 = float(np.mean(d1_b))
    mean_al = float(np.mean(al_b))

    if hr_d1 > 0.5 and hr_al > 0.5 and med_al > 0:
        speedup_median: Optional[float] = float(med_d1 / med_al)
        median_status = "uncensored"
    elif hr_al > 0.5 and hr_d1 <= 0.5 and med_al > 0:
        speedup_median = float(med_d1 / med_al)
        median_status = "d1_median_censored_lower_bound"
    else:
        speedup_median = None
        median_status = "censored"

    speedup_censored_mean = float(mean_d1 / mean_al) if mean_al > 0 else None
    wins_faster = int(np.sum(al_h & ((~d1_h) | (al_b < d1_b))))
    losses_slower = int(np.sum(d1_h & ((~al_h) | (d1_b < al_b))))
    ties = int(len(d1_b) - wins_faster - losses_slower)

    return {
        "n": int(len(d1_b)),
        "hit_rate_d1": hr_d1,
        "hit_rate_algo": hr_al,
        "median_b_d1": med_d1,
        "median_b_algo": med_al,
        "speedup_median": speedup_median,
        "median_status": median_status,
        "censored_mean_b_d1": mean_d1,
        "censored_mean_b_algo": mean_al,
        "speedup_censored_mean": speedup_censored_mean,
        "wins_faster": wins_faster,
        "ties": ties,
        "losses_slower": losses_slower,
    }


def compute_run_diagnostics(
    run_result: Any,
    space: Any = None,
    budget_epochs_cap: Optional[float] = None,
    budget_time_cap: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute per-run primary endpoints, AUACs, mechanism diagnostics, and wall-clock metrics."""
    events = [_as_event_dict(ev) for ev in _get_field(run_result, "events", [])]
    cap_ep = float(
        budget_epochs_cap
        if budget_epochs_cap is not None
        else _get_field(run_result, "budget_epochs_cap")
    )
    traj_ep = build_incumbent_trajectory(events, budget_cap=cap_ep, axis="epochs", confirmed_high_only=False)
    assert traj_ep is not None
    final_hash = traj_ep["final_hash"]
    final_true_val = float(traj_ep["final_true_val"])
    final_obs_val = traj_ep["final_obs_val"]
    winners_curse = None if final_obs_val is None else float(final_obs_val - final_true_val)

    auac_ep = compute_auac(events, budget_cap=cap_ep, axis="epochs", confirmed_high_only=False)
    confirmed_auac_ep = compute_auac(events, budget_cap=cap_ep, axis="epochs", confirmed_high_only=True)

    # Wall-clock axis (optional; None when train_times are unavailable e.g. NB201 Pilot)
    final_true_val_time: Optional[float] = None
    auac_time: Optional[float] = None
    confirmed_auac_time: Optional[float] = None
    if budget_time_cap is not None and budget_time_cap > 0:
        traj_t = build_incumbent_trajectory(events, budget_cap=float(budget_time_cap), axis="time", confirmed_high_only=False)
        if traj_t is not None:
            final_true_val_time = float(traj_t["final_true_val"])
            auac_time = compute_auac(events, budget_cap=float(budget_time_cap), axis="time", confirmed_high_only=False)
            confirmed_auac_time = compute_auac(events, budget_cap=float(budget_time_cap), axis="time", confirmed_high_only=True)

    low_keys = set()
    high_keys = set()
    low_true_high: Dict[str, float] = {}
    high_hashes = set()
    evals_low = 0
    evals_high = 0
    for ev in events:
        if float(ev["cum_epochs"]) > cap_ep + 1e-9:
            break
        h = str(ev["hash"])
        dk = str(ev.get("dedup_key", h))
        fid = str(ev["fidelity"])
        if fid == "low":
            evals_low += 1
            low_keys.add(dk)
            low_true_high[h] = float(ev["val_true_high"])
        else:
            evals_high += 1
            high_keys.add(dk)
            high_hashes.add(h)

    prom_recall_10: Optional[float] = None
    prom_recall_20: Optional[float] = None
    if low_true_high:
        vals = np.asarray(list(low_true_high.values()), dtype=float)
        q90 = float(np.quantile(vals, 0.90))
        q80 = float(np.quantile(vals, 0.80))
        top10 = [h for h, v in low_true_high.items() if v >= q90 - 1e-12]
        top20 = [h for h, v in low_true_high.items() if v >= q80 - 1e-12]
        prom_recall_10 = float(sum(1 for h in top10 if h in high_hashes) / float(len(top10)))
        prom_recall_20 = float(sum(1 for h in top20 if h in high_hashes) / float(len(top20)))

    # Online pool Spearman diagnostics (post-hoc lookup of val_true_high)
    pool_diags = _get_field(run_result, "pool_diagnostics", []) or []
    rhos_all: List[float] = []
    rhos_by_bin: Dict[str, List[float]] = {"n_20": [], "n_40": [], "n_80": [], "n_150": []}
    cf_flags: List[bool] = []
    for pd_item in pool_diags:
        stage = pd_item.get("stage")
        if (stage is None or stage == "high_prom") and "cf_used" in pd_item and pd_item["cf_used"] is not None:
            cf_flags.append(bool(pd_item["cf_used"]))
        if space is None:
            continue
        p_hashes = pd_item.get("pool_hashes") or []
        p_mu = pd_item.get("pred_mu") or []
        if len(p_hashes) != len(p_mu) or len(p_hashes) < 3:
            continue
        y_true_pool = [float(space.val_true(space.hash_to_idx[str(h)], "high")) for h in p_hashes]
        rho = _safe_spearman(p_mu, y_true_pool)
        if rho is None:
            continue
        rhos_all.append(rho)
        n_arc = int(pd_item.get("n_archive", 0))
        if 16 <= n_arc < 30:
            rhos_by_bin["n_20"].append(rho)
        elif 30 <= n_arc < 60:
            rhos_by_bin["n_40"].append(rho)
        elif 60 <= n_arc < 115:
            rhos_by_bin["n_80"].append(rho)
        elif n_arc >= 115:
            rhos_by_bin["n_150"].append(rho)

    cpu_search = float(_get_field(run_result, "cpu_search_sec", 0.0) or 0.0)
    cpu_surr = float(_get_field(run_result, "cpu_surrogate_sec", 0.0) or 0.0)

    return {
        "seed": int(_get_field(run_result, "seed")),
        "task_id": str(_get_field(run_result, "task_id")),
        "branch": str(_get_field(run_result, "branch")),
        "budget_epochs_cap": cap_ep,
        "budget_epochs_used": float(_get_field(run_result, "budget_epochs_used")),
        "budget_time_used": _get_field(run_result, "budget_time_used"),
        "selected_hash": final_hash,
        "reported_selected_hash": _get_field(run_result, "selected_hash"),
        "final_obs_val": final_obs_val,
        "final_true_val": final_true_val,
        "winners_curse_gap": winners_curse,
        "auac": auac_ep,
        "confirmed_high_auac": confirmed_auac_ep,
        "final_true_val_time": final_true_val_time,
        "auac_time": auac_time,
        "confirmed_high_auac_time": confirmed_auac_time,
        "evals_low": evals_low,
        "evals_high": evals_high,
        "unique_low": len(low_keys),
        "unique_high": len(high_keys),
        "promotion_recall_10": prom_recall_10,
        "promotion_recall_20": prom_recall_20,
        "online_pool_spearman_mean": float(np.mean(rhos_all)) if rhos_all else None,
        "online_pool_spearman_n20": float(np.mean(rhos_by_bin["n_20"])) if rhos_by_bin["n_20"] else None,
        "online_pool_spearman_n40": float(np.mean(rhos_by_bin["n_40"])) if rhos_by_bin["n_40"] else None,
        "online_pool_spearman_n80": float(np.mean(rhos_by_bin["n_80"])) if rhos_by_bin["n_80"] else None,
        "online_pool_spearman_n150": float(np.mean(rhos_by_bin["n_150"])) if rhos_by_bin["n_150"] else None,
        "cf_active_frac": float(np.mean(cf_flags)) if cf_flags else None,
        "cpu_search_sec": cpu_search,
        "cpu_surrogate_sec": cpu_surr,
        "cpu_sec_per_seed": cpu_search,
    }


def paired_bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Paired percentile bootstrap CI of the mean difference."""
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("Empty differences array")
    rng = np.random.RandomState(int(seed))
    idx = rng.randint(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    return (
        float(np.quantile(boot_means, alpha / 2.0)),
        float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
    )


def wilcoxon_signed_rank(diffs: Sequence[float], zero_tol: float = 1e-12) -> float:
    """Two-sided Wilcoxon signed-rank p-value dropping exact/near-zero ties."""
    arr = np.asarray(diffs, dtype=float)
    nz = arr[np.abs(arr) > float(zero_tol)]
    if len(nz) == 0:
        return 1.0
    try:
        res = scipy_stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        return 1.0 if math.isnan(p) else p
    except ValueError:
        return 1.0


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * float(p[idx])
        running_max = max(running_max, scaled)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def summarize_paired_contrast(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    """Compute paired mean/median/SD, 95% bootstrap CI, Wilcoxon p, and wins/ties/losses for (a - b)."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Aligned non-empty arrays required")
    d = a - b
    n = len(d)
    ci_lo, ci_hi = paired_bootstrap_ci(d, n_boot=n_boot, seed=boot_seed)
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(n - wins - losses)
    return {
        "n": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(np.mean(d)),
        "median_diff": float(np.median(d)),
        "sd_diff": sd,
        "ci95": [ci_lo, ci_hi],
        "wilcoxon_p": wilcoxon_signed_rank(d),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mde80_unadjusted": float(2.8 * sd / math.sqrt(n)) if n > 1 else None,
    }


def apply_holm_to_contrasts(contrasts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach holm_p across a specified family of contrast dicts."""
    if not contrasts:
        return contrasts
    adj = holm_bonferroni([c["wilcoxon_p"] for c in contrasts])
    out = []
    for c, hp in zip(contrasts, adj):
        item = dict(c)
        item["holm_p"] = float(hp)
        out.append(item)
    return out


def compute_pilot_targets(d1_final_vals: Sequence[float]) -> Dict[str, float]:
    """Compute per-task Speedup-to-Target thresholds from D1 final_true_val across seeds."""
    arr = np.asarray(d1_final_vals, dtype=float)
    if len(arr) == 0:
        raise ValueError("Empty D1 final values")
    tau_med = float(np.median(arr))
    tau_q25 = float(np.quantile(arr, 0.25))
    tau_99pct = float(0.99 * tau_med)
    return {
        "tau_med": tau_med,
        "tau_q25": tau_q25,
        "tau_99pct": tau_99pct,
    }


def attach_report_only_test(
    records: List[Dict[str, Any]],
    task_id: str,
    test_loader: Any = None,
) -> List[Dict[str, Any]]:
    """Strictly post-search attachment of report-only test labels to run summary records.

    Never called inside search, surrogate, or selection code.
    """
    if test_loader is None:
        from v5.src.data import load_report_only_test  # local import keeps module boundary clean

        test_data = load_report_only_test(task_id)
    else:
        test_data = test_loader(task_id)

    enriched: List[Dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        h = item.get("selected_hash")
        if h is not None:
            t_dict = test_data.get(str(h))
            item["test_ori_true"] = t_dict.get("ori_test")
            item["test_x_true"] = t_dict.get("x_test")
        else:
            item["test_ori_true"] = None
            item["test_x_true"] = None
        enriched.append(item)
    return enriched


def sample_curve_on_grid(
    events: Sequence[Dict[str, Any]],
    budget_cap: float,
    grid: Sequence[float],
    axis: str = "epochs",
    confirmed_high_only: bool = False,
) -> Optional[List[float]]:
    """Evaluate step-function incumbent curve at fixed grid checkpoints."""
    traj = build_incumbent_trajectory(
        events, budget_cap=budget_cap, axis=axis, confirmed_high_only=confirmed_high_only
    )
    if traj is None:
        return None
    steps = traj["steps"]
    vals: List[float] = []
    idx = 0
    cur_y = 0.0
    for g in grid:
        while idx < len(steps) and steps[idx][0] <= float(g) + 1e-9:
            cur_y = float(steps[idx][2])
            idx += 1
        vals.append(cur_y)
    return vals


def summarize_experiment_runs(
    task_id: str,
    budget_label: str,
    budget_epochs_cap: int,
    raw_runs: Sequence[Dict[str, Any]],
    seeds: Sequence[int],
    algos: Sequence[str],
    space: Any = None,
    locked_targets: Optional[Dict[str, float]] = None,
    primary_family_pairs: Optional[Sequence[Sequence[str]]] = None,
    mechanism_family_pairs: Optional[Sequence[Sequence[str]]] = None,
    n_boot: int = 20000,
    boot_seed: int = 0,
    test_loader: Any = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute paired statistical summary (Equal-Epoch + Equal-Time) and per-seed table."""
    by_branch_seed: Dict[str, Dict[int, Dict[str, Any]]] = {a: {} for a in algos}
    for r in raw_runs:
        by_branch_seed.setdefault(str(r["branch"]), {})[int(r["seed"])] = r

    d1_branch = "d1" if "d1" in by_branch_seed else algos[0]
    time_cap: Optional[float] = None
    d1_times = [
        by_branch_seed[d1_branch][s].get("budget_time_used")
        for s in seeds
        if s in by_branch_seed[d1_branch]
        and by_branch_seed[d1_branch][s].get("budget_time_used") is not None
        and float(by_branch_seed[d1_branch][s].get("budget_time_used")) > 0.0
    ]
    if len(d1_times) == len(seeds) and len(d1_times) > 0:
        time_cap = float(np.median(d1_times))

    diag_by_branch_seed: Dict[str, Dict[int, Dict[str, Any]]] = {a: {} for a in algos}
    all_seed_rows: List[Dict[str, Any]] = []
    for a in algos:
        for s in seeds:
            rr = by_branch_seed[a][s]
            d = compute_run_diagnostics(
                rr,
                space=space,
                budget_epochs_cap=budget_epochs_cap,
                budget_time_cap=time_cap,
            )
            d["budget_label"] = budget_label
            diag_by_branch_seed[a][s] = d
            all_seed_rows.append(d)

    all_seed_rows = attach_report_only_test(all_seed_rows, task_id=task_id, test_loader=test_loader)
    for row in all_seed_rows:
        diag_by_branch_seed[row["branch"]][int(row["seed"])] = row

    if locked_targets is not None:
        targets = {str(k): float(v) for k, v in locked_targets.items()}
        target_source = "locked_from_pilot"
    else:
        d1_finals = [diag_by_branch_seed[d1_branch][s]["final_true_val"] for s in seeds]
        targets = compute_pilot_targets(d1_finals)
        target_source = "computed_from_d1"

    grid_ep = np.linspace(0.0, float(budget_epochs_cap), 21).tolist()
    grid_time = np.linspace(0.0, float(time_cap), 21).tolist() if time_cap is not None else None
    branch_summaries: Dict[str, Any] = {}
    hits_by_target_branch: Dict[str, Dict[str, List[Dict[str, Any]]]] = {tname: {} for tname in targets}
    hits_time_by_target_branch: Dict[str, Dict[str, List[Dict[str, Any]]]] = {tname: {} for tname in targets}

    for a in algos:
        rows_a = [diag_by_branch_seed[a][s] for s in seeds]
        finals = [r["final_true_val"] for r in rows_a]
        auacs = [r["auac"] for r in rows_a]
        conf_auacs = [r["confirmed_high_auac"] for r in rows_a]
        u_low = [r["unique_low"] for r in rows_a]
        u_high = [r["unique_high"] for r in rows_a]
        pr10 = [r["promotion_recall_10"] for r in rows_a if r["promotion_recall_10"] is not None]
        pr20 = [r["promotion_recall_20"] for r in rows_a if r["promotion_recall_20"] is not None]
        sp_all = [r["online_pool_spearman_mean"] for r in rows_a if r["online_pool_spearman_mean"] is not None]
        sp_20 = [r["online_pool_spearman_n20"] for r in rows_a if r["online_pool_spearman_n20"] is not None]
        sp_40 = [r["online_pool_spearman_n40"] for r in rows_a if r["online_pool_spearman_n40"] is not None]
        sp_80 = [r["online_pool_spearman_n80"] for r in rows_a if r["online_pool_spearman_n80"] is not None]
        sp_150 = [r["online_pool_spearman_n150"] for r in rows_a if r["online_pool_spearman_n150"] is not None]
        cf_fracs = [r["cf_active_frac"] for r in rows_a if r["cf_active_frac"] is not None]
        cpus = [r["cpu_sec_per_seed"] for r in rows_a]
        wc_gaps = [r["winners_curse_gap"] for r in rows_a if r["winners_curse_gap"] is not None]
        test_ori = [r["test_ori_true"] for r in rows_a if r["test_ori_true"] is not None]
        test_x = [r["test_x_true"] for r in rows_a if r["test_x_true"] is not None]

        c_prim = []
        c_conf = []
        c_time = []
        for s in seeds:
            evs = by_branch_seed[a][s]["events"]
            c_prim.append(sample_curve_on_grid(evs, budget_epochs_cap, grid_ep, "epochs", False))
            c_conf.append(sample_curve_on_grid(evs, budget_epochs_cap, grid_ep, "epochs", True))
            if grid_time is not None and time_cap is not None:
                ct = sample_curve_on_grid(evs, time_cap, grid_time, "time", True)
                if ct is not None:
                    c_time.append(ct)

        for tname, tval in targets.items():
            hits_by_target_branch[tname][a] = [
                compute_hitting_budget(
                    by_branch_seed[a][s]["events"], budget_epochs_cap, tval, axis="epochs", confirmed_high_only=True
                )
                for s in seeds
            ]
            if time_cap is not None:
                ht = [
                    compute_hitting_budget(
                        by_branch_seed[a][s]["events"], time_cap, tval, axis="time", confirmed_high_only=True
                    )
                    for s in seeds
                ]
                if all(x is not None for x in ht):
                    hits_time_by_target_branch[tname][a] = ht  # type: ignore[assignment]

        ft_time = [r["final_true_val_time"] for r in rows_a if r["final_true_val_time"] is not None]
        au_time = [r["auac_time"] for r in rows_a if r["auac_time"] is not None]
        cau_time = [r["confirmed_high_auac_time"] for r in rows_a if r["confirmed_high_auac_time"] is not None]

        branch_summaries[a] = {
            "n": len(rows_a),
            "final_true_val_mean": float(np.mean(finals)),
            "final_true_val_sd": float(np.std(finals, ddof=1)) if len(finals) > 1 else 0.0,
            "final_true_val_median": float(np.median(finals)),
            "auac_mean": float(np.mean(auacs)),
            "confirmed_high_auac_mean": float(np.mean(conf_auacs)),
            "unique_low_mean": float(np.mean(u_low)),
            "unique_high_mean": float(np.mean(u_high)),
            "promotion_recall_10_mean": float(np.mean(pr10)) if pr10 else None,
            "promotion_recall_20_mean": float(np.mean(pr20)) if pr20 else None,
            "online_pool_spearman_mean": float(np.mean(sp_all)) if sp_all else None,
            "online_pool_spearman_n20": float(np.mean(sp_20)) if sp_20 else None,
            "online_pool_spearman_n40": float(np.mean(sp_40)) if sp_40 else None,
            "online_pool_spearman_n80": float(np.mean(sp_80)) if sp_80 else None,
            "online_pool_spearman_n150": float(np.mean(sp_150)) if sp_150 else None,
            "cf_active_frac_mean": float(np.mean(cf_fracs)) if cf_fracs else None,
            "winners_curse_gap_mean": float(np.mean(wc_gaps)) if wc_gaps else None,
            "cpu_sec_per_seed_mean": float(np.mean(cpus)),
            "final_true_val_time_mean": float(np.mean(ft_time)) if len(ft_time) == len(rows_a) else None,
            "auac_time_mean": float(np.mean(au_time)) if len(au_time) == len(rows_a) else None,
            "confirmed_high_auac_time_mean": float(np.mean(cau_time)) if len(cau_time) == len(rows_a) else None,
            "report_only_test_ori_mean": float(np.mean(test_ori)) if test_ori else None,
            "report_only_test_x_mean": float(np.mean(test_x)) if test_x else None,
            "curve_epochs_grid": grid_ep,
            "curve_primary_mean": np.mean(c_prim, axis=0).tolist() if c_prim else None,
            "curve_confirmed_high_mean": np.mean(c_conf, axis=0).tolist() if c_conf else None,
            "curve_time_grid": grid_time if len(c_time) == len(seeds) and c_time else None,
            "curve_time_confirmed_mean": np.mean(c_time, axis=0).tolist() if len(c_time) == len(seeds) and c_time else None,
        }

    has_time = (
        time_cap is not None
        and all(branch_summaries[a]["final_true_val_time_mean"] is not None for a in algos)
    )

    speedups: Dict[str, Dict[str, Any]] = {tname: {} for tname in targets}
    speedups_time: Dict[str, Dict[str, Any]] = {tname: {} for tname in targets}
    for tname in targets:
        for a in algos:
            speedups[tname][a] = compute_speedup_summary(
                hits_by_target_branch[tname][d1_branch], hits_by_target_branch[tname][a]
            )
            if has_time and d1_branch in hits_time_by_target_branch[tname] and a in hits_time_by_target_branch[tname]:
                speedups_time[tname][a] = compute_speedup_summary(
                    hits_time_by_target_branch[tname][d1_branch], hits_time_by_target_branch[tname][a]
                )

    contrasts_vs_d1: Dict[str, Any] = {}
    for a in algos:
        if a == d1_branch:
            continue
        item: Dict[str, Any] = {
            "final_true_val": summarize_paired_contrast(
                [diag_by_branch_seed[a][s]["final_true_val"] for s in seeds],
                [diag_by_branch_seed[d1_branch][s]["final_true_val"] for s in seeds],
                n_boot=n_boot,
                boot_seed=boot_seed,
            ),
            "auac": summarize_paired_contrast(
                [diag_by_branch_seed[a][s]["auac"] for s in seeds],
                [diag_by_branch_seed[d1_branch][s]["auac"] for s in seeds],
                n_boot=n_boot,
                boot_seed=boot_seed,
            ),
            "confirmed_high_auac": summarize_paired_contrast(
                [diag_by_branch_seed[a][s]["confirmed_high_auac"] for s in seeds],
                [diag_by_branch_seed[d1_branch][s]["confirmed_high_auac"] for s in seeds],
                n_boot=n_boot,
                boot_seed=boot_seed,
            ),
            "final_true_val_time": None,
            "confirmed_high_auac_time": None,
            "report_only_test_ori": None,
        }
        if has_time:
            item["final_true_val_time"] = summarize_paired_contrast(
                [diag_by_branch_seed[a][s]["final_true_val_time"] for s in seeds],
                [diag_by_branch_seed[d1_branch][s]["final_true_val_time"] for s in seeds],
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
            item["confirmed_high_auac_time"] = summarize_paired_contrast(
                [diag_by_branch_seed[a][s]["confirmed_high_auac_time"] for s in seeds],
                [diag_by_branch_seed[d1_branch][s]["confirmed_high_auac_time"] for s in seeds],
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
        if diag_by_branch_seed[a][seeds[0]].get("test_ori_true") is not None:
            item["report_only_test_ori"] = summarize_paired_contrast(
                [diag_by_branch_seed[a][s]["test_ori_true"] for s in seeds],
                [diag_by_branch_seed[d1_branch][s]["test_ori_true"] for s in seeds],
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
        contrasts_vs_d1[a] = item

    def _build_family(pairs: Sequence[Sequence[str]], metric_key: str) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for pair in pairs:
            x, y = str(pair[0]), str(pair[1])
            if x in diag_by_branch_seed and y in diag_by_branch_seed:
                c = summarize_paired_contrast(
                    [diag_by_branch_seed[x][s][metric_key] for s in seeds],
                    [diag_by_branch_seed[y][s][metric_key] for s in seeds],
                    n_boot=n_boot,
                    boot_seed=boot_seed,
                )
                c["contrast"] = "%s - %s" % (x, y)
                items.append(c)
        return apply_holm_to_contrasts(items)

    prim_pairs = primary_family_pairs or [
        ("v5a_struct", "d1"),
        ("v5b_interleaved", "d1"),
        ("v5c", "v5b_interleaved"),
        ("v5c", "v5a_struct"),
    ]
    mech_pairs = mechanism_family_pairs or [
        ("v5b_struct_low", "v5b_interleaved"),
        ("v5c", "v5b_struct_low"),
        ("v5a_struct", "v5a_raw"),
        ("v5b_interleaved", "random_mf"),
    ]

    primary_holm = _build_family(prim_pairs, "final_true_val")
    primary_time_holm = _build_family(prim_pairs, "final_true_val_time") if has_time else None
    mechanism_holm = _build_family(mech_pairs, "final_true_val")
    mechanism_time_holm = _build_family(mech_pairs, "final_true_val_time") if has_time else None

    summary = {
        "task_id": task_id,
        "budget_label": budget_label,
        "budget_epochs_cap": int(budget_epochs_cap),
        "budget_time_cap": time_cap if has_time else None,
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "target_source": target_source,
        "targets": targets,
        "branches": branch_summaries,
        "speedup_to_target": speedups,
        "speedup_to_target_time": speedups_time if has_time else None,
        "contrasts_vs_d1": contrasts_vs_d1,
        "primary_family_2x2_holm": primary_holm,
        "primary_family_2x2_time_holm": primary_time_holm,
        "mechanism_family_decomp_holm": mechanism_holm,
        "mechanism_family_decomp_time_holm": mechanism_time_holm,
    }
    return summary, all_seed_rows

