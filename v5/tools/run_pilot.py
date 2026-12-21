"""Exploratory Pilot runner and statistical aggregator for V5 (seeds 50001..50020).

Strictly labels all artifacts phase="exploratory_pilot", confirmatory=False.
Test labels (load_report_only_test) are ONLY attached post-search after all
algorithm runs complete and raw search logs are written.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v5.src.stats import (
    apply_holm_to_contrasts,
    attach_report_only_test,
    build_incumbent_trajectory,
    compute_hitting_budget,
    compute_pilot_targets,
    compute_run_diagnostics,
    compute_speedup_summary,
    summarize_paired_contrast,
)

DEFAULT_TASKS = ("nb201_cifar100", "nb201_imagenet16_120", "nb101_cifar10")
DEFAULT_ALGOS = (
    "vanilla",
    "d1",
    "random_mf",
    "v5a_raw",
    "v5a_struct",
    "v5b_2stage",
    "v5b_interleaved",
    "v5c",
)
DEFAULT_SEEDS = list(range(50001, 50021))


def parse_seeds(spec: str) -> List[int]:
    """Parse '50001..50020' or comma-separated seed list."""
    spec = spec.strip()
    if ".." in spec:
        parts = spec.split("..")
        if len(parts) != 2:
            raise ValueError("Invalid seed range: %s" % spec)
        start, end = int(parts[0]), int(parts[1])
        return list(range(start, end + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def parse_budgets(spec: str) -> List[Tuple[str, int]]:
    """Parse budget specs ('base' -> 76*E_high, 'ext' -> 150*E_high, or integer multiplier)."""
    out: List[Tuple[str, int]] = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if tok == "base":
            out.append(("base_76x", 76))
        elif tok == "ext":
            out.append(("ext_150x", 150))
        else:
            m = int(tok)
            out.append(("mult_%dx" % m, m))
    return out


def build_algo_config(task_id: str, e_high: int, e_low: int, mult: int) -> Any:
    """Construct locked Stage 0/1 AlgorithmConfig for a budget multiplier."""
    from v5.src.algorithms import AlgorithmConfig

    return AlgorithmConfig(budget_multiplier=int(mult))


def _run_result_to_dict(res: Any) -> Dict[str, Any]:
    """Serialize RunResult (dataclass or dict) to a JSON-safe dictionary."""
    if isinstance(res, dict):
        return dict(res)
    if hasattr(res, "to_dict"):
        return res.to_dict()
    return {
        "seed": int(res.seed),
        "task_id": str(res.task_id),
        "branch": str(res.branch),
        "budget_epochs_cap": float(res.budget_epochs_cap),
        "budget_epochs_used": float(res.budget_epochs_used),
        "budget_time_used": None if res.budget_time_used is None else float(res.budget_time_used),
        "init_hashes": list(res.init_hashes),
        "events": list(res.events),
        "pool_diagnostics": list(res.pool_diagnostics),
        "selected_hash": str(res.selected_hash),
        "cpu_search_sec": float(res.cpu_search_sec),
        "cpu_surrogate_sec": float(res.cpu_surrogate_sec),
    }


def _sample_curve_on_grid(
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


def summarize_task_runs(
    task_id: str,
    budget_label: str,
    budget_epochs_cap: int,
    raw_runs: Sequence[Dict[str, Any]],
    seeds: Sequence[int],
    algos: Sequence[str],
    space: Any = None,
    n_boot: int = 2000,
    boot_seed: int = 0,
    test_loader: Any = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute full paired statistical summary and per-seed table for one (task, budget)."""
    by_branch_seed: Dict[str, Dict[int, Dict[str, Any]]] = {a: {} for a in algos}
    for r in raw_runs:
        by_branch_seed.setdefault(str(r["branch"]), {})[int(r["seed"])] = r

    # Optional simulated wall-clock budget cap from D1 median total time (NB101)
    time_cap: Optional[float] = None
    if "d1" in by_branch_seed:
        d1_times = [
            by_branch_seed["d1"][s].get("budget_time_used")
            for s in seeds
            if s in by_branch_seed["d1"]
            and by_branch_seed["d1"][s].get("budget_time_used") is not None
            and float(by_branch_seed["d1"][s].get("budget_time_used")) > 0.0
        ]
        if len(d1_times) == len(seeds) and len(d1_times) > 0:
            time_cap = float(np.median(d1_times))

    # Per-seed diagnostics (NO test labels yet)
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

    # Strictly post-search test attachment
    all_seed_rows = attach_report_only_test(all_seed_rows, task_id=task_id, test_loader=test_loader)
    for row in all_seed_rows:
        diag_by_branch_seed[row["branch"]][int(row["seed"])] = row

    # Targets from D1
    d1_branch = "d1" if "d1" in diag_by_branch_seed else algos[0]
    d1_finals = [diag_by_branch_seed[d1_branch][s]["final_true_val"] for s in seeds]
    targets = compute_pilot_targets(d1_finals)

    # Per-branch descriptive stats + Speedup-to-Target + Anytime curves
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

        # Curves
        c_prim = []
        c_conf = []
        c_time = []
        for s in seeds:
            evs = by_branch_seed[a][s]["events"]
            c_prim.append(_sample_curve_on_grid(evs, budget_epochs_cap, grid_ep, "epochs", False))
            c_conf.append(_sample_curve_on_grid(evs, budget_epochs_cap, grid_ep, "epochs", True))
            if grid_time is not None and time_cap is not None:
                ct = _sample_curve_on_grid(evs, time_cap, grid_time, "time", True)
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
                hits_time_by_target_branch[tname][a] = [
                    compute_hitting_budget(
                        by_branch_seed[a][s]["events"], time_cap, tval, axis="time", confirmed_high_only=True
                    )
                    for s in seeds
                ]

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
            "final_true_val_time_mean": float(np.mean(ft_time)) if ft_time else None,
            "auac_time_mean": float(np.mean(au_time)) if au_time else None,
            "confirmed_high_auac_time_mean": float(np.mean(cau_time)) if cau_time else None,
            "report_only_test_ori_mean": float(np.mean(test_ori)) if test_ori else None,
            "report_only_test_x_mean": float(np.mean(test_x)) if test_x else None,
            "curve_epochs_grid": grid_ep,
            "curve_primary_mean": np.mean(c_prim, axis=0).tolist() if c_prim else None,
            "curve_confirmed_high_mean": np.mean(c_conf, axis=0).tolist() if c_conf else None,
            "curve_time_grid": grid_time if c_time else None,
            "curve_time_confirmed_mean": np.mean(c_time, axis=0).tolist() if c_time else None,
        }

    # Speedup summaries vs D1
    speedups: Dict[str, Dict[str, Any]] = {tname: {} for tname in targets}
    speedups_time: Dict[str, Dict[str, Any]] = {tname: {} for tname in targets}
    for tname in targets:
        for a in algos:
            speedups[tname][a] = compute_speedup_summary(
                hits_by_target_branch[tname][d1_branch], hits_by_target_branch[tname][a]
            )
            if time_cap is not None and a in hits_time_by_target_branch[tname]:
                speedups_time[tname][a] = compute_speedup_summary(
                    hits_time_by_target_branch[tname][d1_branch], hits_time_by_target_branch[tname][a]
                )

    # Paired contrasts vs D1
    contrasts_vs_d1: Dict[str, Any] = {}
    for a in algos:
        if a == d1_branch:
            continue
        va = [diag_by_branch_seed[a][s]["final_true_val"] for s in seeds]
        vb = [diag_by_branch_seed[d1_branch][s]["final_true_val"] for s in seeds]
        c_final = summarize_paired_contrast(va, vb, n_boot=n_boot, boot_seed=boot_seed)
        c_auac = summarize_paired_contrast(
            [diag_by_branch_seed[a][s]["auac"] for s in seeds],
            [diag_by_branch_seed[d1_branch][s]["auac"] for s in seeds],
            n_boot=n_boot,
            boot_seed=boot_seed,
        )
        c_cauac = summarize_paired_contrast(
            [diag_by_branch_seed[a][s]["confirmed_high_auac"] for s in seeds],
            [diag_by_branch_seed[d1_branch][s]["confirmed_high_auac"] for s in seeds],
            n_boot=n_boot,
            boot_seed=boot_seed,
        )
        c_test = None
        if diag_by_branch_seed[a][seeds[0]].get("test_ori_true") is not None:
            c_test = summarize_paired_contrast(
                [diag_by_branch_seed[a][s]["test_ori_true"] for s in seeds],
                [diag_by_branch_seed[d1_branch][s]["test_ori_true"] for s in seeds],
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
        contrasts_vs_d1[a] = {
            "final_true_val": c_final,
            "auac": c_auac,
            "confirmed_high_auac": c_cauac,
            "report_only_test_ori": c_test,
        }

    # 2x2 Holm-Bonferroni family (when branches present)
    def _build_family(pairs: Sequence[Tuple[str, str]], metric_key: str) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for x, y in pairs:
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

    family_interleaved = _build_family(
        [("v5a_struct", "d1"), ("v5b_interleaved", "d1"), ("v5c", "v5b_interleaved"), ("v5c", "v5a_struct")],
        "final_true_val",
    )
    family_2stage = _build_family(
        [("v5a_struct", "d1"), ("v5b_2stage", "d1"), ("v5c", "v5b_2stage"), ("v5c", "v5a_struct")],
        "final_true_val",
    )
    ablation_pairs = _build_family(
        [("v5a_struct", "v5a_raw"), ("v5b_2stage", "random_mf"), ("v5b_interleaved", "v5b_2stage")],
        "final_true_val",
    )

    summary = {
        "task_id": task_id,
        "budget_label": budget_label,
        "budget_epochs_cap": int(budget_epochs_cap),
        "budget_time_cap": time_cap,
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "targets": targets,
        "branches": branch_summaries,
        "speedup_to_target": speedups,
        "speedup_to_target_time": speedups_time if time_cap is not None else None,
        "contrasts_vs_d1": contrasts_vs_d1,
        "family_2x2_interleaved_holm": family_interleaved,
        "family_2x2_2stage_holm": family_2stage,
        "ablation_contrasts": ablation_pairs,
    }
    return summary, all_seed_rows


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_pilot(
    tasks: Sequence[str],
    seeds: Sequence[int],
    budgets: Sequence[Tuple[str, int]],
    algos: Sequence[str],
    out_dir: Path,
    n_boot: int = 2000,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    """Execute Pilot matrix across tasks x budgets x seeds x algos and write exploratory artifacts."""
    from v5.src.algorithms import run_algorithm
    from v5.src.data import load_search_space

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_runs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_summaries: Dict[str, Any] = {}
    all_seed_rows: List[Dict[str, Any]] = []

    for task_id in tasks:
        print("[pilot] loading SearchSpaceData:", task_id, flush=True)
        space = load_search_space(task_id)
        for b_label, mult in budgets:
            cfg = build_algo_config(task_id, e_high=space.e_high, e_low=space.e_low, mult=mult)
            b_cap = int(mult) * int(space.e_high)
            run_dicts: List[Dict[str, Any]] = []
            t_task = time.perf_counter()
            for s in seeds:
                for branch in algos:
                    res = run_algorithm(space, branch, int(s), cfg)
                    rd = _run_result_to_dict(res)
                    if rd["budget_epochs_used"] > rd["budget_epochs_cap"] + 1e-9:
                        raise RuntimeError(
                            "Budget cap violated: %s seed=%d branch=%s used=%s > cap=%s"
                            % (task_id, s, branch, rd["budget_epochs_used"], rd["budget_epochs_cap"])
                        )
                    run_dicts.append(rd)

            jsonl_path = raw_dir / ("%s_%s_runs.jsonl" % (task_id, b_label))
            with open(jsonl_path, "w", encoding="utf-8", newline="\n") as f:
                for rd in run_dicts:
                    f.write(json.dumps(rd, sort_keys=True) + "\n")

            summary, seed_rows = summarize_task_runs(
                task_id=task_id,
                budget_label=b_label,
                budget_epochs_cap=b_cap,
                raw_runs=run_dicts,
                seeds=seeds,
                algos=algos,
                space=space,
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
            key = "%s__%s" % (task_id, b_label)
            all_summaries[key] = summary
            all_seed_rows.extend(seed_rows)
            print(
                "[pilot] finished %s (%d runs in %.1fs)"
                % (key, len(run_dicts), time.perf_counter() - t_task),
                flush=True,
            )

    _write_csv(out_dir / "per_seed_metrics.csv", all_seed_rows)

    full_report = {
        "phase": "exploratory_pilot",
        "confirmatory": False,
        "tasks": list(tasks),
        "algos": list(algos),
        "seeds": list(seeds),
        "budgets": [{"label": lbl, "mult_e_high": m} for lbl, m in budgets],
        "n_boot": int(n_boot),
        "boot_seed": int(boot_seed),
        "total_wall_sec": float(time.perf_counter() - t0),
        "results": all_summaries,
    }
    with open(out_dir / "pilot_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, sort_keys=True)

    manifest = {
        "phase": "exploratory_pilot",
        "confirmatory": False,
        "warning": "EXPLORATORY PILOT ONLY (n=%d seeds) - DO NOT CITE AS CONFIRMATORY" % len(seeds),
        "tasks": list(tasks),
        "algos": list(algos),
        "seeds": list(seeds),
        "budgets": [{"label": lbl, "mult_e_high": m} for lbl, m in budgets],
        "total_wall_sec": full_report["total_wall_sec"],
    }
    with open(out_dir / "pilot_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    return full_report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", default="50001..50020")
    p.add_argument("--budgets", default="base")
    p.add_argument("--algos", default=",".join(DEFAULT_ALGOS))
    p.add_argument("--out", default=str(ROOT / "v5_runs" / "pilot_exploratory"))
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    args = p.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = parse_seeds(args.seeds)
    budgets = parse_budgets(args.budgets)
    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    run_pilot(
        tasks=tasks,
        seeds=seeds,
        budgets=budgets,
        algos=algos,
        out_dir=Path(args.out),
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
    )


if __name__ == "__main__":
    main()
