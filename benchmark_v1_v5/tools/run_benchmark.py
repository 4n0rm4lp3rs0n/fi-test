"""Resumable runner, dry-run previewer, and independent auditor for the V1 -> V5 Unified Benchmark.

Modes:
  --mode dry-run    : Run 2 scratch seeds (888001, 888002) into benchmark_v1_v5_runs/dry_run/ (Gate 1).
                      STRICTLY forbidden from touching any of the 302 locked official seeds.
  --mode official   : Verify seed_manifest.json + V5 preregistration_lock.json (21/21 PASS),
                      then execute/resume the 302 official seeds with atomic per-(task, seed) JSONL checkpoints.
                      Supports `--tasks nb201_cifar100` for running 3 tasks in parallel processes.
  --mode aggregate  : Aggregate completed raw_runs into CSV/JSON summaries + run independent audit
                      (including random bit-exact replay check).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_v1_v5.src.v1_adapter import V1Config
from benchmark_v1_v5.src.v2_adapter import V2Config
from benchmark_v1_v5.src.v3_v4_v5_runners import UNIFIED_BRANCHES, V4Config, run_unified_branch
from benchmark_v1_v5.tools.generate_seeds import DEFAULT_MANIFEST_PATH, verify_seed_manifest
from v5.src.algorithms import AlgorithmConfig
from v5.src.data import load_search_space
from v5.tools.run_confirmatory import verify_preregistration_lock

DEFAULT_CONFIG_PATH = ROOT / "benchmark_v1_v5" / "configs" / "benchmark_config.json"
DEFAULT_OUT_DIR = ROOT / "benchmark_v1_v5_runs"


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(str(tmp), str(path))


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Flatten list fields as JSON strings for clean CSV serialization
    fieldnames = list(rows[0].keys())
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            flat = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, (list, dict)):
                    flat[k] = json.dumps(v)
                else:
                    flat[k] = v
            w.writerow(flat)
    os.replace(str(tmp), str(path))


def _validate_seed_runs(
    runs: Sequence[Dict[str, Any]],
    task_id: str,
    seed: int,
    expected_branches: Sequence[str],
    budget_cap: int,
) -> bool:
    if len(runs) != len(expected_branches):
        return False
    seen = set()
    ref_init: Optional[List[str]] = None
    for rd in runs:
        if str(rd.get("task_id")) != str(task_id) or int(rd.get("seed", -1)) != int(seed):
            return False
        seen.add(str(rd.get("branch")))
        if float(rd.get("budget_epochs_used", budget_cap + 1)) > float(budget_cap) + 1e-9:
            return False
        init_h = list(rd.get("init_hashes", []))
        if not init_h:
            return False
        if ref_init is None:
            ref_init = init_h
        elif init_h != ref_init:
            return False
    return seen == set(expected_branches)


def _build_configs(cfg: Dict[str, Any]) -> Tuple[AlgorithmConfig, V1Config, V2Config, V4Config]:
    algo_cfg = AlgorithmConfig(**cfg["algorithm_config"])
    v1_cfg = V1Config(**cfg["v1_config"])
    v2_cfg = V2Config(**cfg["v2_config"])
    v4_cfg = V4Config(**cfg["v4_config"])
    return algo_cfg, v1_cfg, v2_cfg, v4_cfg


def _run_task_seeds(
    task_id: str,
    seeds: Sequence[int],
    branches: Sequence[str],
    cfg: Dict[str, Any],
    raw_root: Path,
    phase_label: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    algo_cfg, v1_cfg, v2_cfg, v4_cfg = _build_configs(cfg)
    space = load_search_space(task_id, require_train_times=bool(cfg.get("require_train_times", True)))
    b_cap = int(cfg["budget_multiplier"]) * int(space.e_high)

    task_raw_dir = raw_root / task_id
    task_raw_dir.mkdir(parents=True, exist_ok=True)

    task_runs: List[Dict[str, Any]] = []
    resumed = 0
    executed = 0
    t_task = time.perf_counter()
    branch_timings: Dict[str, List[float]] = {b: [] for b in branches}

    for idx_s, s in enumerate(seeds, start=1):
        seed_file = task_raw_dir / ("seed_%d.jsonl" % int(s))
        loaded: Optional[List[Dict[str, Any]]] = None
        if seed_file.exists():
            with open(seed_file, "r", encoding="utf-8") as f:
                cand_runs = [json.loads(line) for line in f if line.strip()]
            if _validate_seed_runs(cand_runs, task_id, int(s), branches, b_cap):
                loaded = cand_runs
                resumed += 1

        if loaded is None:
            fresh: List[Dict[str, Any]] = []
            for b in branches:
                res = run_unified_branch(
                    space=space,
                    branch=b,
                    seed=int(s),
                    algo_cfg=algo_cfg,
                    v1_cfg=v1_cfg,
                    v2_cfg=v2_cfg,
                    v4_cfg=v4_cfg,
                )
                rd = res.to_dict()
                fresh.append(rd)
                branch_timings[b].append(float(rd["cpu_search_sec"]))
            if not _validate_seed_runs(fresh, task_id, int(s), branches, b_cap):
                raise RuntimeError("Integrity check failed on seed %d (%s)" % (int(s), task_id))
            tmp_seed = seed_file.with_name(seed_file.name + ".tmp")
            with open(tmp_seed, "w", encoding="utf-8", newline="\n") as f:
                for rd in fresh:
                    f.write(json.dumps(rd, sort_keys=True) + "\n")
            os.replace(str(tmp_seed), str(seed_file))
            loaded = fresh
            executed += 1

        task_runs.extend(loaded)
        if idx_s == 1 or idx_s % 25 == 0 or idx_s == len(seeds):
            elapsed = time.perf_counter() - t_task
            print(
                "[%s][%s] %d/%d seeds (exec=%d, resume=%d, elapsed=%.1fs)"
                % (phase_label, task_id, idx_s, len(seeds), executed, resumed, elapsed),
                flush=True,
            )

    timing_info = {
        "task_id": task_id,
        "n_seeds": len(seeds),
        "executed": executed,
        "resumed": resumed,
        "wall_sec": float(time.perf_counter() - t_task),
        "mean_cpu_sec_by_branch": {
            b: (float(sum(v) / len(v)) if v else None) for b, v in branch_timings.items()
        },
    }
    return task_runs, timing_info


def aggregate_and_audit(
    cfg: Dict[str, Any],
    out_dir: Path,
    seed_external: int,
    seed_internal_single: int,
    seeds_internal_multi: Sequence[int],
    is_dry_run: bool,
    n_replay_samples: int = 6,
) -> Dict[str, Any]:
    """Aggregate raw checkpoints into CSV/JSON and execute independent integrity + replay audit."""
    from benchmark_v1_v5.src.unified_stats import (
        METRIC_GLOSSARY,
        create_posthoc_cache,
        summarize_single_seed_runs,
        summarize_unified_300,
    )

    tasks = list(cfg["tasks"])
    ext_tasks = list(cfg["external_tasks"])
    branches = list(cfg["branches"])
    raw_root = out_dir / "raw_runs"
    algo_cfg, v1_cfg, v2_cfg, v4_cfg = _build_configs(cfg)

    posthoc_cache = create_posthoc_cache()
    nb201_cross = posthoc_cache["nb201_cross_map"]
    nb101_trials = posthoc_cache["nb101_test_trials"]
    n_boot = 500 if is_dry_run else int(cfg.get("n_boot", 20000))
    boot_seed = int(cfg.get("boot_seed", 0))

    single_external: Dict[str, Any] = {}
    single_internal: Dict[str, Any] = {}
    multi_summaries: Dict[str, Any] = {}
    all_seed_rows: List[Dict[str, Any]] = []

    audit_checks: Dict[str, Any] = {
        "is_dry_run": bool(is_dry_run),
        "budget_violations": 0,
        "init_hash_mismatches": 0,
        "missing_runs": 0,
        "total_runs_audited": 0,
        "replay_checks": [],
        "v5_preregistration_lock": verify_preregistration_lock(),
    }

    replay_candidates: List[Tuple[str, int, str, Dict[str, Any]]] = []

    for task_id in tasks:
        space = load_search_space(task_id, require_train_times=bool(cfg.get("require_train_times", True)))
        b_cap = int(cfg["budget_multiplier"]) * int(space.e_high)
        task_raw_dir = raw_root / task_id

        needed_seeds: List[int] = list(seeds_internal_multi)
        if seed_internal_single not in needed_seeds:
            needed_seeds.append(seed_internal_single)
        if task_id in ext_tasks and seed_external not in needed_seeds:
            needed_seeds.append(seed_external)

        runs_by_seed: Dict[int, List[Dict[str, Any]]] = {}
        for s in needed_seeds:
            sf = task_raw_dir / ("seed_%d.jsonl" % int(s))
            if not sf.exists():
                audit_checks["missing_runs"] += len(branches)
                raise FileNotFoundError("Missing checkpoint: %s" % sf)
            with open(sf, "r", encoding="utf-8") as f:
                s_runs = [json.loads(line) for line in f if line.strip()]
            if not _validate_seed_runs(s_runs, task_id, int(s), branches, b_cap):
                audit_checks["budget_violations"] += 1
                raise RuntimeError("Validation failed on %s" % sf)
            ref_init = s_runs[0]["init_hashes"]
            for rd in s_runs:
                audit_checks["total_runs_audited"] += 1
                if rd["init_hashes"] != ref_init:
                    audit_checks["init_hash_mismatches"] += 1
                if float(rd["budget_epochs_used"]) > float(b_cap) + 1e-9:
                    audit_checks["budget_violations"] += 1
                replay_candidates.append((task_id, int(s), str(rd["branch"]), rd))
            runs_by_seed[int(s)] = s_runs

        if task_id in ext_tasks:
            single_external[task_id] = summarize_single_seed_runs(
                task_id=task_id,
                seed=seed_external,
                raw_runs=runs_by_seed[int(seed_external)],
                branches=branches,
                space=space,
                budget_epochs_cap=b_cap,
                nb201_cross_map=nb201_cross,
                nb101_test_trials=nb101_trials,
            )

        single_internal[task_id] = summarize_single_seed_runs(
            task_id=task_id,
            seed=seed_internal_single,
            raw_runs=runs_by_seed[int(seed_internal_single)],
            branches=branches,
            space=space,
            budget_epochs_cap=b_cap,
            nb201_cross_map=nb201_cross,
            nb101_test_trials=nb101_trials,
        )

        multi_raw = [rd for s in seeds_internal_multi for rd in runs_by_seed[int(s)]]
        task_sum, task_rows = summarize_unified_300(
            task_id=task_id,
            budget_epochs_cap=b_cap,
            raw_runs=multi_raw,
            seeds=seeds_internal_multi,
            branches=branches,
            space=space,
            locked_targets_d1=cfg.get("locked_targets", {}).get(task_id),
            family_1_pairs=cfg.get("family_1_vs_vanilla"),
            family_2_pairs=cfg.get("family_2_progression"),
            n_boot=n_boot,
            boot_seed=boot_seed,
            nb201_cross_map=nb201_cross,
            nb101_test_trials=nb101_trials,
        )
        multi_summaries[task_id] = task_sum
        all_seed_rows.extend(task_rows)

    # Bit-exact replay audit across random sample covering all branches & tasks
    audit_rng = random.Random(20261225)
    sample_n = min(int(n_replay_samples), len(replay_candidates))
    chosen_replays = audit_rng.sample(replay_candidates, sample_n)
    space_cache: Dict[str, Any] = {}
    all_replays_exact = True
    for task_id, s, b, orig_rd in chosen_replays:
        if task_id not in space_cache:
            space_cache[task_id] = load_search_space(task_id, require_train_times=True)
        rep = run_unified_branch(
            space=space_cache[task_id],
            branch=b,
            seed=s,
            algo_cfg=algo_cfg,
            v1_cfg=v1_cfg,
            v2_cfg=v2_cfg,
            v4_cfg=v4_cfg,
        ).to_dict()
        orig_trace = [(e["step"], e["hash"], e["fidelity"], e["cum_epochs"], e["val_obs"]) for e in orig_rd["events"]]
        rep_trace = [(e["step"], e["hash"], e["fidelity"], e["cum_epochs"], e["val_obs"]) for e in rep["events"]]
        exact = (
            orig_rd["selected_hash"] == rep["selected_hash"]
            and orig_rd["init_hashes"] == rep["init_hashes"]
            and orig_rd["budget_epochs_used"] == rep["budget_epochs_used"]
            and orig_trace == rep_trace
        )
        if not exact:
            all_replays_exact = False
        audit_checks["replay_checks"].append(
            {"task_id": task_id, "seed": s, "branch": b, "bit_exact": exact}
        )

    audit_checks["all_replays_bit_exact"] = all_replays_exact
    audit_checks["status"] = (
        "PASS"
        if (
            audit_checks["budget_violations"] == 0
            and audit_checks["init_hash_mismatches"] == 0
            and audit_checks["missing_runs"] == 0
            and all_replays_exact
        )
        else "FAIL"
    )

    single_summary_obj = {
        "is_dry_run": bool(is_dry_run),
        "seed_external": int(seed_external),
        "seed_internal_single": int(seed_internal_single),
        "external": single_external,
        "internal_single": single_internal,
        "metric_glossary": METRIC_GLOSSARY,
    }
    multi_summary_obj = {
        "is_dry_run": bool(is_dry_run),
        "n_seeds": len(seeds_internal_multi),
        "seeds": [int(x) for x in seeds_internal_multi],
        "branches": branches,
        "branch_display_names": cfg.get("branch_display_names", {}),
        "n_boot": n_boot,
        "boot_seed": boot_seed,
        "results": multi_summaries,
        "metric_glossary": METRIC_GLOSSARY,
    }

    _write_csv(out_dir / "per_seed_metrics.csv", all_seed_rows)
    _atomic_write_json(out_dir / "single_seed_summary.json", single_summary_obj)
    _atomic_write_json(out_dir / "benchmark_300_summary.json", multi_summary_obj)
    _atomic_write_json(out_dir / "audit_report.json", audit_checks)

    return {
        "single": single_summary_obj,
        "multi": multi_summary_obj,
        "audit": audit_checks,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("dry-run", "official", "aggregate"), required=True)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    p.add_argument("--out", default=None)
    p.add_argument("--tasks", default=None, help="Comma-separated subset of tasks for parallel runs")
    p.add_argument("--dry-run-agg", action="store_true", help="Aggregate dry-run outputs instead of official")
    p.add_argument("--replay-samples", type=int, default=6)
    p.add_argument("--slice-start", type=int, default=None, help="Optional start index into task_seeds for parallel sharding")
    p.add_argument("--slice-end", type=int, default=None, help="Optional end index (exclusive) into task_seeds for parallel sharding")
    args = p.parse_args()

    cfg = _load_json(Path(args.config))
    manifest_info = verify_seed_manifest(Path(args.manifest))
    manifest = _load_json(Path(args.manifest))
    v5_lock = verify_preregistration_lock()
    print("[guard] V5 lock:", v5_lock["status"], "checked=", v5_lock["checked_files"], flush=True)
    print("[guard] Seed manifest:", manifest_info["status"], "sha256=", manifest_info["seeds_sha256"][:16], flush=True)

    tasks_all = list(cfg["tasks"])
    tasks_sel = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else tasks_all
    branches = list(cfg["branches"])

    if args.mode == "dry-run":
        out_dir = Path(args.out) if args.out else (DEFAULT_OUT_DIR / "dry_run")
        dry_seeds = [int(x) for x in cfg["dry_run_seeds"]]
        official_set = {int(manifest["seed_external"]), int(manifest["seed_internal_single"])} | set(
            int(x) for x in manifest["seeds_internal_300"]
        )
        if set(dry_seeds) & official_set:
            raise RuntimeError("FORBIDDEN: dry-run seeds overlap official 302 seeds")

        timings = {}
        t0 = time.perf_counter()
        for tid in tasks_sel:
            _, t_info = _run_task_seeds(tid, dry_seeds, branches, cfg, out_dir / "raw_runs", "dry-run")
            timings[tid] = t_info
        _atomic_write_json(out_dir / "dry_run_timings.json", {"total_wall_sec": time.perf_counter() - t0, "tasks": timings})

        if set(tasks_sel) == set(tasks_all):
            agg = aggregate_and_audit(
                cfg=cfg,
                out_dir=out_dir,
                seed_external=dry_seeds[0],
                seed_internal_single=dry_seeds[1],
                seeds_internal_multi=dry_seeds,
                is_dry_run=True,
                n_replay_samples=args.replay_samples,
            )
            print("[dry-run] AUDIT:", agg["audit"]["status"], "runs=", agg["audit"]["total_runs_audited"], flush=True)
        return

    if args.mode == "official":
        out_dir = Path(args.out) if args.out else DEFAULT_OUT_DIR
        seed_ext = int(manifest["seed_external"])
        seed_int1 = int(manifest["seed_internal_single"])
        seeds_300 = [int(x) for x in manifest["seeds_internal_300"]]
        ext_tasks = set(cfg["external_tasks"])

        for tid in tasks_sel:
            task_seeds: List[int] = []
            if tid in ext_tasks:
                task_seeds.append(seed_ext)
            task_seeds.append(seed_int1)
            task_seeds.extend(seeds_300)
            if args.slice_start is not None or args.slice_end is not None:
                task_seeds = task_seeds[args.slice_start : args.slice_end]
            _run_task_seeds(tid, task_seeds, branches, cfg, out_dir / "raw_runs", "official")
        return

    if args.mode == "aggregate":
        if args.dry_run_agg:
            out_dir = Path(args.out) if args.out else (DEFAULT_OUT_DIR / "dry_run")
            dry_seeds = [int(x) for x in cfg["dry_run_seeds"]]
            agg = aggregate_and_audit(
                cfg=cfg,
                out_dir=out_dir,
                seed_external=dry_seeds[0],
                seed_internal_single=dry_seeds[1],
                seeds_internal_multi=dry_seeds,
                is_dry_run=True,
                n_replay_samples=args.replay_samples,
            )
        else:
            out_dir = Path(args.out) if args.out else DEFAULT_OUT_DIR
            agg = aggregate_and_audit(
                cfg=cfg,
                out_dir=out_dir,
                seed_external=int(manifest["seed_external"]),
                seed_internal_single=int(manifest["seed_internal_single"]),
                seeds_internal_multi=[int(x) for x in manifest["seeds_internal_300"]],
                is_dry_run=False,
                n_replay_samples=args.replay_samples,
            )
        print("[aggregate] AUDIT:", agg["audit"]["status"], "runs=", agg["audit"]["total_runs_audited"], flush=True)


if __name__ == "__main__":
    main()
