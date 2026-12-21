"""Resumable Confirmatory runner & Preregistration Lock verifier for V5.

Enforces preregistration SHA-256 verification before any confirmatory seed runs,
strict seed disjointness from Pilot (50001..50020), require_train_times=True on
all tasks, atomic per-(task_id, seed) JSONL checkpoints for resume, and strictly
post-search attachment of report-only test labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v5.src.stats import summarize_experiment_runs

DEFAULT_CONFIG_PATH = ROOT / "v5" / "configs" / "confirmatory_v5.json"
DEFAULT_LOCK_PATH = ROOT / "v5" / "configs" / "preregistration_lock.json"
DEFAULT_OUT_DIR = ROOT / "v5_runs" / "confirmatory"

LOCKED_CODE_AND_CONFIG_FILES: Tuple[str, ...] = (
    "v5/configs/confirmatory_v5.json",
    "v5/src/data.py",
    "v5/src/features_v5.py",
    "v5/src/budget.py",
    "v5/src/operators.py",
    "v5/src/surrogate.py",
    "v5/src/algorithms.py",
    "v5/src/stats.py",
    "v5/tools/extract_nb201_train_times.py",
    "v5/tools/run_confirmatory.py",
)

LOCKED_DATA_AND_CACHE_FILES: Tuple[str, ...] = (
    "v5_runs/cache/nb201_train_times.npz",
    "v5_runs/cache/nb101_train_times.npz",
    "v5_runs/cache/nb101_report_only_test.npz",
    "v5_runs/pilot_exploratory/pilot_summary.json",
    "eda_results/nb201_full_accuracy_by_arch.csv",
    "v4_runs/gate01/nb201_cifar100_12/features.npz",
    "v4_runs/gate01/nb201_cifar100_200/features.npz",
    "v4_runs/gate01/nb201_imagenet16_120_12/features.npz",
    "v4_runs/gate01/nb201_imagenet16_120_200/features.npz",
    "v4_runs/gate01/nb101_cifar10_36/features.npz",
    "v4_runs/gate01/nb101_cifar10_108/features.npz",
)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def seeds_from_config(cfg: Dict[str, Any]) -> List[int]:
    sr = cfg["seed_range"]
    seeds = list(range(int(sr["start"]), int(sr["end"]) + 1))
    if len(seeds) != int(sr["count"]):
        raise ValueError("seed_range count mismatch in config")
    return seeds


def pilot_seeds_from_config(cfg: Dict[str, Any]) -> List[int]:
    sr = cfg.get("pilot_seed_range", {"start": 50001, "end": 50020})
    return list(range(int(sr["start"]), int(sr["end"]) + 1))


def build_preregistration_lock(
    config_path: Path = DEFAULT_CONFIG_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    root_dir: Path = ROOT,
) -> Dict[str, Any]:
    """Compute and write preregistration_lock.json for all code, config, and data artifacts."""
    cfg = load_json(config_path)
    code_hashes: Dict[str, str] = {}
    for rel in LOCKED_CODE_AND_CONFIG_FILES:
        p = root_dir / rel
        if not p.exists():
            raise FileNotFoundError("Missing file to lock: %s" % p)
        code_hashes[rel] = compute_file_sha256(p)

    data_hashes: Dict[str, str] = {}
    for rel in LOCKED_DATA_AND_CACHE_FILES:
        p = root_dir / rel
        if not p.exists():
            raise FileNotFoundError("Missing data/cache file to lock: %s" % p)
        data_hashes[rel] = compute_file_sha256(p)

    import platform
    import subprocess
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn

    try:
        import tensorflow as tf
        tf_ver = str(tf.__version__)
    except Exception:
        tf_ver = "unavailable"
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root_dir), stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        git_head = "unknown"

    sr = cfg["seed_range"]
    lock_obj = {
        "schema_version": "1.0",
        "phase": "confirmatory_preregistration_lock",
        "confirmatory": True,
        "git_head": git_head,
        "environment": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scipy": str(scipy.__version__),
            "sklearn": str(sklearn.__version__),
            "tensorflow": tf_ver,
        },
        "config_path": str(config_path.relative_to(root_dir)).replace("\\", "/"),
        "tasks": list(cfg["tasks"]),
        "algos": list(cfg["algos"]),
        "seed_range": dict(sr),
        "budget_multiplier": int(cfg["budget_multiplier"]),
        "code_and_config_sha256": code_hashes,
        "data_and_cache_sha256": data_hashes,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock_path.with_name(lock_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(lock_obj, f, indent=2, sort_keys=True)
    os.replace(str(tmp), str(lock_path))
    return lock_obj


def verify_preregistration_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    root_dir: Path = ROOT,
) -> Dict[str, Any]:
    """Verify every locked SHA-256 against disk; raises RuntimeError on any mismatch."""
    if not lock_path.exists():
        raise RuntimeError("Preregistration lock file missing: %s" % lock_path)
    lock_obj = load_json(lock_path)
    mismatches: List[str] = []
    checked = 0
    for section in ("code_and_config_sha256", "data_and_cache_sha256"):
        entries = lock_obj.get(section, {})
        for rel, expected_sha in entries.items():
            p = root_dir / rel
            if not p.exists():
                mismatches.append("%s (MISSING)" % rel)
                continue
            actual_sha = compute_file_sha256(p)
            checked += 1
            if actual_sha != expected_sha:
                mismatches.append("%s (expected=%s, actual=%s)" % (rel, expected_sha[:12], actual_sha[:12]))
    if mismatches:
        raise RuntimeError("Preregistration lock verification FAILED:\n  " + "\n  ".join(mismatches))
    return {"status": "PASS", "checked_files": checked, "lock_sha256": compute_file_sha256(lock_path)}


def build_algo_config_from_dict(cfg_dict: Dict[str, Any]) -> Any:
    """Instantiate AlgorithmConfig from frozen JSON dictionary."""
    from v5.src.algorithms import AlgorithmConfig

    return AlgorithmConfig(**cfg_dict)


def _run_result_to_dict(res: Any) -> Dict[str, Any]:
    if isinstance(res, dict):
        return dict(res)
    return res.to_dict()


def _validate_seed_runs(
    runs: Sequence[Dict[str, Any]],
    task_id: str,
    seed: int,
    expected_algos: Sequence[str],
    budget_cap: int,
) -> bool:
    """Check whether a cached seed JSONL has all expected branches, valid budgets, and shared init_hashes."""
    if len(runs) != len(expected_algos):
        return False
    seen_branches = set()
    ref_init: Optional[List[str]] = None
    for rd in runs:
        if str(rd.get("task_id")) != str(task_id) or int(rd.get("seed", -1)) != int(seed):
            return False
        b = str(rd.get("branch"))
        seen_branches.add(b)
        if float(rd.get("budget_epochs_used", budget_cap + 1)) > float(budget_cap) + 1e-9:
            return False
        init_h = list(rd.get("init_hashes", []))
        if not init_h:
            return False
        if ref_init is None:
            ref_init = init_h
        elif init_h != ref_init:
            return False
    return seen_branches == set(expected_algos)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(str(tmp), str(path))


def _parse_seeds_arg(spec: str) -> List[int]:
    spec = spec.strip()
    if ".." in spec:
        a, b = spec.split("..")
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def run_confirmatory(
    config_path: Path = DEFAULT_CONFIG_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    tasks_override: Optional[Sequence[str]] = None,
    seeds_override: Optional[Sequence[int]] = None,
    algos_override: Optional[Sequence[str]] = None,
    allow_unlocked_smoke: bool = False,
    require_train_times: bool = True,
    root_dir: Path = ROOT,
) -> Dict[str, Any]:
    """Execute or resume V5 Confirmatory (or isolated scratch smoke test)."""
    cfg = load_json(config_path)
    conf_seeds = set(seeds_from_config(cfg))
    pilot_seeds = set(pilot_seeds_from_config(cfg))

    if allow_unlocked_smoke:
        out_resolved = out_dir.resolve()
        default_resolved = DEFAULT_OUT_DIR.resolve()
        if out_resolved == default_resolved or str(out_resolved).startswith(str(default_resolved)):
            raise ValueError("Unlocked smoke tests cannot write into v5_runs/confirmatory")
        tasks = list(tasks_override) if tasks_override is not None else list(cfg["tasks"])
        seeds = list(seeds_override) if seeds_override is not None else [99001, 99002]
        algos = list(algos_override) if algos_override is not None else list(cfg["algos"])
        if set(seeds) & conf_seeds:
            raise ValueError("FORBIDDEN: smoke test cannot touch confirmatory seeds 20265001..20265180")
        if set(seeds) & pilot_seeds:
            raise ValueError("FORBIDDEN: smoke test cannot overlap pilot seeds 50001..50020")
        lock_info = {"status": "UNLOCKED_SMOKE", "lock_sha256": None}
        phase_label = "smoke_test_unlocked"
        is_confirmatory = False
    else:
        if seeds_override is not None or algos_override is not None:
            raise ValueError("Cannot override seeds or algos in locked confirmatory mode")
        lock_info = verify_preregistration_lock(lock_path=lock_path, root_dir=root_dir)
        tasks = list(tasks_override) if tasks_override is not None else list(cfg["tasks"])
        seeds = seeds_from_config(cfg)
        algos = list(cfg["algos"])
        if set(seeds) & pilot_seeds:
            raise ValueError("Confirmatory seeds overlap Pilot seeds 50001..50020")
        phase_label = str(cfg.get("phase", "confirmatory"))
        is_confirmatory = True

    from v5.src.algorithms import run_algorithm
    from v5.src.data import load_search_space

    algo_cfg = build_algo_config_from_dict(cfg["algorithm_config"])
    mult = int(cfg["budget_multiplier"])
    n_boot = int(cfg.get("n_boot", 20000)) if is_confirmatory else min(200, int(cfg.get("n_boot", 20000)))
    boot_seed = int(cfg.get("boot_seed", 0))

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_root = out_dir / "raw_runs"
    raw_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_summaries: Dict[str, Any] = {}
    all_seed_rows: List[Dict[str, Any]] = []
    resumed_seed_count = 0
    executed_seed_count = 0

    for task_id in tasks:
        print("[%s] loading SearchSpaceData: %s (require_train_times=%s)" % (phase_label, task_id, require_train_times), flush=True)
        space = load_search_space(task_id, require_train_times=require_train_times)
        b_cap = mult * int(space.e_high)
        expected_cap = cfg.get("budget_epochs_by_task", {}).get(task_id)
        if expected_cap is not None and int(expected_cap) != b_cap:
            raise ValueError("Budget mismatch for %s: %d vs %d" % (task_id, b_cap, int(expected_cap)))

        task_raw_dir = raw_root / task_id
        task_raw_dir.mkdir(parents=True, exist_ok=True)
        task_runs: List[Dict[str, Any]] = []
        t_task = time.perf_counter()

        for s in seeds:
            seed_file = task_raw_dir / ("seed_%d.jsonl" % int(s))
            loaded_runs: Optional[List[Dict[str, Any]]] = None
            if seed_file.exists():
                with open(seed_file, "r", encoding="utf-8") as f:
                    cand_runs = [json.loads(line) for line in f if line.strip()]
                if _validate_seed_runs(cand_runs, task_id=task_id, seed=int(s), expected_algos=algos, budget_cap=b_cap):
                    loaded_runs = cand_runs
                    resumed_seed_count += 1

            if loaded_runs is None:
                fresh_runs: List[Dict[str, Any]] = []
                for branch in algos:
                    res = run_algorithm(space, branch, int(s), algo_cfg)
                    rd = _run_result_to_dict(res)
                    fresh_runs.append(rd)
                if not _validate_seed_runs(fresh_runs, task_id=task_id, seed=int(s), expected_algos=algos, budget_cap=b_cap):
                    raise RuntimeError("Integrity check failed on fresh seed %d (%s)" % (int(s), task_id))
                tmp_seed = seed_file.with_name(seed_file.name + ".tmp")
                with open(tmp_seed, "w", encoding="utf-8", newline="\n") as f:
                    for rd in fresh_runs:
                        f.write(json.dumps(rd, sort_keys=True) + "\n")
                os.replace(str(tmp_seed), str(seed_file))
                loaded_runs = fresh_runs
                executed_seed_count += 1

            task_runs.extend(loaded_runs)

        locked_t = cfg.get("locked_targets", {}).get(task_id)
        summary, seed_rows = summarize_experiment_runs(
            task_id=task_id,
            budget_label="conf_%dx" % mult,
            budget_epochs_cap=b_cap,
            raw_runs=task_runs,
            seeds=seeds,
            algos=algos,
            space=space,
            locked_targets=locked_t,
            primary_family_pairs=cfg.get("primary_family_2x2"),
            mechanism_family_pairs=cfg.get("mechanism_family_decomp"),
            n_boot=n_boot,
            boot_seed=boot_seed,
        )
        all_summaries[task_id] = summary
        all_seed_rows.extend(seed_rows)
        print(
            "[%s] finished %s (%d seeds in %.1fs)" % (phase_label, task_id, len(seeds), time.perf_counter() - t_task),
            flush=True,
        )

    _write_csv(out_dir / "per_seed_metrics.csv", all_seed_rows)

    full_report = {
        "phase": phase_label,
        "confirmatory": is_confirmatory,
        "lock_info": lock_info,
        "config_sha256": compute_file_sha256(config_path),
        "tasks": tasks,
        "algos": algos,
        "seeds": seeds,
        "budget_multiplier": mult,
        "n_boot": n_boot,
        "boot_seed": boot_seed,
        "resumed_seed_cells": resumed_seed_count,
        "executed_seed_cells": executed_seed_count,
        "total_wall_sec": float(time.perf_counter() - t0),
        "results": all_summaries,
    }
    tmp_sum = out_dir / "confirmatory_summary.json.tmp"
    with open(tmp_sum, "w", encoding="utf-8", newline="\n") as f:
        json.dump(full_report, f, indent=2, sort_keys=True)
    os.replace(str(tmp_sum), str(out_dir / "confirmatory_summary.json"))

    manifest = {
        "phase": phase_label,
        "confirmatory": is_confirmatory,
        "lock_info": lock_info,
        "config_sha256": full_report["config_sha256"],
        "tasks": tasks,
        "algos": algos,
        "n_seeds": len(seeds),
        "seed_min": min(seeds),
        "seed_max": max(seeds),
        "resumed_seed_cells": resumed_seed_count,
        "executed_seed_cells": executed_seed_count,
        "total_wall_sec": full_report["total_wall_sec"],
    }
    tmp_man = out_dir / "confirmatory_manifest.json.tmp"
    with open(tmp_man, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(str(tmp_man), str(out_dir / "confirmatory_manifest.json"))

    return full_report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--lock", default=str(DEFAULT_LOCK_PATH))
    p.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--tasks", default=None)
    p.add_argument("--seeds", default=None)
    p.add_argument("--algos", default=None)
    p.add_argument("--verify-lock-only", action="store_true")
    p.add_argument("--generate-lock", action="store_true")
    p.add_argument("--allow-unlocked-smoke", action="store_true")
    p.add_argument("--no-require-train-times", action="store_true")
    args = p.parse_args()

    cfg_path = Path(args.config)
    lock_path = Path(args.lock)

    if args.generate_lock:
        obj = build_preregistration_lock(config_path=cfg_path, lock_path=lock_path)
        print("GENERATED LOCK:", lock_path, "files=", len(obj["code_and_config_sha256"]) + len(obj["data_and_cache_sha256"]))
        return

    if args.verify_lock_only:
        info = verify_preregistration_lock(lock_path=lock_path)
        print("LOCK VERIFY:", json.dumps(info, sort_keys=True))
        return

    tasks_ov = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    seeds_ov = _parse_seeds_arg(args.seeds) if args.seeds else None
    algos_ov = [a.strip() for a in args.algos.split(",") if a.strip()] if args.algos else None

    run_confirmatory(
        config_path=cfg_path,
        lock_path=lock_path,
        out_dir=Path(args.out),
        tasks_override=tasks_ov,
        seeds_override=seeds_ov,
        algos_override=algos_ov,
        allow_unlocked_smoke=bool(args.allow_unlocked_smoke),
        require_train_times=not bool(args.no_require_train_times),
    )


if __name__ == "__main__":
    main()
