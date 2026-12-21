"""Checkpointed opcode-level streaming extractor for NAS-Bench-201 train_times.

Reads datas/NAS-Bench-201-v1_1-096897.pth using pickletools.genops only.
Extracts per-trial summed train_times for cifar100 and ImageNet16-120 at
budgets hp=12 (12 epochs) and hp=200 (200 epochs), verifying trial-column
order and values against x-valid in features.npz target_trials.
"""
import argparse
import ctypes
import ctypes.wintypes
import hashlib
import json
import os
import pickle
import pickletools
import time
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PTH = ROOT / "datas" / "NAS-Bench-201-v1_1-096897.pth"
DEFAULT_GATE01 = ROOT / "v4_runs" / "gate01"
DEFAULT_CACHE_DIR = ROOT / "v5_runs" / "cache"

ALL_DATASETS = ("cifar10", "cifar10-valid", "cifar100", "ImageNet16-120")
TARGET_DATASETS = ("cifar100", "ImageNet16-120")
KEEP_STRINGS = {
    "arch2infos",
    "full",
    "less",
    "arch_str",
    "all_results",
    "dataset_seed",
    "clear_net_done",
    "cifar10",
    "cifar10-valid",
    "cifar100",
    "ImageNet16-120",
    "train_times",
    "eval_acc1es",
    "eval_losses",
    "eval_times",
    "train_acc1es",
    "train_losses",
    "seed",
    "x-valid@11",
    "x-valid@199",
}


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_rss_mb() -> float:
    """Return process PeakWorkingSetSize in MiB on Windows (or 0.0 if unavailable)."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / 1048576.0
    except Exception:
        pass
    return 0.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_reference_meta(gate01_dir: Path) -> Tuple[np.ndarray, Dict[str, int], Dict[Tuple[str, str], np.ndarray]]:
    ref_specs = {
        ("cifar100", "12"): gate01_dir / "nb201_cifar100_12" / "features.npz",
        ("cifar100", "200"): gate01_dir / "nb201_cifar100_200" / "features.npz",
        ("ImageNet16-120", "12"): gate01_dir / "nb201_imagenet16_120_12" / "features.npz",
        ("ImageNet16-120", "200"): gate01_dir / "nb201_imagenet16_120_200" / "features.npz",
    }
    hashes_ref = None
    ref_trials = {}
    for key, path in ref_specs.items():
        with np.load(str(path), allow_pickle=False) as z:
            h = np.array(z["hashes"])
            t = np.array(z["target_trials"], dtype=np.float32)
        if hashes_ref is None:
            hashes_ref = h
        elif not np.array_equal(hashes_ref, h):
            raise ValueError("Reference hashes misaligned at %s" % (key,))
        ref_trials[key] = t
    arch_to_idx = {str(h): i for i, h in enumerate(hashes_ref.tolist())}
    return hashes_ref, arch_to_idx, ref_trials


def _initial_state(source_size: int) -> dict:
    return {
        "offset": 0,
        "memo": {},
        "prev": None,
        "prev2": None,
        "in_data": False,
        "in_all_results": False,
        "cur_arch": None,
        "cur_hp": None,
        "cur_ds": None,
        "cur_seed": None,
        "cur_section": None,
        "pending_epoch": None,
        "pending_valid": False,
        "seen_archs": [],
        "records": {},
        "source_size": int(source_size),
    }


def _save_checkpoint(ckpt_path: Path, state: dict) -> None:
    os.makedirs(str(ckpt_path.parent), exist_ok=True)
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
    with tmp.open("wb") as g:
        pickle.dump(state, g, protocol=4)
    os.replace(str(tmp), str(ckpt_path))


def extract_nb201_train_times(
    pth_path: Path = DEFAULT_PTH,
    gate01_dir: Path = DEFAULT_GATE01,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_archs: Optional[int] = None,
    ckpt_bytes: int = 750_000_000,
    ckpt_seconds: float = 120.0,
) -> dict:
    """Stream NB201 .pth opcodes, verify x-valid alignment, and write search-safe cache."""
    hashes_ref, arch_to_idx, ref_trials = _load_reference_meta(gate01_dir)
    canonical = set(arch_to_idx.keys())
    if len(canonical) != 15625:
        raise AssertionError("Expected 15625 canonical NB201 architectures, got %d" % len(canonical))

    src_size = pth_path.stat().st_size
    ckpt_path = cache_dir / "nb201_train_times_checkpoint.pkl"
    use_ckpt = max_archs is None and ckpt_path.exists()
    if use_ckpt:
        with ckpt_path.open("rb") as f:
            state = pickle.load(f)
        if state.get("source_size") != src_size:
            raise ValueError("Source .pth size changed since checkpoint")
        print(
            "RESUME from %.3f GB (%d archs)" % (state["offset"] / 1e9, len(state["seen_archs"])),
            flush=True,
        )
    else:
        state = _initial_state(src_size)

    memo = state["memo"]
    prev = state["prev"]
    prev2 = state["prev2"]
    in_data = state["in_data"]
    in_all_results = state["in_all_results"]
    cur_arch = state["cur_arch"]
    cur_hp = state["cur_hp"]
    cur_ds = state["cur_ds"]
    cur_seed = state["cur_seed"]
    cur_section = state["cur_section"]
    pending_epoch = state["pending_epoch"]
    pending_valid = state["pending_valid"]
    seen_archs_list = state["seen_archs"]
    seen_archs_set = set(seen_archs_list)
    records = state["records"]

    t_start = time.monotonic()
    last_ckpt_time = t_start
    last_ckpt_pos = int(state["offset"])

    with pth_path.open("rb") as f:
        if state["offset"] == 0:
            for _ in range(3):
                pickle.load(f)
        else:
            f.seek(int(state["offset"]))

        for op_idx, (op, arg, pos) in enumerate(pickletools.genops(f)):
            name = op.name
            sem = None
            is_keep_val = False

            if name in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE"):
                if isinstance(arg, str) and len(arg) < 200 and (arg in KEEP_STRINGS or arg in canonical):
                    sem = arg
                    is_keep_val = True
            elif name in ("BINGET", "LONG_BINGET", "GET"):
                sem = memo.get(arg)
                if sem is not None:
                    is_keep_val = True
            elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
                if prev is not None:
                    memo[arg] = prev
                continue

            if not in_data:
                if sem == "arch2infos":
                    in_data = True
                prev2 = prev
                prev = sem if is_keep_val else None
                continue

            cur_tok = sem
            if cur_tok is None and name in ("BININT1", "BININT2", "BININT"):
                cur_tok = int(arg)

            if sem is not None:
                if sem in ("full", "less"):
                    cur_hp = "200" if sem == "full" else "12"
                    cur_ds = None
                    cur_seed = None
                    cur_section = None
                    in_all_results = False
                elif sem == "arch_str":
                    cur_section = "arch_str"
                elif cur_section == "arch_str" and sem in canonical:
                    if max_archs is not None and sem not in seen_archs_set and len(seen_archs_set) >= int(max_archs):
                        break
                    cur_arch = sem
                    if sem not in seen_archs_set:
                        seen_archs_set.add(sem)
                        seen_archs_list.append(sem)
                    cur_section = None
                elif sem == "all_results":
                    in_all_results = True
                    cur_section = None
                    pending_epoch = None
                    pending_valid = False
                elif sem == "dataset_seed":
                    in_all_results = False
                    cur_ds = None
                    cur_seed = None
                    cur_section = None
                elif sem in ("train_times", "eval_acc1es", "seed", "eval_names", "eval_losses", "eval_times", "train_acc1es", "train_losses"):
                    cur_section = sem
                    pending_epoch = None
                    pending_valid = False
                elif cur_section == "eval_acc1es" and (
                    (cur_hp == "12" and sem == "x-valid@11") or (cur_hp == "200" and sem == "x-valid@199")
                ):
                    pending_valid = True
            elif in_all_results and name == "TUPLE2" and prev2 in ALL_DATASETS and isinstance(prev, int):
                cur_ds = prev2
                cur_seed = int(prev)
                cur_section = None
                pending_epoch = None
                pending_valid = False
            elif cur_section == "train_times":
                if name in ("BININT1", "BININT2", "BININT"):
                    pending_epoch = int(arg)
                elif name == "BINFLOAT" and pending_epoch is not None:
                    if cur_arch is not None and cur_ds in TARGET_DATASETS and cur_seed is not None:
                        arch_idx = arch_to_idx[cur_arch]
                        key = (arch_idx, cur_hp, cur_ds, cur_seed)
                        rec = records.get(key)
                        if rec is None:
                            records[key] = [1, float(arg), None]
                        else:
                            rec[0] += 1
                            rec[1] += float(arg)
                    pending_epoch = None
                elif name == "SETITEMS":
                    cur_section = None
            elif cur_section == "eval_acc1es" and pending_valid and name == "BINFLOAT":
                if cur_arch is not None and cur_ds in TARGET_DATASETS and cur_seed is not None:
                    arch_idx = arch_to_idx[cur_arch]
                    key = (arch_idx, cur_hp, cur_ds, cur_seed)
                    rec = records.get(key)
                    if rec is None:
                        records[key] = [0, 0.0, float(arg) / 100.0]
                    else:
                        rec[2] = float(arg) / 100.0
                pending_valid = False

            prev2 = prev
            if is_keep_val:
                prev = sem
            elif name in ("BININT1", "BININT2", "BININT") and in_all_results and prev in ALL_DATASETS:
                prev = int(arg)
            else:
                prev = None

            if max_archs is None and op_idx % 200_000 == 0 and name != "STOP":
                now = time.monotonic()
                if (pos - last_ckpt_pos) >= ckpt_bytes or (now - last_ckpt_time) >= ckpt_seconds:
                    cur_pos = f.tell()
                    state.update(
                        {
                            "offset": cur_pos,
                            "memo": memo,
                            "prev": prev,
                            "prev2": prev2,
                            "in_data": in_data,
                            "in_all_results": in_all_results,
                            "cur_arch": cur_arch,
                            "cur_hp": cur_hp,
                            "cur_ds": cur_ds,
                            "cur_seed": cur_seed,
                            "cur_section": cur_section,
                            "pending_epoch": pending_epoch,
                            "pending_valid": pending_valid,
                            "seen_archs": seen_archs_list,
                            "records": records,
                        }
                    )
                    _save_checkpoint(ckpt_path, state)
                    print(
                        "CHECKPOINT %.3f / %.3f GB | archs=%d/15625 | elapsed=%.1fs | peak_rss=%.1f MB"
                        % (cur_pos / 1e9, src_size / 1e9, len(seen_archs_set), now - t_start, get_peak_rss_mb()),
                        flush=True,
                    )
                    last_ckpt_time = now
                    last_ckpt_pos = cur_pos

            if name == "STOP":
                break

    # Assemble arrays & verify against features.npz target_trials
    target_arch_indices = [arch_to_idx[a] for a in seen_archs_list]
    if max_archs is None and len(seen_archs_set) != 15625:
        raise AssertionError("Incomplete extraction: %d / 15625 archs" % len(seen_archs_set))

    grouped = {}  # (arch_idx, hp, ds) -> list of (seed, ep_cnt, tt_sum, xv)
    for (arch_idx, hp, ds, seed_val), rec in records.items():
        grouped.setdefault((arch_idx, hp, ds), []).append((seed_val, rec[0], rec[1], rec[2]))

    out_arrays = {}
    audit_tasks = {}
    spec_list = [
        ("cifar100", "12", 1, "cifar100_12_trials"),
        ("cifar100", "200", 3, "cifar100_200_trials"),
        ("ImageNet16-120", "12", 1, "imagenet16_120_12_trials"),
        ("ImageNet16-120", "200", 3, "imagenet16_120_200_trials"),
    ]

    n_rows = 15625
    for ds, hp, width, out_key in spec_list:
        expected_ep = int(hp)
        ref = ref_trials[(ds, hp)]
        arr_tt = np.full((n_rows, width), np.nan, dtype=np.float32)
        arr_xv = np.full((n_rows, width), np.nan, dtype=np.float32)
        bad_ep = 0
        non_pos = 0
        max_abs_err = 0.0

        for idx in target_arch_indices:
            items = sorted(grouped.get((idx, hp, ds), []), key=lambda x: x[0])
            ref_valid = int(np.sum(np.isfinite(ref[idx])))
            if len(items) != ref_valid:
                raise AssertionError(
                    "Trial count mismatch at (%s, %s, idx=%d): got %d expected %d"
                    % (ds, hp, idx, len(items), ref_valid)
                )
            for col, (_, ep_cnt, tt_sum, xv) in enumerate(items):
                if ep_cnt != expected_ep:
                    bad_ep += 1
                if not (tt_sum > 0.0) or not np.isfinite(tt_sum):
                    non_pos += 1
                if xv is None or not np.isfinite(xv):
                    raise AssertionError("Missing x-valid at (%s, %s, idx=%d, col=%d)" % (ds, hp, idx, col))
                arr_tt[idx, col] = float(tt_sum)
                arr_xv[idx, col] = float(xv)
                err = abs(float(xv) - float(ref[idx, col]))
                if err > max_abs_err:
                    max_abs_err = err

        if bad_ep != 0:
            raise AssertionError("Epoch count mismatch (%s, %s): %d bad entries" % (ds, hp, bad_ep))
        if non_pos != 0:
            raise AssertionError("Non-positive train_time (%s, %s): %d bad entries" % (ds, hp, non_pos))
        if max_abs_err > 1e-6:
            raise AssertionError("Validation alignment error (%s, %s): %g > 1e-6" % (ds, hp, max_abs_err))

        idx_arr = np.array(target_arch_indices, dtype=np.int64)
        nan_match = bool(np.array_equal(np.isnan(arr_tt[idx_arr]), np.isnan(ref[idx_arr])))
        if not nan_match:
            raise AssertionError("NaN mask mismatch at (%s, %s)" % (ds, hp))

        finite_tt = arr_tt[idx_arr][np.isfinite(arr_tt[idx_arr])].astype(np.float64)
        out_arrays[out_key] = arr_tt
        audit_tasks[out_key] = {
            "dataset": ds,
            "hp": hp,
            "n_archs_verified": len(target_arch_indices),
            "n_valid_trials": int(finite_tt.size),
            "expected_epochs": expected_ep,
            "bad_epoch_count": bad_ep,
            "non_positive_count": non_pos,
            "nan_mask_match": nan_match,
            "max_abs_val_err": float(max_abs_err),
            "min_sec": float(np.min(finite_tt)),
            "median_sec": float(np.median(finite_tt)),
            "p95_sec": float(np.percentile(finite_tt, 95)),
            "max_sec": float(np.max(finite_tt)),
        }

    elapsed_total = time.monotonic() - t_start
    peak_rss = get_peak_rss_mb()

    audit_report = {
        "status": "dry_run_ok" if max_archs is not None else "complete_verified",
        "max_archs": max_archs,
        "source_pth": str(pth_path),
        "source_size_bytes": int(src_size),
        "elapsed_sec": float(elapsed_total),
        "peak_rss_mb": float(peak_rss),
        "tasks": audit_tasks,
    }

    if max_archs is None:
        os.makedirs(str(cache_dir), exist_ok=True)
        npz_path = cache_dir / "nb201_train_times.npz"
        tmp_npz = cache_dir / "nb201_train_times.tmp.npz"
        np.savez_compressed(str(tmp_npz), hashes=hashes_ref, **out_arrays)
        os.replace(str(tmp_npz), str(npz_path))

        audit_report["npz_path"] = str(npz_path)
        audit_report["npz_sha256"] = _sha256_file(npz_path)
        audit_report["npz_keys"] = ["hashes"] + [k for _, _, _, k in spec_list]

        audit_path = cache_dir / "nb201_train_times_audit.json"
        tmp_audit = cache_dir / "nb201_train_times_audit.tmp.json"
        tmp_audit.write_text(json.dumps(audit_report, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(str(tmp_audit), str(audit_path))

        if ckpt_path.exists():
            ckpt_path.unlink()

    return audit_report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pth", default=str(DEFAULT_PTH))
    p.add_argument("--gate01-dir", default=str(DEFAULT_GATE01))
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--max-archs", type=int, default=None)
    args = p.parse_args()
    report = extract_nb201_train_times(
        pth_path=Path(args.pth),
        gate01_dir=Path(args.gate01_dir),
        cache_dir=Path(args.cache_dir),
        max_archs=args.max_archs,
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
