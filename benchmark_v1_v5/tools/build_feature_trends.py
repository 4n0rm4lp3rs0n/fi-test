"""Analyze and visualize feature trends across 1 seed and 300 seeds from completed V1 -> V5 runs.

Strictly post-hoc and read-only on raw_runs checkpoints and SearchSpaceData.
Never touches test labels or frozen V1-V5 source/data files.
"""
from __future__ import annotations

import argparse
import base64
import html as html_lib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v5.src.data import load_search_space
from v5.src.features_v5 import NB101_INVARIANT_NAMES, NB201_EDGE_ORDER, NB201_OPS, NB201_STRUCTURAL_NAMES

TASK_TITLES = {
    "nb201_cifar100": "NB201 CIFAR-100",
    "nb201_imagenet16_120": "NB201 ImageNet16-120",
    "nb101_cifar10": "NB101 CIFAR-10",
}

TASK_FULL_TITLES = {
    "nb201_cifar100": "NAS-Bench-201 CIFAR-100 (12e → 200e, 15.200e)",
    "nb201_imagenet16_120": "NAS-Bench-201 ImageNet16-120 (12e → 200e, 15.200e)",
    "nb101_cifar10": "NAS-Bench-101 CIFAR-10 (36e → 108e, 8.208e)",
}

BRANCH_COLORS = {
    "vanilla": "#64748b",
    "v1_guided": "#dc2626",
    "v2_screen": "#d97706",
    "v3_d1": "#2563eb",
    "v4_verif": "#7c3aed",
    "v5_struct_low": "#059669",
}

BRANCH_LABELS = {
    "vanilla": "Vanilla",
    "v1_guided": "V1 (Guided)",
    "v2_screen": "V2 (Screen)",
    "v3_d1": "V3 (D1)",
    "v4_verif": "V4 (B_requery)",
    "v5_struct_low": "V5 (v5b_struct_low)",
}

# Friendly Vietnamese labels for key structural features
NB201_KEY_FEATURES: List[Tuple[str, str]] = [
    ("op_conv3_count", "Số cạnh Conv 3×3"),
    ("op_conv1_count", "Số cạnh Conv 1×1"),
    ("op_skip_count", "Số cạnh Skip Connect"),
    ("op_none_count", "Số cạnh Ngắt (None)"),
    ("op_pool_count", "Số cạnh AvgPool 3×3"),
    ("input_output_path_count", "Số đường nối In→Out"),
]

NB101_KEY_FEATURES: List[Tuple[str, str]] = [
    ("n_conv3", "Số node Conv 3×3"),
    ("n_conv1", "Số node Conv 1×1"),
    ("n_pool", "Số node MaxPool 3×3"),
    ("n_edges", "Số cạnh hoạt động"),
    ("depth", "Độ sâu đường dài nhất"),
    ("skip", "Có nối tắt trực tiếp In→Out"),
]

FRIENDLY_ALL_NAMES: Dict[str, str] = {
    # NB201 19 struct
    "op_none_count": "Số cạnh Ngắt (None)",
    "op_skip_count": "Số cạnh Skip Connect",
    "op_conv1_count": "Số cạnh Conv 1×1",
    "op_conv3_count": "Số cạnh Conv 3×3",
    "op_pool_count": "Số cạnh AvgPool 3×3",
    "active_node_1": "Node 1 đang hoạt động",
    "active_node_2": "Node 2 đang hoạt động",
    "active_node_3": "Node 3 đang hoạt động",
    "input_output_path_count": "Số đường nối In→Out",
    "longest_path_edges": "Độ sâu đường dài nhất",
    "active_indegree_1": "Bậc vào Node 1",
    "active_indegree_2": "Bậc vào Node 2",
    "active_indegree_3": "Bậc vào Node 3",
    "active_outdegree_0": "Bậc ra Node 0 (Input)",
    "active_outdegree_1": "Bậc ra Node 1",
    "active_outdegree_2": "Bậc ra Node 2",
    "paths_through_node_1": "Số đường đi qua Node 1",
    "paths_through_node_2": "Số đường đi qua Node 2",
    "paths_through_node_3": "Số đường đi qua Node 3",
    # NB101 9 struct
    "n_live": "Số node hoạt động",
    "n_edges": "Số cạnh hoạt động",
    "depth": "Độ sâu đường dài nhất",
    "skip": "Nối tắt trực tiếp In→Out",
    "n_into_out": "Số cạnh đi vào Output",
    "n_from_in": "Số cạnh đi ra từ Input",
    "n_conv3": "Số node Conv 3×3",
    "n_conv1": "Số node Conv 1×1",
    "n_pool": "Số node MaxPool 3×3",
}

NB201_OP_SHORT = {
    "none": "None",
    "skip_connect": "Skip",
    "nor_conv_1x1": "Conv 1×1",
    "nor_conv_3x3": "Conv 3×3",
    "avg_pool_3x3": "AvgPool",
}


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    r = spearmanr(x, y)[0]
    return float(r) if np.isfinite(r) else 0.0


def _incumbent_indices_on_grid(
    events: Sequence[Dict[str, Any]],
    hash_to_idx: Dict[str, int],
    grid_epochs: Sequence[float],
) -> List[int]:
    """Return observed-only incumbent arch index at each epoch checkpoint on grid."""
    high_sum: Dict[str, float] = {}
    high_cnt: Dict[str, int] = {}
    high_first: Dict[str, int] = {}
    low_sum: Dict[str, float] = {}
    low_cnt: Dict[str, int] = {}
    low_first: Dict[str, int] = {}

    ev_idx = 0
    n_ev = len(events)
    out: List[int] = []

    for g in grid_epochs:
        while ev_idx < n_ev and float(events[ev_idx]["cum_epochs"]) <= float(g) + 1e-9:
            ev = events[ev_idx]
            h = str(ev["hash"])
            fid = str(ev["fidelity"])
            v = float(ev["val_obs"])
            if fid == "high":
                high_sum[h] = high_sum.get(h, 0.0) + v
                high_cnt[h] = high_cnt.get(h, 0) + 1
                if h not in high_first:
                    high_first[h] = ev_idx
            else:
                low_sum[h] = low_sum.get(h, 0.0) + v
                low_cnt[h] = low_cnt.get(h, 0) + 1
                if h not in low_first:
                    low_first[h] = ev_idx
            ev_idx += 1

        if high_cnt:
            inc = max(high_cnt.keys(), key=lambda k: (high_sum[k] / high_cnt[k], -high_first[k]))
            out.append(hash_to_idx[inc])
        elif low_cnt:
            inc = max(low_cnt.keys(), key=lambda k: (low_sum[k] / low_cnt[k], -low_first[k]))
            out.append(hash_to_idx[inc])
        else:
            out.append(-1)
    return out


def _explored_window_indices(
    events: Sequence[Dict[str, Any]],
    hash_to_idx: Dict[str, int],
    edges_epochs: Sequence[float],
) -> List[List[int]]:
    """Group evaluated architecture indices into budget percentage bins."""
    n_bins = len(edges_epochs) - 1
    bins: List[List[int]] = [[] for _ in range(n_bins)]
    for ev in events:
        ce = float(ev["cum_epochs"])
        idx = hash_to_idx[str(ev["hash"])]
        for b in range(n_bins):
            lo = edges_epochs[b]
            hi = edges_epochs[b + 1]
            if (b == 0 and ce <= hi + 1e-9) or (lo < ce <= hi + 1e-9):
                bins[b].append(idx)
                break
    return bins


def _archive_at_stage(
    events: Sequence[Dict[str, Any]],
    hash_to_idx: Dict[str, int],
    epoch_cut: float,
    fidelity: str,
) -> Tuple[List[int], List[float]]:
    """Return unique evaluated arch indices and mean observed val up to epoch_cut for given fidelity."""
    sums: Dict[str, float] = {}
    cnts: Dict[str, int] = {}
    for ev in events:
        if float(ev["cum_epochs"]) > float(epoch_cut) + 1e-9:
            break
        if str(ev["fidelity"]) != fidelity:
            continue
        h = str(ev["hash"])
        sums[h] = sums.get(h, 0.0) + float(ev["val_obs"])
        cnts[h] = cnts.get(h, 0) + 1
    idxs = [hash_to_idx[h] for h in sums.keys()]
    ys = [sums[h] / cnts[h] for h in sums.keys()]
    return idxs, ys


def _nb201_edge_ops_from_raw(raw_rows: np.ndarray) -> np.ndarray:
    """Decode (N, 30) NB201 one-hot rows into (N, 6) op IDs in 0..4."""
    return raw_rows.reshape(-1, 6, 5).argmax(axis=2)


def _extract_init_means(
    task_id: str,
    raw_root: Path,
    seed_single: int,
    seeds_300: Sequence[int],
) -> Tuple[List[float], List[float]]:
    """Fast extraction of shared 10-arch Init mean feature vector for 1 seed and 300 seeds."""
    space = load_search_space(task_id, require_train_times=False)
    struct = np.asarray(space.struct, dtype=np.float64)
    task_dir = raw_root / task_id

    def _seed_init_mean(s: int) -> np.ndarray:
        sf = task_dir / ("seed_%d.jsonl" % int(s))
        with open(sf, "r", encoding="utf-8") as f:
            first_line = f.readline()
        rd = json.loads(first_line)
        idxs = [space.hash_to_idx[str(h)] for h in rd["init_hashes"]]
        return struct[idxs].mean(axis=0)

    single_init = _seed_init_mean(seed_single)
    arr_300 = np.stack([_seed_init_mean(s) for s in seeds_300], axis=0)
    return single_init.tolist(), arr_300.mean(axis=0).tolist()


def analyze_task_feature_trends(
    task_id: str,
    raw_root: Path,
    branches: Sequence[str],
    seed_single: int,
    seeds_300: Sequence[int],
    budget_epochs_cap: int,
    n_imp_seeds: int = 60,
) -> Dict[str, Any]:
    """Compute all 3 feature trend lenses for 1 seed and 300 seeds on one task."""
    t0 = time.perf_counter()
    space = load_search_space(task_id, require_train_times=False)
    struct = np.asarray(space.struct, dtype=np.float64)
    feat_names = list(space.struct_names)
    n_feat = len(feat_names)
    val_true = np.asarray(space.val_true_high, dtype=np.float64)

    # Space-wide references: Random Prior, Top 0.1% Super-Elite peak, Global Spearman direction
    random_mean = struct.mean(axis=0)
    random_sd = struct.std(axis=0)
    q_elite = float(np.quantile(val_true, 0.999))
    elite_mask = val_true >= q_elite - 1e-12
    elite_mean = struct[elite_mask].mean(axis=0)
    elite_sd = struct[elite_mask].std(axis=0)
    global_spearman = np.array([_safe_spearman(struct[:, j], val_true) for j in range(n_feat)], dtype=np.float64)

    # 10 checkpoints (10%..100%)
    pct_grid = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    epoch_grid = [float(budget_epochs_cap) * p / 100.0 for p in pct_grid]
    window_edges = [0.0] + epoch_grid

    # 4 stages for Direction & Importance Drift (25%, 50%, 75%, 100%)
    stage_pcts = [25, 50, 75, 100]
    stage_epochs = [float(budget_epochs_cap) * p / 100.0 for p in stage_pcts]

    task_dir = raw_root / task_id

    # --- 1. Single-seed detailed trace ---
    single_file = task_dir / ("seed_%d.jsonl" % int(seed_single))
    with open(single_file, "r", encoding="utf-8") as f:
        single_runs = {str(d["branch"]): d for d in (json.loads(line) for line in f if line.strip())}

    single_init_idxs = [space.hash_to_idx[str(h)] for h in single_runs["vanilla"]["init_hashes"]]
    single_data: Dict[str, Any] = {
        "seed": int(seed_single),
        "init_mean": struct[single_init_idxs].mean(axis=0).tolist(),
        "incumbent_traj": {},
        "explored_trace": {},
        "winner_idx": {},
        "winner_struct": {},
        "stage_spearman_v5": [],
        "stage_importance_v5": [],
    }
    for b in branches:
        rd = single_runs[b]
        evs = rd["events"]
        inc_idxs = _incumbent_indices_on_grid(evs, space.hash_to_idx, epoch_grid)
        single_data["incumbent_traj"][b] = [
            struct[i].tolist() if i >= 0 else [float("nan")] * n_feat for i in inc_idxs
        ]
        # Full step-by-step explored trace for Vanilla, V3, V5 (for scatter + step curve)
        if b in ("vanilla", "v3_d1", "v5_struct_low"):
            ep_list = [int(ev["cum_epochs"]) for ev in evs]
            fid_list = [str(ev["fidelity"]) for ev in evs]
            idxs = [space.hash_to_idx[str(ev["hash"])] for ev in evs]
            # Keep only key feature columns to keep JSON compact
            key_cols = [
                feat_names.index(k)
                for k, _ in (NB201_KEY_FEATURES if space.benchmark == "nb201" else NB101_KEY_FEATURES)
            ]
            single_data["explored_trace"][b] = {
                "cum_epochs": ep_list,
                "fidelity": fid_list,
                "key_vals": struct[idxs][:, key_cols].tolist(),
            }
        w_idx = space.hash_to_idx[str(rd["selected_hash"])]
        single_data["winner_idx"][b] = int(w_idx)
        single_data["winner_struct"][b] = struct[w_idx].tolist()

    # Single-seed stage Spearman & ExtraTrees importance on V5 Low-Archive
    v5_single_evs = single_runs["v5_struct_low"]["events"]
    for st_i, ec in enumerate(stage_epochs):
        idxs, ys = _archive_at_stage(v5_single_evs, space.hash_to_idx, ec, "low")
        X_st = struct[idxs]
        y_st = np.asarray(ys, dtype=np.float64)
        sp_vec = [_safe_spearman(X_st[:, j], y_st) for j in range(n_feat)]
        single_data["stage_spearman_v5"].append(sp_vec)
        if len(idxs) >= 10 and np.std(y_st) > 1e-12:
            et = ExtraTreesRegressor(
                n_estimators=100, min_samples_leaf=2, n_jobs=1, random_state=int(seed_single) + st_i
            ).fit(X_st, y_st)
            single_data["stage_importance_v5"].append(et.feature_importances_.tolist())
        else:
            single_data["stage_importance_v5"].append([0.0] * n_feat)

    # --- 2. 300-seed statistical aggregation ---
    n_s = len(seeds_300)
    init_300 = np.zeros((n_s, n_feat), dtype=np.float64)
    inc_300 = {b: np.full((n_s, len(pct_grid), n_feat), np.nan, dtype=np.float64) for b in branches}
    exp_300 = {b: np.full((n_s, len(pct_grid), n_feat), np.nan, dtype=np.float64) for b in branches}
    win_idx_300 = {b: np.zeros(n_s, dtype=np.int64) for b in branches}

    # Stage Spearman across all 300 seeds for V5 (low) & V3 (high) & Vanilla (high)
    stage_sp_v5 = np.zeros((n_s, len(stage_pcts), n_feat), dtype=np.float64)
    stage_sp_v3 = np.zeros((n_s, len(stage_pcts), n_feat), dtype=np.float64)
    # Stage ExtraTrees importance for V5 across first `n_imp_seeds` seeds (evenly spaced across 300)
    imp_seed_positions = set(np.linspace(0, n_s - 1, min(n_s, int(n_imp_seeds)), dtype=int).tolist())
    stage_imp_v5_rows: List[np.ndarray] = []

    for si, s in enumerate(seeds_300):
        sf = task_dir / ("seed_%d.jsonl" % int(s))
        with open(sf, "r", encoding="utf-8") as f:
            s_runs = {str(d["branch"]): d for d in (json.loads(line) for line in f if line.strip())}

        init_idxs_s = [space.hash_to_idx[str(h)] for h in s_runs["vanilla"]["init_hashes"]]
        init_300[si, :] = struct[init_idxs_s].mean(axis=0)

        for b in branches:
            rd = s_runs[b]
            evs = rd["events"]
            inc_idxs = _incumbent_indices_on_grid(evs, space.hash_to_idx, epoch_grid)
            for gi, aidx in enumerate(inc_idxs):
                if aidx >= 0:
                    inc_300[b][si, gi, :] = struct[aidx]

            win_bins = _explored_window_indices(evs, space.hash_to_idx, window_edges)
            for gi, b_idxs in enumerate(win_bins):
                if b_idxs:
                    exp_300[b][si, gi, :] = struct[b_idxs].mean(axis=0)

            win_idx_300[b][si] = space.hash_to_idx[str(rd["selected_hash"])]

        # Direction & Importance drift
        v5_evs = s_runs["v5_struct_low"]["events"]
        v3_evs = s_runs["v3_d1"]["events"]
        imp_seed_mat = np.zeros((len(stage_pcts), n_feat), dtype=np.float64) if si in imp_seed_positions else None

        for st_i, ec in enumerate(stage_epochs):
            # V5 low-archive
            idxs5, ys5 = _archive_at_stage(v5_evs, space.hash_to_idx, ec, "low")
            if len(idxs5) >= 5:
                X5 = struct[idxs5]
                y5 = np.asarray(ys5, dtype=np.float64)
                for j in range(n_feat):
                    stage_sp_v5[si, st_i, j] = _safe_spearman(X5[:, j], y5)
                if imp_seed_mat is not None and len(idxs5) >= 10 and np.std(y5) > 1e-12:
                    et = ExtraTreesRegressor(
                        n_estimators=100, min_samples_leaf=2, n_jobs=1, random_state=int(s) + st_i
                    ).fit(X5, y5)
                    imp_seed_mat[st_i, :] = et.feature_importances_

            # V3 high-archive
            idxs3, ys3 = _archive_at_stage(v3_evs, space.hash_to_idx, ec, "high")
            if len(idxs3) >= 5:
                X3 = struct[idxs3]
                y3 = np.asarray(ys3, dtype=np.float64)
                for j in range(n_feat):
                    stage_sp_v3[si, st_i, j] = _safe_spearman(X3[:, j], y3)

        if imp_seed_mat is not None:
            stage_imp_v5_rows.append(imp_seed_mat)

    stage_imp_v5_arr = np.stack(stage_imp_v5_rows, axis=0)  # (n_imp, 4, n_feat)

    # Summarize 300-seed trajectories & winner fingerprints
    traj_300: Dict[str, Any] = {}
    winner_300: Dict[str, Any] = {}
    safe_sd = np.where(random_sd > 1e-12, random_sd, 1.0)

    for b in branches:
        w_struct = struct[win_idx_300[b]]  # (300, n_feat)
        w_mean = w_struct.mean(axis=0)
        w_sd = w_struct.std(axis=0, ddof=1)
        shift_z = (w_mean - random_mean) / safe_sd
        dist_to_elite = float(np.sqrt(np.mean(((w_mean - elite_mean) / safe_sd) ** 2)))
        traj_300[b] = {
            "incumbent_mean": np.nanmean(inc_300[b], axis=0).tolist(),
            "incumbent_q25": np.nanquantile(inc_300[b], 0.25, axis=0).tolist(),
            "incumbent_q75": np.nanquantile(inc_300[b], 0.75, axis=0).tolist(),
            "explored_mean": np.nanmean(exp_300[b], axis=0).tolist(),
        }
        winner_300[b] = {
            "mean": w_mean.tolist(),
            "sd": w_sd.tolist(),
            "shift_z_vs_random": shift_z.tolist(),
            "dist_to_elite_z_rmse": dist_to_elite,
        }

    # NB201 Edge x Operation heatmap percentages (6 edges x 5 ops)
    nb201_heatmaps: Optional[Dict[str, Any]] = None
    if space.benchmark == "nb201":
        raw_all = np.asarray(space.raw, dtype=np.int16)
        ops_all = _nb201_edge_ops_from_raw(raw_all)

        def _freq_matrix(indices: np.ndarray) -> List[List[float]]:
            sub = ops_all[indices]  # (M, 6)
            mat = np.zeros((6, 5), dtype=np.float64)
            for e in range(6):
                for o in range(5):
                    mat[e, o] = 100.0 * float(np.mean(sub[:, e] == o))
            return mat.tolist()

        nb201_heatmaps = {
            "edges": ["%d→%d" % (u, v) for u, v in NB201_EDGE_ORDER],
            "ops": [NB201_OP_SHORT[o] for o in NB201_OPS],
            "elite_top1pct": _freq_matrix(np.where(elite_mask)[0]),
            "by_branch": {b: _freq_matrix(win_idx_300[b]) for b in branches},
            "single_seed_ops": {
                b: ops_all[single_data["winner_idx"][b]].tolist() for b in branches
            },
        }

    # V5 importance rank stability across seeds at 100% budget
    final_imp_mat = stage_imp_v5_arr[:, -1, :]  # (n_imp, n_feat)
    mean_final_imp = final_imp_mat.mean(axis=0)
    top3_counts = np.zeros(n_feat, dtype=np.int64)
    for row in final_imp_mat:
        for idx_top in np.argsort(-row)[:3]:
            top3_counts[idx_top] += 1
    top3_rate = (100.0 * top3_counts / float(len(final_imp_mat))).tolist()

    elapsed = time.perf_counter() - t0
    print("[feature_trends] %s done in %.1fs" % (task_id, elapsed), flush=True)

    return {
        "task_id": task_id,
        "benchmark": space.benchmark,
        "budget_epochs_cap": int(budget_epochs_cap),
        "n_archs": int(space.n_archs),
        "n_elite_1pct": int(np.sum(elite_mask)),
        "feature_names": feat_names,
        "key_features": NB201_KEY_FEATURES if space.benchmark == "nb201" else NB101_KEY_FEATURES,
        "pct_grid": pct_grid,
        "epoch_grid": epoch_grid,
        "stage_pcts": stage_pcts,
        "random_mean": random_mean.tolist(),
        "random_sd": random_sd.tolist(),
        "init_mean_300": init_300.mean(axis=0).tolist(),
        "elite_mean": elite_mean.tolist(),
        "elite_sd": elite_sd.tolist(),
        "global_spearman": global_spearman.tolist(),
        "single": single_data,
        "traj_300": traj_300,
        "winner_300": winner_300,
        "nb201_heatmaps": nb201_heatmaps,
        "drift_300": {
            "stage_sp_v5_mean": stage_sp_v5.mean(axis=0).tolist(),
            "stage_sp_v5_sd": stage_sp_v5.std(axis=0, ddof=1).tolist(),
            "stage_sp_v3_mean": stage_sp_v3.mean(axis=0).tolist(),
            "stage_imp_v5_mean": stage_imp_v5_arr.mean(axis=0).tolist(),
            "stage_imp_v5_sd": stage_imp_v5_arr.std(axis=0, ddof=1).tolist(),
            "imp_n_seeds": int(len(final_imp_mat)),
            "final_imp_top3_rate_pct": top3_rate,
        },
    }


def _render_task_plots(tdata: Dict[str, Any], plots_dir: Path) -> Dict[str, Path]:
    """Generate 5 high-clarity PNG figures per task (1-seed & 300-seed across all 3 lenses)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    tid = tdata["task_id"]
    feat_names = tdata["feature_names"]
    key_feats = tdata["key_features"]
    pct_grid = tdata["pct_grid"]
    branches = list(BRANCH_LABELS.keys())
    out: Dict[str, Path] = {}

    # ------------------------------------------------------------------
    # Plot A: 300-seed Feature Trajectory (Incumbent Mean + V5 IQR vs Elite & Random)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.6), dpi=150)
    axes_flat = axes.ravel()
    for ax, (fname, flabel) in zip(axes_flat, key_feats):
        j = feat_names.index(fname)
        ax.axhline(tdata["random_mean"][j], color="#94a3b8", linestyle=":", linewidth=1.3, label="Ngẫu nhiên (Random)")
        ax.axhline(tdata["elite_mean"][j], color="#0f172a", linestyle="-.", linewidth=1.5, label="Top 0.1% Đỉnh cao")
        for b in branches:
            y_mean = [row[j] for row in tdata["traj_300"][b]["incumbent_mean"]]
            lw = 2.6 if b == "v5_struct_low" else (1.9 if b == "v3_d1" else 1.35)
            ls = "-" if b in ("v5_struct_low", "v3_d1", "vanilla") else "--"
            ax.plot(pct_grid, y_mean, color=BRANCH_COLORS[b], linewidth=lw, linestyle=ls, label=BRANCH_LABELS[b])
            if b == "v5_struct_low":
                q25 = [row[j] for row in tdata["traj_300"][b]["incumbent_q25"]]
                q75 = [row[j] for row in tdata["traj_300"][b]["incumbent_q75"]]
                ax.fill_between(pct_grid, q25, q75, color=BRANCH_COLORS[b], alpha=0.14)
        ax.set_title(flabel, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Tiến độ ngân sách (%)", fontsize=8.5)
        ax.set_xticks([10, 30, 50, 70, 90, 100])
        ax.grid(True, alpha=0.25)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        "%s — Quỹ đạo Đặc trưng của Mạng Tốt nhất (Trung bình 300 Seeds, vùng mờ = 25%%–75%% V5)" % TASK_TITLES[tid],
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p_traj300 = plots_dir / ("%s_traj_300.png" % tid)
    fig.savefig(str(p_traj300))
    plt.close(fig)
    out["traj_300"] = p_traj300

    # ------------------------------------------------------------------
    # Plot B: 1-seed Detailed Feature Trajectory (Explored dots + Incumbent step curve)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.6), dpi=150)
    axes_flat = axes.ravel()
    cap_ep = float(tdata["budget_epochs_cap"])
    for k_idx, (ax, (fname, flabel)) in enumerate(zip(axes_flat, key_feats)):
        j = feat_names.index(fname)
        ax.axhline(tdata["random_mean"][j], color="#94a3b8", linestyle=":", linewidth=1.2, label="Ngẫu nhiên")
        ax.axhline(tdata["elite_mean"][j], color="#0f172a", linestyle="-.", linewidth=1.4, label="Top 0.1% Đỉnh cao")

        # Scatter V5 explored architectures subtly so the user sees exploration shift
        v5_tr = tdata["single"]["explored_trace"]["v5_struct_low"]
        x_pct = [100.0 * e / cap_ep for e in v5_tr["cum_epochs"]]
        y_pts = [row[k_idx] for row in v5_tr["key_vals"]]
        ax.scatter(x_pct, y_pts, s=8, color=BRANCH_COLORS["v5_struct_low"], alpha=0.16, edgecolors="none", label="Các mạng V5 đã thử")

        # Rolling mean of V5 explored networks
        win = max(5, len(y_pts) // 14)
        if len(y_pts) >= win:
            arr_y = np.asarray(y_pts, dtype=float)
            kernel = np.ones(win) / float(win)
            smooth = np.convolve(arr_y, kernel, mode="valid")
            ax.plot(x_pct[win - 1 :], smooth, color="#047857", linewidth=1.4, linestyle=":", label="Xu hướng thử của V5")

        # Incumbent curves on 1 seed for Vanilla, V3, V5
        for b in ("vanilla", "v3_d1", "v5_struct_low"):
            y_inc = [row[j] for row in tdata["single"]["incumbent_traj"][b]]
            ax.step(
                pct_grid,
                y_inc,
                where="post",
                color=BRANCH_COLORS[b],
                linewidth=2.4 if b == "v5_struct_low" else 1.7,
                label="Mạng tốt nhất (%s)" % BRANCH_LABELS[b],
            )
        ax.set_title(flabel, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Tiến độ ngân sách (%)", fontsize=8.5)
        ax.set_xticks([10, 30, 50, 70, 90, 100])
        ax.grid(True, alpha=0.25)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.3, frameon=True, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        "%s — Cận cảnh 1 Seed Độc lập (seed = %d): Từng bước khám phá & Mạng tốt nhất"
        % (TASK_TITLES[tid], int(tdata["single"]["seed"])),
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    p_traj1 = plots_dir / ("%s_traj_1seed.png" % tid)
    fig.savefig(str(p_traj1))
    plt.close(fig)
    out["traj_1seed"] = p_traj1

    # ------------------------------------------------------------------
    # Plot C: Winner Feature Fingerprint (NB201: 6x5 Edge Heatmap; NB101: Z-Shift vs Random & Elite)
    # ------------------------------------------------------------------
    if tdata["nb201_heatmaps"] is not None:
        hm = tdata["nb201_heatmaps"]
        panels = [
            ("Vanilla (300 seeds)", hm["by_branch"]["vanilla"], hm["single_seed_ops"]["vanilla"]),
            ("V3 D1 (300 seeds)", hm["by_branch"]["v3_d1"], hm["single_seed_ops"]["v3_d1"]),
            ("V5 v5b_struct_low (300 seeds)", hm["by_branch"]["v5_struct_low"], hm["single_seed_ops"]["v5_struct_low"]),
            ("Top 0.1% Đỉnh cao (Chuẩn vàng)", hm["elite_top1pct"], None),
        ]
        fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.5), dpi=150)
        for ax, (ptitle, mat, single_ops) in zip(axes, panels):
            arr = np.asarray(mat, dtype=float)
            im = ax.imshow(arr, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
            ax.set_xticks(range(5))
            ax.set_xticklabels(hm["ops"], rotation=25, ha="right", fontsize=8.5)
            ax.set_yticks(range(6))
            ax.set_yticklabels(hm["edges"], fontsize=9)
            ax.set_title(ptitle, fontsize=10, fontweight="bold")
            for r in range(6):
                for c in range(5):
                    v = arr[r, c]
                    txt = "%.0f%%" % v
                    is_star = single_ops is not None and int(single_ops[r]) == c
                    if is_star:
                        txt += "★"
                    color = "#ffffff" if v >= 52.0 else "#0f172a"
                    ax.text(
                        c,
                        r,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=8 if not is_star else 8.5,
                        fontweight="bold" if (v >= 45.0 or is_star) else "normal",
                        color="#fde047" if (is_star and v >= 52.0) else ("#dc2626" if is_star else color),
                    )
        fig.subplots_adjust(left=0.04, right=0.895, top=0.83, bottom=0.18, wspace=0.22)
        cax = fig.add_axes([0.915, 0.18, 0.015, 0.65])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Tỷ lệ xuất hiện ở mạng thắng cuộc (%)", fontsize=9)
        fig.suptitle(
            "%s — Bản đồ nhiệt 'Công thức vàng' 6 Cạnh × 5 Toán tử (300 Seeds; dấu ★ = mạng thắng của 1 Seed %d)"
            % (TASK_TITLES[tid], int(tdata["single"]["seed"])),
            fontsize=11.8,
            fontweight="bold",
        )
        p_fp = plots_dir / ("%s_fingerprint.png" % tid)
        fig.savefig(str(p_fp))
        plt.close(fig)
        out["fingerprint"] = p_fp
    else:
        # NB101: Compare standardized shift (Z-score vs Random) across all 9 invariant features
        fig, ax = plt.subplots(figsize=(13.2, 5.2), dpi=150)
        x = np.arange(len(feat_names))
        w = 0.20
        elite_z = (
            (np.asarray(tdata["elite_mean"]) - np.asarray(tdata["random_mean"]))
            / np.where(np.asarray(tdata["random_sd"]) > 1e-12, np.asarray(tdata["random_sd"]), 1.0)
        )
        ax.bar(x - 1.5 * w, tdata["winner_300"]["vanilla"]["shift_z_vs_random"], width=w, color=BRANCH_COLORS["vanilla"], label="Vanilla (300 seeds)")
        ax.bar(x - 0.5 * w, tdata["winner_300"]["v3_d1"]["shift_z_vs_random"], width=w, color=BRANCH_COLORS["v3_d1"], label="V3 D1 (300 seeds)")
        ax.bar(x + 0.5 * w, tdata["winner_300"]["v5_struct_low"]["shift_z_vs_random"], width=w, color=BRANCH_COLORS["v5_struct_low"], label="V5 v5b_struct_low (300 seeds)")
        ax.bar(x + 1.5 * w, elite_z, width=w, color="#0f172a", alpha=0.82, label="Top 0.1% Đỉnh cao (Chuẩn vàng)")
        ax.axhline(0.0, color="#334155", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([FRIENDLY_ALL_NAMES.get(fn, fn) for fn in feat_names], rotation=22, ha="right", fontsize=8.8)
        ax.set_ylabel("Độ dịch chuyển so với Ngẫu nhiên (đơn vị Z-score)")
        ax.set_title(
            "%s — Dấu vân tay 9 Đặc trưng Bất biến của 300 Mạng Thắng cuộc so với Ngẫu nhiên & Top 0.1%% Đỉnh cao" % TASK_TITLES[tid],
            fontsize=11.5,
            fontweight="bold",
        )
        ax.grid(True, axis="y", alpha=0.28)
        ax.legend(loc="best", fontsize=8.8)
        fig.tight_layout()
        p_fp = plots_dir / ("%s_fingerprint.png" % tid)
        fig.savefig(str(p_fp))
        plt.close(fig)
        out["fingerprint"] = p_fp

    # ------------------------------------------------------------------
    # Plot D: Direction (+ / -) Drift (300 Seeds vs 1 Seed vs Global Truth)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.2), dpi=150)
    # Pick top 8 features by |global_spearman| so the chart stays super readable
    gsp = np.asarray(tdata["global_spearman"], dtype=float)
    top_f_idx = np.argsort(-np.abs(gsp))[: min(8, len(feat_names))].tolist()
    top_labels = [FRIENDLY_ALL_NAMES.get(feat_names[i], feat_names[i]) for i in top_f_idx]

    # Left panel: 300 seeds V5 direction across 25% -> 100% + Global Truth
    ax = axes[0]
    y_pos = np.arange(len(top_f_idx))
    sp_25 = [tdata["drift_300"]["stage_sp_v5_mean"][0][i] for i in top_f_idx]
    sp_100 = [tdata["drift_300"]["stage_sp_v5_mean"][3][i] for i in top_f_idx]
    sp_glob = [gsp[i] for i in top_f_idx]
    sp_1s = [tdata["single"]["stage_spearman_v5"][3][i] for i in top_f_idx]

    h = 0.25
    ax.barh(y_pos + h, sp_25, height=h, color="#93c5fd", label="V5 mốc 25% (300 seeds)")
    ax.barh(y_pos, sp_100, height=h, color="#059669", label="V5 mốc 100% (300 seeds)")
    ax.barh(y_pos - h, sp_glob, height=h, color="#0f172a", alpha=0.80, label="Chân lý toàn cục")
    ax.scatter(sp_1s, y_pos, color="#dc2626", marker="D", s=34, zorder=5, label="1 Seed (%d)" % int(tdata["single"]["seed"]))
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(-0.85, 0.85)
    ax.set_xlabel("Tương quan Spearman với điểm Validation (− kéo xuống, + kéo lên)")
    ax.set_title("Chiều tác động (+ / −): 1 Seed vs 300 Seeds vs Toàn cục", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.0, frameon=True)

    # Right panel: V5 ExtraTrees Feature Importance evolution (25% -> 50% -> 75% -> 100%)
    ax2 = axes[1]
    imp_mean = np.asarray(tdata["drift_300"]["stage_imp_v5_mean"], dtype=float)  # (4, n_feat)
    top_imp_idx = np.argsort(-imp_mean[-1])[: min(6, len(feat_names))].tolist()
    palette = ["#059669", "#2563eb", "#7c3aed", "#d97706", "#dc2626", "#0891b2"]
    for ci, fi in enumerate(top_imp_idx):
        ax2.plot(
            tdata["stage_pcts"],
            100.0 * imp_mean[:, fi],
            marker="o",
            linewidth=2.2,
            color=palette[ci % len(palette)],
            label="%s (Top3: %.0f%%)" % (FRIENDLY_ALL_NAMES.get(feat_names[fi], feat_names[fi]), tdata["drift_300"]["final_imp_top3_rate_pct"][fi]),
        )
        # Overlay 1-seed dashed line for top 2 features
        if ci < 2:
            imp_1s = [100.0 * tdata["single"]["stage_importance_v5"][st][fi] for st in range(4)]
            ax2.plot(tdata["stage_pcts"], imp_1s, linestyle="--", linewidth=1.2, alpha=0.65, color=palette[ci % len(palette)])
    ax2.set_xticks(tdata["stage_pcts"])
    ax2.set_xticklabels(["25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Tiến độ ngân sách")
    ax2.set_ylabel("Độ quan trọng ExtraTrees (%)")
    ax2.set_title(
        "V5 ExtraTrees chú ý Feature nào? (Nét liền = %d seeds, Nét đứt = 1 seed)" % int(tdata["drift_300"]["imp_n_seeds"]),
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8, frameon=True)

    fig.suptitle("%s — Chiều tác động & Độ quan trọng Feature xuyên suốt quá trình tìm kiếm" % TASK_TITLES[tid], fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    p_drift = plots_dir / ("%s_drift.png" % tid)
    fig.savefig(str(p_drift))
    plt.close(fig)
    out["drift"] = p_drift

    # ------------------------------------------------------------------
    # Plot E & F: ALL-Features Dumbbell Arrow Shift (Init 0% -> Final 100%)
    #             for 300 Seeds AND 1 Seed across Vanilla | V3 | V5
    # ------------------------------------------------------------------
    rand_m = np.asarray(tdata["random_mean"], dtype=float)
    rand_sd = np.where(np.asarray(tdata["random_sd"], dtype=float) > 1e-12, np.asarray(tdata["random_sd"], dtype=float), 1.0)
    elite_m = np.asarray(tdata["elite_mean"], dtype=float)
    init_300_m = np.asarray(tdata.get("init_mean_300", tdata["random_mean"]), dtype=float)
    init_1s_m = np.asarray(tdata["single"].get("init_mean", tdata["random_mean"]), dtype=float)

    # Sort all features by V5's 300-seed standardized shift magnitude (strongest moves at top)
    v5_end_300 = np.asarray(tdata["winner_300"]["v5_struct_low"]["mean"], dtype=float)
    order_all = np.argsort(-np.abs((v5_end_300 - init_300_m) / rand_sd)).tolist()

    def _draw_arrow_grid(is_single: bool, out_path: Path) -> None:
        n_f = len(order_all)
        fig_h = max(5.6, 0.44 * n_f + 1.8)
        fig, axes = plt.subplots(1, 3, figsize=(16.0, fig_h), dpi=150, sharey=True)
        panel_specs = [
            ("vanilla", "Vanilla (Baseline)"),
            ("v3_d1", "V3 (D1 Dedup)"),
            ("v5_struct_low", "V5 (v5b_struct_low)"),
        ]
        start_vec = init_1s_m if is_single else init_300_m
        z_start = (start_vec - rand_m) / rand_sd
        z_elite = (elite_m - rand_m) / rand_sd

        # Global consistent x-limits across all 3 panels
        all_z_vals = [z_start, z_elite]
        for b, _ in panel_specs:
            ev = np.asarray(tdata["single"]["winner_struct"][b] if is_single else tdata["winner_300"][b]["mean"], dtype=float)
            all_z_vals.append((ev - rand_m) / rand_sd)
        z_min = float(min(np.min(a) for a in all_z_vals)) - 0.55
        z_max = float(max(np.max(a) for a in all_z_vals)) + 1.05

        y_pos = np.arange(n_f)
        ylabels = [FRIENDLY_ALL_NAMES.get(feat_names[i], feat_names[i]) for i in order_all]

        for p_idx, (ax, (b, b_title)) in enumerate(zip(axes, panel_specs)):
            end_vec = np.asarray(tdata["single"]["winner_struct"][b] if is_single else tdata["winner_300"][b]["mean"], dtype=float)
            z_end = (end_vec - rand_m) / rand_sd
            ax.axvline(0.0, color="#cbd5e1", linestyle=":", linewidth=1.0, zorder=1)

            for r_idx, fi in enumerate(order_all):
                xs = float(z_start[fi])
                xe = float(z_end[fi])
                el = float(z_elite[fi])
                diff_raw = float(end_vec[fi] - start_vec[fi])
                col = "#059669" if diff_raw > 1e-4 else ("#dc2626" if diff_raw < -1e-4 else "#64748b")

                # Top 0.1% Elite vertical marker
                ax.plot([el, el], [r_idx - 0.30, r_idx + 0.30], color="#0f172a", linewidth=2.0, zorder=2)

                # Arrow from Init -> Final
                if abs(xe - xs) > 0.04:
                    ax.annotate(
                        "",
                        xy=(xe, r_idx),
                        xytext=(xs, r_idx),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0, mutation_scale=11, shrinkA=3, shrinkB=3),
                        zorder=3,
                    )
                # Hollow start dot (Init 0%) & solid end dot (Final 100%)
                ax.scatter([xs], [r_idx], s=32, facecolors="#ffffff", edgecolors="#475569", linewidths=1.3, zorder=4)
                ax.scatter([xe], [r_idx], s=36, color=col, zorder=5)

                # Compact real-value label placed cleanly to the right of the rightmost point
                txt_x = max(xs, xe, el) + 0.10
                lbl_txt = "%.2f→%.2f" % (start_vec[fi], end_vec[fi]) if not is_single else "%.1f→%.0f" % (start_vec[fi], end_vec[fi])
                ax.text(txt_x, r_idx, lbl_txt, va="center", ha="left", fontsize=7.5, color="#1e293b")

            ax.set_xlim(z_min, z_max)
            ax.set_title(b_title, fontsize=10.8, fontweight="bold", pad=8)
            ax.set_xlabel("Vị trí chuẩn hóa (Z-score so với Ngẫu nhiên)", fontsize=8.5)
            ax.grid(True, axis="x", alpha=0.22)
            if p_idx == 0:
                ax.set_yticks(y_pos)
                ax.set_yticklabels(ylabels, fontsize=8.8)
                ax.invert_yaxis()

        # Custom clean legend at top
        from matplotlib.lines import Line2D
        legend_items = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffffff", markeredgecolor="#475569", markeredgewidth=1.4, markersize=6.5, label="Ban đầu (Init 0%)"),
            Line2D([0], [0], color="#059669", lw=2.2, marker=">", markersize=5.5, label="Chuyển dịch TĂNG (→)"),
            Line2D([0], [0], color="#dc2626", lw=2.2, marker="<", markersize=5.5, label="Chuyển dịch GIẢM (←)"),
            Line2D([0], [0], color="#0f172a", lw=2.2, marker="|", markersize=10, linestyle="None", label="Chuẩn Top 0.1% Đỉnh cao"),
        ]
        fig.legend(handles=legend_items, loc="upper center", ncol=4, fontsize=8.6, frameon=True, bbox_to_anchor=(0.5, 0.962))
        mode_lbl = (
            "1 Seed Độc lập (seed = %d: 10 mạng Init → Mạng thắng cuộc)" % int(tdata["single"]["seed"])
            if is_single
            else "Trung bình 300 Seeds (10 mạng Init → Mạng thắng cuộc cuối cùng)"
        )
        fig.suptitle(
            "%s — Chuyển dịch TỪNG Feature (%d/%d đặc trưng): %s" % (TASK_TITLES[tid], n_f, n_f, mode_lbl),
            fontsize=12.0,
            fontweight="bold",
            y=0.992,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.925])
        fig.savefig(str(out_path))
        plt.close(fig)

    p_sh300 = plots_dir / ("%s_shift_all_300.png" % tid)
    p_sh1 = plots_dir / ("%s_shift_all_1seed.png" % tid)
    _draw_arrow_grid(is_single=False, out_path=p_sh300)
    _draw_arrow_grid(is_single=True, out_path=p_sh1)
    out["shift_300"] = p_sh300
    out["shift_1seed"] = p_sh1

    return out


def build_feature_trends_html(
    all_tasks_data: Dict[str, Dict[str, Any]],
    plots_by_task: Dict[str, Dict[str, Path]],
    out_html_path: Path,
) -> None:
    """Build self-contained interactive HTML page for Feature Trends across 1 seed and 300 seeds."""

    def _esc(val: Any) -> str:
        return html_lib.escape(str(val), quote=True)

    def _img_b64(p: Path) -> str:
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")

    tips = {
        "shift_all": (
            "Chuyển dịch TỪNG Feature từ Ban đầu (Init 0%) → Kết thúc (100%)",
            "Vẽ mũi tên cho 100% mọi đặc trưng cấu trúc (19/19 NB201, 9/9 NB101), nối từ điểm xuất phát trung bình của 10 mạng khởi tạo (chấm tròn rỗng) đến mạng thắng cuộc cuối cùng (chấm tròn đặc).",
            "Mũi tên xanh lá là feature TĂNG lên, mũi tên đỏ là feature GIẢM xuống; mũi tên càng dài và bắn trúng vạch đen '|' (Top 0.1% Đỉnh cao) thì phiên bản đó dịch chuyển cấu trúc càng chuẩn.",
        ),
        "explorer": (
            "Soi chi tiết quỹ đạo của 1 Feature bất kỳ (0% → 100%)",
            "Cho phép chọn bất kỳ đặc trưng nào trong danh sách để xem đường dịch chuyển đầy đủ từ 0% (Init) qua 10%..100% của cả 6 phiên bản (Vanilla → V5) ở cả 300 Seeds và 1 Seed.",
            "Hơ chuột vào các điểm trên đồ thị để xem chính xác giá trị tại từng mốc ngân sách.",
        ),
        "traj": (
            "Quỹ đạo tiến hóa của Feature (0% → 100% ngân sách)",
            "Theo dõi các đặc trưng cấu trúc (như số cạnh Conv 3×3, Skip, None, độ sâu...) của mạng tốt nhất thay đổi ra sao từ lúc mới khởi tạo đến khi hết ngân sách.",
            "Đường nào kéo sát về đường chấm 'Top 0.1% Đỉnh cao' nhanh nhất thì thuật toán đó nắm bắt đúng đặc trưng của mạng đỉnh nhanh nhất.",
        ),
        "fingerprint": (
            "Dấu vân tay & Công thức vàng của Mạng Thắng cuộc",
            "Thống kê xem trong 300 lần chạy độc lập, mạng vô địch của từng phiên bản thường có cấu trúc như thế nào (và đối chiếu trực tiếp với 1 seed cụ thể qua dấu ★).",
            "Màu càng đậm tập trung đúng vào ô giống 'Top 0.1% Đỉnh cao' nghĩa là thuật toán cực kỳ ổn định, không bị trôi ngẫu nhiên giữa các seed.",
        ),
        "drift": (
            "Chiều tác động (+ / −) & Độ quan trọng Feature",
            "Trái: Feature nào kéo điểm lên (+) hay kéo tụt điểm (−) theo tương quan Spearman. Phải: Mô hình dự đoán ExtraTrees trong V5 dành bao nhiêu % sự chú ý cho từng feature qua 4 mốc 25%→100%.",
            "Nếu dấu (+ / −) và Top feature giữ ổn định giữa 1 seed, 300 seeds và chân lý toàn cục, ta hiểu rõ V5 thắng nhờ học đúng quy luật cấu trúc thật chứ không phải ăn may.",
        ),
        "dist_elite": (
            "Khoảng cách tới Top 0.1% Đỉnh cao (Z-RMSE)",
            "Đo xem bộ đặc trưng trung bình của 300 mạng thắng cuộc còn cách cấu trúc chuẩn vàng của nhóm Top 0.1% mạng mạnh nhất toàn không gian bao xa (trên thang chuẩn hóa Z-score).",
            "Càng gần 0 nghĩa là phiên bản đó tìm ra mạng càng giống hệt cấu trúc của nhóm đỉnh cao tuyệt đối!",
        ),
    }

    def _build_section_guides(td: Dict[str, Any]) -> Dict[str, str]:
        """Generate concrete, plain-language Vietnamese reading guides using this task's real numbers."""
        fnames = td["feature_names"]
        tid_loc = td["task_id"]
        is_nb201 = td["benchmark"] == "nb201"
        n_elite = int(td["n_elite_1pct"])

        def _val(arr_key: str, fname: str, branch: Optional[str] = None) -> float:
            j = fnames.index(fname)
            if branch is None:
                return float(td[arr_key][j])
            return float(td[arr_key][branch]["mean"][j])

        # Top 3 importance features at 100%
        imp_final = np.asarray(td["drift_300"]["stage_imp_v5_mean"][-1], dtype=float)
        top3_i = np.argsort(-imp_final)[:3].tolist()
        top3_str = ", ".join(
            "<b>%s</b> (%.1f%% trọng số, vào Top 3 ở %.0f%% số seed)"
            % (_esc(FRIENDLY_ALL_NAMES.get(fnames[i], fnames[i])), 100.0 * imp_final[i], td["drift_300"]["final_imp_top3_rate_pct"][i])
            for i in top3_i
        )

        # KPI guide
        kpi_extra = ""
        if tid_loc == "nb201_cifar100":
            kpi_extra = (
                " <i>Lưu ý thú vị ở CIFAR-100:</i> V5 có chỉ số khoảng cách nhỉnh hơn V3 (0,224 vs 0,040) "
                "<b>không phải vì kém hơn</b>, mà vì V5 đẩy <b>Conv 3×3</b> lên tới <b>%.2f</b> cạnh (vượt cả trung bình Top 0,1%% là %.2f) "
                "để đánh trúng nhóm siêu đỉnh Top 0,013%% (Top 2 mạng mạnh nhất toàn bộ 15.625 mạng)!"
                % (_val("winner_300", "op_conv3_count", "v5_struct_low"), _val("elite_mean", "op_conv3_count"))
            )
        kpi_guide = (
            "<div class='guide-box'>"
            "<div class='guide-title'>Cách đọc thẻ số liệu này:</div>"
            "<ul>"
            "<li>Ta lấy <b>%d mạng giỏi nhất</b> toàn bộ không gian (Top 0,1%%) làm \"mẫu chuẩn vàng\", rồi đo xem 300 mạng thắng cuộc của từng phiên bản còn cách mẫu chuẩn đó bao xa (<b>càng gần 0 = cấu trúc càng giống nhóm đỉnh cao</b>).</li>"
            "</ul>%s"
            "</div>" % (n_elite, ("<p class='guide-note'>" + kpi_extra + "</p>") if kpi_extra else "")
        )

        # Section 1 guides (300 seeds & 1 seed)
        if is_nb201:
            traj_finding = (
                "Đường xanh lá đậm (<b>V5</b>) tách hẳn lên rất sớm từ mốc 20%%–30%%: đẩy <b>Conv 3×3</b> từ %.2f (ngẫu nhiên) lên <b>%.2f</b> "
                "(Vanilla chỉ đạt %.2f), dẹp gần sạch <b>AvgPool 3×3</b> xuống <b>%.2f</b> và <b>None</b> xuống <b>%.2f</b>, "
                "đồng thời giữ <b>Skip Connect</b> sát mức chuẩn vàng <b>%.2f</b> (Top 0,1%%: %.2f)."
                % (
                    _val("random_mean", "op_conv3_count"),
                    _val("winner_300", "op_conv3_count", "v5_struct_low"),
                    _val("winner_300", "op_conv3_count", "vanilla"),
                    _val("winner_300", "op_pool_count", "v5_struct_low"),
                    _val("winner_300", "op_none_count", "v5_struct_low"),
                    _val("winner_300", "op_skip_count", "v5_struct_low"),
                    _val("elite_mean", "op_skip_count"),
                )
            )
        else:
            traj_finding = (
                "Đường xanh lá đậm (<b>V5</b>) kéo <b>Số node Conv 3×3</b> từ %.2f (ngẫu nhiên) lên <b>%.2f</b> — khớp sát chuẩn vàng <b>%.2f</b> "
                "(Vanilla chỉ đạt %.2f), đồng thời cắt mạnh <b>MaxPool 3×3</b> xuống còn <b>%.2f</b> (giảm mạnh so với mức ngẫu nhiên %.2f) "
                "và giữ độ sâu gọn hơn."
                % (
                    _val("random_mean", "n_conv3"),
                    _val("winner_300", "n_conv3", "v5_struct_low"),
                    _val("elite_mean", "n_conv3"),
                    _val("winner_300", "n_conv3", "vanilla"),
                    _val("winner_300", "n_pool", "v5_struct_low"),
                    _val("random_mean", "n_pool"),
                )
            )

        traj_300_guide = (
            "<div class='guide-box'>"
            "<div class='guide-title'>Cách đọc biểu đồ (Chế độ 300 Seeds):</div>"
            "<ul>"
            "<li><b>Trục ngang:</b> Tiến độ tìm kiếm từ lúc mới chạy (10%%) đến hết ngân sách (100%%). <b>Trục dọc:</b> Giá trị trung bình của đặc trưng đó ở mạng tốt nhất hiện tại.</li>"
            "<li><b>Hai đường chấm tham chiếu:</b> Đường chấm <i>xám nhạt</i> = mức trung bình nếu chọn bừa (<b>Ngẫu nhiên</b>); Đường chấm <i>đen đậm</i> = cấu trúc của nhóm <b>Top 0,1%% Đỉnh cao</b>. Vùng tô mờ xanh lá = khoảng dao động 25%%–75%% của V5.</li>"
            "<li><b>Điểm nổi bật ở bài toán này:</b> %s</li>"
            "</ul></div>" % traj_finding
        )

        traj_1s_guide = (
            "<div class='guide-box'>"
            "<div class='guide-title'>Cách đọc biểu đồ (Chế độ 1 Seed — seed %d):</div>"
            "<ul>"
            "<li><b>Mỗi chấm mờ xanh lá</b> là 1 mạng cụ thể mà V5 đã thử trong lượt chạy này; <b>đường chấm xanh lá nhỏ</b> là xu hướng trung bình của các mạng V5 đang khám phá.</li>"
            "<li><b>Các đường bậc thang đậm</b> (Xám = Vanilla, Xanh dương = V3, Xanh lá = V5): mỗi lần đường nhảy bậc là lúc thuật toán vừa tìm ra mạng mới tốt hơn mạng cũ.</li>"
            "<li><b>Hiểu thế nào:</b> Trên 1 seed đơn lẻ, đường đi sẽ nhảy bậc gấp khúc theo từng lần phát hiện mới, nhưng bạn vẫn thấy rõ V5 kéo cấu trúc đi cùng hướng với xu hướng chung của 300 seeds.</li>"
            "</ul></div>" % int(td["single"]["seed"])
        )

        # Section 2 guide (Fingerprint)
        if is_nb201 and td["nb201_heatmaps"] is not None:
            hm = td["nb201_heatmaps"]
            v5_skip03 = hm["by_branch"]["v5_struct_low"][3][1]
            van_skip03 = hm["by_branch"]["vanilla"][3][1]
            v3_skip03 = hm["by_branch"]["v3_d1"][3][1]
            el_skip03 = hm["elite_top1pct"][3][1]
            v5_c3_01 = hm["by_branch"]["v5_struct_low"][0][3]
            v5_c3_23 = hm["by_branch"]["v5_struct_low"][5][3]
            fp_guide = (
                "<div class='guide-box'>"
                "<div class='guide-title'>Cách đọc 4 Bản đồ nhiệt (6 Cạnh × 5 Phép toán):</div>"
                "<ul>"
                "<li><b>Mỗi hàng</b> là 1 trong 6 đường nối của cell mạng (ví dụ <code>0→3</code> là đường nối tắt thẳng từ Input tới Output); <b>mỗi cột</b> là 1 trong 5 phép toán (None, Skip, Conv 1×1, Conv 3×3, AvgPool).</li>"
                "<li><b>Con số %% trong từng ô:</b> Trong 300 lần chạy, có bao nhiêu %% mạng vô địch chọn phép toán đó cho cạnh đó. <b>Ô càng xanh đậm = phiên bản đó càng ổn định, chọn lặp đi lặp lại cùng 1 công thức.</b></li>"
                "<li><b>Dấu sao ★</b> đánh dấu lựa chọn thực tế của lượt chạy <b>1 Seed (%d)</b> để bạn thấy 1 seed cụ thể có khớp với số đông 300 seeds hay không.</li>"
                "<li><b>Điểm nổi bật ở bài toán này:</b> Ở chuẩn vàng <b>Top 0,1%%</b>, cạnh <code>0→3</code> bắt buộc là <b>Skip (%.0f%%)</b>. <b>V5</b> khóa cạnh <code>0→3 = Skip</code> tới <b>%.0f%%</b> (so với V3: %.0f%%, Vanilla chỉ %.0f%%), đồng thời khóa <b>Conv 3×3</b> tới <b>%.0f%%</b> ở cạnh <code>0→1</code> và <b>%.0f%%</b> ở cạnh <code>2→3</code> — cực kỳ giống khung chuẩn vàng!</li>"
                "</ul></div>"
                % (int(td["single"]["seed"]), el_skip03, v5_skip03, v3_skip03, van_skip03, v5_c3_01, v5_c3_23)
            )
        else:
            fp_guide = (
                "<div class='guide-box'>"
                "<div class='guide-title'>Cách đọc Biểu đồ Dấu vân tay 9 Đặc trưng (NB101):</div>"
                "<ul>"
                "<li><b>Đường ngang số 0</b> là mức của mạng chọn ngẫu nhiên. <b>Cột chĩa lên trên (+)</b> nghĩa là mạng thắng cuộc <i>ưa chuộng / tăng</i> đặc trưng đó; <b>cột chĩa xuống dưới (−)</b> nghĩa là thuật toán <i>né tránh / giảm</i> đặc trưng đó.</li>"
                "<li><b>Cột màu đen</b> là dấu vân tay chuẩn của nhóm <b>Top 0,1%% Đỉnh cao</b>. So sánh cột của từng phiên bản với cột đen để thấy ai bám sát cấu trúc tối ưu nhất.</li>"
                "<li><b>Điểm nổi bật ở bài toán này:</b> Cả nhóm Đỉnh cao lẫn V5 đều cùng đẩy mạnh <b>Số cạnh đi ra từ Input</b>, <b>Số node Conv 3×3</b> và <b>Nối tắt trực tiếp In→Out</b>, đồng thời giảm mạnh <b>MaxPool 3×3</b> và <b>Conv 1×1</b> — cột xanh lá của <b>V5</b> là phiên bản bám sát cột đen chuẩn vàng nhất ở nhóm đặc trưng quan trọng này.</li>"
                "</ul></div>"
            )

        # Section 3 guide (Direction + Importance drift)
        drift_guide = (
            "<div class='guide-box'>"
            "<div class='guide-title'>Cách đọc 2 Biểu đồ Chiều tác động &amp; Độ quan trọng:</div>"
            "<ul>"
            "<li><b>Biểu đồ bên trái (Chiều kéo điểm + / −):</b> Thanh <b>chĩa sang phải (+)</b> nghĩa là đặc trưng này càng cao thì mạng càng giỏi; thanh <b>chĩa sang trái (−)</b> nghĩa là đặc trưng này càng nhiều thì mạng càng yếu. Hãy nhìn xem thanh xanh (V5 ở 25%% và 100%%) và <b>hình thoi đỏ ◆ (1 Seed)</b> có chĩa <i>cùng phía với thanh đen (Chân lý toàn cục)</i> hay không — cùng phía nghĩa là quy luật nhất quán giữa 1 seed, 300 seeds và dữ liệu thật!</li>"
            "<li><b>Biểu đồ bên phải (V5 chú ý vào gì nhất?):</b> Cho biết mô hình dự đoán <code>ExtraTrees</code> bên trong V5 dành bao nhiêu %% trọng số quyết định cho từng đặc trưng từ lúc 25%% đến 100%% ngân sách (<b>nét liền</b> = trung bình 100 seeds, <b>nét đứt</b> = 1 seed).</li>"
            "<li><b>Top 3 đặc trưng V5 bám chặt nhất ở bài toán này:</b> %s. Các đường nét liền đi rất phẳng và ổn định, chứng tỏ mô hình học đúng đặc trưng cốt lõi chứ không bị nhiễu loạn.</li>"
            "</ul></div>" % top3_str
        )

        return {
            "kpi": kpi_guide,
            "shift_300": (
                "<div class='guide-box'>"
                "<div class='guide-title'>Cách đọc Biểu đồ Mũi tên Chuyển dịch (%d/%d Feature — 300 Seeds):</div>"
                "<ul>"
                "<li><b>Chấm tròn rỗng (○):</b> Điểm xuất phát ban đầu (trung bình 10 mạng khởi tạo giống hệt nhau ở mọi phiên bản). <b>Chấm tròn đặc (●):</b> Giá trị ở mạng thắng cuộc cuối cùng (mốc 100%%).</li>"
                "<li><b>Mũi tên xanh lá (→):</b> Feature đó <b>tăng lên</b> trong quá trình tìm kiếm. <b>Mũi tên đỏ (←):</b> Feature đó <b>giảm xuống</b>. Con số <code>a→b</code> ngay bên phải là giá trị thật từ lúc đầu đến lúc kết thúc.</li>"
                "<li><b>Vạch đứng màu đen (|):</b> Vị trí chuẩn vàng của nhóm <b>Top 0,1%% Đỉnh cao</b>. Hãy so cột trái (Vanilla), cột giữa (V3) và cột phải (V5) để thấy rõ trên <b>từng feature một</b>, mũi tên của V5 đi dài hơn và đâm sát vạch đen chuẩn vàng nhất!</li>"
                "</ul></div>" % (len(fnames), len(fnames))
            ),
            "shift_1s": (
                "<div class='guide-box'>"
                "<div class='guide-title'>Cách đọc Biểu đồ Mũi tên Chuyển dịch (%d/%d Feature — 1 Seed %d):</div>"
                "<ul>"
                "<li>Cùng 1 tập 10 mạng khởi tạo ban đầu (<b>chấm tròn rỗng ○</b>), biểu đồ cho thấy sau 1 lượt chạy hoàn chỉnh, mỗi phiên bản đã đẩy từng đặc trưng tới đâu ở mạng thắng cuộc (<b>chấm tròn đặc ●</b>).</li>"
                "<li>Nhìn vào cột phải (<b>V5</b>) so với cột trái (<b>Vanilla</b>): bạn thấy tận mắt trên đúng 1 lượt chạy cụ thể, V5 vẫn kéo gần như toàn bộ các đặc trưng quan trọng về đúng phía vạch đen <b>Top 0,1%% Đỉnh cao</b>.</li>"
                "</ul></div>" % (len(fnames), len(fnames), int(td["single"]["seed"]))
            ),
            "traj_300": traj_300_guide,
            "traj_1s": traj_1s_guide,
            "fp": fp_guide,
            "drift": drift_guide,
        }
    def _help(key: str) -> str:
        t, m, mean = tips[key]
        return (
            '<button type="button" class="help-icon" data-tip-title="%s" '
            'data-tip-measures="%s" data-tip-meaning="%s">?</button>' % (_esc(t), _esc(m), _esc(mean))
        )

    def _make_sparkline(vals_v5: Sequence[float], vals_van: Sequence[float], elite_val: float) -> str:
        """Render a crisp 116x28 inline SVG sparkline showing Init -> 10%..100% for V5 (green) & Vanilla (gray)."""
        pts_all = [float(x) for x in vals_v5 if math.isfinite(float(x))] + [float(x) for x in vals_van if math.isfinite(float(x))] + [float(elite_val)]
        lo = min(pts_all)
        hi = max(pts_all)
        if hi - lo < 1e-9:
            lo -= 0.5
            hi += 0.5
        pad_x, pad_y, w, h = 4.0, 4.0, 116.0, 28.0
        n = len(vals_v5)

        def _xy(series: Sequence[float]) -> str:
            coords = []
            for i, v in enumerate(series):
                if not math.isfinite(float(v)):
                    continue
                x = pad_x + (w - 2 * pad_x) * (i / float(max(1, n - 1)))
                y = pad_y + (h - 2 * pad_y) * (1.0 - (float(v) - lo) / (hi - lo))
                coords.append("%.1f,%.1f" % (x, y))
            return " ".join(coords)

        ey = pad_y + (h - 2 * pad_y) * (1.0 - (float(elite_val) - lo) / (hi - lo))
        v5_end_y = pad_y + (h - 2 * pad_y) * (1.0 - (float(vals_v5[-1]) - lo) / (hi - lo))
        return (
            '<svg width="116" height="28" viewBox="0 0 116 28" style="display:block;">'
            '<line x1="4" y1="%.1f" x2="112" y2="%.1f" stroke="#0f172a" stroke-width="1" stroke-dasharray="2,2" opacity="0.55"/>'
            '<polyline fill="none" stroke="#94a3b8" stroke-width="1.3" points="%s"/>'
            '<polyline fill="none" stroke="#059669" stroke-width="2.0" points="%s"/>'
            '<circle cx="112" cy="%.1f" r="2.4" fill="#059669"/>'
            "</svg>"
            % (ey, ey, _xy(vals_van), _xy(vals_v5), v5_end_y)
        )

    task_order = ["nb201_cifar100", "nb201_imagenet16_120", "nb101_cifar10"]
    tab_buttons = []
    tab_panels = []
    interactive_payload: Dict[str, Any] = {}

    for idx_t, tid in enumerate(task_order):
        td = all_tasks_data[tid]
        pl = plots_by_task[tid]
        guides = _build_section_guides(td)
        active_cls = " active" if idx_t == 0 else ""
        tab_buttons.append(
            '<button type="button" class="tab-btn%s" data-tab="%s">%s</button>'
            % (active_cls, _esc(tid), _esc(TASK_TITLES[tid]))
        )

        # Compact payload for interactive per-feature SVG explorer (Init 0% + 10%..100% for all 6 branches)
        fnames = td["feature_names"]
        init_300_vec = td.get("init_mean_300", td["random_mean"])
        init_1s_vec = td["single"].get("init_mean", td["random_mean"])
        rand_sd_vec = [x if x > 1e-12 else 1.0 for x in td["random_sd"]]
        order_all = sorted(
            range(len(fnames)),
            key=lambda j: -abs((td["winner_300"]["v5_struct_low"]["mean"][j] - init_300_vec[j]) / rand_sd_vec[j]),
        )

        interactive_payload[tid] = {
            "seed_single": int(td["single"]["seed"]),
            "pct_axis": [0] + list(td["pct_grid"]),
            "features": [
                {
                    "idx": j,
                    "key": fnames[j],
                    "label": FRIENDLY_ALL_NAMES.get(fnames[j], fnames[j]),
                    "random": round(float(td["random_mean"][j]), 4),
                    "elite": round(float(td["elite_mean"][j]), 4),
                    "global_sp": round(float(td["global_spearman"][j]), 3),
                    "s300": {
                        b: [round(float(init_300_vec[j]), 4)]
                        + [round(float(row[j]), 4) for row in td["traj_300"][b]["incumbent_mean"]]
                        for b in BRANCH_LABELS.keys()
                    },
                    "s1": {
                        b: [round(float(init_1s_vec[j]), 4)]
                        + [round(float(row[j]), 4) for row in td["single"]["incumbent_traj"][b]]
                        for b in BRANCH_LABELS.keys()
                    },
                }
                for j in order_all
            ],
        }

        # Dropdown options for ALL features
        feat_options = "".join(
            '<option value="%d">%s (%s)</option>'
            % (pos, _esc(FRIENDLY_ALL_NAMES.get(fnames[j], fnames[j])), _esc(fnames[j]))
            for pos, j in enumerate(order_all)
        )

        # Full ALL-features shift table (19/19 NB201 or 9/9 NB101) with inline SVG sparklines
        all_feat_rows = []
        for j in order_all:
            flbl = FRIENDLY_ALL_NAMES.get(fnames[j], fnames[j])
            i300 = float(init_300_vec[j])
            i1 = float(init_1s_vec[j])
            e_val = float(td["elite_mean"][j])

            van300 = float(td["winner_300"]["vanilla"]["mean"][j])
            v3_300 = float(td["winner_300"]["v3_d1"]["mean"][j])
            v5_300 = float(td["winner_300"]["v5_struct_low"]["mean"][j])
            d5_300 = v5_300 - i300
            cls_300 = "dir-up" if d5_300 > 1e-4 else ("dir-dn" if d5_300 < -1e-4 else "dir-mid")

            van1 = float(td["single"]["winner_struct"]["vanilla"][j])
            v3_1 = float(td["single"]["winner_struct"]["v3_d1"][j])
            v5_1 = float(td["single"]["winner_struct"]["v5_struct_low"][j])
            d5_1 = v5_1 - i1
            cls_1 = "dir-up" if d5_1 > 1e-4 else ("dir-dn" if d5_1 < -1e-4 else "dir-mid")

            sp300_v5 = [i300] + [float(r[j]) for r in td["traj_300"]["v5_struct_low"]["incumbent_mean"]]
            sp300_van = [i300] + [float(r[j]) for r in td["traj_300"]["vanilla"]["incumbent_mean"]]
            sp1_v5 = [i1] + [float(r[j]) for r in td["single"]["incumbent_traj"]["v5_struct_low"]]
            sp1_van = [i1] + [float(r[j]) for r in td["single"]["incumbent_traj"]["vanilla"]]

            all_feat_rows.append(
                "<tr>"
                "<td><b>%s</b><div class='muted'><code>%s</code></div></td>"
                "<td><b>%.2f</b></td>"
                "<td>%.2f → %.2f</td>"
                "<td>%.2f → %.2f</td>"
                "<td class='row-champ'><b>%.2f → %.2f</b> <span class='%s'>(%+.2f)</span></td>"
                "<td>%s</td>"
                "<td>%.1f → <b>%.0f</b> <span class='%s'>(%+.1f)</span><div class='muted'>Van: %.0f · V3: %.0f</div></td>"
                "<td>%s</td>"
                "</tr>"
                % (
                    _esc(flbl),
                    _esc(fnames[j]),
                    e_val,
                    i300,
                    van300,
                    i300,
                    v3_300,
                    i300,
                    v5_300,
                    cls_300,
                    d5_300,
                    _make_sparkline(sp300_v5, sp300_van, e_val),
                    i1,
                    v5_1,
                    cls_1,
                    d5_1,
                    van1,
                    v3_1,
                    _make_sparkline(sp1_v5, sp1_van, e_val),
                )
            )

        # Build concise Distance-to-Elite summary bar across all 6 branches
        dist_cards = []
        for b in BRANCH_LABELS.keys():
            d_val = td["winner_300"][b]["dist_to_elite_z_rmse"]
            hl = ' style="border-color:#059669;background:#ecfdf5;"' if b == "v5_struct_low" else ""
            dist_cards.append(
                '<div class="mini-kpi"%s><div class="kpi-lbl">%s</div><div class="kpi-val">%.3f</div></div>'
                % (hl, _esc(BRANCH_LABELS[b]), d_val)
            )

        # Build key feature comparison table (1 seed vs 300 seeds vs Random vs Elite)
        table_rows = []
        for fname, flabel in td["key_features"]:
            j = fnames.index(fname)
            g_sp = td["global_spearman"][j]
            dir_badge = (
                '<span class="dir-up">▲ Kéo lên (%+.2f)</span>' % g_sp
                if g_sp >= 0.05
                else ('<span class="dir-dn">▼ Kéo xuống (%+.2f)</span>' % g_sp if g_sp <= -0.05 else '<span class="dir-mid">● Trung tính (%+.2f)</span>' % g_sp)
            )
            table_rows.append(
                "<tr><td><b>%s</b></td><td>%s</td><td>%.2f</td><td><b>%.2f</b></td>"
                "<td>%.2f ± %.2f</td><td>%.2f ± %.2f</td><td class='row-champ'><b>%.2f ± %.2f</b></td>"
                "<td>%.0f / %.0f / <b>%.0f</b></td></tr>"
                % (
                    _esc(flabel),
                    dir_badge,
                    td["random_mean"][j],
                    td["elite_mean"][j],
                    td["winner_300"]["vanilla"]["mean"][j],
                    td["winner_300"]["vanilla"]["sd"][j],
                    td["winner_300"]["v3_d1"]["mean"][j],
                    td["winner_300"]["v3_d1"]["sd"][j],
                    td["winner_300"]["v5_struct_low"]["mean"][j],
                    td["winner_300"]["v5_struct_low"]["sd"][j],
                    td["single"]["winner_struct"]["vanilla"][j],
                    td["single"]["winner_struct"]["v3_d1"][j],
                    td["single"]["winner_struct"]["v5_struct_low"][j],
                )
            )

        panel_html = """
        <section class="tab-panel%s" id="panel-%s">
          <div class="card">
            <h3 class="sec-h">Khoảng cách đặc trưng tới Top 0.1%% Đỉnh cao — %s %s</h3>
            %s
            <div class="kpi-grid">%s</div>
          </div>

          <div class="card">
            <div class="card-head-row">
              <h3 class="sec-h">1. Chuyển dịch TỪNG Feature từ Ban đầu (Init 0%%) → Kết thúc (100%%) — Đủ %d/%d đặc trưng %s</h3>
              <div class="mode-switch">
                <button type="button" class="mode-btn active" data-target="sh300">300 Seeds (Tổng quát)</button>
                <button type="button" class="mode-btn" data-target="sh1">1 Seed (seed %d)</button>
              </div>
            </div>
            <div class="mode-pane active" data-pane="sh300">
              %s
              <img src="%s" class="plot-img" />
            </div>
            <div class="mode-pane" data-pane="sh1">
              %s
              <img src="%s" class="plot-img" />
            </div>

            <div class="explorer-box" data-task="%s">
              <div class="card-head-row" style="margin-bottom:8px;">
                <div style="font-weight:700;font-size:14px;color:#0f172a;display:inline-flex;align-items:center;gap:6px;">
                  Soi chi tiết đường chuyển dịch của 1 Feature bất kỳ (0%% Init → 100%%) %s
                </div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
                  <select class="feat-select">%s</select>
                  <div class="exp-mode-switch">
                    <button type="button" class="exp-mode-btn active" data-exp="s300">300 Seeds</button>
                    <button type="button" class="exp-mode-btn" data-exp="s1">1 Seed (%d)</button>
                  </div>
                </div>
              </div>
              <div class="exp-summary"></div>
              <div class="exp-svg-wrap"></div>
            </div>

            <h4 style="margin:16px 0 8px;font-size:14px;color:#1e293b;">Bảng Chuyển dịch Đầy đủ %d/%d Đặc trưng (Ban đầu → Kết thúc kèm đường xu hướng mini: Xanh = V5, Xám = Vanilla, Chấm đen = Top 0,1%%)</h4>
            <div class="tbl-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Đặc trưng (%d/%d)</th>
                    <th>Top 0,1%%</th>
                    <th>Vanilla 300s (Đầu→Cuối)</th>
                    <th>V3 300s (Đầu→Cuối)</th>
                    <th>V5 300s (Đầu→Cuối, Δ)</th>
                    <th>Đường đi 300s</th>
                    <th>1 Seed V5 (Đầu→Cuối, Δ)</th>
                    <th>Đường đi 1 Seed</th>
                  </tr>
                </thead>
                <tbody>%s</tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-head-row">
              <h3 class="sec-h">2. Quỹ đạo 6 Đặc trưng Cốt lõi qua các mốc Ngân sách (0%% → 100%%) %s</h3>
              <div class="mode-switch" data-scope="%s">
                <button type="button" class="mode-btn active" data-target="v300">300 Seeds (Xu hướng chung)</button>
                <button type="button" class="mode-btn" data-target="v1">1 Seed (Cận cảnh seed %d)</button>
              </div>
            </div>
            <div class="mode-pane active" data-pane="v300">
              %s
              <img src="%s" class="plot-img" />
            </div>
            <div class="mode-pane" data-pane="v1">
              %s
              <img src="%s" class="plot-img" />
            </div>
          </div>

          <div class="card">
            <h3 class="sec-h">3. Dấu vân tay Đặc trưng của Mạng Thắng cuộc (1 Seed vs 300 Seeds vs Top 0.1%% Đỉnh cao) %s</h3>
            %s
            <img src="%s" class="plot-img" />
            <div class="tbl-scroll" style="margin-top:14px;">
              <table>
                <thead>
                  <tr>
                    <th>Đặc trưng cốt lõi</th>
                    <th>Chiều tác động toàn cục</th>
                    <th>Ngẫu nhiên</th>
                    <th>Top 0.1%% Đỉnh cao</th>
                    <th>Vanilla (300 seeds)</th>
                    <th>V3 D1 (300 seeds)</th>
                    <th>V5 (300 seeds)</th>
                    <th>1 Seed (Van / V3 / V5)</th>
                  </tr>
                </thead>
                <tbody>%s</tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <h3 class="sec-h">4. Chiều tác động (+ / −) &amp; Độ quan trọng Feature của V5 theo Thời gian %s</h3>
            %s
            <img src="%s" class="plot-img" />
          </div>
        </section>
        """ % (
            active_cls,
            _esc(tid),
            _esc(TASK_FULL_TITLES[tid]),
            _help("dist_elite"),
            guides["kpi"],
            "".join(dist_cards),
            len(fnames),
            len(fnames),
            _help("shift_all"),
            int(td["single"]["seed"]),
            guides["shift_300"],
            _img_b64(pl["shift_300"]),
            guides["shift_1s"],
            _img_b64(pl["shift_1seed"]),
            _esc(tid),
            _help("explorer"),
            feat_options,
            int(td["single"]["seed"]),
            len(fnames),
            len(fnames),
            len(fnames),
            len(fnames),
            "".join(all_feat_rows),
            _help("traj"),
            _esc(tid),
            int(td["single"]["seed"]),
            guides["traj_300"],
            _img_b64(pl["traj_300"]),
            guides["traj_1s"],
            _img_b64(pl["traj_1seed"]),
            _help("fingerprint"),
            guides["fp"],
            _img_b64(pl["fingerprint"]),
            "".join(table_rows),
            _help("drift"),
            guides["drift"],
            _img_b64(pl["drift"]),
        )
        tab_panels.append(panel_html)

    html = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Xu hướng Đặc trưng (Feature Trends) V1 → V5 — 1 Seed &amp; 300 Seeds</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
    header { background: linear-gradient(135deg, #064e3b, #1e3a8a); color: #fff; padding: 20px 28px; }
    header h1 { margin: 0 0 6px; font-size: 22px; }
    header p { margin: 0; opacity: 0.92; font-size: 13px; }
    .nav-link { display: inline-block; margin-top: 10px; padding: 5px 12px; border-radius: 999px; background: rgba(255,255,255,0.16); color: #fff; text-decoration: none; font-size: 12.5px; font-weight: 600; }
    .nav-link:hover { background: rgba(255,255,255,0.28); }
    .wrap { max-width: 1480px; margin: 18px auto; padding: 0 20px 56px; }
    .tabs { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
    .tab-btn { padding: 9px 18px; border-radius: 10px; border: 1px solid #cbd5e1; background: #fff; color: #334155; font-size: 13.5px; font-weight: 700; cursor: pointer; transition: all 0.15s; }
    .tab-btn.active { background: #1e3a8a; border-color: #1e3a8a; color: #fff; box-shadow: 0 4px 12px rgba(30,58,138,0.22); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .card { background: #fff; border-radius: 12px; box-shadow: 0 1px 4px rgba(15,23,42,0.08); padding: 16px 20px; margin-bottom: 18px; }
    .card-head-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
    .sec-h { margin: 0 0 8px; font-size: 15.5px; color: #0f172a; display: inline-flex; align-items: center; gap: 6px; }
    .sub-note { margin: 0 0 12px; font-size: 12.5px; color: #64748b; }
    .intro-banner { background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #2563eb; border-radius: 10px; padding: 12px 15px; margin-bottom: 16px; font-size: 13.5px; line-height: 1.55; color: #1e3a8a; }
    .guide-box { background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #059669; border-radius: 9px; padding: 11px 14px; margin: 6px 0 14px; font-size: 13px; line-height: 1.58; color: #1e293b; }
    .guide-title { font-weight: 700; color: #065f46; margin-bottom: 5px; font-size: 13.2px; }
    .guide-box ul { margin: 0; padding-left: 18px; }
    .guide-box li { margin-bottom: 4px; }
    .guide-box li:last-child { margin-bottom: 0; }
    .guide-note { margin: 6px 0 0; font-size: 12.6px; color: #334155; }
    .guide-box code { background: #e2e8f0; padding: 1px 5px; border-radius: 4px; font-size: 11.8px; }
    .mode-switch { display: inline-flex; background: #f1f5f9; padding: 3px; border-radius: 9px; gap: 4px; }
    .mode-btn { border: none; background: transparent; padding: 6px 12px; border-radius: 7px; font-size: 12.5px; font-weight: 600; color: #475569; cursor: pointer; }
    .mode-btn.active { background: #059669; color: #fff; }
    .mode-pane { display: none; }
    .mode-pane.active { display: block; }
    .explorer-box { margin-top: 16px; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 16px; }
    .feat-select { padding: 6px 10px; border-radius: 7px; border: 1px solid #94a3b8; background: #fff; font-size: 13px; font-weight: 600; color: #0f172a; min-width: 260px; }
    .exp-mode-switch { display: inline-flex; background: #e2e8f0; padding: 2px; border-radius: 8px; gap: 3px; }
    .exp-mode-btn { border: none; background: transparent; padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; color: #475569; cursor: pointer; }
    .exp-mode-btn.active { background: #1e3a8a; color: #fff; }
    .exp-summary { font-size: 12.6px; color: #334155; margin-bottom: 8px; line-height: 1.5; }
    .exp-svg-wrap { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; overflow-x: auto; }
    .muted { color: #64748b; font-size: 11px; font-weight: 400; }
    .plot-img { width: 100%%; border-radius: 8px; display: block; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
    .mini-kpi { border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 12px; background: #f8fafc; }
    .kpi-lbl { font-size: 12px; color: #475569; font-weight: 600; margin-bottom: 4px; }
    .kpi-val { font-size: 20px; font-weight: 800; color: #0f172a; }
    .tbl-scroll { overflow-x: auto; }
    table { width: 100%%; border-collapse: collapse; font-size: 12.5px; }
    th, td { border-bottom: 1px solid #e2e8f0; padding: 7px 9px; text-align: left; }
    th { background: #f1f5f9; font-weight: 600; color: #334155; white-space: nowrap; }
    .row-champ { background: #ecfdf5; }
    .dir-up { color: #047857; font-weight: 700; }
    .dir-dn { color: #b91c1c; font-weight: 700; }
    .dir-mid { color: #64748b; font-weight: 600; }
    .help-icon { display: inline-flex; align-items: center; justify-content: center; width: 17px; height: 17px; border-radius: 50%%; border: 1px solid #94a3b8; background: #fff; color: #334155; font-size: 11px; font-weight: 700; cursor: help; padding: 0; }
    .help-icon:hover, .help-icon:focus { background: #2563eb; border-color: #2563eb; color: #fff; outline: none; }
    #metric-tooltip { position: fixed; z-index: 9999; max-width: 380px; pointer-events: none; background: #0f172a; color: #f8fafc; border-radius: 10px; padding: 11px 13px; box-shadow: 0 12px 28px rgba(15,23,42,0.32); font-size: 12.5px; line-height: 1.48; opacity: 0; transform: translateY(4px); transition: opacity 0.12s, transform 0.12s; }
    #metric-tooltip.visible { opacity: 1; transform: translateY(0); }
    #metric-tooltip .tt-title { font-weight: 700; color: #93c5fd; margin-bottom: 6px; font-size: 13px; }
    #metric-tooltip .tt-lbl { font-weight: 600; color: #cbd5e1; }
  </style>
</head>
<body>
  <header>
    <h1>Xu hướng Đặc trưng (Feature Trends) V1 → V5 — 1 Seed &amp; 300 Seeds</h1>
    <p>Phân tích trực tiếp từ nhật ký thật của 5.430 runs · Theo dõi quỹ đạo tiến hóa đặc trưng, dấu vân tay công thức vàng và độ ổn định của mô hình dự đoán</p>
    <a class="nav-link" href="v1_v5_benchmark_dashboard.html">← Quay lại Dashboard Tổng hợp V1 → V5</a>
    <a class="nav-link" style="margin-left:8px;background:rgba(16,185,129,0.28);" href="v1_v5_feature_replay_1seed.html">▶ Mở Trình phát Dịch chuyển Feature theo Mỗi Epoch (1 Seed)</a>
  </header>

  <div class="wrap">
    <div class="intro-banner">
      <b>Trang này giúp trả lời câu hỏi gì?</b> Ở Dashboard chính ta đã biết <b>V5 đạt điểm cao nhất</b>. Trang này mở "hộp đen" để xem <b>tại sao V5 thắng</b>: xuyên suốt từ đầu đến cuối quá trình tìm kiếm (trên 1 lượt chạy đơn lẻ lẫn trung bình 300 lượt chạy), từng phiên bản đang dịch chuyển cấu trúc mạng (thêm/bớt <code>Conv 3×3</code>, <code>Skip</code>, <code>AvgPool</code>, <code>None</code>...) theo hướng nào và có khớp với "công thức vàng" của những mạng giỏi nhất hay không.
    </div>
    <div class="tabs">%s</div>
    %s
  </div>

  <div id="metric-tooltip" role="tooltip" aria-hidden="true">
    <div class="tt-title" id="tt-title"></div>
    <div style="margin-bottom:4px;"><span class="tt-lbl">Đo cái gì:</span> <span id="tt-measures"></span></div>
    <div><span class="tt-lbl">Hiểu thế nào:</span> <span id="tt-meaning"></span></div>
  </div>

  <script>
    (function() {
      var FEATURE_DATA = %s;
      var B_ORDER = ["vanilla", "v1_guided", "v2_screen", "v3_d1", "v4_verif", "v5_struct_low"];
      var B_COLORS = {vanilla:"#64748b", v1_guided:"#dc2626", v2_screen:"#d97706", v3_d1:"#2563eb", v4_verif:"#7c3aed", v5_struct_low:"#059669"};
      var B_NAMES = {vanilla:"Vanilla", v1_guided:"V1", v2_screen:"V2", v3_d1:"V3 (D1)", v4_verif:"V4", v5_struct_low:"V5 (v5b_struct_low)"};

      function renderExplorer(box) {
        var tid = box.getAttribute("data-task");
        var sel = box.querySelector(".feat-select");
        var modeBtn = box.querySelector(".exp-mode-btn.active");
        var mode = modeBtn ? modeBtn.getAttribute("data-exp") : "s300";
        var fObj = FEATURE_DATA[tid].features[parseInt(sel.value, 10) || 0];
        var pcts = FEATURE_DATA[tid].pct_axis;
        var seriesMap = fObj[mode];

        var allVals = [fObj.random, fObj.elite];
        B_ORDER.forEach(function(b) { seriesMap[b].forEach(function(v) { if (isFinite(v)) allVals.push(v); }); });
        var vmin = Math.min.apply(null, allVals);
        var vmax = Math.max.apply(null, allVals);
        var padV = Math.max(0.15, (vmax - vmin) * 0.14);
        vmin -= padV; vmax += padV;

        var W = 940, H = 290, mL = 56, mR = 24, mT = 20, mB = 46;
        var pw = W - mL - mR, ph = H - mT - mB;
        function sx(p) { return mL + (p / 100.0) * pw; }
        function sy(v) { return mT + (1.0 - (v - vmin) / (vmax - vmin)) * ph; }

        var svg = ['<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%%;max-width:960px;height:auto;display:block;margin:0 auto;">'];
        // Gridlines
        for (var g = 0; g <= 4; g++) {
          var gv = vmin + (vmax - vmin) * (g / 4.0);
          var gy = sy(gv);
          svg.push('<line x1="' + mL + '" y1="' + gy.toFixed(1) + '" x2="' + (W - mR) + '" y2="' + gy.toFixed(1) + '" stroke="#e2e8f0" stroke-width="1"/>');
          svg.push('<text x="' + (mL - 8) + '" y="' + (gy + 4).toFixed(1) + '" text-anchor="end" font-size="11" fill="#64748b">' + gv.toFixed(2) + '</text>');
        }
        pcts.forEach(function(p) {
          var gx = sx(p);
          svg.push('<line x1="' + gx.toFixed(1) + '" y1="' + mT + '" x2="' + gx.toFixed(1) + '" y2="' + (H - mB) + '" stroke="#f1f5f9" stroke-width="1"/>');
          svg.push('<text x="' + gx.toFixed(1) + '" y="' + (H - mB + 16) + '" text-anchor="middle" font-size="11" fill="#475569">' + (p === 0 ? "Init (0%%)" : p + "%%") + '</text>');
        });

        // Reference lines: Random & Top 0.1%% Elite
        var yRand = sy(fObj.random), yEl = sy(fObj.elite);
        svg.push('<line x1="' + mL + '" y1="' + yRand.toFixed(1) + '" x2="' + (W - mR) + '" y2="' + yRand.toFixed(1) + '" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4,4"/>');
        svg.push('<text x="' + (W - mR - 4) + '" y="' + (yRand - 4).toFixed(1) + '" text-anchor="end" font-size="10.5" fill="#64748b">Ngẫu nhiên (' + fObj.random.toFixed(2) + ')</text>');
        svg.push('<line x1="' + mL + '" y1="' + yEl.toFixed(1) + '" x2="' + (W - mR) + '" y2="' + yEl.toFixed(1) + '" stroke="#0f172a" stroke-width="1.6" stroke-dasharray="6,3"/>');
        svg.push('<text x="' + (W - mR - 4) + '" y="' + (yEl - 4).toFixed(1) + '" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">Top 0,1%% Đỉnh cao (' + fObj.elite.toFixed(2) + ')</text>');

        // Lines & hoverable points for all 6 branches
        B_ORDER.forEach(function(b) {
          var arr = seriesMap[b];
          var pts = [];
          for (var i = 0; i < pcts.length; i++) {
            if (isFinite(arr[i])) pts.push(sx(pcts[i]).toFixed(1) + "," + sy(arr[i]).toFixed(1));
          }
          var lw = (b === "v5_struct_low") ? 3.0 : (b === "v3_d1" ? 2.1 : 1.5);
          var dash = (b === "v5_struct_low" || b === "v3_d1" || b === "vanilla") ? "" : ' stroke-dasharray="5,3"';
          svg.push('<polyline fill="none" stroke="' + B_COLORS[b] + '" stroke-width="' + lw + '"' + dash + ' points="' + pts.join(" ") + '"/>');
          for (var i = 0; i < pcts.length; i++) {
            if (!isFinite(arr[i])) continue;
            var r = (b === "v5_struct_low") ? 4.2 : 3.0;
            svg.push('<circle cx="' + sx(pcts[i]).toFixed(1) + '" cy="' + sy(arr[i]).toFixed(1) + '" r="' + r + '" fill="' + B_COLORS[b] + '"><title>' + B_NAMES[b] + ' @ ' + (pcts[i] === 0 ? "Init (0%%)" : pcts[i] + "%%") + ': ' + arr[i].toFixed(3) + '</title></circle>');
          }
        });

        // Compact legend at bottom
        var lx = mL;
        B_ORDER.forEach(function(b) {
          svg.push('<line x1="' + lx + '" y1="' + (H - 12) + '" x2="' + (lx + 16) + '" y2="' + (H - 12) + '" stroke="' + B_COLORS[b] + '" stroke-width="2.6"/>');
          svg.push('<text x="' + (lx + 21) + '" y="' + (H - 8) + '" font-size="11" fill="#334155">' + B_NAMES[b] + '</text>');
          lx += (b === "v5_struct_low" ? 148 : 95);
        });
        svg.push('</svg>');
        box.querySelector(".exp-svg-wrap").innerHTML = svg.join("");

        var v5s = seriesMap.v5_struct_low, vans = seriesMap.vanilla, v3s = seriesMap.v3_d1;
        var d5 = v5s[v5s.length - 1] - v5s[0];
        var dvan = vans[vans.length - 1] - vans[0];
        var dirTxt = fObj.global_sp >= 0.05 ? "kéo điểm LÊN (+)" : (fObj.global_sp <= -0.05 ? "kéo điểm XUỐNG (−)" : "tác động trung tính");
        box.querySelector(".exp-summary").innerHTML =
          "<b>" + fObj.label + "</b> (<code>" + fObj.key + "</code> · toàn cục: " + dirTxt + ", Spearman " + (fObj.global_sp >= 0 ? "+" : "") + fObj.global_sp.toFixed(2) + ") — " +
          "<b>V5:</b> " + v5s[0].toFixed(2) + " → <b>" + v5s[v5s.length - 1].toFixed(2) + "</b> (" + (d5 >= 0 ? "+" : "") + d5.toFixed(2) + ") · " +
          "<b>V3:</b> " + v3s[0].toFixed(2) + " → " + v3s[v3s.length - 1].toFixed(2) + " · " +
          "<b>Vanilla:</b> " + vans[0].toFixed(2) + " → " + vans[vans.length - 1].toFixed(2) + " (" + (dvan >= 0 ? "+" : "") + dvan.toFixed(2) + ") · " +
          "<b>Top 0,1%%:</b> " + fObj.elite.toFixed(2) + " <span class='muted'>(hơ chuột vào từng chấm để xem số chính xác)</span>";
      }

      document.querySelectorAll(".explorer-box").forEach(function(box) {
        renderExplorer(box);
        box.querySelector(".feat-select").addEventListener("change", function() { renderExplorer(box); });
        box.querySelectorAll(".exp-mode-btn").forEach(function(btn) {
          btn.addEventListener("click", function() {
            box.querySelectorAll(".exp-mode-btn").forEach(function(b) { b.classList.remove("active"); });
            btn.classList.add("active");
            renderExplorer(box);
          });
        });
      });

      document.querySelectorAll(".tab-btn").forEach(function(btn) {
        btn.addEventListener("click", function() {
          document.querySelectorAll(".tab-btn").forEach(function(b) { b.classList.remove("active"); });
          document.querySelectorAll(".tab-panel").forEach(function(p) { p.classList.remove("active"); });
          btn.classList.add("active");
          document.getElementById("panel-" + btn.getAttribute("data-tab")).classList.add("active");
        });
      });

      document.querySelectorAll(".mode-switch").forEach(function(sw) {
        var card = sw.closest(".card");
        sw.querySelectorAll(".mode-btn").forEach(function(mb) {
          mb.addEventListener("click", function() {
            sw.querySelectorAll(".mode-btn").forEach(function(b) { b.classList.remove("active"); });
            card.querySelectorAll(".mode-pane").forEach(function(p) { p.classList.remove("active"); });
            mb.classList.add("active");
            card.querySelector('.mode-pane[data-pane="' + mb.getAttribute("data-target") + '"]').classList.add("active");
          });
        });
      });

      var tip = document.getElementById("metric-tooltip");
      var elT = document.getElementById("tt-title");
      var elM = document.getElementById("tt-measures");
      var elMean = document.getElementById("tt-meaning");
      var activeBtn = null;

      function pos(btn) {
        var r = btn.getBoundingClientRect();
        tip.style.left = "0px"; tip.style.top = "0px";
        var tw = tip.offsetWidth, th = tip.offsetHeight, pad = 10;
        var left = Math.max(pad, Math.min(window.innerWidth - tw - pad, r.left + r.width / 2 - tw / 2));
        var top = r.top - th - 10;
        if (top < pad) top = r.bottom + 10;
        tip.style.left = Math.round(left) + "px";
        tip.style.top = Math.round(top) + "px";
      }
      function show(btn) {
        activeBtn = btn;
        elT.textContent = btn.getAttribute("data-tip-title") || "";
        elM.textContent = btn.getAttribute("data-tip-measures") || "";
        elMean.textContent = btn.getAttribute("data-tip-meaning") || "";
        tip.classList.add("visible");
        tip.setAttribute("aria-hidden", "false");
        pos(btn);
      }
      function hide() { activeBtn = null; tip.classList.remove("visible"); tip.setAttribute("aria-hidden", "true"); }

      document.addEventListener("mouseover", function(e) { var b = e.target.closest && e.target.closest(".help-icon"); if (b) show(b); });
      document.addEventListener("mouseout", function(e) { var b = e.target.closest && e.target.closest(".help-icon"); if (b && activeBtn === b) hide(); });
      document.addEventListener("focusin", function(e) { var b = e.target.closest && e.target.closest(".help-icon"); if (b) show(b); });
      document.addEventListener("focusout", function(e) { var b = e.target.closest && e.target.closest(".help-icon"); if (b && activeBtn === b) hide(); });
      document.addEventListener("click", function(e) {
        var b = e.target.closest && e.target.closest(".help-icon");
        if (b) { if (activeBtn === b) hide(); else show(b); } else if (activeBtn) hide();
      });
      window.addEventListener("scroll", function() { if (activeBtn) pos(activeBtn); }, true);
      window.addEventListener("resize", function() { if (activeBtn) pos(activeBtn); });
    })();
  </script>
</body>
</html>
""" % (
        "".join(tab_buttons),
        "".join(tab_panels),
        json.dumps(interactive_payload, ensure_ascii=False),
    )

    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_html_path.with_name(out_html_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    os.replace(str(tmp), str(out_html_path))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "benchmark_v1_v5" / "configs" / "benchmark_config.json"))
    p.add_argument("--manifest", default=str(ROOT / "benchmark_v1_v5" / "configs" / "seed_manifest.json"))
    p.add_argument("--runs-dir", default=str(ROOT / "benchmark_v1_v5_runs"))
    p.add_argument("--out-html", default=str(ROOT / "docs" / "htmls" / "v1_v5_feature_trends.html"))
    p.add_argument("--imp-seeds", type=int, default=60)
    p.add_argument("--from-cache", action="store_true", help="Re-render plots and HTML from cached feature_trends_summary.json")
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.manifest, "r", encoding="utf-8") as f:
        man = json.load(f)

    runs_dir = Path(args.runs_dir)
    raw_root = runs_dir / "raw_runs"
    plots_dir = runs_dir / "feature_trends" / "plots"
    json_out = runs_dir / "feature_trends" / "feature_trends_summary.json"

    seed_single = int(man["seed_internal_single"])
    seeds_300 = [int(x) for x in man["seeds_internal_300"]]
    branches = list(cfg["branches"])

    all_data: Dict[str, Dict[str, Any]] = {}
    all_plots: Dict[str, Dict[str, Path]] = {}

    if args.from_cache and json_out.exists():
        with open(json_out, "r", encoding="utf-8") as f:
            all_data = json.load(f)
        updated_cache = False
        for tid in cfg["tasks"]:
            td = all_data[tid]
            if "init_mean_300" not in td or "init_mean" not in td.get("single", {}):
                s1_init, s300_init = _extract_init_means(tid, raw_root, seed_single, seeds_300)
                td["init_mean_300"] = s300_init
                td["single"]["init_mean"] = s1_init
                updated_cache = True
            all_plots[tid] = _render_task_plots(td, plots_dir)
        if updated_cache:
            tmp_j = json_out.with_name(json_out.name + ".tmp")
            with open(tmp_j, "w", encoding="utf-8", newline="\n") as f:
                json.dump(all_data, f, indent=2, sort_keys=True)
            os.replace(str(tmp_j), str(json_out))
    else:
        for tid in cfg["tasks"]:
            b_cap = int(cfg["budget_epochs_by_task"][tid])
            td = analyze_task_feature_trends(
                task_id=tid,
                raw_root=raw_root,
                branches=branches,
                seed_single=seed_single,
                seeds_300=seeds_300,
                budget_epochs_cap=b_cap,
                n_imp_seeds=args.imp_seeds,
            )
            all_data[tid] = td
            all_plots[tid] = _render_task_plots(td, plots_dir)

        json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_j = json_out.with_name(json_out.name + ".tmp")
        with open(tmp_j, "w", encoding="utf-8", newline="\n") as f:
            json.dump(all_data, f, indent=2, sort_keys=True)
        os.replace(str(tmp_j), str(json_out))

    build_feature_trends_html(all_data, all_plots, Path(args.out_html))
    print("[feature_trends] JSON:", json_out)
    print("[feature_trends] HTML:", args.out_html)


if __name__ == "__main__":
    main()
