"""Extract full 20-seed step-by-step Multi-Fidelity traces for interactive convergence replay.

Runs all 7 branches from notebooks/v5_1_multifidelity_benchmark.ipynb across all 3 benchmarks
(nb201_cifar100, nb201_imagenet16_120, nb101_cifar10) and all 20 CRN seeds (60001..60020)
in parallel while preserving 100% bit-exact determinism (verified against
notebooks/v5_1_multifidelity_results.json).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selfmade import nb101 as nb101_mod
from v5.src.algorithms import AlgorithmConfig, RunResult, _select_incumbent_hash, run_algorithm
from v5.src.budget import AnytimeLogger, BudgetAccountant
from v5.src.data import load_report_only_test, load_search_space
from v5.src.operators import Candidate, PopMember, SpaceOperators, init_common, tournament_select
from v5.src.stats import compute_run_diagnostics

TASK_IDS: Tuple[str, ...] = ("nb201_cifar100", "nb201_imagenet16_120", "nb101_cifar10")
ALL_BRANCHES: Tuple[str, ...] = (
    "d1",
    "v5b_interleaved",
    "v5b_struct_low",
    "mf_v5_1_exploit",
    "mf_v5_1b_cons_ucb",
    "mf_v5_1c_local",
    "mf_v5_1cp_peak_ucb",
)
MF_VARIANTS: Tuple[str, ...] = (
    "mf_v5_1_exploit",
    "mf_v5_1b_cons_ucb",
    "mf_v5_1c_local",
    "mf_v5_1cp_peak_ucb",
)

STAGE_NAMES: Tuple[str, ...] = (
    "INIT_LOW",        # 0: 10 mang khoi tao do o E_low
    "INIT_PROM_HIGH",  # 1: Don k_init=2 mang khoi tao len E_high
    "WARMUP_LOW",      # 2: Warm-up D1 o E_low (< 16 mau)
    "SURR_LOW",        # 3: Vong chinh o E_low (Surrogate hoac D1)
    "PROM_HIGH",       # 4: Thang hang k_prom=2 tu Low Arc -> High Arc
    "TAIL_HIGH",       # 5: Vet ngan sach cuoi len High Arc
    "INIT_HIGH",       # 6: 10 mang khoi tao do thang E_high (d1)
    "SINGLE_HIGH",     # 7: Tien hoa Single-Fidelity E_high (d1)
)
STAGE_TO_ID = {name: idx for idx, name in enumerate(STAGE_NAMES)}

MODE_NAMES: Tuple[str, ...] = (
    "INIT",             # 0
    "PROMOTE",          # 1
    "TAIL_PROM",        # 2
    "WARMUP",           # 3
    "D1_SINGLE",        # 4
    "D1_NO_SURR",       # 5
    "ETR_UCB_PICK",     # 6
    "ETR_RAND_EXPLORE", # 7
    "EXPLOIT",          # 8
    "PEAK_REFINE",      # 9
    "PEAK_UCB",         # 10
    "UCB_TABU",         # 11
    "UCB_SCHED",        # 12
    "UCB_FALLBACK",     # 13
)
MODE_TO_ID = {name: idx for idx, name in enumerate(MODE_NAMES)}

_NB101_OPS = ("conv1x1-bn-relu", "conv3x3-bn-relu", "maxpool3x3")
_NB101_ALL_PAIRS = [(i, j) for i in range(6) for j in range(i + 1, 7)]

# Worker-local globals (populated once per worker process per task)
_WORKER_SPACE: Any = None
_WORKER_PCA_INFO: Optional[Dict[str, Any]] = None


# =============================================================================
# 1. Exact V5.1 -> V5.1c+ Multi-Fidelity Engine (bit-exact with notebook)
# =============================================================================

def fit_etr_forest(X_struct: np.ndarray, y_obs: np.ndarray, seed: int) -> ExtraTreesRegressor:
    model = ExtraTreesRegressor(
        n_estimators=100,
        min_samples_leaf=2,
        n_jobs=1,
        random_state=int(seed),
    )
    model.fit(np.asarray(X_struct, dtype=np.float32), np.asarray(y_obs, dtype=np.float64))
    return model


def get_local_attribution(
    model: ExtraTreesRegressor, x_struct: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x_struct, dtype=np.float32)
    n_trees = len(model.estimators_)
    phi = np.zeros(x.shape[0], dtype=np.float64)
    y_cur_trees = np.zeros(n_trees, dtype=np.float64)
    cur_leaves = np.zeros(n_trees, dtype=np.int32)
    root_sum = 0.0

    for t_idx, est in enumerate(model.estimators_):
        tr = est.tree_
        left, right = tr.children_left, tr.children_right
        feat, thresh = tr.feature, tr.threshold
        vals = tr.value[:, 0, 0]
        root_sum += float(vals[0])

        node = 0
        while left[node] != right[node]:
            f = int(feat[node])
            nxt = int(left[node]) if x[f] <= thresh[node] else int(right[node])
            phi[f] += float(vals[nxt] - vals[node])
            node = nxt
        y_cur_trees[t_idx] = float(vals[node])
        cur_leaves[t_idx] = int(node)

    return root_sum / float(n_trees), phi / float(n_trees), y_cur_trees, cur_leaves


def extract_forest_leaves_fast(
    model: ExtraTreesRegressor, X_tr: np.ndarray, y_tr: np.ndarray
) -> Dict[str, np.ndarray]:
    X_arr = np.asarray(X_tr, dtype=np.float32)
    y_arr = np.asarray(y_tr, dtype=np.float64)
    d = X_arr.shape[1]
    scale = np.maximum(X_arr.std(axis=0).astype(np.float64), 1e-6)
    leaf_matrix = model.apply(X_arr)

    lo_list, hi_list, cent_list = [], [], []
    val_list, lmax_list, n_list, tree_list, lnode_list = [], [], [], [], []

    for t_idx, est in enumerate(model.estimators_):
        tr = est.tree_
        left, right = tr.children_left, tr.children_right
        feat, thresh = tr.feature, tr.threshold
        vals = tr.value[:, 0, 0]
        n_nodes = tr.node_count

        lids = leaf_matrix[:, t_idx]
        uniq_lids, inv = np.unique(lids, return_inverse=True)
        n_uniq = len(uniq_lids)
        counts = np.bincount(inv, minlength=n_uniq)
        cent_sum = np.zeros((n_uniq, d), dtype=np.float64)
        np.add.at(cent_sum, inv, X_arr)
        cents_t = (cent_sum / counts[:, None]).astype(np.float32)
        lmax_t = np.full(n_uniq, -np.inf, dtype=np.float64)
        np.maximum.at(lmax_t, inv, y_arr)

        lid_pos = np.full(n_nodes, -1, dtype=np.int32)
        lid_pos[uniq_lids] = np.arange(n_uniq, dtype=np.int32)

        lo_cur = np.full(d, -np.inf, dtype=np.float64)
        hi_cur = np.full(d, np.inf, dtype=np.float64)

        def _dfs(node: int) -> None:
            lc = int(left[node])
            rc = int(right[node])
            if lc == rc:
                pos = int(lid_pos[node])
                if pos >= 0:
                    lo_list.append(lo_cur.copy())
                    hi_list.append(hi_cur.copy())
                    cent_list.append(cents_t[pos])
                    val_list.append(float(vals[node]))
                    lmax_list.append(float(lmax_t[pos]))
                    n_list.append(int(counts[pos]))
                    tree_list.append(t_idx)
                    lnode_list.append(node)
                return
            f = int(feat[node])
            th = float(thresh[node])
            old_hi = hi_cur[f]
            if th < old_hi:
                hi_cur[f] = th
            _dfs(lc)
            hi_cur[f] = old_hi
            old_lo = lo_cur[f]
            if th > old_lo:
                lo_cur[f] = th
            _dfs(rc)
            lo_cur[f] = old_lo

        _dfs(0)

    cent_mat = np.asarray(cent_list, dtype=np.float32)
    return {
        "scale": scale,
        "lo_mat": np.asarray(lo_list, dtype=np.float64),
        "hi_mat": np.asarray(hi_list, dtype=np.float64),
        "cent_mat": cent_mat,
        "cent_std": cent_mat.astype(np.float64) / scale[None, :],
        "val_vec": np.asarray(val_list, dtype=np.float64),
        "leaf_max_vec": np.asarray(lmax_list, dtype=np.float64),
        "n_vec": np.asarray(n_list, dtype=np.int32),
        "tree_vec": np.asarray(tree_list, dtype=np.int32),
        "leaf_node_vec": np.asarray(lnode_list, dtype=np.int32),
    }


def compute_subset_deltas(
    fl: Dict[str, np.ndarray], idx: np.ndarray, x_struct: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x_struct, dtype=np.float64)
    lo = fl["lo_mat"][idx]
    hi = fl["hi_mat"][idx]
    scale = fl["scale"]

    low_viol = np.isfinite(lo) & (x[None, :] <= lo)
    hi_viol = np.isfinite(hi) & (x[None, :] > hi)

    delta = np.zeros_like(lo)
    delta = np.where(low_viol, (lo + 0.1 * scale[None, :]) - x[None, :], delta)
    delta = np.where(hi_viol, hi - x[None, :], delta)
    dist = np.sum(np.abs(delta) / scale[None, :], axis=1)
    return delta, dist


class TabuLeafMemory:
    def __init__(self, r_tabu: float = 0.25, m_fail: int = 3, tenure: int = 6) -> None:
        self.r_tabu = float(r_tabu)
        self.m_fail = int(m_fail)
        self.tenure = int(tenure)
        self.entries: List[Dict[str, Any]] = []
        self.n_tabu_triggers: int = 0

    @staticmethod
    def _rms_dist(a: np.ndarray, b: np.ndarray) -> float:
        diff = a - b
        return float(np.sqrt(np.mean(diff * diff)))

    def active_mask(self, cent_std_mat: np.ndarray, step: int) -> np.ndarray:
        m = cent_std_mat.shape[0]
        mask = np.zeros(m, dtype=bool)
        active = [e for e in self.entries if step < e["tabu_until"]]
        if not active:
            return mask
        for e in active:
            diff = cent_std_mat - e["cent_std"][None, :]
            rms = np.sqrt(np.mean(diff * diff, axis=1))
            mask |= (rms < self.r_tabu)
        return mask

    def record(
        self,
        step: int,
        target_cent_std: Optional[np.ndarray],
        parent_val: float,
        child_val: float,
        best_before: float,
    ) -> None:
        if target_cent_std is None:
            return
        improved = (child_val > best_before + 1e-9) or (child_val > parent_val + 1e-4)

        best_e, best_d = None, 1e9
        for e in self.entries:
            d = self._rms_dist(e["cent_std"], target_cent_std)
            if d < self.r_tabu and d < best_d:
                best_d, best_e = d, e

        if best_e is None:
            best_e = {"cent_std": target_cent_std.copy(), "fails": 0, "tabu_until": -1}
            self.entries.append(best_e)

        if improved:
            best_e["fails"] = 0
            best_e["tabu_until"] = -1
        else:
            best_e["fails"] += 1
            if best_e["fails"] >= self.m_fail:
                best_e["tabu_until"] = int(step) + self.tenure
                best_e["fails"] = 0
                self.n_tabu_triggers += 1

        if len(self.entries) > 40:
            self.entries = [e for e in self.entries if step < e["tabu_until"] or e["fails"] > 0][-40:]


def ucb_escape_direction_fast(
    fl: Dict[str, np.ndarray],
    model: ExtraTreesRegressor,
    x_struct: np.ndarray,
    cur_leaves: np.ndarray,
    tabu_mask: Optional[np.ndarray],
    rng: random.Random,
    beta_esc: float = 1.5,
    n_sample: int = 50,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    not_cur = fl["leaf_node_vec"] != cur_leaves[fl["tree_vec"]]
    valid = np.where(not_cur & (~tabu_mask))[0] if tabu_mask is not None else np.where(not_cur)[0]
    if len(valid) == 0:
        valid = np.where(not_cur)[0]
    if len(valid) == 0:
        z = np.zeros_like(x_struct, dtype=np.float64)
        return z, z, None, {"ucb": 0.0, "mu": 0.0, "sig": 0.0, "target_cent_raw": None}

    k = min(int(n_sample), len(valid))
    picked = np.array(rng.sample(valid.tolist(), k), dtype=np.int32)
    cents = fl["cent_mat"][picked]

    preds = np.stack([est.predict(cents) for est in model.estimators_], axis=0)
    mu = preds.mean(axis=0)
    sig = preds.std(axis=0)
    ucb = mu + float(beta_esc) * sig

    best_i = int(np.argmax(ucb))
    leaf_id = int(picked[best_i])
    d_sub, _ = compute_subset_deltas(fl, np.array([leaf_id], dtype=np.int32), x_struct)
    d_vec = d_sub[0]
    conf = (np.abs(d_vec) > 1e-12).astype(np.float64)
    return d_vec, conf, fl["cent_std"][leaf_id], {
        "ucb": float(ucb[best_i]),
        "mu": float(mu[best_i]),
        "sig": float(sig[best_i]),
        "target_cent_raw": fl["cent_mat"][leaf_id].astype(np.float64),
    }


def direction_v5_1_single_tree(
    fl: Dict[str, np.ndarray],
    x_struct: np.ndarray,
    y_cur_trees: np.ndarray,
    cur_leaves: np.ndarray,
    rng: random.Random,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    n_trees = len(y_cur_trees)
    for t_idx in rng.sample(range(n_trees), min(6, n_trees)):
        idx = np.where(
            (fl["tree_vec"] == t_idx)
            & (fl["leaf_node_vec"] != cur_leaves[t_idx])
            & (fl["val_vec"] > float(y_cur_trees[t_idx]) + 1e-12)
        )[0]
        if len(idx) == 0:
            continue
        delta_sub, dist_sub = compute_subset_deltas(fl, idx, x_struct)
        ok = dist_sub > 1e-12
        if not np.any(ok):
            continue
        idx, delta_sub, dist_sub = idx[ok], delta_sub[ok], dist_sub[ok]
        gains = fl["val_vec"][idx] - float(y_cur_trees[t_idx])
        best_i = int(np.argmax(gains / (dist_sub + 0.5)))
        d_vec = delta_sub[best_i]
        conf = (np.abs(d_vec) > 1e-12).astype(np.float64)
        return d_vec, conf, {
            "tree": int(t_idx),
            "y_target": float(fl["val_vec"][idx[best_i]]),
            "target_cent_raw": fl["cent_mat"][idx[best_i]].astype(np.float64),
        }
    return None, None, {"tree": -1, "y_target": float(y_cur_trees.mean()), "target_cent_raw": None}


def direction_v5_1b_global_consensus(
    fl: Dict[str, np.ndarray],
    x_struct: np.ndarray,
    val_obs_x: float,
    y_cur_trees: np.ndarray,
    cur_leaves: np.ndarray,
    top_k: int = 50,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    y_cur_per_leaf = y_cur_trees[fl["tree_vec"]]
    gain = fl["val_vec"] - y_cur_per_leaf
    not_cur = fl["leaf_node_vec"] != cur_leaves[fl["tree_vec"]]

    mask = (gain > 1e-12) & (fl["val_vec"] > float(val_obs_x)) & not_cur
    if not np.any(mask):
        mask = (gain > 1e-12) & (fl["val_vec"] > float(y_cur_trees.mean())) & not_cur
    if not np.any(mask):
        return None, None, {"n_voting_trees": 0, "target_cent_raw": None}

    idx = np.where(mask)[0]
    delta_sub, dist_sub = compute_subset_deltas(fl, idx, x_struct)
    ok = dist_sub > 1e-12
    if not np.any(ok):
        return None, None, {"n_voting_trees": 0, "target_cent_raw": None}
    idx, delta_sub, dist_sub = idx[ok], delta_sub[ok], dist_sub[ok]

    scores = gain[idx] / (dist_sub + 0.5)
    if len(idx) > top_k:
        top_loc = np.argpartition(-scores, top_k)[:top_k]
        idx, delta_sub, scores = idx[top_loc], delta_sub[top_loc], scores[top_loc]

    w = scores / float(scores.sum())
    delta_cons = (w[:, None] * delta_sub).sum(axis=0)
    conf = (np.abs(delta_cons) > 1e-12).astype(np.float64)
    cent_raw = (w[:, None] * fl["cent_mat"][idx].astype(np.float64)).sum(axis=0)
    return delta_cons, conf, {
        "n_voting_trees": int(len(np.unique(fl["tree_vec"][idx]))),
        "y_target_mean": float(np.sum(w * fl["val_vec"][idx])),
        "target_cent_raw": cent_raw,
    }


def _pool_basin_delta_fast(
    fl: Dict[str, np.ndarray],
    x_struct: np.ndarray,
    b_idx: np.ndarray,
    b_scores: np.ndarray,
    b_cos: np.ndarray,
    min_conf: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    w = b_scores / float(b_scores.sum())
    D_b, _ = compute_subset_deltas(fl, b_idx, x_struct)

    delta_mean = (w[:, None] * D_b).sum(axis=0)
    net_vote = (w[:, None] * np.sign(D_b)).sum(axis=0)
    conf = np.abs(net_vote)
    active_w = (w[:, None] * (np.abs(D_b) > 1e-12)).sum(axis=0)

    keep_dim = (conf >= float(min_conf)) & (np.abs(delta_mean) > 1e-12)
    if not np.any(keep_dim):
        top_d = np.argsort(-conf)[:3]
        keep_dim = np.zeros(len(conf), dtype=bool)
        keep_dim[top_d] = (np.abs(delta_mean[top_d]) > 1e-12)

    delta_step = np.where(keep_dim, delta_mean / np.maximum(active_w, 0.10), 0.0)
    conf_clean = np.where(keep_dim, conf, 0.0)
    basin_cent_std = (w[:, None] * fl["cent_std"][b_idx]).sum(axis=0)
    basin_cent_raw = (w[:, None] * fl["cent_mat"][b_idx].astype(np.float64)).sum(axis=0)

    return delta_step, conf_clean, basin_cent_std, {
        "n_basin_trees": int(len(np.unique(fl["tree_vec"][b_idx]))),
        "mean_cos": float(np.sum(w * b_cos)),
        "n_active_dims": int(np.sum(keep_dim)),
        "y_target_mean": float(np.sum(w * fl["val_vec"][b_idx])),
        "target_cent_raw": basin_cent_raw,
    }


def direction_v5_1c_local(
    fl: Dict[str, np.ndarray],
    model: ExtraTreesRegressor,
    x_struct: np.ndarray,
    val_obs_x: float,
    y_cur_trees: np.ndarray,
    cur_leaves: np.ndarray,
    is_top1: bool,
    tabu_mask: np.ndarray,
    peak_mode: str = "PEAK_REFINE",
    min_conf_mode: str = "fixed",
    top_anchor: int = 25,
    top_basin: int = 40,
    cos_thresh: float = 0.25,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], str, Dict[str, Any]]:
    x = np.asarray(x_struct, dtype=np.float64)
    d = float(len(x))
    scale = fl["scale"]
    x_std = x / scale
    min_conf = 0.08 if min_conf_mode == "fixed" else (0.5 / d)

    y_cur_per_leaf = y_cur_trees[fl["tree_vec"]]
    gain = fl["val_vec"] - y_cur_per_leaf
    not_cur = fl["leaf_node_vec"] != cur_leaves[fl["tree_vec"]]
    better_val = (fl["val_vec"] > float(val_obs_x)) | (fl["leaf_max_vec"] > float(val_obs_x) + 1e-12)
    not_tabu = ~tabu_mask

    mask = (gain > 1e-12) & better_val & not_cur & not_tabu
    sub_mode = "EXPLOIT"
    eff_gain_arr = gain

    if int(np.sum(mask)) < 3:
        if is_top1 or float(val_obs_x) >= float(np.max(fl["leaf_max_vec"])) - 1e-12:
            if peak_mode == "PEAK_UCB":
                q40 = float(np.quantile(fl["val_vec"], 0.40))
                base_m = (fl["val_vec"] >= q40) & not_cur
                p_mask = base_m & not_tabu
                if int(np.sum(p_mask)) < 5:
                    p_mask = base_m
                if not np.any(p_mask):
                    p_mask = not_cur
                if not np.any(p_mask):
                    return None, None, None, "NONE", {}

                p_idx = np.where(p_mask)[0]
                cd = fl["cent_std"][p_idx] - x_std[None, :]
                cn = np.linalg.norm(cd, axis=1)
                c_rms_p = cn / math.sqrt(d)
                ok_p = c_rms_p > 0.05
                if np.any(ok_p):
                    p_idx, cd, cn, c_rms_p = p_idx[ok_p], cd[ok_p], cn[ok_p], c_rms_p[ok_p]
                u_p = cd / np.maximum(cn[:, None], 1e-9)

                if len(p_idx) > 60:
                    near_loc = np.argpartition(c_rms_p, 30)[:30]
                    high_loc = np.argpartition(-fl["val_vec"][p_idx], 30)[:30]
                    sel = np.unique(np.concatenate([near_loc, high_loc]))
                    p_idx, c_rms_p, u_p = p_idx[sel], c_rms_p[sel], u_p[sel]

                cents = fl["cent_mat"][p_idx]
                preds = np.stack([est.predict(cents) for est in model.estimators_], axis=0)
                mu, sig = preds.mean(axis=0), preds.std(axis=0)
                ucb = mu + 1.5 * sig
                ucb_z = (ucb - float(np.mean(ucb))) / max(float(np.std(ucb)), 1e-6)
                peak_sc = ucb_z - 0.50 * c_rms_p

                best_loc = int(np.argmax(peak_sc))
                cos_p = u_p @ u_p[best_loc]
                in_flank = (cos_p >= 0.35) & (ucb >= float(np.median(ucb)))
                if not np.any(in_flank):
                    in_flank = np.zeros(len(p_idx), dtype=bool)
                    in_flank[best_loc] = True

                f_loc = np.where(in_flank)[0]
                f_w = np.exp(np.clip(peak_sc[f_loc] - float(np.max(peak_sc[f_loc])), -10.0, 0.0)) * np.maximum(
                    cos_p[f_loc], 0.1
                )
                if len(f_loc) > 15:
                    keep = np.argpartition(-f_w, 15)[:15]
                    f_loc, f_w = f_loc[keep], f_w[keep]

                ds, cf, cs, info = _pool_basin_delta_fast(
                    fl, x, p_idx[f_loc], f_w, np.maximum(cos_p[f_loc], 0.05), min_conf=min_conf
                )
                info.update({"ucb": float(ucb[best_loc]), "mu": float(mu[best_loc]), "sig": float(sig[best_loc])})
                return ds, cf, cs, "PEAK_UCB", info
            else:
                q85 = float(np.quantile(fl["val_vec"], 0.85))
                mask = (fl["val_vec"] >= q85) & not_cur & not_tabu
                if int(np.sum(mask)) < 3:
                    mask = (fl["val_vec"] >= q85) & not_cur
                if not np.any(mask):
                    return None, None, None, "NONE", {}
                sub_mode = "PEAK_REFINE"
                eff_gain_arr = np.maximum(fl["val_vec"] - float(np.median(fl["val_vec"])), 1e-4)
        else:
            return None, None, None, "TABU_EXHAUSTED", {}

    idx = np.where(mask)[0]
    cdiff = fl["cent_std"][idx] - x_std[None, :]
    cnorm = np.linalg.norm(cdiff, axis=1)
    c_rms = cnorm / math.sqrt(d)
    min_r = 0.05 if sub_mode == "PEAK_REFINE" else 1e-9
    ok = c_rms > min_r
    if not np.any(ok):
        return None, None, None, "NONE", {}
    idx, cdiff, cnorm, c_rms = idx[ok], cdiff[ok], cnorm[ok], c_rms[ok]
    u_cent = cdiff / np.maximum(cnorm[:, None], 1e-9)

    base_scores = eff_gain_arr[idx] / (c_rms + 0.35)
    m_anc = min(int(top_anchor), len(idx))
    top_loc = np.argpartition(-base_scores, m_anc)[:m_anc] if len(idx) > m_anc else np.arange(len(idx))
    U_anc = u_cent[top_loc]
    anchor_local = int(np.argmax(np.maximum(0.0, U_anc @ U_anc.T) @ base_scores[top_loc]))
    u_anchor = U_anc[anchor_local]

    cos_all = u_cent @ u_anchor
    in_basin = cos_all >= float(cos_thresh)
    if not np.any(in_basin):
        in_basin = np.zeros(len(idx), dtype=bool)
        in_basin[int(np.argmax(base_scores))] = True

    b_idx = idx[in_basin]
    b_cos = np.maximum(cos_all[in_basin], 0.05)
    b_scores = base_scores[in_basin] * b_cos
    if len(b_idx) > top_basin:
        keep = np.argpartition(-b_scores, top_basin)[:top_basin]
        b_idx, b_scores, b_cos = b_idx[keep], b_scores[keep], b_cos[keep]

    ds, cf, cs, info = _pool_basin_delta_fast(fl, x, b_idx, b_scores, b_cos, min_conf=min_conf)
    return ds, cf, cs, sub_mode, info


def score_direction(
    cand_structs: np.ndarray,
    parent_struct: np.ndarray,
    phi: np.ndarray,
    delta_step: np.ndarray,
    conf: np.ndarray,
    scale: np.ndarray,
    protect_good: bool = True,
) -> np.ndarray:
    C = np.asarray(cand_structs, dtype=np.float64)
    P = np.asarray(parent_struct, dtype=np.float64)
    diff = C - P[None, :]

    phi_norm = np.abs(phi) / (float(np.abs(phi).sum()) + 1e-9)
    scores = np.zeros(C.shape[0], dtype=np.float64)

    nz = (np.abs(delta_step) > 1e-12) & (conf > 0.0)
    if np.any(nz):
        progress = np.clip(diff[:, nz] / delta_step[None, nz], -1.0, 1.0)
        if protect_good:
            w = conf[nz] * (1.0 + 2.0 * (phi[nz] < 0.0).astype(np.float64) * phi_norm[nz])
        else:
            w = conf[nz]
        scores += progress @ w

    if protect_good:
        prot = (~nz) & (phi > 0.0)
        if np.any(prot):
            drift = np.abs(diff[:, prot]) / scale[None, prot]
            scores -= 0.5 * (drift @ phi_norm[prot])
    return scores


def score_crossover(
    cand_structs: np.ndarray,
    pa_struct: np.ndarray,
    pb_struct: np.ndarray,
    phi_a: np.ndarray,
    phi_b: np.ndarray,
    delta_a: np.ndarray,
    conf_a: np.ndarray,
    scale: np.ndarray,
    protect_good: bool = True,
) -> np.ndarray:
    scores = score_direction(cand_structs, pa_struct, phi_a, delta_a, conf_a, scale, protect_good=protect_good)
    pos_b = phi_b > 0.0
    if np.any(pos_b):
        C = np.asarray(cand_structs, dtype=np.float64)
        PB = np.asarray(pb_struct, dtype=np.float64)
        phi_b_norm = np.abs(phi_b) / (float(np.abs(phi_b).sum()) + 1e-9)
        sim_b = np.exp(-np.abs(C[:, pos_b] - PB[None, pos_b]) / scale[None, pos_b])
        scores += 0.3 * (sim_b @ phi_b_norm[pos_b])
    return scores


def softmax_pick(scores: np.ndarray, tau: float, rng: random.Random, scaled: bool = False) -> int:
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 1:
        return 0
    if scaled:
        std_s = float(np.std(s))
        if std_s < 1e-12:
            return rng.randrange(len(s))
        denom = max(float(tau) * std_s, 1e-6)
    else:
        denom = max(float(tau), 1e-6)
    z = (s - float(np.max(s))) / denom
    w = np.exp(np.clip(z, -60.0, 0.0))
    r = rng.random() * float(w.sum())
    acc = 0.0
    for i, wi in enumerate(w):
        acc += float(wi)
        if r <= acc:
            return i
    return len(s) - 1


def _record_top_scored(cands: Sequence[Candidate], sc: np.ndarray, out_list: Optional[List[int]], cap: int = 12) -> None:
    if out_list is None or not cands:
        return
    order = np.argsort(-sc)
    for k in order[:cap]:
        out_list.append(int(cands[int(k)].idx))


def crossover_nb201(
    ops: SpaceOperators,
    pa: PopMember,
    pb: PopMember,
    phi_a: np.ndarray,
    phi_b: np.ndarray,
    delta_a: np.ndarray,
    conf_a: np.ndarray,
    scale: np.ndarray,
    protect_good: bool,
    seen: Set[str],
    rng: random.Random,
    tau: float = 0.35,
    scaled_softmax: bool = True,
    trace_cands: Optional[List[int]] = None,
) -> Optional[Candidate]:
    ga, gb = pa.genome, pb.genome
    diff_pos = [i for i in range(6) if ga[i] != gb[i]]
    if len(diff_pos) < 2:
        return None

    cands, local_seen = [], set()
    for mask in range(1, (1 << len(diff_pos)) - 1):
        g = list(ga)
        for b_i, pos in enumerate(diff_pos):
            if (mask >> b_i) & 1:
                g[pos] = gb[pos]
        cand = ops.resolve_genome(tuple(g))
        if cand is not None and cand.dedup_key not in seen and cand.dedup_key not in local_seen:
            local_seen.add(cand.dedup_key)
            cands.append(cand)

    if not cands:
        return None
    c_structs = ops.space.struct[[c.idx for c in cands]]
    sc = score_crossover(
        c_structs, ops.space.struct[pa.idx], ops.space.struct[pb.idx],
        phi_a, phi_b, delta_a, conf_a, scale, protect_good=protect_good,
    )
    pick_i = softmax_pick(sc, tau, rng, scaled=scaled_softmax)
    _record_top_scored(cands, sc, trace_cands, cap=10)
    return cands[pick_i]


def mutate_nb201(
    ops: SpaceOperators,
    base: Candidate,
    phi: np.ndarray,
    delta: np.ndarray,
    conf: np.ndarray,
    scale: np.ndarray,
    protect_good: bool,
    seen: Set[str],
    rng: random.Random,
    tau: float = 0.35,
    scaled_softmax: bool = True,
    trace_cands: Optional[List[int]] = None,
) -> Optional[Candidate]:
    g0 = base.genome
    cands, local_seen = [], set()

    for i in range(6):
        for op_id in range(5):
            if op_id == g0[i]:
                continue
            g = list(g0)
            g[i] = op_id
            cand = ops.resolve_genome(tuple(g))
            if cand is not None and cand.dedup_key not in seen and cand.dedup_key not in local_seen:
                local_seen.add(cand.dedup_key)
                cands.append(cand)

    if not cands:
        for _ in range(100):
            p1, p2 = rng.sample(range(6), 2)
            g = list(g0)
            g[p1] = rng.choice([q for q in range(5) if q != g[p1]])
            g[p2] = rng.choice([q for q in range(5) if q != g[p2]])
            cand = ops.resolve_genome(tuple(g))
            if cand is not None and cand.dedup_key not in seen and cand.dedup_key not in local_seen:
                local_seen.add(cand.dedup_key)
                cands.append(cand)
                if len(cands) >= 24:
                    break

    if not cands:
        return None
    c_structs = ops.space.struct[[c.idx for c in cands]]
    sc = score_direction(
        c_structs, ops.space.struct[base.idx], phi, delta, conf, scale, protect_good=protect_good
    )
    pick_i = softmax_pick(sc, tau, rng, scaled=scaled_softmax)
    _record_top_scored(cands, sc, trace_cands, cap=12)
    return cands[pick_i]


def matrix_to_string(mat: np.ndarray) -> str:
    return "-".join("".join(str(int(mat[r, col])) for r in range(col)) for col in range(1, mat.shape[0]))


def nb101_live_nodes(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    fw = np.zeros(n, dtype=bool)
    fw[0] = True
    for j in range(1, n):
        fw[j] = bool((mat[:j, j].astype(bool) & fw[:j]).any())
    bw = np.zeros(n, dtype=bool)
    bw[n - 1] = True
    for j in range(n - 2, -1, -1):
        bw[j] = bool((mat[j, j + 1:].astype(bool) & bw[j + 1:]).any())
    return fw & bw


def nb101_edits_legacy(
    mat: np.ndarray, node_ops: List[str], delta: np.ndarray, rng: random.Random, max_edits: int = 24
) -> List[Tuple[np.ndarray, List[str]]]:
    n = mat.shape[0]
    live = nb101_live_nodes(mat)
    live_inner = [i for i in range(1, n - 1) if live[i]]
    n_edges = int(mat.sum())
    edits: List[Tuple[np.ndarray, List[str]]] = []

    op_d = {"conv3x3-bn-relu": float(delta[6]), "conv1x1-bn-relu": float(delta[7]), "maxpool3x3": float(delta[8])}
    for u in live_inner:
        cur = node_ops[u]
        tgts = sorted([op for op in _NB101_OPS if op != cur], key=lambda op: -(op_d[op] - op_d[cur]))
        for tgt in tgts:
            o2 = list(node_ops)
            o2[u] = tgt
            edits.append((mat.copy(), o2))

    if delta[3] > 0 and mat[0, n - 1] == 0 and n_edges < 9:
        m2 = mat.copy()
        m2[0, n - 1] = 1
        if nb101_mod.valid_architecture(m2, 9)[0]:
            edits.append((m2, list(node_ops)))
    elif delta[3] < 0 and mat[0, n - 1] == 1:
        m2 = mat.copy()
        m2[0, n - 1] = 0
        if nb101_mod.valid_architecture(m2, 9)[0]:
            edits.append((m2, list(node_ops)))

    pairs = list(_NB101_ALL_PAIRS)
    rng.shuffle(pairs)
    for i, j in pairs:
        if len(edits) >= max_edits:
            break
        if mat[i, j] == 0 and n_edges < 9 and (live[i] or live[j]):
            m2 = mat.copy()
            m2[i, j] = 1
            if nb101_mod.valid_architecture(m2, 9)[0]:
                edits.append((m2, list(node_ops)))
        elif mat[i, j] == 1:
            m2 = mat.copy()
            m2[i, j] = 0
            if nb101_mod.valid_architecture(m2, 9)[0]:
                edits.append((m2, list(node_ops)))
    return edits[:max_edits]


def nb101_edits_v5_1c(
    mat: np.ndarray, node_ops: List[str], delta: np.ndarray, conf: np.ndarray, rng: random.Random
) -> List[Tuple[np.ndarray, List[str]]]:
    n = mat.shape[0]
    live = nb101_live_nodes(mat)
    live_inner = [i for i in range(1, n - 1) if live[i]]
    dead_inner = [i for i in range(1, n - 1) if not live[i]]
    n_edges = int(mat.sum())
    edits: List[Tuple[np.ndarray, List[str]]] = []

    op_d = {
        "conv3x3-bn-relu": float(delta[6] * conf[6]),
        "conv1x1-bn-relu": float(delta[7] * conf[7]),
        "maxpool3x3": float(delta[8] * conf[8]),
    }
    for u in live_inner:
        cur = node_ops[u]
        tgts = sorted([op for op in _NB101_OPS if op != cur], key=lambda op: -(op_d[op] - op_d[cur]))
        for tgt in tgts:
            o2 = list(node_ops)
            o2[u] = tgt
            edits.append((mat.copy(), o2))

    removable_edges: List[Tuple[int, int]] = []
    for i, j in _NB101_ALL_PAIRS:
        if mat[i, j] == 0:
            if n_edges < 9 and (live[i] or live[j]):
                m2 = mat.copy()
                m2[i, j] = 1
                if nb101_mod.valid_architecture(m2, 9)[0]:
                    edits.append((m2, list(node_ops)))
        else:
            m2 = mat.copy()
            m2[i, j] = 0
            if nb101_mod.valid_architecture(m2, 9)[0]:
                edits.append((m2, list(node_ops)))
                removable_edges.append((i, j))

    if n_edges >= 9 and removable_edges:
        want_adds: List[Tuple[int, int]] = []
        if delta[3] > 0 and conf[3] > 0 and mat[0, n - 1] == 0:
            want_adds.append((0, n - 1))
        if delta[5] > 0 and conf[5] > 0:
            want_adds.extend([(0, u) for u in live_inner if mat[0, u] == 0])
        if delta[4] > 0 and conf[4] > 0:
            want_adds.extend([(u, n - 1) for u in live_inner if mat[u, n - 1] == 0])
        if delta[2] > 0 and conf[2] > 0:
            want_adds.extend([(u, v) for u in live_inner for v in live_inner if u < v and mat[u, v] == 0])

        def _rem_prio(edge: Tuple[int, int]) -> float:
            ei, ej = edge
            p = 0.0
            if ei == 0 and ej == n - 1 and delta[3] < 0:
                p += 2.0
            if ei == 0 and delta[5] < 0:
                p += 1.0
            if ej == n - 1 and delta[4] < 0:
                p += 1.0
            return -p

        rem_sorted = sorted(removable_edges, key=_rem_prio)
        rewire_cnt = 0
        for ai, aj in want_adds[:6]:
            for ri, rj in rem_sorted[:4]:
                if (ai, aj) == (ri, rj):
                    continue
                m2 = mat.copy()
                m2[ri, rj] = 0
                m2[ai, aj] = 1
                if nb101_mod.valid_architecture(m2, 9)[0]:
                    edits.append((m2, list(node_ops)))
                    rewire_cnt += 1
                    if rewire_cnt >= 10:
                        break
            if rewire_cnt >= 10:
                break

    if delta[0] > 0 and conf[0] > 0 and dead_inner and n_edges <= 7:
        for u in dead_inner[:2]:
            m2 = mat.copy()
            m2[0, u] = 1
            m2[u, n - 1] = 1
            if int(m2.sum()) <= 9 and nb101_mod.valid_architecture(m2, 9)[0]:
                edits.append((m2, list(node_ops)))
    return edits


def mutate_nb101(
    ops: SpaceOperators,
    base: Candidate,
    phi: np.ndarray,
    delta: np.ndarray,
    conf: np.ndarray,
    scale: np.ndarray,
    protect_good: bool,
    seen: Set[str],
    rng: random.Random,
    tau: float = 0.35,
    scaled_softmax: bool = True,
    full_9d_edits: bool = True,
    trace_cands: Optional[List[int]] = None,
) -> Optional[Candidate]:
    mat0 = nb101_mod.string_to_matrix(base.genome.code)
    ops0 = list(base.genome.operations)
    cands, local_seen = [], set()

    step1 = (
        nb101_edits_v5_1c(mat0, ops0, delta, conf, rng)
        if full_9d_edits
        else nb101_edits_legacy(mat0, ops0, delta, rng, max_edits=24)
    )
    cap1 = 100 if full_9d_edits else 20
    for m1, o1 in step1:
        cand = ops.resolve_genome(nb101_mod.GenomeNB101(matrix_to_string(m1), o1))
        if cand is not None and cand.dedup_key not in seen and cand.dedup_key not in local_seen:
            local_seen.add(cand.dedup_key)
            cands.append(cand)
            if len(cands) >= cap1:
                break

    if not cands:
        for m1, o1 in step1[:6]:
            sub2 = (
                nb101_edits_v5_1c(m1, o1, delta, conf, rng)[:8]
                if full_9d_edits
                else nb101_edits_legacy(m1, o1, delta, rng, max_edits=6)
            )
            for m2, o2 in sub2:
                cand = ops.resolve_genome(nb101_mod.GenomeNB101(matrix_to_string(m2), o2))
                if cand is not None and cand.dedup_key not in seen and cand.dedup_key not in local_seen:
                    local_seen.add(cand.dedup_key)
                    cands.append(cand)
                    if len(cands) >= 16:
                        break
            if len(cands) >= 16:
                break

    if not cands:
        return None
    c_structs = ops.space.struct[[c.idx for c in cands]]
    sc = score_direction(
        c_structs, ops.space.struct[base.idx], phi, delta, conf, scale, protect_good=protect_good
    )
    pick_i = softmax_pick(sc, tau, rng, scaled=scaled_softmax)
    _record_top_scored(cands, sc, trace_cands, cap=12)
    return cands[pick_i]


def crossover_nb101(
    ops: SpaceOperators,
    pa: PopMember,
    pb: PopMember,
    phi_a: np.ndarray,
    phi_b: np.ndarray,
    delta_a: np.ndarray,
    conf_a: np.ndarray,
    scale: np.ndarray,
    protect_good: bool,
    seen: Set[str],
    rng: random.Random,
    tau: float = 0.35,
    scaled_softmax: bool = True,
    max_cands: int = 20,
    trace_cands: Optional[List[int]] = None,
) -> Optional[Candidate]:
    cands, local_seen = [], set()
    sub_seed = rng.getrandbits(64)
    prev_state = random.getstate()
    try:
        random.seed(sub_seed)
        for _ in range(max_cands + 4):
            c1, c2 = ops._nb101_space.vanilla_crossover(pa.genome, pb.genome)
            if c1 is None:
                continue
            for cg in (c1, c2):
                cand = ops.resolve_genome(cg)
                if cand is not None and cand.dedup_key not in seen and cand.dedup_key not in local_seen:
                    local_seen.add(cand.dedup_key)
                    cands.append(cand)
                    if len(cands) >= max_cands:
                        break
            if len(cands) >= max_cands:
                break
    finally:
        random.setstate(prev_state)

    if not cands:
        return None
    c_structs = ops.space.struct[[c.idx for c in cands]]
    sc = score_crossover(
        c_structs, ops.space.struct[pa.idx], ops.space.struct[pb.idx],
        phi_a, phi_b, delta_a, conf_a, scale, protect_good=protect_good,
    )
    pick_i = softmax_pick(sc, tau, rng, scaled=scaled_softmax)
    _record_top_scored(cands, sc, trace_cands, cap=10)
    return cands[pick_i]


def generate_one_low_child(
    variant: str,
    ops: SpaceOperators,
    pop: List[PopMember],
    model: ExtraTreesRegressor,
    fl: Dict[str, np.ndarray],
    tabu_mask: Optional[np.ndarray],
    req_esc: bool,
    seen_low: Set[str],
    rng: random.Random,
    tournament_size: int,
) -> Tuple[Optional[Candidate], Dict[str, Any]]:
    top1_hash = max(pop, key=lambda m: m.val_obs).arch_hash
    is_v5_1c_family = variant in ("mf_v5_1c_local", "mf_v5_1cp_peak_ucb")
    tau = 0.35 if is_v5_1c_family else (0.20 if variant == "mf_v5_1b_cons_ucb" else 0.25)
    scaled_sm = is_v5_1c_family
    full_9d = is_v5_1c_family

    if req_esc:
        non_top = [m for m in pop if m.arch_hash != top1_hash]
        pa = tournament_select(non_top if non_top else pop, tournament_size, rng)
    else:
        pa = tournament_select(pop, tournament_size, rng)
    pb = tournament_select(pop, tournament_size, rng)
    if pb.val_obs > pa.val_obs and not req_esc:
        pa, pb = pb, pa

    pa_is_top1 = (pa.arch_hash == top1_hash)
    _, phi_a, y_cur_a, cur_l_a = get_local_attribution(model, ops.space.struct[pa.idx])
    _, phi_b, _, _ = get_local_attribution(model, ops.space.struct[pb.idx])

    target_cent = None
    info: Dict[str, Any] = {}
    if req_esc:
        delta_a, conf_a, target_cent, info = ucb_escape_direction_fast(
            fl, model, ops.space.struct[pa.idx], cur_l_a, tabu_mask, rng
        )
        eff_mode = "UCB_SCHED"
    elif variant == "mf_v5_1_exploit":
        delta_a, conf_a, info = direction_v5_1_single_tree(
            fl, ops.space.struct[pa.idx], y_cur_a, cur_l_a, rng
        )
        eff_mode = "EXPLOIT"
        if delta_a is None:
            delta_a, conf_a, target_cent, info = ucb_escape_direction_fast(
                fl, model, ops.space.struct[pa.idx], cur_l_a, None, rng
            )
            eff_mode = "UCB_FALLBACK"
    elif variant == "mf_v5_1b_cons_ucb":
        delta_a, conf_a, info = direction_v5_1b_global_consensus(
            fl, ops.space.struct[pa.idx], pa.val_obs, y_cur_a, cur_l_a
        )
        eff_mode = "EXPLOIT"
        if delta_a is None:
            delta_a, conf_a, target_cent, info = ucb_escape_direction_fast(
                fl, model, ops.space.struct[pa.idx], cur_l_a, None, rng
            )
            eff_mode = "UCB_FALLBACK"
    else:
        peak_mode = "PEAK_REFINE" if variant == "mf_v5_1c_local" else "PEAK_UCB"
        conf_mode = "fixed" if variant == "mf_v5_1c_local" else "dim_inv"
        delta_a, conf_a, target_cent, sub_mode, info = direction_v5_1c_local(
            fl, model, ops.space.struct[pa.idx], pa.val_obs, y_cur_a, cur_l_a,
            pa_is_top1, tabu_mask, peak_mode=peak_mode, min_conf_mode=conf_mode,
        )
        if delta_a is None:
            delta_a, conf_a, target_cent, info = ucb_escape_direction_fast(
                fl, model, ops.space.struct[pa.idx], cur_l_a, tabu_mask, rng
            )
            eff_mode = "UCB_TABU"
        else:
            eff_mode = sub_mode

    trace_cands: List[int] = []
    protect = eff_mode in ("EXPLOIT", "PEAK_REFINE", "PEAK_UCB")
    if ops.benchmark == "nb201":
        c_cross = crossover_nb201(
            ops, pa, pb, phi_a, phi_b, delta_a, conf_a, fl["scale"], protect, seen_low, rng,
            tau=tau, scaled_softmax=scaled_sm, trace_cands=trace_cands,
        )
    else:
        c_cross = crossover_nb101(
            ops, pa, pb, phi_a, phi_b, delta_a, conf_a, fl["scale"], protect, seen_low, rng,
            tau=tau, scaled_softmax=scaled_sm, max_cands=20 if full_9d else 16, trace_cands=trace_cands,
        )

    if c_cross is None or rng.random() < 0.5:
        base = c_cross if c_cross is not None else Candidate(pa.idx, pa.arch_hash, pa.dedup_key, pa.genome)
        phi_m, delta_m, conf_m = phi_a, delta_a, conf_a
        if c_cross is not None:
            _, phi_m, y_cur_m, cur_l_m = get_local_attribution(model, ops.space.struct[base.idx])
            if eff_mode == "EXPLOIT":
                if variant == "mf_v5_1_exploit":
                    dm, cm, _ = direction_v5_1_single_tree(fl, ops.space.struct[base.idx], y_cur_m, cur_l_m, rng)
                elif variant == "mf_v5_1b_cons_ucb":
                    dm, cm, _ = direction_v5_1b_global_consensus(
                        fl, ops.space.struct[base.idx], pa.val_obs, y_cur_m, cur_l_m
                    )
                else:
                    peak_mode = "PEAK_REFINE" if variant == "mf_v5_1c_local" else "PEAK_UCB"
                    conf_mode = "fixed" if variant == "mf_v5_1c_local" else "dim_inv"
                    dm, cm, _, _, _ = direction_v5_1c_local(
                        fl, model, ops.space.struct[base.idx], pa.val_obs, y_cur_m, cur_l_m,
                        pa_is_top1, tabu_mask, peak_mode=peak_mode, min_conf_mode=conf_mode,
                    )
                if dm is not None:
                    delta_m, conf_m = dm, cm
        if ops.benchmark == "nb201":
            child = mutate_nb201(
                ops, base, phi_m, delta_m, conf_m, fl["scale"], protect, seen_low, rng,
                tau=tau, scaled_softmax=scaled_sm, trace_cands=trace_cands,
            ) or c_cross
        else:
            child = mutate_nb101(
                ops, base, phi_m, delta_m, conf_m, fl["scale"], protect, seen_low, rng,
                tau=tau, scaled_softmax=scaled_sm, full_9d_edits=full_9d, trace_cands=trace_cands,
            ) or c_cross
    else:
        child = c_cross

    if child is None:
        fb = ops.generate_d1_pool(pop, seen_low, 4, rng, tournament_size, 0.05)
        child = fb[0] if fb else None

    # Deduplicate trace_cands preserving score-priority order, cap to 14
    uniq_cands: List[int] = []
    seen_c: Set[int] = set()
    for ci in trace_cands:
        if ci not in seen_c:
            seen_c.add(ci)
            uniq_cands.append(ci)
            if len(uniq_cands) >= 14:
                break

    # Top-4 Saabas features by |phi_a|
    top_f_idx = np.argsort(-np.abs(phi_a))[:4]
    phi_top = [
        [int(fi), int(round(float(phi_a[fi]) * 100000)), int(round(float(delta_a[fi]) * 100))]
        for fi in top_f_idx
    ]

    extra_info: Dict[str, Any] = {}
    for k_ex in ("tree", "y_target", "n_voting_trees", "y_target_mean", "n_basin_trees", "mean_cos", "ucb", "mu", "sig"):
        if k_ex in info:
            v_ex = info[k_ex]
            extra_info[k_ex] = round(float(v_ex), 4) if isinstance(v_ex, float) else int(v_ex)

    return child, {
        "mode": eff_mode,
        "pa_val": float(pa.val_obs),
        "target_cent_std": target_cent,
        "target_cent_raw": info.get("target_cent_raw"),
        "pa_idx": int(pa.idx),
        "pb_idx": int(pb.idx),
        "surr_cands": uniq_cands,
        "phi_top": phi_top,
        "extra": extra_info,
    }


def run_mf_tree_guided_traced(
    space: Any,
    variant: str,
    seed: int,
    cfg: Optional[AlgorithmConfig] = None,
) -> Tuple[RunResult, Dict[str, int], List[Dict[str, Any]]]:
    assert variant in MF_VARIANTS
    cfg = cfg or AlgorithmConfig()
    seed_i = int(seed)
    t0 = time.perf_counter()
    surr_sec = 0.0

    max_epochs = int(cfg.budget_multiplier) * int(space.e_high)
    budget = BudgetAccountant(max_epochs=max_epochs)
    logger = AnytimeLogger()
    ops = SpaceOperators(space)

    init_cands = init_common(space, seed_i, n_init=cfg.n_init)
    init_hashes = [c.arch_hash for c in init_cands]
    rng = random.Random(seed_i + 1000003)

    seen_dedup: Dict[str, Set[str]] = {"low": set(), "high": set()}
    visit_counts: Dict[Tuple[str, str], int] = {}
    obs_archive: Dict[str, Dict[str, List[float]]] = {"low": {}, "high": {}}
    first_step: Dict[Tuple[str, str], int] = {}
    cand_by_hash: Dict[str, Candidate] = {}
    pop: List[PopMember] = []
    mode_counts: Dict[str, int] = {}
    step_metas: List[Dict[str, Any]] = []

    use_tabu = variant in ("mf_v5_1c_local", "mf_v5_1cp_peak_ucb")
    tabu_mem = TabuLeafMemory(r_tabu=0.25, m_fail=3, tenure=6) if use_tabu else None
    step_counter = 0
    low_step = 0
    best_low = -1e9

    def evaluate(cand: Candidate, fidelity: str, meta_info: Dict[str, Any]) -> Optional[float]:
        nonlocal step_counter, low_step, best_low
        cost_epochs = int(space.e_low if fidelity == "low" else space.e_high)
        if not budget.can_afford(cost_epochs):
            return None
        key = (cand.arch_hash, fidelity)
        vi = visit_counts.get(key, 0)
        visit_counts[key] = vi + 1
        val_obs, time_obs = space.observe(cand.idx, fidelity, seed_i, visit_idx=vi)
        cum_e, cum_t = budget.consume(fidelity, cost_epochs, time_obs)

        is_new = cand.dedup_key not in seen_dedup[fidelity]
        seen_dedup[fidelity].add(cand.dedup_key)
        obs_archive[fidelity].setdefault(cand.arch_hash, []).append(float(val_obs))
        if (fidelity, cand.arch_hash) not in first_step:
            first_step[(fidelity, cand.arch_hash)] = step_counter
        cand_by_hash[cand.arch_hash] = cand

        logger.record(
            step_counter, cand.arch_hash, cand.dedup_key, fidelity, cost_epochs,
            cum_e, time_obs, cum_t, float(val_obs), float(space.val_true(cand.idx, "high")), is_new,
        )
        step_metas.append(meta_info)
        step_counter += 1
        if fidelity == "low":
            low_step += 1
            if float(val_obs) > best_low:
                best_low = float(val_obs)
        return float(val_obs)

    def push_aging(cand: Candidate, val_obs: float) -> None:
        pop.append(PopMember(cand.idx, cand.arch_hash, cand.dedup_key, cand.genome, float(val_obs)))
        if len(pop) > cfg.pop_size:
            del pop[0]

    def promote_candidates(k_do: int, stage_name: str, mode_name: str) -> int:
        if k_do <= 0:
            return 0
        cands = [h for h in obs_archive["low"] if h not in obs_archive["high"]]
        if not cands:
            return 0
        k_actual = min(int(k_do), len(cands), budget.remaining_epochs // int(space.e_high))
        if k_actual <= 0:
            return 0
        selected_hashes = sorted(
            cands,
            key=lambda h: (-float(np.mean(obs_archive["low"][h])), first_step[("low", h)], h),
        )[:k_actual]
        promoted = 0
        for h in selected_hashes:
            if evaluate(
                cand_by_hash[h],
                "high",
                {"stage": stage_name, "mode": mode_name, "refit": 0, "pa_idx": -1, "pb_idx": -1, "surr": None},
            ) is None:
                break
            promoted += 1
        return promoted

    # 1. Init 10 low + promote k_init=2 high
    for cand in init_cands:
        v = evaluate(
            cand,
            "low",
            {"stage": "INIT_LOW", "mode": "INIT", "refit": 0, "pa_idx": -1, "pb_idx": -1, "surr": None},
        )
        if v is None:
            break
        push_aging(cand, v)
    promote_candidates(cfg.k_init, "INIT_PROM_HIGH", "PROMOTE")

    # 2. Interleaved Multi-Fidelity loop
    l_low = cfg.l_low_nb201 if space.benchmark == "nb201" else cfg.l_low_nb101
    cycle_cost = int(l_low) * int(space.e_low) + int(cfg.k_prom) * int(space.e_high)
    surr_cache: Dict[str, Any] = {"model": None, "fl": None, "batch_idx": 0}

    while budget.can_afford(cycle_cost) and len(seen_dedup["low"]) < space.n_archs:
        low_done = 0
        while low_done < int(l_low):
            n_batch = min(cfg.batch_size, int(l_low) - low_done)
            if len(obs_archive["low"]) < cfg.n_warmup:
                chosen = ops.generate_d1_pool(
                    pop, seen_dedup["low"], cfg.pool_size, rng, cfg.tournament_size, cfg.mutation_rate
                )[:n_batch]
                metas = [
                    {
                        "stage": "WARMUP_LOW",
                        "mode": "WARMUP",
                        "pa_val": best_low,
                        "target_cent_std": None,
                        "refit": 0,
                        "pa_idx": -1,
                        "pb_idx": -1,
                        "surr": None,
                    }
                    for _ in chosen
                ]
            else:
                ts = time.perf_counter()
                b_idx = surr_cache["batch_idx"]
                did_refit = 0
                if surr_cache["model"] is None or (b_idx % cfg.v5c_low_refit_batches == 0):
                    tr_h = list(obs_archive["low"].keys())
                    X_tr = space.struct[[cand_by_hash[h].idx for h in tr_h]]
                    y_tr = np.array([np.mean(obs_archive["low"][h]) for h in tr_h], dtype=np.float64)
                    mdl = fit_etr_forest(X_tr, y_tr, seed=seed_i + step_counter)
                    fl = extract_forest_leaves_fast(mdl, X_tr, y_tr)
                    surr_cache["model"] = mdl
                    surr_cache["fl"] = fl
                    did_refit = 1
                surr_cache["batch_idx"] = b_idx + 1

                mdl, fl = surr_cache["model"], surr_cache["fl"]
                n_arc_low = len(obs_archive["low"])
                tabu_mask = tabu_mem.active_mask(fl["cent_std"], low_step) if tabu_mem is not None else None

                progress = float(budget.used_epochs) / float(budget.max_epochs)
                p_esc = max(0.0, 0.25 * (1.0 - progress / 0.65)) if variant == "mf_v5_1b_cons_ucb" else 0.0

                chosen, metas = [], []
                batch_seen = set(seen_dedup["low"])
                for slot_i in range(n_batch):
                    req_esc = (variant == "mf_v5_1b_cons_ucb" and slot_i == 1 and rng.random() < p_esc * 2.0)
                    child, meta = generate_one_low_child(
                        variant, ops, pop, mdl, fl, tabu_mask, req_esc, batch_seen, rng, cfg.tournament_size
                    )
                    if child is not None:
                        batch_seen.add(child.dedup_key)
                        chosen.append(child)
                        meta["stage"] = "SURR_LOW"
                        meta["refit"] = did_refit if slot_i == 0 else 0
                        meta["surr"] = {
                            "k": "tree",
                            "c": meta["surr_cands"],
                            "target_cent_raw": meta["target_cent_raw"],
                            "phi": meta["phi_top"],
                            "n_arc": n_arc_low,
                            "extra": meta["extra"],
                        }
                        metas.append(meta)
                surr_sec += time.perf_counter() - ts

            if not chosen:
                break
            evals_done = 0
            for cand, meta in zip(chosen, metas):
                best_before = best_low
                v = evaluate(cand, "low", meta)
                if v is None:
                    break
                push_aging(cand, v)
                if tabu_mem is not None:
                    tabu_mem.record(low_step - 1, meta.get("target_cent_std"), float(meta["pa_val"]), v, best_before)
                mname = meta["mode"]
                mode_counts[mname] = mode_counts.get(mname, 0) + 1
                evals_done += 1
            if evals_done == 0:
                break
            low_done += evals_done

        promote_candidates(cfg.k_prom, "PROM_HIGH", "PROMOTE")

    # 3. Tail-fill remaining E_high capacity
    tail_prom = budget.remaining_epochs // int(space.e_high)
    if tail_prom > 0:
        promote_candidates(tail_prom, "TAIL_HIGH", "TAIL_PROM")

    selected_hash = _select_incumbent_hash(obs_archive["high"], obs_archive["low"], first_step)
    res = RunResult(
        seed=seed_i,
        task_id=str(space.task_id),
        branch=variant,
        budget_epochs_cap=budget.max_epochs,
        budget_epochs_used=budget.used_epochs,
        budget_time_used=budget.used_time_sec,
        init_hashes=init_hashes,
        events=logger.events,
        pool_diagnostics=[],
        selected_hash=selected_hash,
        cpu_search_sec=float(time.perf_counter() - t0),
        cpu_surrogate_sec=float(surr_sec),
    )
    return res, mode_counts, step_metas


# =============================================================================
# 2. PCA Coordinate System & Compact Trace Serialization
# =============================================================================

def build_pca_projection(space: Any) -> Dict[str, Any]:
    """Fit 2D PCA on standardized struct, orienting PC1 positively with val_true_high."""
    X = space.struct.astype(np.float64)
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xz = (X - mean) / std

    pca = PCA(n_components=2, random_state=42).fit(Xz)
    comps = pca.components_.copy()
    Z = Xz @ comps.T

    # Orient PC1 positively with val_true_high; on NB101 also orient PC2 positively with val_true_high
    for k in range(2):
        r = float(np.corrcoef(Z[:, k], space.val_true_high)[0, 1])
        if (k == 0 and r < 0.0) or (k == 1 and space.benchmark == "nb101" and r < 0.0):
            comps[k] = -comps[k]
            Z[:, k] = -Z[:, k]

    xmin, xmax = float(Z[:, 0].min()), float(Z[:, 0].max())
    ymin, ymax = float(Z[:, 1].min()), float(Z[:, 1].max())
    # Add 2% padding
    xpad = max((xmax - xmin) * 0.02, 1e-6)
    ypad = max((ymax - ymin) * 0.02, 1e-6)
    xmin -= xpad
    xmax += xpad
    ymin -= ypad
    ymax += ypad

    xq = np.clip(np.round((Z[:, 0] - xmin) / (xmax - xmin) * 10000.0), 0, 10000).astype(np.int32)
    yq = np.clip(np.round((Z[:, 1] - ymin) / (ymax - ymin) * 10000.0), 0, 10000).astype(np.int32)

    return {
        "mean": mean,
        "std": std,
        "comps": comps,
        "xmin": xmin,
        "xmax": xmax,
        "ymin": ymin,
        "ymax": ymax,
        "var_ratio": [round(float(v) * 100.0, 1) for v in pca.explained_variance_ratio_],
        "xq": xq,
        "yq": yq,
    }


def project_point_to_q(pca_info: Dict[str, Any], raw_struct: Optional[np.ndarray]) -> Tuple[int, int]:
    if raw_struct is None:
        return -1, -1
    xz = (np.asarray(raw_struct, dtype=np.float64) - pca_info["mean"]) / pca_info["std"]
    z = xz @ pca_info["comps"].T
    tx = int(np.clip(round((float(z[0]) - pca_info["xmin"]) / (pca_info["xmax"] - pca_info["xmin"]) * 10000.0), 0, 10000))
    ty = int(np.clip(round((float(z[1]) - pca_info["ymin"]) / (pca_info["ymax"] - pca_info["ymin"]) * 10000.0), 0, 10000))
    return tx, ty


def encode_baseline_run(
    space: Any,
    res: RunResult,
    cfg: AlgorithmConfig,
) -> Dict[str, Any]:
    """Encode d1 / v5b_interleaved / v5b_struct_low into uniform trace dict (raw global arch indices)."""
    n_ev = len(res.events)
    branch = res.branch
    h2i = space.hash_to_idx

    # Identify last low event index to separate PROM_HIGH vs TAIL_HIGH
    last_low_pos = -1
    for pos, ev in enumerate(res.events):
        if ev.fidelity == "low":
            last_low_pos = pos

    # Map pool_diagnostics for v5b_struct_low
    diag_by_step: Dict[int, Tuple[int, Dict[str, Any]]] = {}
    for d_idx, pd_item in enumerate(res.pool_diagnostics):
        if pd_item.get("stage") == "low":
            diag_by_step[int(pd_item["step"])] = (d_idx, pd_item)

    ev_idx: List[int] = []
    ev_fid: List[int] = []
    ev_stage: List[int] = []
    ev_mode: List[int] = []
    ev_ce: List[int] = []
    ev_vo: List[int] = []
    ev_vt: List[int] = []
    ev_rf: List[int] = []
    ev_pa: List[int] = []
    ev_pb: List[int] = []
    ev_sp: List[int] = []
    surr_records: List[Dict[str, Any]] = []

    low_seen_count = 0
    active_pool_id = -1
    active_pool_rem = 0

    for pos, ev in enumerate(res.events):
        ai = int(h2i[ev.hash])
        fid = 0 if ev.fidelity == "low" else 1
        rf = 0
        sp_id = -1

        if branch == "d1":
            st = "INIT_HIGH" if pos < cfg.n_init else "SINGLE_HIGH"
            md = "INIT" if pos < cfg.n_init else "D1_SINGLE"
        else:
            if fid == 0:
                if low_seen_count < cfg.n_init:
                    st = "INIT_LOW"
                    md = "INIT"
                elif low_seen_count < cfg.n_warmup:
                    st = "WARMUP_LOW"
                    md = "WARMUP"
                else:
                    st = "SURR_LOW"
                    if branch == "v5b_interleaved":
                        md = "D1_NO_SURR"
                    else:
                        if pos in diag_by_step:
                            d_idx, pd_item = diag_by_step[pos]
                            rf = 1 if (d_idx % cfg.v5c_low_refit_batches == 0) else 0
                            pool_idxs = [int(h2i[h]) for h in pd_item["pool_hashes"]]
                            mu = pd_item["pred_mu"]
                            sd = pd_item["pred_std"]
                            ucb = pd_item["pred_ucb"]
                            order = sorted(range(len(pool_idxs)), key=lambda j: (-float(ucb[j]), j))
                            top_rows = [
                                [
                                    pool_idxs[j],
                                    int(round(float(mu[j]) * 100000)),
                                    int(round(float(sd[j]) * 100000)),
                                    int(round(float(ucb[j]) * 100000)),
                                ]
                                for j in order[:6]
                            ]
                            active_pool_id = len(surr_records)
                            surr_records.append(
                                {
                                    "k": "pool",
                                    "c": pool_idxs,
                                    "top": top_rows,
                                    "n_arc": int(pd_item["n_archive"]),
                                }
                            )
                            sp_id = active_pool_id
                            active_pool_rem = cfg.batch_size - 1
                            md = "ETR_UCB_PICK"
                        elif active_pool_rem > 0 and active_pool_id >= 0:
                            sp_id = active_pool_id
                            active_pool_rem -= 1
                            md = "ETR_RAND_EXPLORE"
                        else:
                            md = "D1_NO_SURR"
                low_seen_count += 1
            else:
                active_pool_rem = 0
                if pos < cfg.n_init + cfg.k_init:
                    st = "INIT_PROM_HIGH"
                    md = "PROMOTE"
                elif pos > last_low_pos:
                    st = "TAIL_HIGH"
                    md = "TAIL_PROM"
                else:
                    st = "PROM_HIGH"
                    md = "PROMOTE"

        ev_idx.append(ai)
        ev_fid.append(fid)
        ev_stage.append(STAGE_TO_ID[st])
        ev_mode.append(MODE_TO_ID[md])
        ev_ce.append(int(ev.cum_epochs))
        ev_vo.append(int(round(float(ev.val_obs) * 100000)))
        ev_vt.append(int(round(float(ev.val_true_high) * 100000)))
        ev_rf.append(rf)
        ev_pa.append(-1)
        ev_pb.append(-1)
        ev_sp.append(sp_id)

    diag = compute_run_diagnostics(res, space=space)
    return {
        "summary": {
            "final_val": float(diag["final_true_val"]),
            "auac": float(diag["auac"]),
            "n_low": int(sum(1 for f in ev_fid if f == 0)),
            "n_high": int(sum(1 for f in ev_fid if f == 1)),
            "epochs_used": int(res.budget_epochs_used),
            "cpu_s": round(float(res.cpu_search_sec), 3),
            "selected_idx": int(h2i[res.selected_hash]),
        },
        "events": {
            "i": ev_idx,
            "f": ev_fid,
            "st": ev_stage,
            "md": ev_mode,
            "ce": ev_ce,
            "vo": ev_vo,
            "vt": ev_vt,
            "rf": ev_rf,
            "pa": ev_pa,
            "pb": ev_pb,
            "sp": ev_sp,
        },
        "surr": surr_records,
    }


def encode_mf_tree_run(
    space: Any,
    pca_info: Dict[str, Any],
    res: RunResult,
    step_metas: List[Dict[str, Any]],
) -> Dict[str, Any]:
    h2i = space.hash_to_idx
    ev_idx: List[int] = []
    ev_fid: List[int] = []
    ev_stage: List[int] = []
    ev_mode: List[int] = []
    ev_ce: List[int] = []
    ev_vo: List[int] = []
    ev_vt: List[int] = []
    ev_rf: List[int] = []
    ev_pa: List[int] = []
    ev_pb: List[int] = []
    ev_sp: List[int] = []
    surr_records: List[Dict[str, Any]] = []

    for ev, meta in zip(res.events, step_metas):
        ai = int(h2i[ev.hash])
        fid = 0 if ev.fidelity == "low" else 1
        st = str(meta["stage"])
        md = str(meta["mode"])
        rf = int(meta.get("refit", 0))
        pa = int(meta.get("pa_idx", -1))
        pb = int(meta.get("pb_idx", -1))
        sp_id = -1

        surr = meta.get("surr")
        if surr is not None:
            tx, ty = project_point_to_q(pca_info, surr.get("target_cent_raw"))
            sp_id = len(surr_records)
            surr_records.append(
                {
                    "k": "tree",
                    "c": surr["c"],
                    "tx": tx,
                    "ty": ty,
                    "phi": surr["phi"],
                    "n_arc": int(surr["n_arc"]),
                    "ex": surr["extra"],
                }
            )

        ev_idx.append(ai)
        ev_fid.append(fid)
        ev_stage.append(STAGE_TO_ID[st])
        ev_mode.append(MODE_TO_ID.get(md, MODE_TO_ID["EXPLOIT"]))
        ev_ce.append(int(ev.cum_epochs))
        ev_vo.append(int(round(float(ev.val_obs) * 100000)))
        ev_vt.append(int(round(float(ev.val_true_high) * 100000)))
        ev_rf.append(rf)
        ev_pa.append(pa)
        ev_pb.append(pb)
        ev_sp.append(sp_id)

    diag = compute_run_diagnostics(res, space=space)
    return {
        "summary": {
            "final_val": float(diag["final_true_val"]),
            "auac": float(diag["auac"]),
            "n_low": int(sum(1 for f in ev_fid if f == 0)),
            "n_high": int(sum(1 for f in ev_fid if f == 1)),
            "epochs_used": int(res.budget_epochs_used),
            "cpu_s": round(float(res.cpu_search_sec), 3),
            "selected_idx": int(h2i[res.selected_hash]),
        },
        "events": {
            "i": ev_idx,
            "f": ev_fid,
            "st": ev_stage,
            "md": ev_mode,
            "ce": ev_ce,
            "vo": ev_vo,
            "vt": ev_vt,
            "rf": ev_rf,
            "pa": ev_pa,
            "pb": ev_pb,
            "sp": ev_sp,
        },
        "surr": surr_records,
    }


def _init_worker(task_id: str, pca_light: Dict[str, Any]) -> None:
    global _WORKER_SPACE, _WORKER_PCA_INFO
    _WORKER_SPACE = load_search_space(task_id, require_train_times=True)
    _WORKER_PCA_INFO = pca_light


def _run_one_seed_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    space = _WORKER_SPACE
    pca_info = _WORKER_PCA_INFO
    cfg = AlgorithmConfig()
    seed_i = int(seed)
    out: Dict[str, Any] = {}
    ref_init = None

    for b in ALL_BRANCHES:
        if b in MF_VARIANTS:
            res, _mc, metas = run_mf_tree_guided_traced(space, b, seed_i, cfg)
            if ref_init is None:
                ref_init = res.init_hashes
            assert res.init_hashes == ref_init and res.budget_epochs_used <= res.budget_epochs_cap
            out[b] = encode_mf_tree_run(space, pca_info, res, metas)
        else:
            res = run_algorithm(space, b, seed_i, cfg)
            if ref_init is None:
                ref_init = res.init_hashes
            assert res.init_hashes == ref_init and res.budget_epochs_used <= res.budget_epochs_cap
            out[b] = encode_baseline_run(space, res, cfg)
    return seed_i, out


def _sample_nb101_background(space: Any, n_bg: int = 4000, seed: int = 2026) -> List[int]:
    """Stratified background sample across 423,624 NB101 architectures + Top-400 + Global Max."""
    rng = np.random.RandomState(seed)
    n = int(space.n_archs)
    vh = space.val_true_high
    order = np.argsort(vh)
    chosen: Set[int] = set()

    # Include top-350 elites (including exact global max)
    for idx in order[-350:]:
        chosen.add(int(idx))

    # Stratified across 20 quantile bins
    bins = np.array_split(order[:-350], 20)
    per_bin = max(1, (n_bg - len(chosen)) // 20)
    for b in bins:
        take = rng.choice(b, size=min(per_bin, len(b)), replace=False)
        for idx in take:
            chosen.add(int(idx))

    return sorted(chosen)


def _remap_nb101_indices(
    space: Any,
    pca_info: Dict[str, Any],
    seeds_data: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Remap 423,624 global NB101 indices to a dense local table (bg + all touched archs)."""
    bg_idxs = _sample_nb101_background(space, n_bg=3800, seed=2026)
    bg_set = set(bg_idxs)
    touched: Set[int] = set()
    global_max_idx = int(np.argmax(space.val_true_high))
    touched.add(global_max_idx)

    for s_key, b_map in seeds_data.items():
        for b, rdata in b_map.items():
            touched.add(int(rdata["summary"]["selected_idx"]))
            evs = rdata["events"]
            for arr_k in ("i", "pa", "pb"):
                for v in evs[arr_k]:
                    if v >= 0:
                        touched.add(int(v))
            for sr in rdata["surr"]:
                for v in sr["c"]:
                    touched.add(int(v))
                if sr["k"] == "pool":
                    for row in sr["top"]:
                        touched.add(int(row[0]))

    # Order: first bg_idxs (so JS knows [0..n_bg-1] is background cloud), then extra touched
    extra_touched = sorted(touched - bg_set)
    local_to_global = bg_idxs + extra_touched
    g2l = {g: l for l, g in enumerate(local_to_global)}

    # Remap all indices inside seeds_data
    for s_key, b_map in seeds_data.items():
        for b, rdata in b_map.items():
            rdata["summary"]["selected_idx"] = g2l[int(rdata["summary"]["selected_idx"])]
            evs = rdata["events"]
            evs["i"] = [g2l[int(v)] for v in evs["i"]]
            evs["pa"] = [g2l[int(v)] if v >= 0 else -1 for v in evs["pa"]]
            evs["pb"] = [g2l[int(v)] if v >= 0 else -1 for v in evs["pb"]]
            for sr in rdata["surr"]:
                sr["c"] = [g2l[int(v)] for v in sr["c"]]
                if sr["k"] == "pool":
                    for row in sr["top"]:
                        row[0] = g2l[int(row[0])]

    g_arr = np.array(local_to_global, dtype=np.int32)
    struct_sub = np.rint(space.struct[g_arr]).astype(np.int32)
    # Pack 9 small digits [0..9] into a single int for ultra-compact storage
    assert int(struct_sub.min()) >= 0 and int(struct_sub.max()) <= 9, (
        f"NB101 struct out of [0..9]: min={struct_sub.min()}, max={struct_sub.max()}"
    )
    mult = np.array([10 ** (8 - k) for k in range(9)], dtype=np.int64)
    packed_struct = (struct_sub @ mult).tolist()

    space_table = {
        "n_total": int(space.n_archs),
        "n_local": len(local_to_global),
        "n_bg": len(bg_idxs),
        "global_max_local": g2l[global_max_idx],
        "global_max_val": round(float(space.val_true_high[global_max_idx]), 5),
        "x": pca_info["xq"][g_arr].tolist(),
        "y": pca_info["yq"][g_arr].tolist(),
        "vh": np.rint(space.val_true_high[g_arr].astype(np.float64) * 100000.0).astype(np.int32).tolist(),
        "vl": np.rint(space.val_true_low[g_arr].astype(np.float64) * 100000.0).astype(np.int32).tolist(),
        "s9": packed_struct,
        "gid": local_to_global,
        "var_ratio": pca_info["var_ratio"],
    }
    return space_table, seeds_data


def verify_against_reference(
    tasks_payload: Dict[str, Any],
    seeds: Sequence[int],
    ref_path: Path,
) -> None:
    if not ref_path.exists():
        print(f"[WARN] Reference file not found at {ref_path}; skipping reference check.")
        return
    with open(str(ref_path), "r", encoding="utf-8") as f:
        ref = json.load(f)

    max_err = 0.0
    checked = 0
    for tid in TASK_IDS:
        if tid not in ref or tid not in tasks_payload:
            continue
        per_seed_ref = ref[tid].get("per_seed_val", {})
        for b in ALL_BRANCHES:
            if b not in per_seed_ref:
                continue
            ref_vals = per_seed_ref[b]
            for s in seeds:
                idx_in_20 = int(s) - 60001
                if 0 <= idx_in_20 < len(ref_vals):
                    got = float(tasks_payload[tid]["seeds"][str(s)][b]["summary"]["final_val"])
                    want = float(ref_vals[idx_in_20])
                    err = abs(got - want)
                    if err > max_err:
                        max_err = err
                    if err > 1e-9:
                        raise AssertionError(
                            f"BIT-EXACT MISMATCH on {tid} / {b} / seed={s}: got={got:.8f} vs ref={want:.8f}"
                        )
                    checked += 1
    print(f"[PASS] Verified {checked} runs bit-exact against {ref_path.name} (max_abs_err = {max_err:.2e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 20-seed MF V5.1 convergence traces.")
    parser.add_argument("--seed-start", type=int, default=60001)
    parser.add_argument("--seed-end", type=int, default=60020)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "v5_runs" / "mf_v5_1_replay_20seeds.json.gz"),
    )
    args = parser.parse_args()

    seeds = list(range(int(args.seed_start), int(args.seed_end) + 1))
    n_workers = max(1, min(int(args.workers), len(seeds)))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"Extracting traces for {len(TASK_IDS)} tasks x {len(seeds)} seeds x {len(ALL_BRANCHES)} branches = "
          f"{len(TASK_IDS) * len(seeds) * len(ALL_BRANCHES)} runs using {n_workers} workers...")

    shared_nb201: Optional[Dict[str, Any]] = None
    tasks_payload: Dict[str, Any] = {}

    for tid in TASK_IDS:
        t_task = time.perf_counter()
        sp = load_search_space(tid, require_train_times=True)
        pca_info = build_pca_projection(sp)
        pca_light = {k: pca_info[k] for k in ("mean", "std", "comps", "xmin", "xmax", "ymin", "ymax")}

        # Shared NB201 geometry (identical across cifar100 and imagenet16_120)
        if sp.benchmark == "nb201" and shared_nb201 is None:
            ops_mat = sp.raw.reshape(sp.n_archs, 6, 5).argmax(axis=2).astype(np.int32)
            p5 = np.array([1, 5, 25, 125, 625, 3125], dtype=np.int32)
            ops_packed = (ops_mat @ p5).tolist()
            shared_nb201 = {
                "n_total": int(sp.n_archs),
                "x": pca_info["xq"].tolist(),
                "y": pca_info["yq"].tolist(),
                "ops5": ops_packed,
                "var_ratio": pca_info["var_ratio"],
            }

        print(f"\n>>> [{tid}] low={sp.e_low}e -> high={sp.e_high}e | n_archs={sp.n_archs} | running {len(seeds)} seeds...")
        seeds_data: Dict[str, Dict[str, Any]] = {}

        if n_workers == 1:
            _init_worker(tid, pca_light)
            for idx_s, s in enumerate(seeds, start=1):
                s_done, res_map = _run_one_seed_worker(s)
                seeds_data[str(s_done)] = res_map
                print(f"    [{tid}] seed {s_done} ({idx_s}/{len(seeds)}) done in {time.perf_counter() - t_task:.1f}s")
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(tid, pca_light),
            ) as ex:
                futs = {ex.submit(_run_one_seed_worker, s): s for s in seeds}
                done_cnt = 0
                for fut in as_completed(futs):
                    s_done, res_map = fut.result()
                    seeds_data[str(s_done)] = res_map
                    done_cnt += 1
                    if done_cnt % 4 == 0 or done_cnt == len(seeds):
                        print(f"    [{tid}] {done_cnt}/{len(seeds)} seeds done ({time.perf_counter() - t_task:.1f}s)")

        # Post-hoc report-only test accuracy (strictly after search completes)
        ro_test = load_report_only_test(tid)
        for s_key, b_map in seeds_data.items():
            for b, rdata in b_map.items():
                sel_gidx = int(rdata["summary"]["selected_idx"])
                rdata["summary"]["test_ro"] = round(float(ro_test.ori_test[sel_gidx]), 5)

        # Build space payload
        if sp.benchmark == "nb201":
            gmax_idx = int(np.argmax(sp.val_true_high))
            space_payload = {
                "shared_nb201": True,
                "n_total": int(sp.n_archs),
                "global_max_local": gmax_idx,
                "global_max_val": round(float(sp.val_true_high[gmax_idx]), 5),
                "vh": np.rint(sp.val_true_high.astype(np.float64) * 100000.0).astype(np.int32).tolist(),
                "vl": np.rint(sp.val_true_low.astype(np.float64) * 100000.0).astype(np.int32).tolist(),
                "var_ratio": pca_info["var_ratio"],
            }
        else:
            space_payload, seeds_data = _remap_nb101_indices(sp, pca_info, seeds_data)
            space_payload["shared_nb201"] = False

        # Sort seeds keys chronologically
        ordered_seeds = {str(s): seeds_data[str(s)] for s in seeds}
        cfg = AlgorithmConfig()
        tasks_payload[tid] = {
            "task_id": tid,
            "benchmark": str(sp.benchmark),
            "e_low": int(sp.e_low),
            "e_high": int(sp.e_high),
            "budget_cap": int(cfg.budget_multiplier) * int(sp.e_high),
            "l_low": int(cfg.l_low_nb201 if sp.benchmark == "nb201" else cfg.l_low_nb101),
            "k_init": int(cfg.k_init),
            "k_prom": int(cfg.k_prom),
            "n_init": int(cfg.n_init),
            "n_warmup": int(cfg.n_warmup),
            "pop_size": int(cfg.pop_size),
            "pool_size": int(cfg.pool_size),
            "struct_names": list(sp.struct_names),
            "space": space_payload,
            "seeds": ordered_seeds,
        }
        print(f"    [{tid}] Finished in {time.perf_counter() - t_task:.1f}s")

    verify_against_reference(
        tasks_payload,
        seeds,
        ROOT / "notebooks" / "v5_1_multifidelity_results.json",
    )

    bundle = {
        "meta": {
            "seeds": seeds,
            "tasks": list(TASK_IDS),
            "branches": list(ALL_BRANCHES),
            "stage_names": list(STAGE_NAMES),
            "mode_names": list(MODE_NAMES),
        },
        "shared_nb201": shared_nb201,
        "tasks": tasks_payload,
    }

    t_save = time.perf_counter()
    raw_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    with gzip.open(str(out_path), "wb", compresslevel=6) as f:
        f.write(raw_bytes)
    gz_size = out_path.stat().st_size
    print(
        f"\nSaved trace bundle: {out_path}\n"
        f"  Raw JSON : {len(raw_bytes) / 1e6:.2f} MB\n"
        f"  Gzipped  : {gz_size / 1e6:.2f} MB (save {time.perf_counter() - t_save:.1f}s)\n"
        f"  Total    : {time.perf_counter() - t_all:.1f}s"
    )


if __name__ == "__main__":
    main()
