"""Build an interactive epoch-by-epoch 1-seed Feature Shift Replay HTML page.

Reads strictly from completed raw_runs JSONL checkpoints for 1 seed
(`seed_internal_single = 1337768785`, all 3 tasks; plus optional `seed_external = 418700296`
on NB201) and `SearchSpaceData`. Never touches test labels or frozen V1-V5 files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_v1_v5.tools.build_feature_trends import (
    BRANCH_COLORS,
    BRANCH_LABELS,
    FRIENDLY_ALL_NAMES,
    NB201_OP_SHORT,
    TASK_FULL_TITLES,
    TASK_TITLES,
)
from v5.src.data import load_search_space
from v5.src.features_v5 import NB201_EDGE_ORDER, NB201_OPS


def _build_branch_epoch_frames(
    rd: Dict[str, Any],
    space: Any,
    struct: np.ndarray,
    val_true: np.ndarray,
    nb201_ops_all: Any,
    timeline_epochs: Sequence[int],
    rolling_window: int = 10,
) -> Dict[str, Any]:
    """Compute incumbent & rolling-explored feature vectors at every epoch on timeline_epochs."""
    evs = rd["events"]
    h2i = space.hash_to_idx
    init_idxs = [h2i[str(h)] for h in rd["init_hashes"]]
    init_vec = struct[init_idxs].mean(axis=0)
    init_best_idx = max(init_idxs, key=lambda idx: float(val_true[idx]))

    high_sum: Dict[str, float] = {}
    high_cnt: Dict[str, int] = {}
    high_first: Dict[str, int] = {}
    low_sum: Dict[str, float] = {}
    low_cnt: Dict[str, int] = {}
    low_first: Dict[str, int] = {}

    explored_idxs: List[int] = list(init_idxs)
    ev_ptr = 0
    n_ev = len(evs)

    inc_vecs: List[List[float]] = []
    rec_vecs: List[List[float]] = []
    inc_vals: List[float] = []
    inc_arch_idxs: List[int] = []
    inc_changed: List[int] = []
    eval_counts: List[int] = []
    last_fids: List[str] = []
    inc_ops_nb201: List[List[int]] = []

    prev_inc_idx = -1
    last_fid = "init"

    for ep in timeline_epochs:
        if ep == 0:
            inc_vecs.append([round(float(x), 3) for x in init_vec])
            rec_vecs.append([round(float(x), 3) for x in init_vec])
            inc_vals.append(round(float(np.mean(val_true[init_idxs])), 5))
            inc_arch_idxs.append(-1)
            inc_changed.append(0)
            eval_counts.append(0)
            last_fids.append("init")
            if nb201_ops_all is not None:
                inc_ops_nb201.append([-1] * 6)
            continue

        while ev_ptr < n_ev and int(evs[ev_ptr]["cum_epochs"]) <= int(ep):
            ev = evs[ev_ptr]
            h = str(ev["hash"])
            fid = str(ev["fidelity"])
            v = float(ev["val_obs"])
            aidx = h2i[h]
            explored_idxs.append(aidx)
            last_fid = fid
            if fid == "high":
                high_sum[h] = high_sum.get(h, 0.0) + v
                high_cnt[h] = high_cnt.get(h, 0) + 1
                if h not in high_first:
                    high_first[h] = ev_ptr
            else:
                low_sum[h] = low_sum.get(h, 0.0) + v
                low_cnt[h] = low_cnt.get(h, 0) + 1
                if h not in low_first:
                    low_first[h] = ev_ptr
            ev_ptr += 1

        if high_cnt:
            inc_h = max(high_cnt.keys(), key=lambda k: (high_sum[k] / high_cnt[k], -high_first[k]))
            cur_idx = h2i[inc_h]
        elif low_cnt:
            inc_h = max(low_cnt.keys(), key=lambda k: (low_sum[k] / low_cnt[k], -low_first[k]))
            cur_idx = h2i[inc_h]
        else:
            cur_idx = init_best_idx

        win_slice = explored_idxs[-int(rolling_window) :]
        rec_vec = struct[win_slice].mean(axis=0)

        changed = 1 if (prev_inc_idx != -1 and cur_idx != prev_inc_idx) else (1 if (prev_inc_idx == -1 and ev_ptr > 0) else 0)
        prev_inc_idx = cur_idx

        inc_vecs.append([round(float(x), 3) for x in struct[cur_idx]])
        rec_vecs.append([round(float(x), 3) for x in rec_vec])
        inc_vals.append(round(float(val_true[cur_idx]), 5))
        inc_arch_idxs.append(int(cur_idx))
        inc_changed.append(changed)
        eval_counts.append(int(ev_ptr))
        last_fids.append(last_fid)
        if nb201_ops_all is not None:
            inc_ops_nb201.append([int(x) for x in nb201_ops_all[cur_idx]])

    out: Dict[str, Any] = {
        "inc_vecs": inc_vecs,
        "rec_vecs": rec_vecs,
        "inc_vals": inc_vals,
        "inc_arch_idxs": inc_arch_idxs,
        "inc_changed": inc_changed,
        "eval_counts": eval_counts,
        "last_fids": last_fids,
    }
    if nb201_ops_all is not None:
        out["inc_ops_nb201"] = inc_ops_nb201
    return out


def extract_replay_dataset(
    cfg: Dict[str, Any],
    manifest: Dict[str, Any],
    raw_root: Path,
) -> Dict[str, Any]:
    """Extract compact epoch-by-epoch 1-seed replay payload for all 3 tasks."""
    seed_single = int(manifest["seed_internal_single"])
    branches = list(cfg["branches"])
    datasets: Dict[str, Any] = {}

    for tid in cfg["tasks"]:
        space = load_search_space(tid, require_train_times=False)
        struct = np.asarray(space.struct, dtype=np.float64)
        val_true = np.asarray(space.val_true_high, dtype=np.float64)
        feat_names = list(space.struct_names)
        nb201_ops_all = space.raw.reshape(-1, 6, 5).argmax(axis=2) if space.benchmark == "nb201" else None

        rand_mean = struct.mean(axis=0)
        rand_sd = np.where(struct.std(axis=0) > 1e-12, struct.std(axis=0), 1.0)
        q_elite = float(np.quantile(val_true, 0.999))
        elite_mean = struct[val_true >= q_elite - 1e-12].mean(axis=0)
        global_max = float(np.max(val_true))

        sf = raw_root / tid / ("seed_%d.jsonl" % seed_single)
        with open(sf, "r", encoding="utf-8") as f:
            runs = {str(d["branch"]): d for d in (json.loads(line) for line in f if line.strip())}

        # Union of ALL cum_epochs checkpoints across all 6 branches starting from 0 (Init)
        ep_set = {0}
        for b in branches:
            for ev in runs[b]["events"]:
                ep_set.add(int(ev["cum_epochs"]))
        timeline = sorted(ep_set)

        init_idxs = [space.hash_to_idx[str(h)] for h in runs["vanilla"]["init_hashes"]]
        init_mean = struct[init_idxs].mean(axis=0)

        # Sort features by V5's absolute standardized shift on this 1 seed (biggest movers on top)
        v5_final_idx = space.hash_to_idx[str(runs["v5_struct_low"]["selected_hash"])]
        v5_final_vec = struct[v5_final_idx]
        feat_order = sorted(
            range(len(feat_names)),
            key=lambda j: -abs((v5_final_vec[j] - init_mean[j]) / rand_sd[j]),
        )

        # Build branch trajectories reordered by feat_order
        branch_frames: Dict[str, Any] = {}
        for b in branches:
            bf = _build_branch_epoch_frames(
                rd=runs[b],
                space=space,
                struct=struct,
                val_true=val_true,
                nb201_ops_all=nb201_ops_all,
                timeline_epochs=timeline,
                rolling_window=10,
            )
            # Reorder columns of inc_vecs and rec_vecs to match feat_order
            bf["inc_vecs"] = [[row[j] for j in feat_order] for row in bf["inc_vecs"]]
            bf["rec_vecs"] = [[row[j] for j in feat_order] for row in bf["rec_vecs"]]
            branch_frames[b] = bf

        # Compute min/max Z-score across all frames for stable axis scaling
        z_lo = -1.5
        z_hi = 1.5
        for pos, j in enumerate(feat_order):
            for val in (init_mean[j], elite_mean[j]):
                z = (float(val) - float(rand_mean[j])) / float(rand_sd[j])
                z_lo = min(z_lo, z)
                z_hi = max(z_hi, z)
            for b in ("vanilla", "v1_guided", "v2_screen", "v3_d1", "v4_verif", "v5_struct_low"):
                for row in branch_frames[b]["inc_vecs"]:
                    z = (float(row[pos]) - float(rand_mean[j])) / float(rand_sd[j])
                    z_lo = min(z_lo, z)
                    z_hi = max(z_hi, z)

        datasets[tid] = {
            "task_id": tid,
            "title": TASK_TITLES[tid],
            "full_title": TASK_FULL_TITLES[tid],
            "benchmark": space.benchmark,
            "seed": seed_single,
            "e_low": int(space.e_low),
            "e_high": int(space.e_high),
            "budget_cap": int(cfg["budget_epochs_by_task"][tid]),
            "global_max": round(global_max, 5),
            "timeline": timeline,
            "z_min": round(z_lo - 0.35, 2),
            "z_max": round(z_hi + 0.35, 2),
            "features": [
                {
                    "key": feat_names[j],
                    "label": FRIENDLY_ALL_NAMES.get(feat_names[j], feat_names[j]),
                    "init": round(float(init_mean[j]), 3),
                    "rand_mean": round(float(rand_mean[j]), 4),
                    "rand_sd": round(float(rand_sd[j]), 4),
                    "elite": round(float(elite_mean[j]), 3),
                }
                for j in feat_order
            ],
            "nb201_edges": ["%d→%d" % (u, v) for u, v in NB201_EDGE_ORDER] if space.benchmark == "nb201" else None,
            "nb201_op_names": [NB201_OP_SHORT[o] for o in NB201_OPS] if space.benchmark == "nb201" else None,
            "branches": branch_frames,
        }

    return {
        "seed": seed_single,
        "branch_order": branches,
        "branch_labels": BRANCH_LABELS,
        "branch_colors": BRANCH_COLORS,
        "tasks": datasets,
    }


def build_replay_html(payload: Dict[str, Any], out_html_path: Path) -> None:
    """Write standalone interactive 1-seed epoch-by-epoch feature shift replay HTML."""
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    html = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Phát lại Dịch chuyển Từng Feature theo Mỗi Epoch (1 Seed)</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
    header { background: linear-gradient(135deg, #064e3b, #1e3a8a); color: #fff; padding: 18px 26px; }
    header h1 { margin: 0 0 5px; font-size: 21px; }
    header p { margin: 0; opacity: 0.92; font-size: 13px; }
    .nav-row { margin-top: 10px; display: flex; gap: 8px; flex-wrap: wrap; }
    .nav-link { display: inline-block; padding: 5px 12px; border-radius: 999px; background: rgba(255,255,255,0.16); color: #fff; text-decoration: none; font-size: 12.2px; font-weight: 600; }
    .nav-link:hover { background: rgba(255,255,255,0.28); }
    .wrap { max-width: 1480px; margin: 16px auto; padding: 0 18px 56px; }
    .guide-banner { background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #2563eb; border-radius: 10px; padding: 11px 14px; margin-bottom: 14px; font-size: 13px; line-height: 1.55; color: #1e3a8a; }
    .top-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
    .tabs { display: flex; gap: 8px; flex-wrap: wrap; }
    .tab-btn { padding: 8px 16px; border-radius: 9px; border: 1px solid #cbd5e1; background: #fff; color: #334155; font-size: 13px; font-weight: 700; cursor: pointer; }
    .tab-btn.active { background: #1e3a8a; border-color: #1e3a8a; color: #fff; box-shadow: 0 3px 10px rgba(30,58,138,0.22); }
    .mode-switch { display: inline-flex; background: #e2e8f0; padding: 3px; border-radius: 9px; gap: 4px; }
    .mode-btn { border: none; background: transparent; padding: 6px 12px; border-radius: 7px; font-size: 12.5px; font-weight: 600; color: #475569; cursor: pointer; }
    .mode-btn.active { background: #059669; color: #fff; }
    .card { background: #fff; border-radius: 12px; box-shadow: 0 1px 4px rgba(15,23,42,0.08); padding: 14px 18px; margin-bottom: 14px; }

    /* Player controls */
    .player-sticky { position: sticky; top: 8px; z-index: 40; border: 1px solid #cbd5e1; box-shadow: 0 6px 20px rgba(15,23,42,0.10); }
    .ctrl-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
    .ctrl-btn { padding: 6px 12px; border-radius: 8px; border: 1px solid #cbd5e1; background: #fff; color: #0f172a; font-size: 12.5px; font-weight: 700; cursor: pointer; }
    .ctrl-btn:hover { background: #f1f5f9; }
    .ctrl-btn.primary { background: #059669; border-color: #059669; color: #fff; min-width: 86px; }
    .ctrl-btn.primary:hover { background: #047857; }
    .ctrl-btn.accent { background: #eff6ff; border-color: #93c5fd; color: #1d4ed8; }
    .speed-sel { padding: 5px 8px; border-radius: 7px; border: 1px solid #cbd5e1; font-size: 12.5px; font-weight: 600; background: #fff; }
    .epoch-readout { margin-left: auto; font-size: 15px; font-weight: 800; color: #0f172a; background: #f1f5f9; padding: 5px 12px; border-radius: 8px; font-variant-numeric: tabular-nums; }
    .slider-wrap { display: flex; align-items: center; gap: 10px; }
    #epoch-slider { flex: 1; accent-color: #059669; height: 7px; cursor: pointer; }

    /* Live HUD + mini accuracy timeline */
    .hud-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; margin-top: 10px; }
    .hud-card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 9px 12px; background: #f8fafc; transition: box-shadow 0.2s, border-color 0.2s; }
    .hud-card.flash { border-color: #059669; box-shadow: 0 0 0 3px rgba(5,150,105,0.22); background: #ecfdf5; }
    .hud-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
    .hud-name { font-size: 12.5px; font-weight: 800; }
    .hud-badge { font-size: 11px; padding: 1px 7px; border-radius: 999px; background: #e2e8f0; color: #334155; font-weight: 600; }
    .hud-val { font-size: 18px; font-weight: 800; font-variant-numeric: tabular-nums; color: #0f172a; }
    .hud-sub { font-size: 11.5px; color: #64748b; margin-top: 2px; }

    /* Branch selector checkboxes */
    .branch-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 12.5px; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid #e2e8f0; }
    .b-chip { display: inline-flex; align-items: center; gap: 5px; padding: 4px 10px; border-radius: 999px; border: 1px solid #cbd5e1; background: #fff; cursor: pointer; font-weight: 600; user-select: none; }
    .b-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

    /* Legend row */
    .legend-bar { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12.2px; color: #334155; margin-bottom: 10px; align-items: center; }
    .leg-item { display: inline-flex; align-items: center; gap: 6px; }
    .leg-hollow { width: 11px; height: 11px; border-radius: 50%; border: 2px solid #475569; background: #fff; display: inline-block; }
    .leg-bar { width: 3px; height: 14px; background: #0f172a; display: inline-block; }

    /* Single unified feature shift table */
    .unified-tbl { width: 100%; border-collapse: collapse; }
    .unified-tbl th { background: #f1f5f9; color: #334155; font-size: 12px; font-weight: 700; text-align: left; padding: 8px 10px; border-bottom: 2px solid #cbd5e1; white-space: nowrap; }
    .unified-tbl td { padding: 5px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; }
    .unified-tbl tbody tr:nth-child(even) { background: #f8fafc; }
    .unified-tbl tbody tr.row-moved { background: #fffbeb; }
    .feat-name-cell { width: 200px; }
    .feat-lbl { font-size: 12.5px; font-weight: 700; color: #0f172a; }
    .feat-key { font-size: 10.5px; color: #64748b; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    .track-cell { min-width: 420px; }
    .vals-cell { width: 320px; }
    .val-chips { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
    .v-chip { display: inline-flex; align-items: center; gap: 4px; font-size: 11.2px; padding: 2px 7px; border-radius: 999px; border: 1px solid #e2e8f0; background: #fff; font-variant-numeric: tabular-nums; transition: transform 0.15s, box-shadow 0.15s; }
    .v-chip.chip-moved { font-weight: 800; box-shadow: 0 0 0 2px currentColor; transform: scale(1.04); }
    .v-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
    .ref-cell { width: 125px; font-size: 11.5px; color: #475569; font-variant-numeric: tabular-nums; white-space: nowrap; }

    /* NB201 live 6-edge genome strip */
    .edge-strip { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
    .edge-pill { font-size: 11px; padding: 2px 7px; border-radius: 6px; font-weight: 700; border: 1px solid rgba(15,23,42,0.12); }
    .op-0 { background: #f1f5f9; color: #64748b; }
    .op-1 { background: #dbeafe; color: #1d4ed8; }
    .op-2 { background: #fef3c7; color: #b45309; }
    .op-3 { background: #d1fae5; color: #065f46; }
    .op-4 { background: #fee2e2; color: #b91c1c; }

    /* Mini accuracy chart */
    .acc-chart-wrap { margin-top: 8px; cursor: crosshair; }
    .muted { color: #64748b; font-size: 11.5px; }
  </style>
</head>
<body>
  <header>
    <h1>Phát lại Dịch chuyển Từng Feature sau Mỗi Epoch — 1 Seed Độc lập (seed = <span id="hdr-seed"></span>)</h1>
    <p>Kéo thanh trượt Epoch hoặc bấm ▶ Phát để xem trực tiếp 100% đặc trưng dịch chuyển qua từng mốc epoch · Phím tắt: <b>Space</b> (Phát/Dừng), <b>← / →</b> (Lùi/Tiến 1 mốc)</p>
    <div class="nav-row">
      <a class="nav-link" href="v1_v5_feature_trends.html">← Xem Xu hướng Feature (1 Seed &amp; 300 Seeds)</a>
      <a class="nav-link" href="v1_v5_benchmark_dashboard.html">← Quay lại Dashboard Tổng hợp V1 → V5</a>
    </div>
  </header>

  <div class="wrap">
    <div class="guide-banner">
      <b>Cách xem nhanh trong 5 giây:</b>
      (1) Chọn 1 trong 3 bài toán bên dưới và tích chọn các phiên bản muốn so sánh (có thể bật đủ cả 6 phiên bản ngay trên <b>cùng 1 bảng duy nhất</b>!).
      (2) Bấm <b>▶ Phát</b> hoặc kéo thanh <b>Epoch</b>: trên mỗi dòng đặc trưng, <b>chấm rỗng ○</b> là điểm xuất phát ban đầu (<code>Init 0e</code>), <b>vạch đứng đen |</b> là chuẩn <b>Top 0,1% Đỉnh cao</b>, và <b>mỗi phiên bản chạy bằng đúng màu riêng của nó</b> trên cùng 1 thanh ngang.
      (3) Mỗi khi phiên bản nào <b>vừa dịch chuyển</b> tại mốc epoch đó, chấm màu và thẻ số của chính phiên bản đó sẽ <b>phát sáng viền nổi bật</b> ngay lập tức!
    </div>

    <div class="top-bar">
      <div class="tabs" id="task-tabs"></div>
      <div class="mode-switch" id="view-mode-switch">
        <button type="button" class="mode-btn active" data-mode="inc">Mạng tốt nhất hiện có (Incumbent)</button>
        <button type="button" class="mode-btn" data-mode="rec">10 mạng gần nhất đang thử (Trôi mượt)</button>
      </div>
    </div>

    <div class="card player-sticky">
      <div class="ctrl-row">
        <button type="button" class="ctrl-btn primary" id="btn-play">▶ Phát</button>
        <button type="button" class="ctrl-btn" id="btn-reset" title="Về Init 0e">⏮ 0e</button>
        <button type="button" class="ctrl-btn" id="btn-prev" title="Mốc epoch trước">◀ Lùi</button>
        <button type="button" class="ctrl-btn" id="btn-next" title="Mốc epoch tiếp">Tiến ▶</button>
        <button type="button" class="ctrl-btn accent" id="btn-next-jump" title="Nhảy thẳng tới epoch tiếp theo mà V5 đổi mạng tốt nhất">⏭ Nhảy tới lần V5 đổi mạng</button>
        <label style="font-size:12.5px;font-weight:600;color:#475569;">Tốc độ:
          <select id="speed-sel" class="speed-sel">
            <option value="450">0.5× (Chậm)</option>
            <option value="200" selected>1× (Vừa)</option>
            <option value="85">2× (Nhanh)</option>
            <option value="32">5× (Rất nhanh)</option>
          </select>
        </label>
        <div class="epoch-readout" id="epoch-readout">Epoch: 0 / 15.200 (0.0%)</div>
      </div>

      <div class="slider-wrap">
        <span class="muted">0e (Init)</span>
        <input type="range" id="epoch-slider" min="0" max="100" value="0" step="1" />
        <span class="muted" id="max-ep-lbl">15.200e</span>
      </div>

      <div class="acc-chart-wrap" id="acc-chart-wrap" title="Bấm trực tiếp lên đồ thị để nhảy tới đúng mốc epoch đó"></div>
      <div class="hud-grid" id="hud-grid"></div>
    </div>

    <div class="card">
      <div class="branch-bar" id="branch-bar">
        <span style="font-weight:700;color:#334155;">Bật / tắt phiên bản trên bảng:</span>
      </div>
      <div class="legend-bar">
        <span class="leg-item"><span class="leg-hollow"></span> Ban đầu (Init 0e)</span>
        <span class="leg-item"><span class="leg-bar"></span> Chuẩn Top 0,1% Đỉnh cao</span>
        <span class="leg-item"><span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#059669;box-shadow:0 0 0 3px rgba(5,150,105,0.35);"></span> Chấm &amp; đường cùng màu từng phiên bản (tỏa sáng khi vừa dịch chuyển!)</span>
      </div>
      <div style="overflow-x:auto;">
        <table class="unified-tbl">
          <thead>
            <tr>
              <th>Đặc trưng (<span id="feat-count-lbl">19/19</span>)</th>
              <th>Chuyển dịch đồng thời các phiên bản (từ Init ○ → vị trí hiện tại ● so với chuẩn Top 0,1% |)</th>
              <th>Init / Top 0,1%</th>
              <th>Giá trị hiện tại từng phiên bản (màu nào của bản đó)</th>
            </tr>
          </thead>
          <tbody id="unified-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    (function() {
      var PAYLOAD = __PAYLOAD_JSON__;
      var TASK_ORDER = ["nb201_cifar100", "nb201_imagenet16_120", "nb101_cifar10"];
      var curTask = TASK_ORDER[0];
      var curMode = "inc"; // "inc" or "rec"
      var curFrame = 0;
      var selectedBranches = ["vanilla", "v1_guided", "v2_screen", "v3_d1", "v4_verif", "v5_struct_low"];
      var timerId = null;

      document.getElementById("hdr-seed").textContent = PAYLOAD.seed;

      // Build task tabs
      var tabsEl = document.getElementById("task-tabs");
      TASK_ORDER.forEach(function(tid) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tab-btn" + (tid === curTask ? " active" : "");
        btn.textContent = PAYLOAD.tasks[tid].title;
        btn.addEventListener("click", function() {
          stopPlay();
          curTask = tid;
          curFrame = 0;
          tabsEl.querySelectorAll(".tab-btn").forEach(function(b) { b.classList.remove("active"); });
          btn.classList.add("active");
          initTaskUI();
        });
        tabsEl.appendChild(btn);
      });

      // Build branch toggles
      var bBar = document.getElementById("branch-bar");
      PAYLOAD.branch_order.forEach(function(b) {
        var lbl = document.createElement("label");
        lbl.className = "b-chip";
        var cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = selectedBranches.indexOf(b) >= 0;
        cb.addEventListener("change", function() {
          if (cb.checked) {
            if (selectedBranches.indexOf(b) < 0) selectedBranches.push(b);
          } else {
            if (selectedBranches.length <= 1) { cb.checked = true; return; }
            selectedBranches = selectedBranches.filter(function(x) { return x !== b; });
          }
          selectedBranches.sort(function(a, c) {
            return PAYLOAD.branch_order.indexOf(a) - PAYLOAD.branch_order.indexOf(c);
          });
          renderFrame(false);
        });
        var dot = document.createElement("span");
        dot.className = "b-dot";
        dot.style.background = PAYLOAD.branch_colors[b];
        lbl.appendChild(cb);
        lbl.appendChild(dot);
        lbl.appendChild(document.createTextNode(PAYLOAD.branch_labels[b]));
        bBar.appendChild(lbl);
      });

      // View mode toggle
      document.querySelectorAll("#view-mode-switch .mode-btn").forEach(function(btn) {
        btn.addEventListener("click", function() {
          curMode = btn.getAttribute("data-mode");
          document.querySelectorAll("#view-mode-switch .mode-btn").forEach(function(b) { b.classList.remove("active"); });
          btn.classList.add("active");
          renderFrame(false);
        });
      });

      var slider = document.getElementById("epoch-slider");
      var btnPlay = document.getElementById("btn-play");

      function stopPlay() {
        if (timerId !== null) {
          clearInterval(timerId);
          timerId = null;
        }
        btnPlay.textContent = "▶ Phát";
      }

      function startPlay() {
        var td = PAYLOAD.tasks[curTask];
        if (curFrame >= td.timeline.length - 1) curFrame = 0;
        btnPlay.textContent = "⏸ Dừng";
        var delay = parseInt(document.getElementById("speed-sel").value, 10) || 200;
        timerId = setInterval(function() {
          if (curFrame < td.timeline.length - 1) {
            curFrame++;
            slider.value = curFrame;
            renderFrame(true);
          } else {
            stopPlay();
          }
        }, delay);
      }

      btnPlay.addEventListener("click", function() {
        if (timerId !== null) stopPlay(); else startPlay();
      });
      document.getElementById("speed-sel").addEventListener("change", function() {
        if (timerId !== null) { stopPlay(); startPlay(); }
      });
      document.getElementById("btn-reset").addEventListener("click", function() {
        stopPlay(); curFrame = 0; slider.value = 0; renderFrame(false);
      });
      document.getElementById("btn-prev").addEventListener("click", function() {
        stopPlay(); if (curFrame > 0) { curFrame--; slider.value = curFrame; renderFrame(true); }
      });
      document.getElementById("btn-next").addEventListener("click", function() {
        stopPlay();
        var td = PAYLOAD.tasks[curTask];
        if (curFrame < td.timeline.length - 1) { curFrame++; slider.value = curFrame; renderFrame(true); }
      });
      document.getElementById("btn-next-jump").addEventListener("click", function() {
        stopPlay();
        var td = PAYLOAD.tasks[curTask];
        var ch = td.branches.v5_struct_low.inc_changed;
        for (var i = curFrame + 1; i < ch.length; i++) {
          if (ch[i] === 1) {
            curFrame = i; slider.value = curFrame; renderFrame(true); return;
          }
        }
        curFrame = ch.length - 1; slider.value = curFrame; renderFrame(true);
      });
      slider.addEventListener("input", function() {
        stopPlay();
        curFrame = parseInt(slider.value, 10) || 0;
        renderFrame(true);
      });

      document.addEventListener("keydown", function(e) {
        if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
        if (e.code === "Space") { e.preventDefault(); if (timerId !== null) stopPlay(); else startPlay(); }
        else if (e.code === "ArrowRight") { e.preventDefault(); document.getElementById("btn-next").click(); }
        else if (e.code === "ArrowLeft") { e.preventDefault(); document.getElementById("btn-prev").click(); }
      });

      function renderAccChart(td) {
        var W = 1280, H = 92, mL = 44, mR = 14, mT = 10, mB = 20;
        var pw = W - mL - mR, ph = H - mT - mB;
        var tl = td.timeline, cap = td.budget_cap;
        var vmin = 1.0, vmax = td.global_max;
        selectedBranches.forEach(function(b) {
          td.branches[b].inc_vals.forEach(function(v, i) { if (i > 0 && v < vmin) vmin = v; });
        });
        if (vmin >= vmax) vmin = vmax - 0.05;
        vmin -= (vmax - vmin) * 0.08;
        vmax += (vmax - vmin) * 0.06;

        function sx(ep) { return mL + (ep / cap) * pw; }
        function sy(v) { return mT + (1.0 - (v - vmin) / (vmax - vmin)) * ph; }

        var svg = ['<svg id="acc-svg" viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;height:auto;display:block;">'];
        svg.push('<rect x="' + mL + '" y="' + mT + '" width="' + pw + '" height="' + ph + '" fill="#f8fafc" stroke="#e2e8f0"/>');
        // Global max line
        var yg = sy(td.global_max);
        svg.push('<line x1="' + mL + '" y1="' + yg.toFixed(1) + '" x2="' + (W - mR) + '" y2="' + yg.toFixed(1) + '" stroke="#0f172a" stroke-width="1" stroke-dasharray="3,3" opacity="0.5"/>');
        svg.push('<text x="' + (mL - 5) + '" y="' + (yg + 3).toFixed(1) + '" text-anchor="end" font-size="9.5" fill="#475569">' + td.global_max.toFixed(3) + '</text>');
        svg.push('<text x="' + (mL - 5) + '" y="' + (H - mB) + '" text-anchor="end" font-size="9.5" fill="#64748b">' + vmin.toFixed(3) + '</text>');

        selectedBranches.forEach(function(b) {
          var vals = td.branches[b].inc_vals;
          var pts = [];
          for (var i = 1; i < tl.length; i++) {
            pts.push(sx(tl[i]).toFixed(1) + "," + sy(vals[i]).toFixed(1));
          }
          var lw = b === "v5_struct_low" ? 2.4 : 1.5;
          svg.push('<polyline fill="none" stroke="' + PAYLOAD.branch_colors[b] + '" stroke-width="' + lw + '" points="' + pts.join(" ") + '"/>');
        });

        // Current epoch cursor
        var curEp = tl[curFrame];
        var cx = sx(curEp);
        svg.push('<line x1="' + cx.toFixed(1) + '" y1="' + mT + '" x2="' + cx.toFixed(1) + '" y2="' + (H - mB) + '" stroke="#dc2626" stroke-width="2"/>');
        selectedBranches.forEach(function(b) {
          if (curFrame > 0) {
            var cy = sy(td.branches[b].inc_vals[curFrame]);
            svg.push('<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="3.6" fill="' + PAYLOAD.branch_colors[b] + '" stroke="#fff" stroke-width="1"/>');
          }
        });
        svg.push('<text x="' + Math.min(W - 60, Math.max(mL + 40, cx)).toFixed(1) + '" y="' + (H - 5) + '" text-anchor="middle" font-size="10" font-weight="700" fill="#dc2626">' + curEp + 'e</text>');
        svg.push('</svg>');

        var wrap = document.getElementById("acc-chart-wrap");
        wrap.innerHTML = svg.join("");
        var svgEl = document.getElementById("acc-svg");
        svgEl.addEventListener("click", function(ev) {
          stopPlay();
          var r = svgEl.getBoundingClientRect();
          var relX = ((ev.clientX - r.left) / r.width) * W;
          var frac = Math.max(0, Math.min(1, (relX - mL) / pw));
          var targetEp = frac * cap;
          var bestI = 0, bestD = 1e18;
          for (var i = 0; i < tl.length; i++) {
            var d = Math.abs(tl[i] - targetEp);
            if (d < bestD) { bestD = d; bestI = i; }
          }
          curFrame = bestI;
          slider.value = curFrame;
          renderFrame(true);
        });
      }

      function renderUnifiedTrackSvg(zStart, zElite, items, zMin, zMax) {
        var nB = items.length;
        var rowStep = nB <= 3 ? 11 : 9;
        var padTop = 9, padBot = 9;
        var H = padTop + padBot + Math.max(1, nB - 1) * rowStep;
        var W = 480, pL = 14, pR = 14;
        var span = Math.max(0.1, zMax - zMin);
        function sx(z) {
          var c = Math.max(zMin, Math.min(zMax, z));
          return pL + ((c - zMin) / span) * (W - pL - pR);
        }
        var x0 = sx(0), xs = sx(zStart), xe = sx(zElite);
        var parts = ['<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;height:' + H + 'px;display:block;">'];
        // Reference lines spanning full height of the unified row
        parts.push('<line x1="' + x0.toFixed(1) + '" y1="2" x2="' + x0.toFixed(1) + '" y2="' + (H - 2) + '" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="2,2"/>');
        parts.push('<line x1="' + xs.toFixed(1) + '" y1="2" x2="' + xs.toFixed(1) + '" y2="' + (H - 2) + '" stroke="#94a3b8" stroke-width="1.1" opacity="0.65"/>');
        parts.push('<line x1="' + xe.toFixed(1) + '" y1="1" x2="' + xe.toFixed(1) + '" y2="' + (H - 1) + '" stroke="#0f172a" stroke-width="2.2"/>');

        // One color-coded lane per branch inside the same row so dots NEVER obscure each other
        items.forEach(function(it, i) {
          var y = (nB === 1) ? (H / 2) : (padTop + i * rowStep);
          var xc = sx(it.zCur);
          var col = it.color;
          var lw = it.branch === "v5_struct_low" ? 2.8 : (it.moved ? 2.4 : 1.7);
          var op = it.moved ? 1.0 : (it.branch === "v5_struct_low" ? 0.95 : 0.78);

          // Faint horizontal lane guide
          parts.push('<line x1="' + pL + '" y1="' + y.toFixed(1) + '" x2="' + (W - pR) + '" y2="' + y.toFixed(1) + '" stroke="#f1f5f9" stroke-width="1"/>');

          // Colored shift segment from Init -> current branch position
          if (Math.abs(xc - xs) > 2.0) {
            parts.push('<line x1="' + xs.toFixed(1) + '" y1="' + y.toFixed(1) + '" x2="' + xc.toFixed(1) + '" y2="' + y.toFixed(1) + '" stroke="' + col + '" stroke-width="' + lw + '" stroke-linecap="round" opacity="' + op + '"/>');
          }
          // Halo glow if THIS branch just moved at this exact epoch
          if (it.moved) {
            parts.push('<circle cx="' + xc.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="7.2" fill="' + col + '" opacity="0.26"/>');
          }
          // Hollow init anchor on the lane
          parts.push('<circle cx="' + xs.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="2.3" fill="#fff" stroke="#64748b" stroke-width="1"/>');
          // Branch solid dot (color-coded) with hover title
          var rDot = it.moved ? 4.6 : (it.branch === "v5_struct_low" ? 4.0 : 3.3);
          parts.push('<circle cx="' + xc.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="' + rDot + '" fill="' + col + '" stroke="#fff" stroke-width="0.9"><title>' + it.label + ': ' + it.valStr + ' (Init ' + it.initStr + ')</title></circle>');
        });

        parts.push('</svg>');
        return parts.join("");
      }

      function renderFrame(detectChanges) {
        var td = PAYLOAD.tasks[curTask];
        var ep = td.timeline[curFrame];
        var pct = (100.0 * ep / td.budget_cap).toFixed(1);
        document.getElementById("epoch-readout").textContent =
          "Epoch: " + ep.toLocaleString("vi-VN") + " / " + td.budget_cap.toLocaleString("vi-VN") + " (" + pct + "%) · Khung " + curFrame + "/" + (td.timeline.length - 1);
        document.getElementById("feat-count-lbl").textContent = td.features.length + "/" + td.features.length;

        renderAccChart(td);

        // HUD cards
        var hudEl = document.getElementById("hud-grid");
        var hudHtml = [];
        selectedBranches.forEach(function(b) {
          var bf = td.branches[b];
          var val = bf.inc_vals[curFrame];
          var evN = bf.eval_counts[curFrame];
          var fid = bf.last_fids[curFrame];
          var aidx = bf.inc_arch_idxs[curFrame];
          var justCh = detectChanges && curFrame > 0 && bf.inc_changed[curFrame] === 1;
          var fidTxt = fid === "init" ? "Khởi tạo" : (fid === "low" ? td.e_low + "e (Low)" : td.e_high + "e (High)");
          var edgeHtml = "";
          if (td.nb201_edges && bf.inc_ops_nb201) {
            var ops = bf.inc_ops_nb201[curFrame];
            if (ops[0] >= 0) {
              var pills = [];
              for (var e = 0; e < 6; e++) {
                pills.push('<span class="edge-pill op-' + ops[e] + '">' + td.nb201_edges[e] + ': ' + td.nb201_op_names[ops[e]] + '</span>');
              }
              edgeHtml = '<div class="edge-strip">' + pills.join("") + '</div>';
            }
          }
          hudHtml.push(
            '<div class="hud-card' + (justCh ? ' flash' : '') + '" style="' + (justCh ? ('border-color:' + PAYLOAD.branch_colors[b] + ';') : '') + '">' +
              '<div class="hud-top">' +
                '<span class="hud-name" style="color:' + PAYLOAD.branch_colors[b] + ';">' + PAYLOAD.branch_labels[b] + '</span>' +
                '<span class="hud-badge">' + (justCh ? '★ Vừa lên mạng mới!' : (evN + ' lần thử · ' + fidTxt)) + '</span>' +
              '</div>' +
              '<div class="hud-val">' + (curFrame === 0 ? 'Init (' + val.toFixed(4) + ')' : 'val_true: ' + val.toFixed(5)) + '</div>' +
              '<div class="hud-sub">' + (aidx >= 0 ? ('Mạng tốt nhất: #' + aidx + ' · Cách đỉnh: ' + (td.global_max - val).toFixed(5)) : 'Trung bình 10 mạng khởi tạo chung') + '</div>' +
              edgeHtml +
            '</div>'
          );
        });
        hudEl.innerHTML = hudHtml.join("");

        // Single unified table: 1 row per feature, all selected branches moving together on one shared track
        var tbody = document.getElementById("unified-tbody");
        var prevF = Math.max(0, curFrame - 1);
        var shortTag = {vanilla:"Van", v1_guided:"V1", v2_screen:"V2", v3_d1:"V3", v4_verif:"V4", v5_struct_low:"V5"};
        var rowsHtml = [];

        td.features.forEach(function(f, idx) {
          var vInit = f.init;
          var zS = (vInit - f.rand_mean) / f.rand_sd;
          var zE = (f.elite - f.rand_mean) / f.rand_sd;
          var anyMoved = false;
          var items = [];
          var chips = [];

          selectedBranches.forEach(function(b) {
            var bf = td.branches[b];
            var vCur = (curMode === "inc") ? bf.inc_vecs[curFrame][idx] : bf.rec_vecs[curFrame][idx];
            var vPrev = (curMode === "inc") ? bf.inc_vecs[prevF][idx] : bf.rec_vecs[prevF][idx];
            var moved = detectChanges && curFrame > 0 && Math.abs(vCur - vPrev) > 1e-4;
            if (moved) anyMoved = true;
            var zC = (vCur - f.rand_mean) / f.rand_sd;
            var col = PAYLOAD.branch_colors[b];
            var curStr = (curMode === "inc" && curFrame > 0) ? vCur.toFixed(0) : vCur.toFixed(2);
            items.push({
              branch: b,
              label: PAYLOAD.branch_labels[b],
              color: col,
              zCur: zC,
              moved: moved,
              valStr: curStr,
              initStr: vInit.toFixed(1),
            });
            chips.push(
              '<span class="v-chip' + (moved ? ' chip-moved' : '') + '" style="color:' + col + ';border-color:' + col + '55;">' +
                '<span class="v-dot" style="background:' + col + ';"></span>' +
                '<span style="color:#334155;">' + shortTag[b] + ':</span> <b>' + curStr + '</b>' +
              '</span>'
            );
          });

          var trackSvg = renderUnifiedTrackSvg(zS, zE, items, td.z_min, td.z_max);
          rowsHtml.push(
            '<tr class="' + (anyMoved ? 'row-moved' : '') + '">' +
              '<td class="feat-name-cell"><div class="feat-lbl">' + f.label + '</div><div class="feat-key">' + f.key + '</div></td>' +
              '<td class="track-cell">' + trackSvg + '</td>' +
              '<td class="ref-cell">○ ' + vInit.toFixed(2) + '<br/><b>| ' + f.elite.toFixed(2) + '</b></td>' +
              '<td class="vals-cell"><div class="val-chips">' + chips.join("") + '</div></td>' +
            '</tr>'
          );
        });
        tbody.innerHTML = rowsHtml.join("");
      }

      function initTaskUI() {
        var td = PAYLOAD.tasks[curTask];
        slider.max = td.timeline.length - 1;
        slider.value = curFrame;
        document.getElementById("max-ep-lbl").textContent = td.budget_cap.toLocaleString("vi-VN") + "e";
        renderFrame(false);
      }

      initTaskUI();
    })();
  </script>
</body>
</html>
""".replace("__PAYLOAD_JSON__", data_json)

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
    p.add_argument("--out-html", default=str(ROOT / "docs" / "htmls" / "v1_v5_feature_replay_1seed.html"))
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.manifest, "r", encoding="utf-8") as f:
        man = json.load(f)

    payload = extract_replay_dataset(cfg, man, Path(args.runs_dir) / "raw_runs")
    build_replay_html(payload, Path(args.out_html))
    size_kb = Path(args.out_html).stat().st_size / 1024.0
    print("[replay_1seed] HTML:", args.out_html, "(%.1f KB)" % size_kb)
    for tid, td in payload["tasks"].items():
        print("  %s: %d epoch frames, %d features" % (tid, len(td["timeline"]), len(td["features"])))


if __name__ == "__main__":
    main()
