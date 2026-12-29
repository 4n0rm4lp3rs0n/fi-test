"""Build standalone interactive HTML viewer for 20-seed Multi-Fidelity convergence replay.

Reads the compressed trace bundle produced by `v5/tools/extract_mf_v5_1_traces.py`
and emits a single offline-ready HTML file at
`docs/htmls/v5_1_mf_convergence_replay_20seeds.html`.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
import time
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Replay Hội tụ Multi-Fidelity V5 → V5.1c+ (3 Môi trường × 20 Seeds × 7 Model)</title>
  <style>
    :root {
      --bg: #050a14;
      --bg-panel: #0c1425;
      --bg-card: #111b31;
      --bg-soft: #16223d;
      --border: #1f3052;
      --border-hi: #334e80;
      --text: #e2e8f0;
      --text-dim: #94a3b8;
      --text-muted: #64748b;
      --c-unvisited: #475569;
      --c-surr: #f59e0b;
      --c-low: #38bdf8;
      --c-high: #10b981;
      --c-pop: #c084fc;
      --c-cur: #f43f5e;
      --c-inc: #facc15;
      --c-gmax: #ef4444;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; font-size: 13px; overflow-anchor: none; }
    body {
      background-image:
        linear-gradient(to right, rgba(30, 41, 59, 0.25) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(30, 41, 59, 0.25) 1px, transparent 1px),
        radial-gradient(circle at 50% 0%, rgba(56, 189, 248, 0.08), transparent 55%);
      background-size: 32px 32px, 32px 32px, 100% 100%;
      min-height: 100vh;
    }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "JetBrains Mono", monospace; font-variant-numeric: tabular-nums; }
    .num { font-variant-numeric: tabular-nums; }

    /* HEADER */
    header {
      background: rgba(6, 11, 22, 0.92);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      position: sticky;
      top: 0;
      z-index: 60;
    }
    .hdr-top { max-width: 1680px; margin: 0 auto; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
    .hdr-title-wrap { display: flex; align-items: center; gap: 11px; }
    .hdr-icon {
      width: 38px; height: 38px; border-radius: 10px;
      background: linear-gradient(135deg, rgba(16,185,129,0.22), rgba(56,189,248,0.22));
      border: 1px solid rgba(56,189,248,0.4);
      display: flex; align-items: center; justify-content: center; font-size: 18px; flex-shrink: 0;
    }
    header h1 { margin: 0; font-size: 17px; font-weight: 800; color: #f8fafc; letter-spacing: -0.01em; }
    header .sub { margin: 2px 0 0; font-size: 11.8px; color: var(--text-dim); }
    .hdr-nav { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
    .nav-pill {
      padding: 5px 11px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--bg-card); color: var(--text-dim); text-decoration: none;
      font-size: 11.8px; font-weight: 600; transition: all 0.15s;
    }
    .nav-pill:hover { border-color: var(--c-low); color: #fff; }

    .wrap { max-width: 1680px; margin: 0 auto; padding: 14px 20px 48px; }

    /* SELECTOR BAR: ENV + SEED + VIEW TABS */
    .selector-bar {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: stretch; justify-content: space-between;
      margin-bottom: 12px;
    }
    .env-tabs { display: flex; gap: 8px; flex-wrap: wrap; }
    .env-btn {
      padding: 8px 13px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--bg-panel); color: var(--text-dim); cursor: pointer; text-align: left;
      transition: all 0.15s;
    }
    .env-btn:hover { border-color: var(--border-hi); color: #fff; }
    .env-btn.active {
      background: linear-gradient(135deg, rgba(14,165,233,0.22), rgba(16,185,129,0.16));
      border-color: var(--c-low); color: #fff;
      box-shadow: 0 0 0 1px rgba(56,189,248,0.35), 0 4px 14px rgba(2,132,199,0.22);
    }
    .env-btn .et { font-weight: 800; font-size: 13px; display: flex; align-items: center; gap: 6px; }
    .env-btn .es { font-size: 11px; color: var(--text-dim); margin-top: 2px; }
    .env-btn.active .es { color: #bae6fd; }
    .tag-heldout { font-size: 9.5px; padding: 1px 6px; border-radius: 999px; background: rgba(245,158,11,0.2); border: 1px solid rgba(245,158,11,0.45); color: #fcd34d; font-weight: 700; }

    .view-tabs { display: inline-flex; background: var(--bg-panel); border: 1px solid var(--border); padding: 4px; border-radius: 10px; gap: 4px; align-items: center; }
    .view-btn {
      border: none; background: transparent; color: var(--text-dim); padding: 7px 13px;
      border-radius: 7px; font-size: 12.2px; font-weight: 700; cursor: pointer; transition: all 0.15s;
    }
    .view-btn:hover { color: #fff; background: rgba(255,255,255,0.05); }
    .view-btn.active { background: #0284c7; color: #fff; box-shadow: 0 2px 8px rgba(2,132,199,0.35); }

    /* SEED BAR */
    .seed-panel {
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 11px;
      padding: 9px 13px; margin-bottom: 12px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    }
    .seed-lbl { font-size: 11.8px; font-weight: 700; color: var(--text-dim); white-space: nowrap; }
    .seed-strip { display: flex; flex-wrap: wrap; gap: 4px; flex: 1; }
    .seed-pill {
      padding: 4px 8px; border-radius: 7px; border: 1px solid var(--border);
      background: var(--bg-card); color: var(--text-dim); font-size: 11px; font-weight: 700;
      cursor: pointer; display: inline-flex; align-items: center; gap: 4px; transition: all 0.12s;
    }
    .seed-pill:hover { border-color: var(--c-low); color: #fff; }
    .seed-pill.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; box-shadow: 0 0 0 2px rgba(96,165,250,0.28); }
    .seed-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
    .seed-nav-btn {
      padding: 4px 9px; border-radius: 7px; border: 1px solid var(--border); background: var(--bg-card);
      color: var(--text); font-size: 11.5px; font-weight: 700; cursor: pointer;
    }
    .seed-nav-btn:hover { background: var(--bg-soft); border-color: var(--border-hi); }

    /* COLOR LEGEND BANNER (CRITICAL USER REQUIREMENT) */
    .legend-card {
      background: linear-gradient(90deg, rgba(15,23,42,0.95), rgba(17,27,49,0.95));
      border: 1px solid var(--border-hi); border-left: 4px solid var(--c-surr);
      border-radius: 11px; padding: 10px 14px; margin-bottom: 12px;
    }
    .legend-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 7px; }
    .legend-title { font-size: 12px; font-weight: 800; color: #f8fafc; text-transform: uppercase; letter-spacing: 0.04em; }
    .proj-switch { display: inline-flex; background: #070d1a; border: 1px solid var(--border); padding: 3px; border-radius: 8px; gap: 3px; flex-wrap: wrap; }
    .proj-btn {
      border: none; background: transparent; color: var(--text-dim); padding: 4px 10px;
      border-radius: 6px; font-size: 11.4px; font-weight: 700; cursor: pointer;
    }
    .proj-btn:hover { color: #fff; }
    .proj-btn.active { background: #0f766e; color: #fff; }
    .legend-items { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; font-size: 11.8px; color: #cbd5e1; }
    .leg { display: inline-flex; align-items: center; gap: 6px; }
    .sw-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
    .sw-diamond { width: 10px; height: 10px; transform: rotate(45deg); display: inline-block; flex-shrink: 0; }
    .sw-sq { width: 10px; height: 10px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
    .sw-ring { width: 12px; height: 12px; border-radius: 50%; border: 2px solid var(--c-pop); background: transparent; display: inline-block; flex-shrink: 0; }
    .sw-cur { width: 12px; height: 12px; border-radius: 50%; border: 2px solid var(--c-cur); background: rgba(244,63,94,0.28); box-shadow: 0 0 8px rgba(244,63,94,0.65); display: inline-block; }

    /* PLAYER CARD */
    .card { background: var(--bg-panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 15px; margin-bottom: 12px; }
    .player-card { border-color: var(--border-hi); box-shadow: 0 8px 26px rgba(0,0,0,0.45); }
    .ctrl-row { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; margin-bottom: 9px; }
    .btn {
      padding: 6px 11px; border-radius: 8px; border: 1px solid var(--border-hi);
      background: var(--bg-card); color: #f1f5f9; font-size: 12px; font-weight: 700; cursor: pointer;
      display: inline-flex; align-items: center; gap: 5px; transition: all 0.12s;
    }
    .btn:hover { background: var(--bg-soft); border-color: var(--c-low); }
    .btn.primary { background: #059669; border-color: #10b981; color: #fff; min-width: 88px; justify-content: center; }
    .btn.primary:hover { background: #047857; }
    .btn.playing { background: #d97706; border-color: #f59e0b; }
    .btn.accent { background: rgba(14,165,233,0.16); border-color: rgba(56,189,248,0.45); color: #7dd3fc; }
    .btn.accent:hover { background: rgba(14,165,233,0.28); color: #fff; }
    select.sel {
      padding: 5px 8px; border-radius: 7px; border: 1px solid var(--border-hi);
      background: var(--bg-card); color: #f1f5f9; font-size: 12px; font-weight: 600;
    }
    .readout {
      margin-left: auto; background: #070d1a; border: 1px solid var(--border-hi);
      border-radius: 8px; padding: 5px 12px; font-size: 12.6px; font-weight: 800; color: #f8fafc;
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    }
    .fid-pill { padding: 2px 8px; border-radius: 999px; font-size: 10.8px; font-weight: 800; }
    .fid-low { background: rgba(56,189,248,0.18); border: 1px solid rgba(56,189,248,0.5); color: #7dd3fc; }
    .fid-high { background: rgba(16,185,129,0.2); border: 1px solid rgba(16,185,129,0.55); color: #6ee7b7; }
    .fid-surr { background: rgba(245,158,11,0.2); border: 1px solid rgba(245,158,11,0.55); color: #fcd34d; }
    .fid-none { background: rgba(148,163,184,0.16); border: 1px solid rgba(148,163,184,0.35); color: #cbd5e1; }
    .fid-refit { background: rgba(244,63,94,0.22); border: 1px solid rgba(244,63,94,0.6); color: #fda4af; }

    .slider-row { display: flex; align-items: center; gap: 10px; }
    #time-slider { flex: 1; accent-color: #10b981; cursor: pointer; height: 7px; }
    .layer-toggles { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; align-items: center; font-size: 11.5px; color: var(--text-dim); }
    .chk-chip {
      display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px;
      border: 1px solid var(--border); background: var(--bg-card); cursor: pointer; user-select: none;
      font-size: 11.4px; font-weight: 600; color: #cbd5e1;
    }
    .chk-chip input { margin: 0; accent-color: #38bdf8; cursor: pointer; }

    /* TAB 1: CONVERGENCE CHART + LIVE TABLE + 7-MODEL GRID */
    .conv-split { display: grid; grid-template-columns: minmax(0, 1.02fr) minmax(0, 1.18fr); gap: 12px; margin-bottom: 12px; }
    @media (max-width: 1220px) { .conv-split { grid-template-columns: 1fr; } }
    .chart-box { position: relative; background: #070d1a; border: 1px solid var(--border); border-radius: 10px; padding: 8px; }
    #conv-canvas { width: 100%; height: 278px; display: block; cursor: crosshair; }

    .live-tbl-wrap { overflow-x: auto; background: #070d1a; border: 1px solid var(--border); border-radius: 10px; }
    table.tbl { width: 100%; border-collapse: collapse; font-size: 11.3px; }
    table.tbl th {
      background: #0e172a; color: var(--text-dim); font-weight: 700; text-align: left;
      padding: 6px 6px; border-bottom: 1px solid var(--border-hi); white-space: nowrap;
    }
    table.tbl td { padding: 5px 6px; border-bottom: 1px solid rgba(31,48,82,0.55); vertical-align: middle; white-space: nowrap; }
    table.tbl tbody tr:hover { background: rgba(56,189,248,0.08); }
    table.tbl tbody tr.row-best { background: rgba(16,185,129,0.12); }
    .r { text-align: right; }

    .grid-7 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 11px; }
    @media (max-width: 1420px) { .grid-7 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 780px) { .grid-7 { grid-template-columns: 1fr; } }
    .race-bar-row { display: grid; grid-template-columns: 116px 1fr 58px; gap: 6px; align-items: center; margin: 5px 0; font-size: 11px; }
    .race-track { height: 10px; border-radius: 5px; background: #070d1a; border: 1px solid var(--border); overflow: hidden; }
    .race-fill { height: 100%; border-radius: 4px; transition: width 0.14s; }
    .m-card {
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 12px;
      overflow: hidden; display: flex; flex-direction: column; transition: border-color 0.15s, box-shadow 0.15s;
    }
    .m-card:hover { border-color: var(--c-low); box-shadow: 0 6px 20px rgba(2,132,199,0.18); }
    .m-card.is-leader { border-color: rgba(16,185,129,0.75); box-shadow: 0 0 0 1px rgba(16,185,129,0.3); }
    .m-hdr { padding: 9px 12px; background: #0a1222; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
    .m-title { font-weight: 800; font-size: 13px; color: #f8fafc; display: flex; align-items: center; gap: 6px; }
    .m-sub { font-size: 10.8px; color: var(--text-dim); margin-top: 2px; }
    .m-canvas-wrap { position: relative; background: #060b16; cursor: pointer; }
    .m-canvas { width: 100%; height: 248px; display: block; }
    .m-ftr {
      padding: 7px 11px; background: #0a1222; border-top: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px;
      font-size: 11px; color: var(--text-dim);
    }
    .cnt-group { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
    .cnt-b { display: inline-flex; align-items: center; gap: 3px; font-weight: 700; }

    /* TAB 2: DEEP INSPECTOR */
    .insp-branch-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .insp-b-btn {
      padding: 6px 11px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--bg-card); color: var(--text-dim); font-size: 11.8px; font-weight: 700;
      cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
    }
    .insp-b-btn:hover { border-color: var(--border-hi); color: #fff; }
    .insp-b-btn.active { background: #1e293b; border-color: var(--c-low); color: #fff; box-shadow: 0 0 0 1px rgba(56,189,248,0.45); }

    .insp-grid { display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(340px, 1fr); gap: 12px; align-items: start; }
    @media (max-width: 1160px) { .insp-grid { grid-template-columns: 1fr; } }
    .big-canvas-box { position: sticky; top: 80px; background: #060b16; border: 1px solid var(--border-hi); border-radius: 12px; overflow: hidden; }
    @media (max-width: 1160px) { .big-canvas-box { position: relative; top: auto; } }
    #big-canvas { width: 100%; height: 610px; display: block; cursor: grab; }
    #big-canvas:active { cursor: grabbing; }
    .canvas-overlay-btns { position: absolute; top: 10px; left: 56px; display: flex; gap: 5px; z-index: 5; }
    .mini-btn {
      padding: 4px 8px; border-radius: 6px; border: 1px solid var(--border-hi);
      background: rgba(10,18,34,0.86); color: #e2e8f0; font-size: 11px; font-weight: 700; cursor: pointer;
    }
    .mini-btn:hover { background: #1e293b; border-color: var(--c-low); }
    #hover-tip {
      position: absolute; pointer-events: none; z-index: 20; display: none;
      background: rgba(8, 13, 26, 0.96); border: 1px solid var(--c-low); border-radius: 9px;
      padding: 8px 10px; font-size: 11.4px; color: #f1f5f9; max-width: 310px;
      box-shadow: 0 10px 28px rgba(0,0,0,0.65); line-height: 1.48;
    }

    .anatomy-stack { display: flex; flex-direction: column; gap: 10px; overflow-anchor: none; }
    .sub-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
    #an-surr-body { min-height: 158px; max-height: 225px; overflow-y: auto; }
    #an-arch-box { min-height: 52px; }
    .sub-card h3 { margin: 0 0 7px; font-size: 12px; font-weight: 800; color: #f8fafc; text-transform: uppercase; letter-spacing: 0.04em; display: flex; justify-content: space-between; align-items: center; }
    .kv-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; font-size: 11.5px; }
    .kv { background: #080f1e; border: 1px solid rgba(31,48,82,0.7); border-radius: 7px; padding: 6px 8px; }
    .kv .k { font-size: 10.2px; color: var(--text-muted); text-transform: uppercase; }
    .kv .v { font-size: 12.8px; font-weight: 800; color: #f8fafc; margin-top: 2px; }

    /* NB201 6-edge strip & NB101 struct pills */
    .edge-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }
    .epill { font-size: 10.8px; font-weight: 700; padding: 3px 7px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.1); }
    .op-0 { background: #1e293b; color: #94a3b8; }
    .op-1 { background: rgba(56,189,248,0.18); color: #7dd3fc; border-color: rgba(56,189,248,0.35); }
    .op-2 { background: rgba(245,158,11,0.2); color: #fcd34d; border-color: rgba(245,158,11,0.4); }
    .op-3 { background: rgba(16,185,129,0.22); color: #6ee7b7; border-color: rgba(16,185,129,0.45); }
    .op-4 { background: rgba(244,63,94,0.2); color: #fda4af; border-color: rgba(244,63,94,0.4); }

    /* Saabas bars */
    .phi-row { display: grid; grid-template-columns: 128px 1fr 74px; gap: 6px; align-items: center; margin: 4px 0; font-size: 11px; }
    .phi-bar-bg { height: 10px; background: #070d1a; border-radius: 5px; position: relative; overflow: hidden; border: 1px solid var(--border); }
    .phi-bar-fill { position: absolute; top: 0; bottom: 0; border-radius: 4px; }

    /* State breakdown stacked bar */
    .stack-bar { height: 12px; border-radius: 6px; overflow: hidden; display: flex; background: #070d1a; border: 1px solid var(--border); margin: 6px 0; }
    .stack-seg { height: 100%; transition: width 0.15s; }

    /* Clickable step log */
    .log-box { position: relative; max-height: 220px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; background: #070d1a; overflow-anchor: none; }
    .log-row {
      display: grid; grid-template-columns: 44px 72px 86px 1fr 62px; gap: 4px; align-items: center;
      padding: 4px 7px; border-bottom: 1px solid rgba(31,48,82,0.45); font-size: 10.9px; cursor: pointer;
    }
    .log-row:hover { background: rgba(56,189,248,0.1); }
    .log-row.cur { background: rgba(244,63,94,0.22); border-left: 3px solid var(--c-cur); font-weight: 700; }

    /* TAB 3: 20-SEED MATRIX */
    .matrix-tbl td.win-cell { background: rgba(16,185,129,0.18); color: #6ee7b7; font-weight: 800; }
    .matrix-tbl td.gmax-cell { box-shadow: inset 0 0 0 1px rgba(250,204,21,0.75); }
    .matrix-tbl tbody tr { cursor: pointer; }
    .matrix-tbl tbody tr.active-seed { background: rgba(56,189,248,0.16); outline: 1px solid var(--c-low); }

    .hidden { display: none !important; }
    .loading-mask {
      position: fixed; inset: 0; background: rgba(5,10,20,0.9); z-index: 200;
      display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
      color: #e2e8f0; font-size: 14px; font-weight: 700;
    }
    .spinner { width: 32px; height: 32px; border: 3px solid var(--border-hi); border-top-color: var(--c-low); border-radius: 50%; animation: spin 0.8s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    ::-webkit-scrollbar { width: 7px; height: 7px; }
    ::-webkit-scrollbar-track { background: #070d1a; }
    ::-webkit-scrollbar-thumb { background: #263859; border-radius: 999px; }
  </style>
</head>
<body>
  <div id="loading-mask" class="loading-mask">
    <div class="spinner"></div>
    <div id="loading-msg">Đang giải nén dữ liệu 20 seeds Multi-Fidelity...</div>
  </div>

  <header>
    <div class="hdr-top">
      <div class="hdr-title-wrap">
        <div class="hdr-icon">🧭</div>
        <div>
          <h1>Replay Hội tụ &amp; Quỹ đạo Tìm kiếm Multi-Fidelity (V5 → V5.1c+)</h1>
          <p class="sub" id="hdr-sub">Đủ 3 môi trường · 20 seeds CRN (60001–60020) · 7 model · Tô màu rõ Chưa xét / Surrogate / Low Arc / Pop FIFO / High Arc · Phím tắt: <b>Space</b> (Phát/Dừng), <b>←/→</b> (Từng bước)</p>
        </div>
      </div>
      <div class="hdr-nav">
        <a class="nav-pill" href="v5_pipeline_1seed.html">Sơ đồ Pipeline V5</a>
        <a class="nav-pill" href="v5_example_1seed.html">Ví dụ 1 Seed V5</a>
        <a class="nav-pill" href="v1_v5_feature_replay_1seed.html">Replay Feature V1→V5</a>
      </div>
    </div>
  </header>

  <div class="wrap">
    <!-- 1. ENVIRONMENT + MAIN VIEW TABS -->
    <div class="selector-bar">
      <div class="env-tabs" id="env-tabs"></div>
      <div class="view-tabs" id="view-tabs">
        <button type="button" class="view-btn active" data-view="grid">⚡ So sánh cả 7 Model</button>
        <button type="button" class="view-btn" data-view="inspect">🔍 Soi chi tiết 1 Model</button>
        <button type="button" class="view-btn" data-view="matrix">📊 Ma trận 20 Seeds</button>
      </div>
    </div>

    <!-- 2. SEED SELECTOR (ALL 20 SEEDS) -->
    <div class="seed-panel">
      <span class="seed-lbl">Seed (20 loại độc lập):</span>
      <button type="button" class="seed-nav-btn" id="btn-seed-prev" title="Seed trước">◀</button>
      <div class="seed-strip" id="seed-strip"></div>
      <button type="button" class="seed-nav-btn" id="btn-seed-next" title="Seed sau">▶</button>
    </div>

    <!-- 3. EXPLICIT COLOR LEGEND + PROJECTION MODE -->
    <div class="legend-card">
      <div class="legend-head">
        <div class="legend-title">Bảng quy ước màu từng trạng thái mô hình kiến trúc (<span id="leg-env-note" class="mono"></span>)</div>
        <div class="proj-switch" id="proj-switch">
          <button type="button" class="proj-btn active" data-proj="lowhigh">🔀 Tương quan Low ↔ High</button>
          <button type="button" class="proj-btn" data-proj="landscape">⛰ Địa hình Hội tụ (PC1 × Val High)</button>
          <button type="button" class="proj-btn" data-proj="pca">🗺 Bản đồ Cấu trúc 2D (PCA PC1×PC2)</button>
        </div>
      </div>
      <div class="legend-items">
        <span class="leg"><span class="sw-dot" style="background:var(--c-unvisited);"></span><b>Chưa xét</b> (Không gian nền)</span>
        <span class="leg"><span class="sw-diamond" style="background:var(--c-surr);border:1px solid #fef3c7;"></span><b>Ở Surrogate</b> (Pool 24 ETR / Láng giềng cây chấm điểm + Đích lá ⊕)</span>
        <span class="leg"><span class="sw-dot" style="background:var(--c-low);border:1px solid #bae6fd;"></span><b id="leg-low-lbl">Low Arc (12e)</b> (Đã đo fidelity thấp, chưa lên High)</span>
        <span class="leg"><span class="sw-ring"></span><b>Pop FIFO (10)</b> (Bể chọn cha mẹ)</span>
        <span class="leg"><span class="sw-sq" style="background:var(--c-high);border:1px solid #d1fae5;"></span><b id="leg-high-lbl">High Arc (200e)</b> (Đã đo fidelity cao / Thăng hạng ⬆)</span>
        <span class="leg"><span class="sw-cur"></span><b>Bước hiện tại</b> (Vừa đo tại mốc này)</span>
        <span class="leg"><span style="color:var(--c-inc);font-size:14px;line-height:1;">★</span><b>Đỉnh hiện tại (Incumbent)</b></span>
        <span class="leg"><span style="color:var(--c-gmax);font-size:14px;line-height:1;">✦</span><b>Global Max thật</b> (Ẩn khi search)</span>
      </div>
    </div>

    <!-- 4. PLAYER CONTROLS -->
    <div class="card player-card" id="player-card">
      <div class="ctrl-row">
        <button type="button" class="btn primary" id="btn-play">▶ Phát</button>
        <button type="button" class="btn" id="btn-reset" title="Về 0e">⏮ 0e</button>
        <button type="button" class="btn" id="btn-prev" title="Lùi 1 mốc (←)">◀ Lùi</button>
        <button type="button" class="btn" id="btn-next" title="Tiến 1 mốc (→)">Tiến ▶</button>
        <button type="button" class="btn accent" id="btn-jump-surr" title="Nhảy tới bước Surrogate (Low) tiếp theo">◆ Tới bước Surrogate</button>
        <button type="button" class="btn accent" id="btn-jump-prom" title="Nhảy tới lần thăng hạng High (200e/108e) tiếp theo">⬆ Tới đợt Promote High</button>
        <button type="button" class="btn accent" id="btn-jump-inc" title="Nhảy tới lần đổi Đỉnh Incumbent tiếp theo">★ Tới lần đổi Đỉnh</button>
        <label style="font-size:11.8px;font-weight:700;color:var(--text-dim);display:inline-flex;align-items:center;gap:5px;">Tốc độ:
          <select id="speed-sel" class="sel">
            <option value="520">0.25× (Rất chậm)</option>
            <option value="260">0.5× (Chậm)</option>
            <option value="120" selected>1× (Vừa)</option>
            <option value="55">2× (Nhanh)</option>
            <option value="22">5× (Rất nhanh)</option>
          </select>
        </label>
        <div class="readout mono" id="epoch-readout">Epoch: 0 / 15.200 (0.0%)</div>
      </div>

      <div class="slider-row">
        <span class="mono" style="font-size:11px;color:var(--text-dim);" id="slider-min-lbl">0e</span>
        <input type="range" id="time-slider" min="0" max="100" value="0" step="1" />
        <span class="mono" style="font-size:11px;color:var(--text-dim);" id="slider-max-lbl">15.200e</span>
      </div>

      <div class="layer-toggles">
        <span style="font-weight:700;">Lớp hiển thị:</span>
        <label class="chk-chip"><input type="checkbox" id="chk-bg" checked /> Nền Chưa xét</label>
        <label class="chk-chip"><input type="checkbox" id="chk-heat" checked /> Lớp nhiệt Val nền mờ</label>
        <label class="chk-chip"><input type="checkbox" id="chk-surr" checked /> Surrogate ◆ &amp; Đích lá</label>
        <label class="chk-chip"><input type="checkbox" id="chk-low" checked /> Low Arc ●</label>
        <label class="chk-chip"><input type="checkbox" id="chk-pop" checked /> Viền Pop FIFO (10)</label>
        <label class="chk-chip"><input type="checkbox" id="chk-high" checked /> High Arc ■</label>
        <label class="chk-chip"><input type="checkbox" id="chk-trail" checked /> Đường di chuyển Đỉnh</label>
        <label class="chk-chip"><input type="checkbox" id="chk-arrows" checked /> Mũi tên Cha → Con</label>
      </div>
    </div>

    <!-- ==================== VIEW 1: ALL 7 MODELS GRID ==================== -->
    <section id="view-grid">
      <div class="conv-split">
        <div class="chart-box">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;padding:0 4px;">
            <span style="font-size:12px;font-weight:800;color:#f8fafc;">Đường hội tụ đồng thời cả 7 Model — <span class="mono" style="color:#7dd3fc;">val_true_high(Incumbent)</span> theo Epoch (bấm để tua!)</span>
            <span class="mono" style="font-size:11px;color:#fcd34d;" id="conv-gmax-lbl"></span>
          </div>
          <canvas id="conv-canvas"></canvas>
        </div>
        <div class="live-tbl-wrap">
          <table class="tbl">
            <thead>
              <tr>
                <th>Model (Fidelity)</th>
                <th>Bước hiện tại</th>
                <th class="r">Surr</th>
                <th class="r">Low Arc</th>
                <th class="r">High Arc</th>
                <th class="r">Đỉnh ★ (True)</th>
                <th class="r">Gap GMax</th>
                <th></th>
              </tr>
            </thead>
            <tbody id="live-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="grid-7" id="grid-7"></div>
    </section>

    <!-- ==================== VIEW 2: SINGLE MODEL DEEP INSPECTOR ==================== -->
    <section id="view-inspect" class="hidden">
      <div class="insp-branch-bar" id="insp-branch-bar"></div>
      <div class="insp-grid">
        <div class="big-canvas-box">
          <div class="canvas-overlay-btns">
            <button type="button" class="mini-btn" id="btn-zoom-in">+ Phóng to</button>
            <button type="button" class="mini-btn" id="btn-zoom-out">− Thu nhỏ</button>
            <button type="button" class="mini-btn" id="btn-zoom-reset">↺ Đặt lại góc nhìn</button>
          </div>
          <canvas id="big-canvas"></canvas>
          <div id="hover-tip"></div>
        </div>

        <div class="anatomy-stack">
          <div class="sub-card">
            <h3><span>Giải phẫu bước hiện tại</span><span id="an-step-badge" class="fid-pill fid-low mono"></span></h3>
            <div class="kv-grid" id="an-kv"></div>
            <div id="an-arch-box" style="margin-top:8px;"></div>
          </div>

          <div class="sub-card">
            <h3><span>Cơ chế Surrogate tại bước này</span><span id="an-surr-badge" class="fid-pill fid-surr mono"></span></h3>
            <div id="an-surr-body" style="font-size:11.6px;color:#cbd5e1;line-height:1.5;"></div>
          </div>

          <div class="sub-card">
            <h3><span>Phân bổ Kho lưu trữ tại mốc này</span><span id="an-total-lbl" class="mono" style="font-size:10.8px;color:var(--text-dim);"></span></h3>
            <div class="stack-bar" id="an-stack-bar"></div>
            <div id="an-stack-legend" style="display:flex;flex-wrap:wrap;gap:6px 12px;font-size:11.2px;color:#cbd5e1;"></div>
          </div>

          <div class="sub-card">
            <h3><span>Nhật ký từng bước (bấm để nhảy)</span><span class="mono" style="font-size:10.5px;color:var(--text-dim);" id="an-log-cnt"></span></h3>
            <div class="log-box mono" id="an-log-box"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== VIEW 3: 20-SEED MATRIX ==================== -->
    <section id="view-matrix" class="hidden">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
          <div>
            <h2 style="margin:0;font-size:15px;color:#f8fafc;">Tổng hợp 20 Seeds × 7 Model — <span id="mat-env-title" style="color:#7dd3fc;"></span></h2>
            <p style="margin:3px 0 0;font-size:11.8px;color:var(--text-dim);">Bấm vào bất kỳ dòng Seed nào để nhảy thẳng vào phát lại quá trình hội tụ của Seed đó (ô viền vàng = chạm đúng Global Max!). Ghi chú fidelity được in rõ ở từng cột.</p>
          </div>
        </div>
        <div style="overflow-x:auto;margin-bottom:14px;">
          <table class="tbl" id="mat-summary-tbl"></table>
        </div>
        <div style="overflow-x:auto;">
          <table class="tbl matrix-tbl" id="mat-seeds-tbl"></table>
        </div>
      </div>
    </section>
  </div>

  <script>
  (function() {
    "use strict";

    // =========================================================================
    // EMBEDDED METADATA & COMPRESSED PAYLOAD CHUNKS
    // =========================================================================
    const META = __META_JSON__;
    const B64_SHARED_NB201 = "__B64_SHARED_NB201__";
    const B64_TASKS = __B64_TASKS_JSON__;

    const BRANCH_INFO = {
      d1: {
        name: "d1 (Single-Fid)",
        short: "d1",
        color: "#94a3b8",
        isMF: false,
        surrType: "Không Surrogate (Thuần D1)",
        desc: "Chỉ chạy 1 mức E_high (200e NB201 / 108e NB101), 0 mẫu Low, 76 mẫu High."
      },
      v5b_interleaved: {
        name: "v5b_interleaved",
        short: "MF Vanilla",
        color: "#60a5fa",
        isMF: true,
        surrType: "Không Surrogate (MF + D1)",
        desc: "Multi-Fidelity xen kẽ Low→High thuần D1 (tách riêng lợi ích Multi-Fidelity)."
      },
      v5b_struct_low: {
        name: "v5b_struct_low",
        short: "V5 Champ (Pool 24)",
        color: "#34d399",
        isMF: true,
        surrType: "ETR hộp đen lọc Pool M=24 → 2",
        desc: "Nhà vô địch V5: ETR 100 cây chấm UCB=μ+0.5σ trên 24 con D1 (1 Top-UCB + 1 Rand)."
      },
      mf_v5_1_exploit: {
        name: "mf_v5_1_exploit",
        short: "MF V5.1 (1-Tree)",
        color: "#f472b6",
        isMF: true,
        surrType: "1-Tree Thompson + Saabas (0 predict)",
        desc: "V5.1 bản đầu ghép MF: bốc 1 cây ETR rút hướng lá tốt nhất + Saabas dẫn hướng toán tử."
      },
      mf_v5_1b_cons_ucb: {
        name: "mf_v5_1b_cons_ucb",
        short: "MF V5.1b (Global)",
        color: "#fb923c",
        isMF: true,
        surrType: "100-Tree Global + UCB-ESC (0 predict)",
        desc: "V5.1b ghép MF: đồng thuận Top-50 lá toàn rừng 100 cây + lịch thoát UCB-ESC."
      },
      mf_v5_1c_local: {
        name: "mf_v5_1c_local",
        short: "MF V5.1c (Local)",
        color: "#a78bfa",
        isMF: true,
        surrType: "Nearest-Basin + PEAK_REFINE + Tabu",
        desc: "V5.1c ghép MF: đồng thuận cụm gần nhất + PEAK_REFINE Top-15% + Sổ đen Tabu."
      },
      mf_v5_1cp_peak_ucb: {
        name: "mf_v5_1cp_peak_ucb",
        short: "MF V5.1c+ (PeakUCB)",
        color: "#facc15",
        isMF: true,
        surrType: "Nearest-Basin + PEAK_UCB + Tabu",
        desc: "V5.1c+ ghép MF: cụm gần nhất + PEAK_UCB quanh đỉnh + min_conf=0.5/d + Tabu."
      }
    };

    const ENV_TITLES = {
      nb201_cifar100: { title: "NB201 CIFAR-100", sub: "Low 12e → High 200e · Cap 15.200e · 15.625 mạng", heldout: false },
      nb201_imagenet16_120: { title: "NB201 ImageNet16-120", sub: "Low 12e → High 200e · Cap 15.200e · 15.625 mạng", heldout: true },
      nb101_cifar10: { title: "NB101 CIFAR-10", sub: "Low 36e → High 108e · Cap 8.208e · 423.624 mạng", heldout: false }
    };

    const NB201_EDGES = ["0→1", "0→2", "1→2", "0→3", "1→3", "2→3"];
    const NB201_OP_SHORT = ["None", "Skip", "Conv1×1", "Conv3×3", "AvgPool"];
    const NB101_STRUCT_LABELS = ["n_live", "n_edges", "depth", "skip", "in→out", "from_in", "Conv3×3", "Conv1×1", "MaxPool"];

    const STAGE_LABELS = [
      "Init Low", "Init Promote ⬆", "Warm-up Low", "Vòng chính Low",
      "Promote High ⬆", "Tail-Fill High ⬆", "Init High", "Single-Fid High"
    ];
    const MODE_LABELS = {
      INIT: "Khởi tạo chung",
      PROMOTE: "Thăng hạng Low→High",
      TAIL_PROM: "Vét ngân sách High",
      WARMUP: "Warm-up D1 (<16 mẫu)",
      D1_SINGLE: "D1 Single-Fidelity",
      D1_NO_SURR: "D1 (Không Surrogate)",
      ETR_UCB_PICK: "ETR Pool 24 → Top-UCB",
      ETR_RAND_EXPLORE: "ETR Pool 24 → Explore",
      EXPLOIT: "Cây dẫn hướng EXPLOIT",
      PEAK_REFINE: "Đỉnh PEAK_REFINE",
      PEAK_UCB: "Đỉnh PEAK_UCB",
      UCB_TABU: "Thoát hố UCB_TABU",
      UCB_SCHED: "Lịch thoát UCB_SCHED",
      UCB_FALLBACK: "Fallback UCB_FALLBACK"
    };

    // =========================================================================
    // GZIP DECOMPRESSION (NATIVE DecompressionStream)
    // =========================================================================
    async function decompressB64Json(b64) {
      const binStr = atob(b64);
      const bytes = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
      if (typeof DecompressionStream === "undefined") {
        throw new Error("Trình duyệt không hỗ trợ DecompressionStream('gzip'). Vui lòng mở bằng Chrome / Edge / Firefox bản mới.");
      }
      const ds = new DecompressionStream("gzip");
      const stream = new Blob([bytes]).stream().pipeThrough(ds);
      const txt = await new Response(stream).text();
      return JSON.parse(txt);
    }

    const CACHE = {
      sharedNb201: null,
      tasks: {},
      bgCanvas: {}, // keyed by `${taskId}|${proj}|${showBg}|${showHeat}|${w}x${h}`
      derivedRun: {} // cached precomputed incumbent trajectories per `${taskId}|${seed}|${branch}`
    };

    // =========================================================================
    // APP STATE
    // =========================================================================
    const STATE = {
      taskId: META.tasks[0],
      seed: META.seeds[0],
      view: "grid",        // "grid" | "inspect" | "matrix"
      proj: "lowhigh",     // "lowhigh" | "landscape" | "pca"
      inspectBranch: "mf_v5_1_exploit",
      timeline: [0],       // sorted unique epochs for (task, seed) in grid mode
      tPos: 0,             // index into timeline (grid) OR step index 0..T (inspect)
      playing: false,
      timer: null,
      speedMs: 120,
      visibleBranches: new Set(META.branches),
      layers: { bg: true, heat: true, surr: true, low: true, pop: true, high: true, trail: true, arrows: true },
      zoom: { scale: 1, ox: 0, oy: 0, dragging: false, lx: 0, ly: 0 }
    };

    function fmtNum(v, dec) {
      if (v === null || v === undefined || !isFinite(v)) return "—";
      return Number(v).toFixed(dec === undefined ? 5 : dec);
    }
    function fmtInt(n) {
      return Number(n).toLocaleString("vi-VN");
    }
    function decodeNb201Ops(code5) {
      const out = [];
      let v = code5;
      for (let k = 0; k < 6; k++) { out.push(v % 5); v = Math.floor(v / 5); }
      return out;
    }
    function decodeNb101S9(packed) {
      const s = String(packed).padStart(9, "0");
      const out = [];
      for (let k = 0; k < 9; k++) out.push(Number(s[k]));
      return out;
    }

    function getSpaceArrays(task) {
      const sp = task.space;
      if (sp.shared_nb201) {
        return {
          x: CACHE.sharedNb201.x,
          y: CACHE.sharedNb201.y,
          vh: sp.vh,
          vl: sp.vl,
          nBg: sp.n_total,
          nTotal: sp.n_total,
          gmaxLocal: sp.global_max_local,
          gmaxVal: sp.global_max_val,
          varRatio: sp.var_ratio,
          isNb201: true
        };
      }
      return {
        x: sp.x,
        y: sp.y,
        vh: sp.vh,
        vl: sp.vl,
        nBg: sp.n_bg,
        nTotal: sp.n_total,
        gmaxLocal: sp.global_max_local,
        gmaxVal: sp.global_max_val,
        varRatio: sp.var_ratio,
        isNb201: false
      };
    }

    function getValBounds(task) {
      if (task._vbounds) return task._vbounds;
      const sa = getSpaceArrays(task);
      // Use robust lower bound (p2) so extreme broken architectures (val~0.10) don't squash top 95%
      const sampleH = [];
      const sampleL = [];
      const step = Math.max(1, Math.floor(sa.nBg / 2500));
      for (let i = 0; i < sa.nBg; i += step) {
        sampleH.push(sa.vh[i] / 100000);
        sampleL.push(sa.vl[i] / 100000);
      }
      sampleH.sort((a, b) => a - b);
      sampleL.sort((a, b) => a - b);
      const hLo = sampleH[Math.floor(sampleH.length * 0.03)];
      const hHi = Math.max(sa.gmaxVal, sampleH[sampleH.length - 1]);
      const lLo = sampleL[Math.floor(sampleL.length * 0.03)];
      const lHi = sampleL[sampleL.length - 1];
      task._vbounds = {
        hMin: Math.max(0, hLo - (hHi - hLo) * 0.04),
        hMax: Math.min(1, hHi + (hHi - hLo) * 0.04),
        lMin: Math.max(0, lLo - (lHi - lLo) * 0.04),
        lMax: Math.min(1, lHi + (lHi - lLo) * 0.04)
      };
      return task._vbounds;
    }

    // Deterministic tiny micro-jitter on discrete PCA axes so overlapping NB201 topologies fan into readable clusters
    function hashUnit(idx, salt) {
      let x = ((idx + 1) * 2654435761 ^ salt) >>> 0;
      x = (((x >>> 16) ^ x) * 0x45d9f3b) >>> 0;
      x = ((x >>> 16) ^ x) >>> 0;
      return (x / 4294967295) - 0.5;
    }

    // Normalized coordinates in [0, 1] for any local arch idx under current projection
    function pointNormXY(task, idx, proj) {
      const sa = getSpaceArrays(task);
      const vb = getValBounds(task);
      const jAmp = sa.isNb201 ? 0.026 : 0.008;
      if (proj === "pca") {
        const jx = hashUnit(idx, 0x9e3779b9) * jAmp;
        const jy = hashUnit(idx, 0x85ebca6b) * jAmp;
        return [
          Math.max(0.01, Math.min(0.99, sa.x[idx] / 10000 + jx)),
          Math.max(0.01, Math.min(0.99, sa.y[idx] / 10000 + jy))
        ];
      }
      const vh = sa.vh[idx] / 100000;
      const nyH = Math.max(0, Math.min(1, (vh - vb.hMin) / (vb.hMax - vb.hMin)));
      if (proj === "landscape") {
        const jx = hashUnit(idx, 0x9e3779b9) * jAmp;
        return [Math.max(0.01, Math.min(0.99, sa.x[idx] / 10000 + jx)), nyH];
      }
      const vl = sa.vl[idx] / 100000;
      const nxL = Math.max(0, Math.min(1, (vl - vb.lMin) / (vb.lMax - vb.lMin)));
      return [nxL, nyH];
    }

    // Precompute exact per-step incumbent (matches _select_incumbent_hash) for fast random access
    function getDerivedRun(task, seed, branch) {
      const key = `${task.task_id}|${seed}|${branch}`;
      if (CACHE.derivedRun[key]) return CACHE.derivedRun[key];
      const run = task.seeds[String(seed)][branch];
      const ev = run.events;
      const T = ev.i.length;
      const incIdx = new Int32Array(T);
      const incValTrue = new Float64Array(T);
      const incValObs = new Float64Array(T);
      const incChanged = new Uint8Array(T);

      const sumLow = new Map(), cntLow = new Map(), firstLow = new Map();
      const sumHigh = new Map(), cntHigh = new Map(), firstHigh = new Map();
      let curInc = -1;
      let curIncTrue = 0;

      for (let t = 0; t < T; t++) {
        const ai = ev.i[t];
        const fid = ev.f[t];
        const vo = ev.vo[t] / 100000;
        if (fid === 0) {
          sumLow.set(ai, (sumLow.get(ai) || 0) + vo);
          cntLow.set(ai, (cntLow.get(ai) || 0) + 1);
          if (!firstLow.has(ai)) firstLow.set(ai, t);
        } else {
          sumHigh.set(ai, (sumHigh.get(ai) || 0) + vo);
          cntHigh.set(ai, (cntHigh.get(ai) || 0) + 1);
          if (!firstHigh.has(ai)) firstHigh.set(ai, t);
        }

        const useHigh = sumHigh.size > 0;
        const sMap = useHigh ? sumHigh : sumLow;
        const cMap = useHigh ? cntHigh : cntLow;
        const fMap = useHigh ? firstHigh : firstLow;

        let bestI = -1, bestM = -1e9, bestF = 1e9;
        for (const [k, sVal] of sMap.entries()) {
          const m = sVal / cMap.get(k);
          const f = fMap.get(k);
          if (m > bestM + 1e-12 || (Math.abs(m - bestM) <= 1e-12 && (f < bestF || (f === bestF && k < bestI)))) {
            bestM = m; bestF = f; bestI = k;
          }
        }
        const sa = getSpaceArrays(task);
        const bt = sa.vh[bestI] / 100000;
        if (bestI !== curInc) {
          incChanged[t] = 1;
          curInc = bestI;
          curIncTrue = bt;
        }
        incIdx[t] = bestI;
        incValTrue[t] = curIncTrue;
        incValObs[t] = bestM;
      }

      const d = { run, T, incIdx, incValTrue, incValObs, incChanged };
      CACHE.derivedRun[key] = d;
      return d;
    }

    // Reconstruct exact archive sets at step `stepIdx` (-1 means before step 0, i.e., 0e)
    function buildStepState(task, seed, branch, stepIdx) {
      const d = getDerivedRun(task, seed, branch);
      const ev = d.run.events;
      const isMF = BRANCH_INFO[branch].isMF;
      const popSize = task.pop_size;

      const lowSet = new Set();
      const highSet = new Set();
      const popQueue = [];
      const incTrail = [];
      let prevInc = -1;

      const maxT = Math.min(stepIdx, d.T - 1);
      for (let t = 0; t <= maxT; t++) {
        const ai = ev.i[t];
        const fid = ev.f[t];
        if (fid === 0) {
          lowSet.add(ai);
          if (isMF) {
            popQueue.push(ai);
            if (popQueue.length > popSize) popQueue.shift();
          }
        } else {
          highSet.add(ai);
          if (!isMF) {
            popQueue.push(ai);
            if (popQueue.length > popSize) popQueue.shift();
          }
        }
        const inc = d.incIdx[t];
        if (inc !== prevInc) {
          incTrail.push(inc);
          prevInc = inc;
        }
      }

      // Low-only = in lowSet and NOT yet promoted to highSet
      const lowOnly = [];
      for (const ai of lowSet) {
        if (!highSet.has(ai)) lowOnly.push(ai);
      }
      const highList = Array.from(highSet);
      const popSet = new Set(popQueue);

      let curStep = maxT;
      let curIdx = -1, curFid = -1, curStage = -1, curMode = -1, curCe = 0, curVo = 0, curVt = 0, curRf = 0;
      let paIdx = -1, pbIdx = -1, surrRec = null;
      if (curStep >= 0) {
        curIdx = ev.i[curStep];
        curFid = ev.f[curStep];
        curStage = ev.st[curStep];
        curMode = ev.md[curStep];
        curCe = ev.ce[curStep];
        curVo = ev.vo[curStep] / 100000;
        curVt = ev.vt[curStep] / 100000;
        curRf = ev.rf[curStep];
        paIdx = ev.pa[curStep];
        pbIdx = ev.pb[curStep];
        const spId = ev.sp[curStep];
        if (spId >= 0) surrRec = d.run.surr[spId];
      }

      const surrSet = new Set();
      if (surrRec && surrRec.c) {
        for (const ci of surrRec.c) surrSet.add(ci);
      }

      return {
        step: curStep,
        totalSteps: d.T,
        cumEpochs: curCe,
        curIdx, curFid, curStage, curMode, curVo, curVt, curRf,
        paIdx, pbIdx, surrRec, surrSet,
        lowOnly, lowAllCount: lowSet.size, highList, highSet, lowSet,
        popSet,
        incIdx: curStep >= 0 ? d.incIdx[curStep] : -1,
        incValTrue: curStep >= 0 ? d.incValTrue[curStep] : 0,
        incValObs: curStep >= 0 ? d.incValObs[curStep] : 0,
        incTrail
      };
    }

    // Find last step index with cum_epochs <= targetEpoch
    function stepAtEpoch(d, targetEpoch) {
      if (targetEpoch <= 0) return -1;
      const ce = d.run.events.ce;
      let lo = 0, hi = d.T - 1, ans = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (ce[mid] <= targetEpoch) { ans = mid; lo = mid + 1; }
        else hi = mid - 1;
      }
      return ans;
    }

    function buildEpochTimeline(task, seed) {
      const set = new Set([0]);
      for (const b of META.branches) {
        const ev = task.seeds[String(seed)][b].events;
        for (let t = 0; t < ev.ce.length; t++) set.add(ev.ce[t]);
      }
      const arr = Array.from(set).sort((a, b) => a - b);
      return arr;
    }

    // =========================================================================
    // CANVAS RENDERING (OFFSCREEN BACKGROUND CACHE + SHARP 60FPS OVERLAYS)
    // =========================================================================
    function valToHeatColor(normV) {
      // Subtle cool-indigo -> teal -> warm amber tint for optional background landscape shading
      const t = Math.max(0, Math.min(1, normV));
      if (t < 0.5) {
        const u = t * 2;
        const r = Math.round(30 + u * 16);
        const g = Math.round(41 + u * 55);
        const b = Math.round(72 + u * 58);
        return `rgba(${r},${g},${b},0.42)`;
      }
      const u = (t - 0.5) * 2;
      const r = Math.round(46 + u * 145);
      const g = Math.round(96 + u * 62);
      const b = Math.round(130 - u * 75);
      return `rgba(${r},${g},${b},0.48)`;
    }

    function getBackgroundBitmap(task, proj, w, h, showBg, showHeat, pad) {
      const key = `${task.task_id}|${proj}|${showBg ? 1 : 0}|${showHeat ? 1 : 0}|${w}x${h}|${pad.l},${pad.r},${pad.t},${pad.b}`;
      if (CACHE.bgCanvas[key]) return CACHE.bgCanvas[key];
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const ctx = off.getContext("2d");

      ctx.fillStyle = "#060b16";
      ctx.fillRect(0, 0, w, h);

      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;

      // Subtle grid lines
      ctx.strokeStyle = "rgba(30, 48, 82, 0.42)";
      ctx.lineWidth = 1;
      for (let g = 0; g <= 4; g++) {
        const gx = pad.l + (pw * g) / 4;
        const gy = pad.t + (ph * g) / 4;
        ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      }

      if (showBg) {
        const sa = getSpaceArrays(task);
        const vb = getValBounds(task);
        const rDot = w > 520 ? 1.85 : 1.35;
        if (!showHeat) {
          ctx.fillStyle = "rgba(100, 116, 139, 0.30)";
          for (let i = 0; i < sa.nBg; i++) {
            const [nx, ny] = pointNormXY(task, i, proj);
            const px = pad.l + nx * pw;
            const py = pad.t + (1 - ny) * ph;
            ctx.fillRect(px - rDot * 0.5, py - rDot * 0.5, rDot, rDot);
          }
        } else {
          // Bucketed by 12 quantiles for ultra-fast batch fillStyle changes
          const buckets = Array.from({ length: 12 }, () => []);
          for (let i = 0; i < sa.nBg; i++) {
            const vh = sa.vh[i] / 100000;
            const t = Math.max(0, Math.min(0.999, (vh - vb.hMin) / (vb.hMax - vb.hMin)));
            buckets[Math.floor(t * 12)].push(i);
          }
          for (let bi = 0; bi < 12; bi++) {
            ctx.fillStyle = valToHeatColor((bi + 0.5) / 12);
            const arr = buckets[bi];
            for (let j = 0; j < arr.length; j++) {
              const [nx, ny] = pointNormXY(task, arr[j], proj);
              const px = pad.l + nx * pw;
              const py = pad.t + (1 - ny) * ph;
              ctx.fillRect(px - rDot * 0.5, py - rDot * 0.5, rDot, rDot);
            }
          }
        }
      }

      // Axis labels
      const sa = getSpaceArrays(task);
      const vb = getValBounds(task);
      ctx.fillStyle = "#64748b";
      ctx.font = w > 520 ? "600 11px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace";
      const xLbl = proj === "lowhigh"
        ? `Val Low (${task.e_low}e) →`
        : (task.benchmark === "nb201"
            ? `PC1 Cấu trúc (${sa.varRatio[0]}% var, giàu đường nối →)`
            : `PC1 Cấu trúc (${sa.varRatio[0]}% var, skip/rộng →)`);
      const yLbl = proj === "pca"
        ? `PC2 (${sa.varRatio[1]}%)`
        : `Val True (${task.e_high}e)`;

      ctx.textAlign = "center";
      ctx.fillText(xLbl, pad.l + pw / 2, h - 5);
      ctx.save();
      ctx.translate(12, pad.t + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(yLbl, 0, 0);
      ctx.restore();

      if (proj !== "pca") {
        ctx.textAlign = "right";
        ctx.fillText(vb.hMax.toFixed(3), pad.l - 4, pad.t + 8);
        ctx.fillText(vb.hMin.toFixed(3), pad.l - 4, pad.t + ph);
      }

      // Limit cache size
      const keys = Object.keys(CACHE.bgCanvas);
      if (keys.length > 24) delete CACHE.bgCanvas[keys[0]];
      CACHE.bgCanvas[key] = off;
      return off;
    }

    function drawStar(ctx, cx, cy, outerR, innerR, fill, stroke) {
      ctx.beginPath();
      for (let i = 0; i < 10; i++) {
        const r = i % 2 === 0 ? outerR : innerR;
        const ang = -Math.PI / 2 + (i * Math.PI) / 5;
        const x = cx + Math.cos(ang) * r;
        const y = cy + Math.sin(ang) * r;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.4; ctx.stroke(); }
    }

    function drawDiamond(ctx, cx, cy, r, fill, stroke) {
      ctx.beginPath();
      ctx.moveTo(cx, cy - r);
      ctx.lineTo(cx + r, cy);
      ctx.lineTo(cx, cy + r);
      ctx.lineTo(cx - r, cy);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
    }

    function drawArrow(ctx, x1, y1, x2, y2, color, dashed, width) {
      const dx = x2 - x1, dy = y2 - y1;
      const dist = Math.hypot(dx, dy);
      if (dist < 3) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = width || 1.6;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);
      const ang = Math.atan2(dy, dx);
      const hl = 6.5;
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - hl * Math.cos(ang - 0.42), y2 - hl * Math.sin(ang - 0.42));
      ctx.lineTo(x2 - hl * Math.cos(ang + 0.42), y2 - hl * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    function renderSpaceCanvas(canvas, task, st, branch, isBig) {
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return null;
      const dpr = window.devicePixelRatio || 1;
      const W = Math.round(rect.width);
      const H = Math.round(rect.height);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.save();
      ctx.scale(dpr, dpr);

      const pad = isBig ? { l: 48, r: 18, t: 28, b: 26 } : { l: 38, r: 10, t: 12, b: 20 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const z = isBig ? STATE.zoom : { scale: 1, ox: 0, oy: 0 };
      const mapXY = (nx, ny) => {
        const bx = pad.l + nx * pw;
        const by = pad.t + (1 - ny) * ph;
        return [(bx - W / 2) * z.scale + W / 2 + z.ox, (by - H / 2) * z.scale + H / 2 + z.oy];
      };
      const pt = (idx) => {
        const [nx, ny] = pointNormXY(task, idx, STATE.proj);
        return mapXY(nx, ny);
      };

      // Blit cached background (transformed when zoomed in big inspector)
      ctx.fillStyle = "#060b16";
      ctx.fillRect(0, 0, W, H);
      const bg = getBackgroundBitmap(task, STATE.proj, W, H, STATE.layers.bg, STATE.layers.heat, pad);
      ctx.save();
      if (isBig && (z.scale !== 1 || z.ox !== 0 || z.oy !== 0)) {
        ctx.translate(W / 2 + z.ox, H / 2 + z.oy);
        ctx.scale(z.scale, z.scale);
        ctx.translate(-W / 2, -H / 2);
      }
      ctx.drawImage(bg, 0, 0, W, H);
      ctx.restore();

      const sa = getSpaceArrays(task);
      const hitPoints = isBig ? [] : null;

      // 1. Global Max reference line (for landscape / lowhigh) + marker
      const [gx, gy] = pt(sa.gmaxLocal);
      if (STATE.proj !== "pca") {
        ctx.save();
        ctx.strokeStyle = "rgba(239, 68, 68, 0.35)";
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(W - pad.r, gy); ctx.stroke();
        ctx.restore();
      }

      // 2. Low Arc (only those NOT yet promoted to High) — SKY CYAN ●
      if (STATE.layers.low) {
        const rLow = isBig ? 4.1 : 2.6;
        ctx.fillStyle = "rgba(56, 189, 248, 0.80)";
        ctx.strokeStyle = "rgba(2, 132, 199, 0.9)";
        ctx.lineWidth = 0.8;
        for (let k = 0; k < st.lowOnly.length; k++) {
          const idx = st.lowOnly[k];
          const [px, py] = pt(idx);
          ctx.beginPath();
          ctx.arc(px, py, rLow, 0, Math.PI * 2);
          ctx.fill();
          if (isBig) ctx.stroke();
          if (hitPoints) hitPoints.push({ idx, px, py, role: `Low Arc (${task.e_low}e)` });
        }
      }

      // 3. Surrogate Candidates — AMBER/GOLD ◆ (Pool 24 or Tree-Guided neighborhood)
      if (STATE.layers.surr && st.surrRec && st.surrRec.c && st.surrRec.c.length > 0) {
        const rS = isBig ? 5.6 : 3.7;
        for (let k = 0; k < st.surrRec.c.length; k++) {
          const idx = st.surrRec.c[k];
          const [px, py] = pt(idx);
          const isPicked = idx === st.curIdx;
          drawDiamond(
            ctx, px, py,
            isPicked ? rS + 1.5 : rS,
            isPicked ? "#fbbf24" : "rgba(245, 158, 11, 0.85)",
            isPicked ? "#ffffff" : "#fef3c7"
          );
          if (hitPoints) hitPoints.push({ idx, px, py, role: st.surrRec.k === "pool" ? "Surrogate Pool (ETR.predict)" : "Surrogate Guided Candidate (0 predict)" });
        }
      }

      // 4. Pop FIFO (10 active parents) — PURPLE OUTER RING ○
      if (STATE.layers.pop && st.popSet.size > 0) {
        const rPop = isBig ? 7.2 : 4.7;
        ctx.strokeStyle = "rgba(192, 132, 252, 0.92)";
        ctx.lineWidth = isBig ? 1.8 : 1.2;
        for (const idx of st.popSet) {
          const [px, py] = pt(idx);
          ctx.beginPath();
          ctx.arc(px, py, rPop, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // 5. High Arc — EMERALD GREEN ■
      if (STATE.layers.high) {
        const sH = isBig ? 8.2 : 5.4;
        ctx.fillStyle = "#10b981";
        ctx.strokeStyle = "#d1fae5";
        ctx.lineWidth = isBig ? 1.2 : 0.85;
        for (let k = 0; k < st.highList.length; k++) {
          const idx = st.highList[k];
          const [px, py] = pt(idx);
          ctx.fillRect(px - sH / 2, py - sH / 2, sH, sH);
          ctx.strokeRect(px - sH / 2, py - sH / 2, sH, sH);
          if (hitPoints) hitPoints.push({ idx, px, py, role: `High Arc (${task.e_high}e)` });
        }
      }

      // 6. Incumbent Convergence Trail
      if (STATE.layers.trail && st.incTrail.length > 1) {
        ctx.save();
        ctx.strokeStyle = "rgba(250, 204, 21, 0.58)";
        ctx.lineWidth = isBig ? 2.1 : 1.4;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let k = 0; k < st.incTrail.length; k++) {
          const [px, py] = pt(st.incTrail[k]);
          if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      // 7. Directional Arrows: Parents -> Child AND Parent A ⇢ ETR Target Leaf Box (in PCA view)
      if (STATE.layers.arrows && st.curIdx >= 0) {
        const [cx, cy] = pt(st.curIdx);
        if (st.paIdx >= 0) {
          const [pax, pay] = pt(st.paIdx);
          drawArrow(ctx, pax, pay, cx, cy, "rgba(244, 63, 94, 0.9)", false, isBig ? 2.2 : 1.5);
          // Mark Parent A
          ctx.beginPath(); ctx.arc(pax, pay, isBig ? 6 : 3.8, 0, Math.PI * 2);
          ctx.strokeStyle = "#fb7185"; ctx.lineWidth = 2; ctx.stroke();
        }
        if (st.pbIdx >= 0 && st.pbIdx !== st.paIdx) {
          const [pbx, pby] = pt(st.pbIdx);
          drawArrow(ctx, pbx, pby, cx, cy, "rgba(192, 132, 252, 0.72)", true, isBig ? 1.7 : 1.1);
        }
        // ETR Target Leaf Centroid crosshair + dashed arrow in PCA mode (and horizontal X arrow in Landscape)
        if (STATE.layers.surr && st.surrRec && st.surrRec.k === "tree" && st.surrRec.tx >= 0) {
          if (STATE.proj === "pca") {
            const [tx, ty] = mapXY(st.surrRec.tx / 10000, st.surrRec.ty / 10000);
            if (st.paIdx >= 0) {
              const [pax, pay] = pt(st.paIdx);
              drawArrow(ctx, pax, pay, tx, ty, "rgba(250, 204, 21, 0.85)", true, isBig ? 2.0 : 1.3);
            }
            ctx.save();
            ctx.strokeStyle = "#facc15";
            ctx.lineWidth = isBig ? 2.2 : 1.5;
            const cr = isBig ? 8 : 5;
            ctx.beginPath(); ctx.arc(tx, ty, cr, 0, Math.PI * 2); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(tx - cr - 3, ty); ctx.lineTo(tx + cr + 3, ty); ctx.moveTo(tx, ty - cr - 3); ctx.lineTo(tx, ty + cr + 3); ctx.stroke();
            ctx.restore();
          }
        }
      }

      // 8. Global Max Marker (Target Diamond ✦)
      ctx.save();
      ctx.beginPath(); ctx.arc(gx, gy, isBig ? 9.5 : 6.5, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = isBig ? 1.8 : 1.2; ctx.stroke();
      drawDiamond(ctx, gx, gy, isBig ? 6.2 : 4.2, "#ef4444", "#ffffff");
      if (isBig) {
        ctx.fillStyle = "#fecaca";
        ctx.font = "700 10.5px ui-monospace, monospace";
        ctx.textAlign = gx > W - 120 ? "right" : "left";
        ctx.fillText(`Global Max (${sa.gmaxVal.toFixed(5)})`, gx + (gx > W - 120 ? -12 : 12), gy + 4);
      }
      ctx.restore();
      if (hitPoints) hitPoints.push({ idx: sa.gmaxLocal, px: gx, py: gy, role: `Global Max (${task.e_high}e)` });

      // 9. Current Step Active Model Halo ◎ (ROSE RED, or bright EMERALD PROMOTE burst)
      if (st.curIdx >= 0) {
        const [cx, cy] = pt(st.curIdx);
        const isProm = st.curFid === 1 && BRANCH_INFO[branch].isMF;
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, isBig ? 13 : 8.5, 0, Math.PI * 2);
        ctx.fillStyle = isProm ? "rgba(16, 185, 129, 0.25)" : "rgba(244, 63, 94, 0.25)";
        ctx.fill();
        ctx.strokeStyle = isProm ? "#34d399" : "#f43f5e";
        ctx.lineWidth = isBig ? 2.4 : 1.8;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, isBig ? 5.2 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = isProm ? "#10b981" : "#f43f5e";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
      }

      // 10. Current Incumbent Star ★
      if (st.incIdx >= 0) {
        const [ix, iy] = pt(st.incIdx);
        drawStar(ctx, ix, iy, isBig ? 11.5 : 7.8, isBig ? 5.0 : 3.4, "#facc15", "#0f172a");
        if (hitPoints) hitPoints.push({ idx: st.incIdx, px: ix, py: iy, role: "Đỉnh hiện tại (Incumbent ★)" });
      }

      ctx.restore();
      return hitPoints;
    }

    // =========================================================================
    // ANYTIME CONVERGENCE CHART (ALL 7 MODELS SYNCHRONIZED)
    // =========================================================================
    function renderConvergenceChart(task, seed, curEpoch) {
      const canvas = document.getElementById("conv-canvas");
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 20 || rect.height < 20) return;
      const dpr = window.devicePixelRatio || 1;
      const W = Math.round(rect.width), H = Math.round(rect.height);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.save();
      ctx.scale(dpr, dpr);

      const pad = { l: 54, r: 16, t: 14, b: 26 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      ctx.fillStyle = "#070d1a";
      ctx.fillRect(0, 0, W, H);

      const sa = getSpaceArrays(task);
      const cap = task.budget_cap;
      let yMin = sa.gmaxVal, yMax = sa.gmaxVal;
      const deriveds = {};
      for (const b of META.branches) {
        const d = getDerivedRun(task, seed, b);
        deriveds[b] = d;
        for (let t = 0; t < d.T; t++) {
          const v = d.incValTrue[t];
          if (v > 0 && v < yMin) yMin = v;
          if (v > yMax) yMax = v;
        }
      }
      const span = Math.max(yMax - yMin, 0.005);
      yMin = Math.max(0, yMin - span * 0.08);
      yMax = Math.min(1, yMax + span * 0.08);

      const xOf = (ep) => pad.l + (ep / cap) * pw;
      const yOf = (val) => pad.t + (1 - (val - yMin) / (yMax - yMin)) * ph;

      // Grid
      ctx.strokeStyle = "rgba(31, 48, 82, 0.5)";
      ctx.lineWidth = 1;
      ctx.font = "600 10.5px ui-monospace, monospace";
      ctx.fillStyle = "#64748b";
      for (let g = 0; g <= 4; g++) {
        const gy = pad.t + (ph * g) / 4;
        const val = yMax - ((yMax - yMin) * g) / 4;
        ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(W - pad.r, gy); ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(val.toFixed(4), pad.l - 6, gy + 3.5);
      }
      for (let g = 0; g <= 4; g++) {
        const ep = Math.round((cap * g) / 4);
        const gx = xOf(ep);
        ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(`${fmtInt(ep)}e`, gx, H - 7);
      }

      // Global max line
      const gmy = yOf(sa.gmaxVal);
      ctx.save();
      ctx.strokeStyle = "rgba(239, 68, 68, 0.65)";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.3;
      ctx.beginPath(); ctx.moveTo(pad.l, gmy); ctx.lineTo(W - pad.r, gmy); ctx.stroke();
      ctx.restore();

      // Step-function curves for all 7 branches
      for (const b of META.branches) {
        if (!STATE.visibleBranches.has(b)) continue;
        const d = deriveds[b];
        const ce = d.run.events.ce;
        const col = BRANCH_INFO[b].color;

        // Full ghost curve (low opacity) so user sees future path
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.24;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let t = 0; t < d.T; t++) {
          const x = xOf(ce[t]), y = yOf(d.incValTrue[t]);
          if (t === 0) ctx.moveTo(x, y);
          else { ctx.lineTo(x, yOf(d.incValTrue[t - 1])); ctx.lineTo(x, y); }
        }
        ctx.lineTo(xOf(cap), yOf(d.incValTrue[d.T - 1]));
        ctx.stroke();

        // Active curve up to curEpoch
        const sIdx = stepAtEpoch(d, curEpoch);
        if (sIdx >= 0) {
          ctx.globalAlpha = 0.96;
          ctx.lineWidth = b === "mf_v5_1_exploit" || b === "v5b_struct_low" ? 2.5 : 2.0;
          ctx.beginPath();
          for (let t = 0; t <= sIdx; t++) {
            const x = xOf(ce[t]), y = yOf(d.incValTrue[t]);
            if (t === 0) ctx.moveTo(x, y);
            else { ctx.lineTo(x, yOf(d.incValTrue[t - 1])); ctx.lineTo(x, y); }
          }
          const cx = xOf(curEpoch), cy = yOf(d.incValTrue[sIdx]);
          ctx.lineTo(cx, cy);
          ctx.stroke();

          // Current dot
          ctx.fillStyle = col;
          ctx.beginPath(); ctx.arc(cx, cy, 4.2, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = "#060b16"; ctx.lineWidth = 1.2; ctx.stroke();
        }
        ctx.restore();
      }

      // Playhead vertical line
      const px = xOf(curEpoch);
      ctx.save();
      ctx.strokeStyle = "rgba(248, 250, 252, 0.78)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
      ctx.restore();

      ctx.restore();
    }

    // =========================================================================
    // UI BUILDERS & SYNC RENDERING
    // =========================================================================
    let LAST_BIG_HITS = [];
    let LAST_INSP_BAR_KEY = "";
    let LAST_LOG_KEY = "";
    let LAST_LOG_CUR_STEP = -999;

    function renderEnvTabs() {
      const box = document.getElementById("env-tabs");
      box.innerHTML = "";
      for (const tid of META.tasks) {
        const info = ENV_TITLES[tid];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "env-btn" + (STATE.taskId === tid ? " active" : "");
        btn.innerHTML = `<div class="et">${info.title}${info.heldout ? ' <span class="tag-heldout">Held-out</span>' : ""}</div><div class="es mono">${info.sub}</div>`;
        btn.addEventListener("click", () => selectEnv(tid));
        box.appendChild(btn);
      }
    }

    function renderSeedStrip(task) {
      const strip = document.getElementById("seed-strip");
      strip.innerHTML = "";
      for (let idx = 0; idx < META.seeds.length; idx++) {
        const s = META.seeds[idx];
        const bMap = task.seeds[String(s)];
        let bestB = META.branches[0], bestV = -1;
        for (const b of META.branches) {
          const v = bMap[b].summary.final_val;
          if (v > bestV) { bestV = v; bestB = b; }
        }
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = "seed-pill mono" + (STATE.seed === s ? " active" : "");
        pill.title = `Seed ${s} · Dẫn đầu: ${bestB} (${bestV.toFixed(5)})`;
        pill.innerHTML = `<span class="seed-dot" style="background:${BRANCH_INFO[bestB].color};"></span>${s}`;
        pill.addEventListener("click", () => selectSeed(s));
        strip.appendChild(pill);
      }
    }

    function buildGrid7Skeleton() {
      const g = document.getElementById("grid-7");
      g.innerHTML = "";
      for (const b of META.branches) {
        const bi = BRANCH_INFO[b];
        const card = document.createElement("div");
        card.className = "m-card";
        card.id = `mcard-${b}`;
        card.innerHTML = `
          <div class="m-hdr">
            <div>
              <div class="m-title">
                <span class="seed-dot" style="width:10px;height:10px;background:${bi.color};"></span>
                <span>${bi.name}</span>
                <span class="fid-pill mono" id="mfid-${b}"></span>
              </div>
              <div class="m-sub">${bi.surrType}</div>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:3px;">
              <span class="fid-pill mono" id="mmode-${b}">Init</span>
              <span class="mono" style="font-size:10.5px;color:#facc15;font-weight:800;" id="minc-${b}">★ —</span>
            </div>
          </div>
          <div class="m-canvas-wrap" data-branch="${b}" title="Bấm để phóng to soi chi tiết model này">
            <canvas class="m-canvas" id="mcanv-${b}"></canvas>
          </div>
          <div class="m-ftr mono" id="mftr-${b}"></div>
        `;
        card.querySelector(".m-canvas-wrap").addEventListener("click", () => {
          STATE.inspectBranch = b;
          switchView("inspect");
        });
        g.appendChild(card);
      }

      // 8th balanced card: Live Seed Race & Fidelity Epoch Guide
      const summaryCard = document.createElement("div");
      summaryCard.className = "m-card";
      summaryCard.id = "mcard-summary";
      summaryCard.innerHTML = `
        <div class="m-hdr">
          <div>
            <div class="m-title"><span>🏁 Đua Hội tụ &amp; Ghi chú Epoch</span></div>
            <div class="m-sub" id="race-sub">Xếp hạng trực tiếp tại mốc hiện tại</div>
          </div>
          <span class="fid-pill fid-high mono" id="race-seed-pill"></span>
        </div>
        <div style="padding:10px 12px;flex:1;display:flex;flex-direction:column;justify-content:space-between;gap:8px;background:#080f1e;">
          <div id="race-bars"></div>
          <div id="race-notes" class="mono" style="font-size:10.7px;color:#94a3b8;background:#060b16;border:1px solid var(--border);border-radius:8px;padding:7px 9px;line-height:1.55;"></div>
        </div>
      `;
      g.appendChild(summaryCard);
    }

    function buildInspectorBranchBar(task) {
      const barKey = `${task.task_id}|${STATE.inspectBranch}`;
      if (LAST_INSP_BAR_KEY === barKey) return;
      LAST_INSP_BAR_KEY = barKey;
      const bar = document.getElementById("insp-branch-bar");
      bar.innerHTML = "";
      for (const b of META.branches) {
        const bi = BRANCH_INFO[b];
        const fidTxt = bi.isMF ? `${task.e_low}e→${task.e_high}e` : `Chỉ ${task.e_high}e`;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "insp-b-btn" + (STATE.inspectBranch === b ? " active" : "");
        btn.innerHTML = `<span class="seed-dot" style="width:9px;height:9px;background:${bi.color};"></span><span>${bi.name}</span><span class="mono" style="font-size:10.3px;opacity:0.75;">(${fidTxt})</span>`;
        btn.addEventListener("click", () => {
          const curEp = currentEpoch();
          STATE.inspectBranch = b;
          syncSliderToEpoch(curEp);
          renderAll();
        });
        bar.appendChild(btn);
      }
    }

    function currentEpoch() {
      const task = CACHE.tasks[STATE.taskId];
      if (!task) return 0;
      if (STATE.view === "inspect") {
        const d = getDerivedRun(task, STATE.seed, STATE.inspectBranch);
        if (STATE.tPos <= 0) return 0;
        const s = Math.min(STATE.tPos - 1, d.T - 1);
        return d.run.events.ce[s];
      }
      return STATE.timeline[Math.min(STATE.tPos, STATE.timeline.length - 1)] || 0;
    }

    function syncSliderToEpoch(targetEp) {
      const task = CACHE.tasks[STATE.taskId];
      const slider = document.getElementById("time-slider");
      if (STATE.view === "inspect") {
        const d = getDerivedRun(task, STATE.seed, STATE.inspectBranch);
        slider.min = 0;
        slider.max = d.T;
        const sIdx = stepAtEpoch(d, targetEp);
        STATE.tPos = sIdx + 1;
        slider.value = STATE.tPos;
        document.getElementById("slider-min-lbl").textContent = "Bước 0 (0e)";
        document.getElementById("slider-max-lbl").textContent = `Bước ${d.T} (${fmtInt(d.run.summary.epochs_used)}e)`;
      } else {
        slider.min = 0;
        slider.max = STATE.timeline.length - 1;
        let bestP = 0;
        for (let k = 0; k < STATE.timeline.length; k++) {
          if (STATE.timeline[k] <= targetEp) bestP = k; else break;
        }
        STATE.tPos = bestP;
        slider.value = STATE.tPos;
        document.getElementById("slider-min-lbl").textContent = "0e (Init)";
        document.getElementById("slider-max-lbl").textContent = `${fmtInt(task.budget_cap)}e`;
      }
    }

    function renderGridView(task) {
      const ep = currentEpoch();
      const sa = getSpaceArrays(task);
      const pct = ((ep / task.budget_cap) * 100).toFixed(1);
      document.getElementById("epoch-readout").innerHTML =
        `<span>Epoch: ${fmtInt(ep)} / ${fmtInt(task.budget_cap)} (${pct}%)</span>` +
        `<span class="fid-pill fid-low">Low = ${task.e_low}e</span>` +
        `<span class="fid-pill fid-high">High = ${task.e_high}e</span>`;
      document.getElementById("conv-gmax-lbl").textContent = `Global Max = ${sa.gmaxVal.toFixed(5)} @ ${task.e_high}e`;

      renderConvergenceChart(task, STATE.seed, ep);

      // Compute states for all 7 branches
      const states = {};
      let leadVal = -1;
      for (const b of META.branches) {
        const d = getDerivedRun(task, STATE.seed, b);
        const sIdx = stepAtEpoch(d, ep);
        const st = buildStepState(task, STATE.seed, b, sIdx);
        states[b] = { d, st };
        if (st.incValTrue > leadVal) leadVal = st.incValTrue;
      }

      // Live comparison table
      const tbody = document.getElementById("live-tbody");
      tbody.innerHTML = "";
      for (const b of META.branches) {
        const bi = BRANCH_INFO[b];
        const { d, st } = states[b];
        const isLead = st.step >= 0 && Math.abs(st.incValTrue - leadVal) < 1e-9;
        const fidLbl = bi.isMF ? `${task.e_low}e→${task.e_high}e` : `Chỉ ${task.e_high}e`;
        const stepBadge = st.step < 0
          ? `<span class="fid-pill fid-none">0e</span>`
          : (st.curFid === 0
              ? `<span class="fid-pill fid-low">+${task.e_low}e Low</span>`
              : `<span class="fid-pill fid-high">+${task.e_high}e High${bi.isMF ? " ⬆" : ""}</span>`);
        const surrCnt = st.surrSet.size;
        const gap = st.step >= 0 ? (sa.gmaxVal - st.incValTrue) : sa.gmaxVal;

        const tr = document.createElement("tr");
        if (isLead) tr.className = "row-best";
        tr.innerHTML = `
          <td>
            <label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
              <input type="checkbox" ${STATE.visibleBranches.has(b) ? "checked" : ""} data-vis="${b}" style="accent-color:${bi.color};" />
              <span class="seed-dot" style="background:${bi.color};"></span>
              <b>${bi.short}</b>
              <span class="mono" style="font-size:10px;color:var(--text-dim);">(${fidLbl})</span>
            </label>
          </td>
          <td>${stepBadge} <span class="mono" style="font-size:10.3px;color:var(--text-dim);">${st.step >= 0 ? META.mode_names[st.curMode] : ""}</span></td>
          <td class="r mono" style="color:${surrCnt > 0 ? "#fcd34d" : "#64748b"};font-weight:700;">${surrCnt}</td>
          <td class="r mono" style="color:#7dd3fc;">${st.lowOnly.length}</td>
          <td class="r mono" style="color:#6ee7b7;font-weight:700;">${st.highList.length}</td>
          <td class="r mono" style="color:${isLead ? "#facc15" : "#f8fafc"};font-weight:800;">${st.step >= 0 ? st.incValTrue.toFixed(5) : "—"}</td>
          <td class="r mono" style="color:${gap < 1e-6 ? "#6ee7b7" : "#94a3b8"};">${gap < 1e-6 ? "0 (MAX!)" : "-" + gap.toFixed(5)}</td>
          <td><button type="button" class="mini-btn" data-insp="${b}">🔍</button></td>
        `;
        tr.querySelector("input[data-vis]").addEventListener("change", (e) => {
          if (e.target.checked) STATE.visibleBranches.add(b); else STATE.visibleBranches.delete(b);
          renderConvergenceChart(task, STATE.seed, currentEpoch());
        });
        tr.querySelector("button[data-insp]").addEventListener("click", () => {
          STATE.inspectBranch = b;
          switchView("inspect");
        });
        tbody.appendChild(tr);

        // Update 7-model grid card
        const card = document.getElementById(`mcard-${b}`);
        card.className = "m-card" + (isLead ? " is-leader" : "");
        const mfid = document.getElementById(`mfid-${b}`);
        mfid.className = "fid-pill mono " + (bi.isMF ? "fid-low" : "fid-none");
        mfid.textContent = fidLbl;

        const mmode = document.getElementById(`mmode-${b}`);
        if (st.step < 0) {
          mmode.className = "fid-pill mono fid-none";
          mmode.textContent = "Chờ 0e";
        } else if (st.curRf) {
          mmode.className = "fid-pill mono fid-refit";
          mmode.textContent = `REFIT · ${META.mode_names[st.curMode]}`;
        } else if (st.curFid === 1) {
          mmode.className = "fid-pill mono fid-high";
          mmode.textContent = bi.isMF ? `⬆ ${task.e_high}e HIGH` : `${task.e_high}e HIGH`;
        } else if (st.surrSet.size > 0) {
          mmode.className = "fid-pill mono fid-surr";
          mmode.textContent = META.mode_names[st.curMode];
        } else {
          mmode.className = "fid-pill mono fid-low";
          mmode.textContent = META.mode_names[st.curMode];
        }

        document.getElementById(`minc-${b}`).textContent =
          st.step >= 0 ? `★ ${st.incValTrue.toFixed(5)} (obs ${st.incValObs.toFixed(4)})` : "★ —";

        const visitedTotal = new Set([...st.lowSet, ...st.highSet]).size;
        const unvisited = sa.nTotal - visitedTotal;
        document.getElementById(`mftr-${b}`).innerHTML = `
          <span>B.${st.step + 1}/${st.totalSteps} · ${fmtInt(st.cumEpochs)}e</span>
          <span class="cnt-group">
            <span class="cnt-b" style="color:#94a3b8;" title="Chưa xét">⚪${fmtInt(unvisited)}</span>
            <span class="cnt-b" style="color:#fbbf24;" title="Đang ở Surrogate">◆${st.surrSet.size}</span>
            <span class="cnt-b" style="color:#38bdf8;" title="Low Arc (${task.e_low}e)">●${st.lowOnly.length}</span>
            <span class="cnt-b" style="color:#10b981;" title="High Arc (${task.e_high}e)">■${st.highList.length}</span>
          </span>
        `;

        renderSpaceCanvas(document.getElementById(`mcanv-${b}`), task, st, b, false);
      }

      // Update 8th Race & Fidelity Guide Card
      document.getElementById("race-seed-pill").textContent = `Seed ${STATE.seed}`;
      document.getElementById("race-sub").textContent = `Cập nhật sống tại ${fmtInt(ep)} / ${fmtInt(task.budget_cap)}e (${pct}%)`;
      const ranked = META.branches.map((b) => ({
        b, bi: BRANCH_INFO[b], val: states[b].st.incValTrue, step: states[b].st.step
      })).sort((a, c) => c.val - a.val);
      const vb = getValBounds(task);
      const minR = Math.max(vb.hMin, ranked[ranked.length - 1].val - 0.015);
      const maxR = Math.max(sa.gmaxVal, minR + 0.005);
      document.getElementById("race-bars").innerHTML = ranked.map((r, ri) => {
        const wPct = r.step < 0 ? 0 : Math.max(4, Math.min(100, ((r.val - minR) / (maxR - minR)) * 100));
        return `<div class="race-bar-row">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:${ri === 0 ? "800" : "600"};color:${ri === 0 ? "#facc15" : "#e2e8f0"};">#${ri + 1} ${r.bi.short}</span>
          <div class="race-track"><div class="race-fill" style="width:${wPct}%;background:${r.bi.color};"></div></div>
          <span class="mono" style="text-align:right;font-weight:800;color:${ri === 0 ? "#6ee7b7" : "#cbd5e1"};">${r.step >= 0 ? r.val.toFixed(5) : "—"}</span>
        </div>`;
      }).join("");
      const sm0Mf = task.seeds[String(STATE.seed)]["v5b_struct_low"].summary;
      const sm0D1 = task.seeds[String(STATE.seed)]["d1"].summary;
      document.getElementById("race-notes").innerHTML =
        `<div><b style="color:#7dd3fc;">● Multi-Fidelity (6 model):</b> Low <b>${task.e_low}e</b> (${sm0Mf.n_low} mẫu) → High <b>${task.e_high}e</b> (${sm0Mf.n_high} mẫu) = <b>${fmtInt(sm0Mf.epochs_used)}e</b></div>` +
        `<div><b style="color:#cbd5e1;">■ Single-Fid (d1):</b> Chỉ High <b>${task.e_high}e</b> (${sm0D1.n_high} mẫu) = <b>${fmtInt(sm0D1.epochs_used)}e</b></div>` +
        `<div><b style="color:#fcd34d;">◆ Chu kỳ MF:</b> Init ${task.n_init}L+${task.k_init}H · Lặp ${task.l_low}L+${task.k_prom}H · Refit ETR mỗi 2 batch (4L)</div>`;
    }

    function renderInspectView(task) {
      buildInspectorBranchBar(task);
      const b = STATE.inspectBranch;
      const bi = BRANCH_INFO[b];
      const d = getDerivedRun(task, STATE.seed, b);
      const stepIdx = Math.min(STATE.tPos, d.T) - 1;
      const st = buildStepState(task, STATE.seed, b, stepIdx);
      const sa = getSpaceArrays(task);

      const pct = ((st.cumEpochs / task.budget_cap) * 100).toFixed(1);
      const fidNote = st.step < 0
        ? `<span class="fid-pill fid-none">Khởi điểm 0e</span>`
        : (st.curFid === 0
            ? `<span class="fid-pill fid-low">Đang đo Low: +${task.e_low}e</span>`
            : `<span class="fid-pill fid-high">Đang đo High: +${task.e_high}e${bi.isMF ? " (Promote ⬆)" : ""}</span>`);
      document.getElementById("epoch-readout").innerHTML =
        `<span>${bi.name} · Bước ${st.step + 1}/${d.T} · ${fmtInt(st.cumEpochs)} / ${fmtInt(task.budget_cap)}e (${pct}%)</span>${fidNote}`;

      // Big interactive canvas
      LAST_BIG_HITS = renderSpaceCanvas(document.getElementById("big-canvas"), task, st, b, true) || [];

      // Anatomy card
      const badge = document.getElementById("an-step-badge");
      if (st.step < 0) {
        badge.className = "fid-pill fid-none mono"; badge.textContent = "Chưa bắt đầu (0e)";
      } else {
        badge.className = "fid-pill mono " + (st.curFid === 1 ? "fid-high" : (st.surrSet.size > 0 ? "fid-surr" : "fid-low"));
        badge.textContent = `${STAGE_LABELS[st.curStage]} · ${st.curFid === 0 ? task.e_low + "e" : task.e_high + "e"}`;
      }

      const modeName = st.step >= 0 ? META.mode_names[st.curMode] : "—";
      const modeDesc = MODE_LABELS[modeName] || modeName;
      document.getElementById("an-kv").innerHTML = `
        <div class="kv"><div class="k">Chế độ bước này</div><div class="v" style="font-size:11.8px;color:#fcd34d;">${modeDesc}${st.curRf ? ' <span class="fid-pill fid-refit">REFIT ETR</span>' : ""}</div></div>
        <div class="kv"><div class="k">Fidelity / Chi phí</div><div class="v mono" style="color:${st.curFid === 1 ? "#6ee7b7" : "#7dd3fc"};">${st.step < 0 ? "0e" : (st.curFid === 0 ? `Low (+${task.e_low}e)` : `High (+${task.e_high}e)`)}</div></div>
        <div class="kv"><div class="k">val_obs (thuật toán thấy)</div><div class="v mono">${st.step >= 0 ? st.curVo.toFixed(5) : "—"}</div></div>
        <div class="kv"><div class="k">val_true_high (${task.e_high}e hậu kiểm)</div><div class="v mono" style="color:#6ee7b7;">${st.step >= 0 ? st.curVt.toFixed(5) : "—"}</div></div>
        <div class="kv"><div class="k">Đỉnh đang chọn (Incumbent ★)</div><div class="v mono" style="color:#facc15;">${st.incIdx >= 0 ? st.incValTrue.toFixed(5) : "—"}</div></div>
        <div class="kv"><div class="k">Khoảng cách tới Global Max</div><div class="v mono">${st.incIdx >= 0 ? (sa.gmaxVal - st.incValTrue < 1e-6 ? "0.00000 (ĐỈNH!)" : "-" + (sa.gmaxVal - st.incValTrue).toFixed(5)) : "—"}</div></div>
      `;

      // Architecture structure box
      const archBox = document.getElementById("an-arch-box");
      if (st.curIdx < 0) {
        archBox.innerHTML = `<div style="color:var(--text-muted);font-size:11.5px;">Bấm <b>▶ Phát</b> hoặc <b>Tiến ▶</b> để xem từng kiến trúc đi vào Low Arc / Surrogate / High Arc.</div>`;
      } else if (sa.isNb201) {
        const ops = decodeNb201Ops(CACHE.sharedNb201.ops5[st.curIdx]);
        const pills = ops.map((opId, ei) => `<span class="epill op-${opId}">${NB201_EDGES[ei]}: ${NB201_OP_SHORT[opId]}</span>`).join("");
        archBox.innerHTML = `<div style="font-size:11px;color:var(--text-dim);">Kiến trúc NB201 <span class="mono" style="color:#fff;">idx=${st.curIdx}</span> (6 cạnh có hướng):</div><div class="edge-row">${pills}</div>`;
      } else {
        const s9 = decodeNb101S9(task.space.s9[st.curIdx]);
        const gid = task.space.gid[st.curIdx];
        const pills = s9.map((val, k) => `<span class="epill op-${k >= 6 ? (k === 6 ? 3 : (k === 7 ? 2 : 4)) : 1}">${NB101_STRUCT_LABELS[k]}=${val}</span>`).join("");
        archBox.innerHTML = `<div style="font-size:11px;color:var(--text-dim);">Kiến trúc NB101 <span class="mono" style="color:#fff;">idx=${gid}</span> (9 đặc trưng bất biến):</div><div class="edge-row">${pills}</div>`;
      }

      // Surrogate inspector card
      const sBadge = document.getElementById("an-surr-badge");
      const sBody = document.getElementById("an-surr-body");
      if (!st.surrRec) {
        sBadge.className = "fid-pill fid-none mono";
        sBadge.textContent = bi.isMF ? (st.curFid === 1 ? "Cổng Promote High" : "Không dùng Surrogate") : "Single-Fid D1";
        if (st.step < 0) {
          sBody.innerHTML = `Mô tả model: <b>${bi.desc}</b>`;
        } else if (st.curFid === 1 && bi.isMF) {
          sBody.innerHTML = `Bước thăng hạng <b>Low Arc (${task.e_low}e) → High Arc (${task.e_high}e)</b>: chọn mạng có trung bình <code>val_obs_low</code> cao nhất chưa từng đo ở <code>${task.e_high}e</code> để xác thực thật.`;
        } else if (b === "d1" || b === "v5b_interleaved") {
          sBody.innerHTML = `Nhánh <b>${bi.name}</b> KHÔNG huấn luyện mô hình Surrogate — sinh con thuần túy bằng tiến hóa D1 (lọc trùng).`;
        } else {
          sBody.innerHTML = `Giai đoạn <b>${STAGE_LABELS[st.curStage]}</b> (chưa đủ <code>n_warmup = ${task.n_warmup}</code> mẫu Low để bật rừng cây ETR 100 cây).`;
        }
      } else if (st.surrRec.k === "pool") {
        sBadge.className = "fid-pill fid-surr mono";
        sBadge.textContent = `ETR.predict trên ${st.surrRec.c.length} con (Train N=${st.surrRec.n_arc})`;
        const rows = st.surrRec.top.map((r, ri) => {
          const [cidx, mu, sd, ucb] = r;
          const picked = cidx === st.curIdx;
          return `<tr style="${picked ? "background:rgba(245,158,11,0.22);font-weight:800;" : ""}">
            <td class="mono">#${ri + 1} (${sa.isNb201 ? cidx : task.space.gid[cidx]}) ${picked ? "★ CHỌN" : ""}</td>
            <td class="r mono">${(mu / 100000).toFixed(4)}</td>
            <td class="r mono">±${(sd / 100000).toFixed(4)}</td>
            <td class="r mono" style="color:#fcd34d;">${(ucb / 100000).toFixed(4)}</td>
          </tr>`;
        }).join("");
        sBody.innerHTML = `
          <div style="margin-bottom:5px;">Rừng ETR 100 cây (học trên <b>${st.surrRec.n_arc}</b> mẫu Low <code>${task.e_low}e</code>) chấm điểm <b>${st.surrRec.c.length} ứng viên Pool D1</b> (các thoi ◆ màu cam trên bản đồ), chọn <b>1 Top-UCB + 1 Random Explore</b> và loại 22 con:</div>
          <table class="tbl"><thead><tr><th>Top Pool UCB</th><th class="r">μ</th><th class="r">σ</th><th class="r">UCB</th></tr></thead><tbody>${rows}</tbody></table>
        `;
      } else {
        sBadge.className = "fid-pill fid-surr mono";
        sBadge.textContent = `Cây mở ruột · 0 ETR.predict (N=${st.surrRec.n_arc})`;
        const phiRows = (st.surrRec.phi || []).map(([fi, phiInt, delInt]) => {
          const fname = task.struct_names[fi] || `f${fi}`;
          const phiV = phiInt / 100000;
          const delV = delInt / 100;
          const pctW = Math.min(48, Math.abs(phiV) * 600);
          const pos = phiV >= 0;
          const barStyle = pos
            ? `left:50%;width:${pctW}%;background:#10b981;`
            : `right:50%;width:${pctW}%;background:#f43f5e;`;
          const delTxt = Math.abs(delV) > 0.01 ? (delV > 0 ? `↑+${delV.toFixed(1)}` : `↓${delV.toFixed(1)}`) : "giữ";
          return `<div class="phi-row">
            <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${fname}">${fname}</span>
            <div class="phi-bar-bg"><div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:#334155;"></div><div class="phi-bar-fill" style="${barStyle}"></div></div>
            <span class="mono" style="text-align:right;color:${pos ? "#6ee7b7" : "#fda4af"};">${phiV >= 0 ? "+" : ""}${phiV.toFixed(3)} <span style="color:#fcd34d;">${delTxt}</span></span>
          </div>`;
        }).join("");
        const exPairs = Object.entries(st.surrRec.ex || {}).map(([k, v]) => `<code>${k}=${v}</code>`).join(" · ");
        sBody.innerHTML = `
          <div style="margin-bottom:5px;">
            Dùng <b>Saabas Attribution (φ)</b> trên Cha A (idx=<code>${st.paIdx >= 0 ? (sa.isNb201 ? st.paIdx : task.space.gid[st.paIdx]) : "—"}</code>) + mũi tên lá cây <b>δ</b> chấm độ khớp cho <b>${st.surrRec.c.length} láng giềng</b> (◆ vàng cam) để chọn thẳng con mới — <b>0 gọi ETR.predict!</b>
          </div>
          ${exPairs ? `<div class="mono" style="font-size:10.5px;color:#93c5fd;margin-bottom:6px;">${exPairs}</div>` : ""}
          <div style="font-size:10.8px;color:var(--text-dim);margin-bottom:3px;">Top 4 đặc trưng Saabas (Xanh = giữ mạnh, Đỏ = chỗ đau cần sửa, Vàng = đích δ):</div>
          ${phiRows}
        `;
      }

      // Archive state breakdown bar
      const nVisited = new Set([...st.lowSet, ...st.highSet]).size;
      const nUnvis = sa.nTotal - nVisited;
      const nLowOnly = st.lowOnly.length;
      const nHigh = st.highList.length;
      const nSurr = st.surrSet.size;
      // Scale bar visually relative to visited+surr (plus a visual cap for unvisited so colored segments stay visible)
      const denom = Math.max(1, nLowOnly + nHigh + nSurr);
      const wHigh = (nHigh / denom) * 70;
      const wLow = (nLowOnly / denom) * 70;
      const wSurr = (nSurr / denom) * 70;
      const wUnv = Math.max(12, 100 - wHigh - wLow - wSurr);
      document.getElementById("an-total-lbl").textContent = `Tổng không gian: ${fmtInt(sa.nTotal)} mạng`;
      document.getElementById("an-stack-bar").innerHTML = `
        <div class="stack-seg" style="width:${wHigh}%;background:var(--c-high);" title="High Arc"></div>
        <div class="stack-seg" style="width:${wLow}%;background:var(--c-low);" title="Low Arc"></div>
        <div class="stack-seg" style="width:${wSurr}%;background:var(--c-surr);" title="Surrogate"></div>
        <div class="stack-seg" style="width:${wUnv}%;background:var(--c-unvisited);" title="Chưa xét"></div>
      `;
      document.getElementById("an-stack-legend").innerHTML = `
        <span><b style="color:var(--c-high);">■ High Arc (${task.e_high}e):</b> ${nHigh}</span>
        <span><b style="color:var(--c-low);">● Low Arc (${task.e_low}e):</b> ${nLowOnly} <span style="color:var(--text-muted);">(tổng đo low: ${st.lowAllCount})</span></span>
        <span><b style="color:var(--c-surr);">◆ Surrogate:</b> ${nSurr}</span>
        <span><b style="color:var(--c-pop);">○ Pop FIFO:</b> ${st.popSet.size}/${task.pop_size}</span>
        <span><b style="color:#94a3b8;">⚪ Chưa xét:</b> ${fmtInt(nUnvis)} (${((nUnvis / sa.nTotal) * 100).toFixed(2)}%)</span>
      `;

      // Clickable event log (cached DOM per run + internal-only scrollTop so page NEVER jumps!)
      const logBox = document.getElementById("an-log-box");
      document.getElementById("an-log-cnt").textContent = `${d.T} bước`;
      const logKey = `${task.task_id}|${STATE.seed}|${b}`;
      if (LAST_LOG_KEY !== logKey) {
        LAST_LOG_KEY = logKey;
        LAST_LOG_CUR_STEP = -999;
        const ev = d.run.events;
        const rowsHtml = [];
        for (let t = 0; t < d.T; t++) {
          const fid = ev.f[t];
          const tagCol = fid === 1 ? "#6ee7b7" : (ev.sp[t] >= 0 ? "#fcd34d" : "#7dd3fc");
          const fidTag = fid === 1 ? `+${task.e_high}e H` : `+${task.e_low}e L`;
          const mStr = META.mode_names[ev.md[t]];
          const incMark = d.incChanged[t] ? "★" : "";
          rowsHtml.push(
            `<div class="log-row" data-step="${t}">
              <span style="color:var(--text-dim);">#${t + 1}</span>
              <span style="color:${tagCol};font-weight:700;">${fidTag}</span>
              <span style="color:#cbd5e1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${mStr}</span>
              <span style="color:#94a3b8;">obs ${(ev.vo[t] / 100000).toFixed(4)} / true <b style="color:#f8fafc;">${(ev.vt[t] / 100000).toFixed(4)}</b></span>
              <span style="text-align:right;color:#facc15;">${incMark} ${fmtInt(ev.ce[t])}e</span>
            </div>`
          );
        }
        logBox.innerHTML = rowsHtml.join("");
        logBox.onclick = (e) => {
          const row = e.target.closest(".log-row");
          if (!row) return;
          stopPlay();
          STATE.tPos = Number(row.getAttribute("data-step")) + 1;
          document.getElementById("time-slider").value = STATE.tPos;
          renderAll();
        };
      }
      if (LAST_LOG_CUR_STEP !== st.step) {
        const prevRow = logBox.children[LAST_LOG_CUR_STEP];
        if (prevRow) prevRow.classList.remove("cur");
        const curRow = st.step >= 0 ? logBox.children[st.step] : null;
        if (curRow) {
          curRow.classList.add("cur");
          const rowTop = curRow.offsetTop;
          const rowH = curRow.offsetHeight;
          const boxH = logBox.clientHeight;
          if (rowTop < logBox.scrollTop || rowTop + rowH > logBox.scrollTop + boxH) {
            logBox.scrollTop = Math.max(0, rowTop - Math.floor((boxH - rowH) / 2));
          }
        }
        LAST_LOG_CUR_STEP = st.step;
      }
    }

    function renderMatrixView(task) {
      const sa = getSpaceArrays(task);
      const info = ENV_TITLES[task.task_id];
      document.getElementById("mat-env-title").textContent = `${info.title} (${info.sub} · Global Max = ${sa.gmaxVal.toFixed(5)})`;

      // Summary across all 20 seeds
      const sumTbl = document.getElementById("mat-summary-tbl");
      const sumRows = [];
      for (const b of META.branches) {
        const bi = BRANCH_INFO[b];
        const vals = [], auacs = [], tests = [];
        let gmaxHits = 0, w = 0, t = 0, l = 0;
        for (const s of META.seeds) {
          const sm = task.seeds[String(s)][b].summary;
          const refV = task.seeds[String(s)]["v5b_struct_low"].summary.final_val;
          vals.push(sm.final_val);
          auacs.push(sm.auac);
          tests.push(sm.test_ro);
          if (Math.abs(sm.final_val - sa.gmaxVal) < 2e-5) gmaxHits++;
          if (sm.final_val > refV + 1e-9) w++;
          else if (sm.final_val < refV - 1e-9) l++;
          else t++;
        }
        const sorted = vals.slice().sort((a, b2) => a - b2);
        const mean = vals.reduce((a, c) => a + c, 0) / vals.length;
        const med = sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
        const auacM = auacs.reduce((a, c) => a + c, 0) / auacs.length;
        const testM = tests.reduce((a, c) => a + c, 0) / tests.length;
        const fidSpec = bi.isMF ? `Low ${task.e_low}e → High ${task.e_high}e` : `Chỉ High ${task.e_high}e`;
        const sm0 = task.seeds[String(META.seeds[0])][b].summary;
        sumRows.push({ b, bi, fidSpec, nLow: sm0.n_low, nHigh: sm0.n_high, epUsed: sm0.epochs_used, mean, med, auacM, testM, gmaxHits, wtl: b === "v5b_struct_low" ? "—" : `${w}W/${t}T/${l}L` });
      }
      sumRows.sort((a, b2) => b2.mean - a.mean);

      sumTbl.innerHTML = `
        <thead>
          <tr>
            <th>Hạng</th>
            <th>Model</th>
            <th>Lịch Fidelity &amp; Mẫu (Low / High)</th>
            <th>Surrogate</th>
            <th class="r">Val Mean (20 seeds)</th>
            <th class="r">Val Median</th>
            <th class="r">AUAC Mean</th>
            <th class="r">Test RO Mean</th>
            <th class="r">Chạm GMax</th>
            <th class="r">vs v5b_struct_low</th>
          </tr>
        </thead>
        <tbody>
          ${sumRows.map((r, ri) => `
            <tr class="${ri === 0 ? "row-best" : ""}">
              <td class="mono" style="font-weight:800;">#${ri + 1}</td>
              <td><span class="seed-dot" style="background:${r.bi.color};margin-right:6px;"></span><b>${r.bi.name}</b></td>
              <td class="mono" style="color:${r.bi.isMF ? "#7dd3fc" : "#94a3b8"};">${r.fidSpec} (${r.nLow}L + ${r.nHigh}H = ${fmtInt(r.epUsed)}e)</td>
              <td style="color:var(--text-dim);">${r.bi.surrType}</td>
              <td class="r mono" style="font-weight:800;color:#f8fafc;">${r.mean.toFixed(5)}</td>
              <td class="r mono">${r.med.toFixed(5)}</td>
              <td class="r mono">${r.auacM.toFixed(5)}</td>
              <td class="r mono" style="color:#6ee7b7;">${r.testM.toFixed(5)}</td>
              <td class="r mono" style="color:#facc15;font-weight:800;">${r.gmaxHits}/${META.seeds.length}</td>
              <td class="r mono">${r.wtl}</td>
            </tr>
          `).join("")}
        </tbody>
      `;

      // 20-seed matrix
      const matTbl = document.getElementById("mat-seeds-tbl");
      const headCols = META.branches.map((b) => {
        const bi = BRANCH_INFO[b];
        const fTxt = bi.isMF ? `${task.e_low}e→${task.e_high}e` : `${task.e_high}e`;
        return `<th class="r"><span class="seed-dot" style="background:${bi.color};margin-right:4px;"></span>${bi.short}<br/><span class="mono" style="font-size:9.8px;font-weight:600;color:var(--text-muted);">${fTxt}</span></th>`;
      }).join("");

      const bodyRows = META.seeds.map((s) => {
        const bMap = task.seeds[String(s)];
        let rowMax = -1;
        for (const b of META.branches) rowMax = Math.max(rowMax, bMap[b].summary.final_val);
        const cells = META.branches.map((b) => {
          const v = bMap[b].summary.final_val;
          const isWin = Math.abs(v - rowMax) < 1e-9;
          const isGmax = Math.abs(v - sa.gmaxVal) < 2e-5;
          return `<td class="r mono${isWin ? " win-cell" : ""}${isGmax ? " gmax-cell" : ""}" data-s="${s}" data-b="${b}">${v.toFixed(5)}${isGmax ? " ★" : ""}</td>`;
        }).join("");
        return `<tr class="${STATE.seed === s ? "active-seed" : ""}" data-s="${s}">
          <td class="mono" style="font-weight:800;color:#7dd3fc;">Seed ${s}</td>
          ${cells}
          <td class="r"><button type="button" class="mini-btn" data-play-seed="${s}">▶ Xem Replay</button></td>
        </tr>`;
      }).join("");

      matTbl.innerHTML = `<thead><tr><th>Seed CRN</th>${headCols}<th class="r">Thao tác</th></tr></thead><tbody>${bodyRows}</tbody>`;
      matTbl.querySelectorAll("tbody tr").forEach((tr) => {
        tr.addEventListener("click", (e) => {
          const s = Number(tr.getAttribute("data-s"));
          const tdB = e.target.closest("td[data-b]");
          selectSeed(s);
          if (tdB) {
            STATE.inspectBranch = tdB.getAttribute("data-b");
            switchView("grid");
          } else {
            switchView("grid");
          }
        });
      });
    }

    function renderAll() {
      const task = CACHE.tasks[STATE.taskId];
      if (!task) return;
      document.getElementById("leg-env-note").textContent =
        `${ENV_TITLES[task.task_id].title} · Low=${task.e_low}e · High=${task.e_high}e · Cap=${fmtInt(task.budget_cap)}e`;
      document.getElementById("leg-low-lbl").textContent = `Low Arc (${task.e_low}e)`;
      document.getElementById("leg-high-lbl").textContent = `High Arc (${task.e_high}e)`;

      if (STATE.view === "grid") renderGridView(task);
      else if (STATE.view === "inspect") renderInspectView(task);
      else renderMatrixView(task);
    }

    // =========================================================================
    // NAVIGATION, PLAYBACK & INTERACTIONS
    // =========================================================================
    function stopPlay() {
      STATE.playing = false;
      if (STATE.timer) { clearInterval(STATE.timer); STATE.timer = null; }
      const btn = document.getElementById("btn-play");
      btn.textContent = "▶ Phát";
      btn.classList.remove("playing");
    }

    function startPlay() {
      stopPlay();
      const slider = document.getElementById("time-slider");
      if (STATE.tPos >= Number(slider.max)) {
        STATE.tPos = 0;
        slider.value = 0;
      }
      STATE.playing = true;
      const btn = document.getElementById("btn-play");
      btn.textContent = "⏸ Tạm dừng";
      btn.classList.add("playing");
      STATE.timer = setInterval(() => {
        const maxV = Number(slider.max);
        if (STATE.tPos >= maxV) {
          stopPlay();
          return;
        }
        STATE.tPos += 1;
        slider.value = STATE.tPos;
        renderAll();
      }, STATE.speedMs);
    }

    async function ensureTaskLoaded(tid) {
      const mask = document.getElementById("loading-mask");
      const msg = document.getElementById("loading-msg");
      if (!CACHE.sharedNb201) {
        mask.classList.remove("hidden");
        msg.textContent = "Đang giải nén không gian cấu trúc NB201 (15.625 mạng)...";
        CACHE.sharedNb201 = await decompressB64Json(B64_SHARED_NB201);
      }
      if (!CACHE.tasks[tid]) {
        mask.classList.remove("hidden");
        msg.textContent = `Đang giải nén 20 seeds × 7 model cho ${ENV_TITLES[tid].title}...`;
        CACHE.tasks[tid] = await decompressB64Json(B64_TASKS[tid]);
      }
      mask.classList.add("hidden");
    }

    function pickInitialLandingEpoch(task, seed) {
      // Land on an active Surrogate-Low step around ~26% budget so every color (Unvisited/Surrogate/Low/Pop/High/Incumbent) is visible immediately
      const target = Math.round(task.budget_cap * 0.26);
      const d = getDerivedRun(task, seed, "mf_v5_1_exploit");
      const ev = d.run.events;
      for (let t = 0; t < d.T; t++) {
        if (ev.ce[t] >= target && ev.f[t] === 0 && ev.sp[t] >= 0) return ev.ce[t];
      }
      return 0;
    }

    async function selectEnv(tid) {
      stopPlay();
      STATE.taskId = tid;
      STATE.zoom = { scale: 1, ox: 0, oy: 0, dragging: false, lx: 0, ly: 0 };
      renderEnvTabs();
      await ensureTaskLoaded(tid);
      const task = CACHE.tasks[tid];
      STATE.timeline = buildEpochTimeline(task, STATE.seed);
      renderSeedStrip(task);
      syncSliderToEpoch(pickInitialLandingEpoch(task, STATE.seed));
      renderAll();
    }

    function selectSeed(seed) {
      stopPlay();
      STATE.seed = seed;
      const task = CACHE.tasks[STATE.taskId];
      STATE.timeline = buildEpochTimeline(task, STATE.seed);
      renderSeedStrip(task);
      syncSliderToEpoch(pickInitialLandingEpoch(task, STATE.seed));
      renderAll();
    }

    function switchView(v) {
      stopPlay();
      const prevEp = currentEpoch();
      STATE.view = v;
      document.querySelectorAll(".view-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-view") === v);
      });
      document.getElementById("view-grid").classList.toggle("hidden", v !== "grid");
      document.getElementById("view-inspect").classList.toggle("hidden", v !== "inspect");
      document.getElementById("view-matrix").classList.toggle("hidden", v !== "matrix");
      document.getElementById("player-card").classList.toggle("hidden", v === "matrix");
      if (v !== "matrix") syncSliderToEpoch(prevEp);
      renderAll();
    }

    function jumpToNextEvent(kind) {
      stopPlay();
      const task = CACHE.tasks[STATE.taskId];
      if (!task) return;
      if (STATE.view === "inspect") {
        const d = getDerivedRun(task, STATE.seed, STATE.inspectBranch);
        const startT = STATE.tPos;
        for (let t = startT; t < d.T; t++) {
          const hit = kind === "prom"
            ? (d.run.events.f[t] === 1)
            : (kind === "surr" ? (d.run.events.sp[t] >= 0) : (d.incChanged[t] === 1));
          if (hit) {
            STATE.tPos = t + 1;
            document.getElementById("time-slider").value = STATE.tPos;
            renderAll();
            return;
          }
        }
      } else {
        const curEp = currentEpoch();
        let nextEp = null;
        for (const b of META.branches) {
          if (kind === "prom" && !BRANCH_INFO[b].isMF) continue;
          const d = getDerivedRun(task, STATE.seed, b);
          for (let t = 0; t < d.T; t++) {
            const ep = d.run.events.ce[t];
            if (ep <= curEp) continue;
            const hit = kind === "prom"
              ? (d.run.events.f[t] === 1)
              : (kind === "surr" ? (d.run.events.sp[t] >= 0) : (d.incChanged[t] === 1));
            if (hit && (nextEp === null || ep < nextEp)) { nextEp = ep; break; }
          }
        }
        if (nextEp !== null) {
          syncSliderToEpoch(nextEp);
          renderAll();
        }
      }
    }

    function wireEvents() {
      document.querySelectorAll(".view-btn").forEach((b) => {
        b.addEventListener("click", () => switchView(b.getAttribute("data-view")));
      });
      document.querySelectorAll(".proj-btn").forEach((b) => {
        b.addEventListener("click", () => {
          STATE.proj = b.getAttribute("data-proj");
          STATE.zoom = { scale: 1, ox: 0, oy: 0, dragging: false, lx: 0, ly: 0 };
          document.querySelectorAll(".proj-btn").forEach((x) => x.classList.toggle("active", x === b));
          renderAll();
        });
      });

      document.getElementById("btn-seed-prev").addEventListener("click", () => {
        const i = META.seeds.indexOf(STATE.seed);
        selectSeed(META.seeds[(i - 1 + META.seeds.length) % META.seeds.length]);
      });
      document.getElementById("btn-seed-next").addEventListener("click", () => {
        const i = META.seeds.indexOf(STATE.seed);
        selectSeed(META.seeds[(i + 1) % META.seeds.length]);
      });

      document.getElementById("btn-play").addEventListener("click", () => {
        if (STATE.playing) stopPlay(); else startPlay();
      });
      document.getElementById("btn-reset").addEventListener("click", () => {
        stopPlay(); STATE.tPos = 0; document.getElementById("time-slider").value = 0; renderAll();
      });
      document.getElementById("btn-prev").addEventListener("click", () => {
        stopPlay();
        if (STATE.tPos > 0) { STATE.tPos -= 1; document.getElementById("time-slider").value = STATE.tPos; renderAll(); }
      });
      document.getElementById("btn-next").addEventListener("click", () => {
        stopPlay();
        const mx = Number(document.getElementById("time-slider").max);
        if (STATE.tPos < mx) { STATE.tPos += 1; document.getElementById("time-slider").value = STATE.tPos; renderAll(); }
      });
      document.getElementById("btn-jump-surr").addEventListener("click", () => jumpToNextEvent("surr"));
      document.getElementById("btn-jump-prom").addEventListener("click", () => jumpToNextEvent("prom"));
      document.getElementById("btn-jump-inc").addEventListener("click", () => jumpToNextEvent("inc"));

      document.getElementById("speed-sel").addEventListener("change", (e) => {
        STATE.speedMs = Number(e.target.value);
        if (STATE.playing) startPlay();
      });

      document.getElementById("time-slider").addEventListener("input", (e) => {
        stopPlay();
        STATE.tPos = Number(e.target.value);
        renderAll();
      });

      // Layer checkboxes
      const chkMap = [
        ["chk-bg", "bg"], ["chk-heat", "heat"], ["chk-surr", "surr"], ["chk-low", "low"],
        ["chk-pop", "pop"], ["chk-high", "high"], ["chk-trail", "trail"], ["chk-arrows", "arrows"]
      ];
      for (const [id, key] of chkMap) {
        document.getElementById(id).addEventListener("change", (e) => {
          STATE.layers[key] = e.target.checked;
          renderAll();
        });
      }

      // Click/drag on Convergence chart to scrub epochs
      const convC = document.getElementById("conv-canvas");
      let scrubbing = false;
      function scrubFromEvent(e) {
        const task = CACHE.tasks[STATE.taskId];
        if (!task) return;
        const rect = convC.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const frac = Math.max(0, Math.min(1, (x - 54) / Math.max(1, rect.width - 70)));
        syncSliderToEpoch(Math.round(frac * task.budget_cap));
        renderAll();
      }
      convC.addEventListener("mousedown", (e) => { stopPlay(); scrubbing = true; scrubFromEvent(e); });
      window.addEventListener("mousemove", (e) => { if (scrubbing) scrubFromEvent(e); });
      window.addEventListener("mouseup", () => { scrubbing = false; });

      // Big Inspector canvas: zoom, pan, hover tooltip
      const bigC = document.getElementById("big-canvas");
      const tip = document.getElementById("hover-tip");
      document.getElementById("btn-zoom-in").addEventListener("click", () => { STATE.zoom.scale = Math.min(8, STATE.zoom.scale * 1.35); renderAll(); });
      document.getElementById("btn-zoom-out").addEventListener("click", () => { STATE.zoom.scale = Math.max(1, STATE.zoom.scale / 1.35); if (STATE.zoom.scale === 1) { STATE.zoom.ox = 0; STATE.zoom.oy = 0; } renderAll(); });
      document.getElementById("btn-zoom-reset").addEventListener("click", () => { STATE.zoom = { scale: 1, ox: 0, oy: 0, dragging: false, lx: 0, ly: 0 }; renderAll(); });

      bigC.addEventListener("wheel", (e) => {
        e.preventDefault();
        const fac = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        STATE.zoom.scale = Math.max(1, Math.min(8, STATE.zoom.scale * fac));
        if (STATE.zoom.scale === 1) { STATE.zoom.ox = 0; STATE.zoom.oy = 0; }
        renderAll();
      }, { passive: false });

      bigC.addEventListener("mousedown", (e) => {
        STATE.zoom.dragging = true; STATE.zoom.lx = e.clientX; STATE.zoom.ly = e.clientY;
      });
      window.addEventListener("mouseup", () => { STATE.zoom.dragging = false; });
      bigC.addEventListener("mousemove", (e) => {
        const rect = bigC.getBoundingClientRect();
        if (STATE.zoom.dragging) {
          STATE.zoom.ox += e.clientX - STATE.zoom.lx;
          STATE.zoom.oy += e.clientY - STATE.zoom.ly;
          STATE.zoom.lx = e.clientX; STATE.zoom.ly = e.clientY;
          renderAll();
          return;
        }
        const mx = e.clientX - rect.left, my = e.clientY - rect.top;
        let best = null, bestD = 14;
        for (let k = LAST_BIG_HITS.length - 1; k >= 0; k--) {
          const hp = LAST_BIG_HITS[k];
          const dist = Math.hypot(hp.px - mx, hp.py - my);
          if (dist < bestD) { bestD = dist; best = hp; }
        }
        if (!best) { tip.style.display = "none"; return; }
        const task = CACHE.tasks[STATE.taskId];
        const sa = getSpaceArrays(task);
        const vh = sa.vh[best.idx] / 100000;
        const vl = sa.vl[best.idx] / 100000;
        let extra = "";
        if (sa.isNb201) {
          const ops = decodeNb201Ops(CACHE.sharedNb201.ops5[best.idx]);
          extra = `<div class="mono" style="margin-top:4px;color:#93c5fd;">${ops.map((o, i) => `${NB201_EDGES[i]}:${NB201_OP_SHORT[o]}`).join(" · ")}</div>`;
        } else {
          const s9 = decodeNb101S9(task.space.s9[best.idx]);
          extra = `<div class="mono" style="margin-top:4px;color:#93c5fd;">live=${s9[0]} edges=${s9[1]} depth=${s9[2]} skip=${s9[3]} c3=${s9[6]} c1=${s9[7]} pool=${s9[8]}</div>`;
        }
        tip.innerHTML = `
          <div style="font-weight:800;color:#facc15;">${best.role}</div>
          <div class="mono">arch_idx: <b>${sa.isNb201 ? best.idx : task.space.gid[best.idx]}</b></div>
          <div class="mono">Val Low (${task.e_low}e): <b style="color:#7dd3fc;">${vl.toFixed(5)}</b></div>
          <div class="mono">Val High (${task.e_high}e): <b style="color:#6ee7b7;">${vh.toFixed(5)}</b></div>
          ${extra}
        `;
        tip.style.display = "block";
        tip.style.left = Math.min(rect.width - 280, mx + 14) + "px";
        tip.style.top = Math.max(8, my - 12) + "px";
      });
      bigC.addEventListener("mouseleave", () => { tip.style.display = "none"; });

      // Keyboard shortcuts
      window.addEventListener("keydown", (e) => {
        if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
        if (e.code === "Space") { e.preventDefault(); if (STATE.playing) stopPlay(); else startPlay(); }
        else if (e.code === "ArrowRight") { e.preventDefault(); document.getElementById("btn-next").click(); }
        else if (e.code === "ArrowLeft") { e.preventDefault(); document.getElementById("btn-prev").click(); }
      });

      window.addEventListener("resize", () => renderAll());
    }

    async function boot() {
      buildGrid7Skeleton();
      wireEvents();
      await selectEnv(META.tasks[0]);
    }

    boot().catch((err) => {
      document.getElementById("loading-msg").textContent = "Lỗi khởi tạo: " + err.message;
      console.error(err);
    });
  })();
  </script>
</body>
</html>
"""


def _gzip_b64(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    gz = gzip.compress(raw, compresslevel=9)
    return base64.b64encode(gz).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive HTML from extracted MF traces.")
    parser.add_argument(
        "--in",
        dest="in_path",
        type=str,
        default=str(ROOT / "v5_runs" / "mf_v5_1_replay_20seeds.json.gz"),
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        type=str,
        default=str(ROOT / "docs" / "htmls" / "v5_1_mf_convergence_replay_20seeds.html"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(str(in_path), "rb") as f:
        bundle = json.loads(f.read().decode("utf-8"))

    meta_json = json.dumps(bundle["meta"], separators=(",", ":"))
    b64_shared = _gzip_b64(bundle["shared_nb201"])
    b64_tasks: Dict[str, str] = {}
    for tid, tdata in bundle["tasks"].items():
        b64_tasks[tid] = _gzip_b64(tdata)
        print(f"  Chunk {tid:22s}: {len(b64_tasks[tid]) / 1e6:.2f} MB (base64 gzip)")

    html = (
        HTML_TEMPLATE.replace("__META_JSON__", meta_json)
        .replace("__B64_SHARED_NB201__", b64_shared)
        .replace("__B64_TASKS_JSON__", json.dumps(b64_tasks, separators=(",", ":")))
    )
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Built interactive HTML: {out_path}\n"
        f"  Size : {out_path.stat().st_size / 1e6:.2f} MB\n"
        f"  Time : {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
