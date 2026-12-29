"""Build Vietnamese Markdown report, PNG plots, and interactive HTML dashboard for V1 -> V5 Benchmark."""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_v1_v5.src.unified_stats import NA_NO_SURROGATE

TASK_TITLES = {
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


def _fmt_f(val: Optional[float], digits: int = 5) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return ("%." + str(digits) + "f") % float(val)


def _fmt_delta(val: Optional[float], digits: int = 5) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return ("%+." + str(digits) + "f") % float(val)


def _fmt_p(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    v = float(val)
    if v < 1e-4:
        return "%.2e" % v
    return "%.4f" % v


def _fmt_trials(trials: Optional[Sequence[float]], obs_vals: Optional[Sequence[float]] = None) -> str:
    if not trials:
        return "[]"
    obs_set = [round(float(x), 6) for x in (obs_vals or [])]
    parts = []
    for t in trials:
        rt = round(float(t), 6)
        s = "%.5f" % float(t)
        if rt in obs_set:
            s = "**%s★**" % s
        parts.append(s)
    return "[" + ", ".join(parts) + "]"


def _md_escape_code(text: str) -> str:
    """Escape pipe characters so NB201 genome strings never split Markdown table cells."""
    return str(text).replace("|", "\\|")


def _fmt_speedup(sp: Optional[Dict[str, Any]]) -> str:
    if not sp:
        return "N/A"
    val = sp.get("speedup_median")
    hr = sp.get("hit_rate_algo", 0.0) * 100.0
    st = sp.get("median_status", "")
    if val is None:
        return "censored (Hit %.0f%%)" % hr
    prefix = "≥ " if "lower_bound" in st else ""
    return "%s%.2f× (Hit %.0f%%)" % (prefix, float(val), hr)


def _build_plots(multi: Dict[str, Any], plots_dir: Path) -> Dict[str, Path]:
    """Generate publication-quality PNG plots (anytime curves + final val bar comparison)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    branches = multi["branches"]
    disp = multi.get("branch_display_names", {})
    results = multi["results"]
    tasks = list(results.keys())
    saved: Dict[str, Path] = {}

    # Plot 1: Anytime Confirmed-High Curves (Equal-Epoch) across 3 tasks
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.8 * len(tasks), 4.6), dpi=150)
    if len(tasks) == 1:
        axes = [axes]
    for ax, tid in zip(axes, tasks):
        bsum = results[tid]["branch_summaries"]
        for b in branches:
            grid = bsum[b].get("curve_epochs_grid")
            curve = bsum[b].get("curve_confirmed_high_mean")
            if grid and curve:
                # Start plotting from first non-zero point so y-axis focuses on informative region
                nz = [i for i, y in enumerate(curve) if y > 0]
                if nz:
                    ax.plot(
                        [grid[i] for i in nz],
                        [curve[i] for i in nz],
                        label=disp.get(b, b),
                        color=BRANCH_COLORS.get(b, "#333333"),
                        linewidth=2.4 if b == "v5_struct_low" else 1.6,
                        linestyle="-" if b in ("v5_struct_low", "v3_d1", "vanilla") else "--",
                    )
        ax.set_title(TASK_TITLES.get(tid, tid), fontsize=10, fontweight="bold")
        ax.set_xlabel("Ngân sách tích lũy (Epochs)")
        ax.set_ylabel("Confirmed-High Val True (Mean)")
        ax.grid(True, alpha=0.28)
    axes[-1].legend(loc="lower right", fontsize=8, framealpha=0.92)
    fig.suptitle(
        "Đường cong Anytime V1 → V5 (Equal-Epoch, n = %d seeds)" % int(multi["n_seeds"]),
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = plots_dir / "v1_v5_anytime_epochs.png"
    fig.savefig(str(p1))
    plt.close(fig)
    saved["anytime_epochs"] = p1

    # Plot 2: Final True Val & Regret progression V1 -> V5
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.8 * len(tasks), 4.5), dpi=150)
    if len(tasks) == 1:
        axes = [axes]
    for ax, tid in zip(axes, tasks):
        bsum = results[tid]["branch_summaries"]
        means = [bsum[b]["final_true_val_mean"] for b in branches]
        sds = [bsum[b]["final_true_val_sd"] for b in branches]
        x = np.arange(len(branches))
        colors = [BRANCH_COLORS.get(b, "#333333") for b in branches]
        bars = ax.bar(x, means, yerr=sds, capsize=3, color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.6)
        lo = min(means) - max(0.005, 1.8 * max(sds))
        hi = min(1.0, results[tid]["global_max_val_true"] + 0.002)
        ax.set_ylim(max(0.0, lo), hi)
        ax.axhline(results[tid]["global_max_val_true"], color="#111827", linestyle=":", linewidth=1.2, label="Global Max")
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace("_", "\n") for b in branches], fontsize=8)
        ax.set_title(TASK_TITLES.get(tid, tid), fontsize=10, fontweight="bold")
        ax.set_ylabel("Final True Val (Mean ± SD)")
        ax.grid(True, axis="y", alpha=0.28)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2.0, m, "%.4f" % m, ha="center", va="bottom", fontsize=7.5)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(
        "So sánh Chất lượng Cuối cùng V1 → V5 (n = %d seeds)" % int(multi["n_seeds"]),
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = plots_dir / "v1_v5_final_comparison.png"
    fig.savefig(str(p2))
    plt.close(fig)
    saved["final_comparison"] = p2

    # Plot 3: Equal Simulated Wall-Clock Time Anytime Curves
    if all(results[tid].get("has_wall_clock") for tid in tasks):
        fig, axes = plt.subplots(1, len(tasks), figsize=(5.8 * len(tasks), 4.6), dpi=150)
        if len(tasks) == 1:
            axes = [axes]
        for ax, tid in zip(axes, tasks):
            bsum = results[tid]["branch_summaries"]
            for b in branches:
                grid = bsum[b].get("curve_time_grid")
                curve = bsum[b].get("curve_time_confirmed_mean")
                if grid and curve:
                    nz = [i for i, y in enumerate(curve) if y > 0]
                    if nz:
                        ax.plot(
                            [grid[i] / 3600.0 for i in nz],
                            [curve[i] for i in nz],
                            label=disp.get(b, b),
                            color=BRANCH_COLORS.get(b, "#333333"),
                            linewidth=2.4 if b == "v5_struct_low" else 1.6,
                            linestyle="-" if b in ("v5_struct_low", "v3_d1", "vanilla") else "--",
                        )
            ax.set_title(TASK_TITLES.get(tid, tid), fontsize=10, fontweight="bold")
            ax.set_xlabel("Thời gian GPU mô phỏng (Giờ)")
            ax.set_ylabel("Confirmed-High Val True (Mean)")
            ax.grid(True, alpha=0.28)
        axes[-1].legend(loc="lower right", fontsize=8, framealpha=0.92)
        fig.suptitle(
            "Đường cong Anytime V1 → V5 (Equal Simulated Wall-Clock Time, n = %d seeds)" % int(multi["n_seeds"]),
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p3 = plots_dir / "v1_v5_anytime_time.png"
        fig.savefig(str(p3))
        plt.close(fig)
        saved["anytime_time"] = p3

    return saved


def build_markdown_report(
    single: Dict[str, Any],
    multi: Dict[str, Any],
    audit: Dict[str, Any],
    out_md_path: Path,
) -> str:
    """Render complete Vietnamese Markdown report with metric glossary and all required tables."""
    is_dry = bool(multi.get("is_dry_run"))
    disp = multi.get("branch_display_names", {})
    branches = multi["branches"]
    n_seeds = int(multi["n_seeds"])
    lines: List[str] = []

    title = (
        "# BÁO CÁO NHÁP CỔNG 1 (DRY-RUN 2 SEEDS) — BENCHMARK THỐNG NHẤT V1 → V5"
        if is_dry
        else "# BÁO CÁO TỔNG HỢP THỰC NGHIỆM ĐỐI CHỨNG THỐNG NHẤT V1 → V5 (302 SEEDS)"
    )
    lines.append(title)
    lines.append("")
    lines.append(
        "> **Khung công bằng thống nhất:** `pop_size = 10` (Aging FIFO), `n_init = 10` (chung `init_common` trên mọi nhánh), "
        "`tournament_size = 3`, `mutation_rate = 0,05`, CRN tất định theo `sha256`, ngân sách `76 × E_high` "
        "(`NB201: 15.200e`; `NB101: 8.208e`) + cắt trục **Equal Simulated Wall-Clock Time**. "
        "`test_accuracy` tuyệt đối **report-only**."
    )
    lines.append(
        "> **Trạng thái kiểm toán độc lập:** `%s` (`%d` runs, `0` vượt ngân sách = `%d`, `0` lệch `init_hashes` = `%d`, "
        "Bit-exact replay = `%s`, Khóa Preregistration V5 = `%s` `%d/21` file)."
        % (
            audit["status"],
            audit["total_runs_audited"],
            audit["budget_violations"],
            audit["init_hash_mismatches"],
            audit["all_replays_bit_exact"],
            audit["v5_preregistration_lock"]["status"],
            audit["v5_preregistration_lock"]["checked_files"],
        )
    )
    lines.append("")

    # 1. Metric Glossary (REQUIRED)
    lines.append("## 1. Bảng Chú thích Giải thích Đầy đủ Mọi Độ đo")
    lines.append("")
    lines.append("| Độ đo | Dùng để đo cái gì? | Thể hiện điều gì? |")
    lines.append("|---|---|---|")
    for item in multi["metric_glossary"]:
        lines.append("| %s | %s | %s |" % (item["metric"], item["measures"], item["meaning"]))
    lines.append("")

    # 2. External Part (1 independent seed, NB201 CIFAR-100 & ImageNet16-120)
    lines.append("## 2. Phần \"Bề ngoài\" — 1 Seed Độc lập (`seed_external = %d`, NB201)" % int(single["seed_external"]))
    lines.append("")
    lines.append(
        "*Ghi chú:* Trong cột `Val Trials (200e)`, giá trị đánh dấu **in đậm có dấu `★`** là trial mà thuật toán thực tế quan sát được (`val_obs`). "
        "Cột `Cross-Dataset ori-test` gắn hậu kiểm report-only để kiểm tra độ tổng quát sang cả `CIFAR-10`, `CIFAR-100` và `ImageNet16-120`."
    )
    lines.append("")

    for tid, block in single["external"].items():
        lines.append("### 2.%d. %s (Global Max = `%s`, `n_archs = %d`)" % (
            1 if "cifar100" in tid else 2,
            TASK_TITLES.get(tid, tid),
            _fmt_f(block["global_max_val_true"], 5),
            block["n_archs"],
        ))
        lines.append("")
        lines.append(
            "| Nhánh | `idx` & Mã Genome thắng cuộc | `val_obs` | `val_trials_200e` (`n`, `sd`) | `val_true` (Mean) | "
            "`test ori` / `x-test` | Cross-Dataset `ori-test` (C10 / C100 / IN16) | Regret & Rank (Top%) | "
            "Tìm thấy tại (`cum_epochs`, `step`, `high#`) | Tài nguyên (`epochs`, `U_L/U_H`, `CPU s`, `GPU h`) |"
        )
        lines.append("|---|---|---:|---|---:|---|---|---|---|---|")
        for b in branches:
            r = block["rows_by_branch"][b]
            trials_str = "%s (`n=%d`, `sd=%s`)" % (
                _fmt_trials(r["val_trials_high"], r["observed_high_vals"]),
                r["n_trials_high"],
                _fmt_f(r["trial_sd_high"], 5),
            )
            cross_str = "%s / %s / %s" % (
                _fmt_f(r.get("cross_cifar10_ori_test"), 4),
                _fmt_f(r.get("cross_cifar100_ori_test"), 4),
                _fmt_f(r.get("cross_imagenet16_120_ori_test"), 4),
            )
            found_str = "`%se` (step `%s`, high `#%s`)" % (
                r["found_at_cum_epochs"],
                r["found_at_eval_step"],
                r["found_at_high_idx"],
            )
            res_str = "`%de` · `U=%d/%d` · `CPU %.2fs` · `GPU %.2fh`" % (
                int(r["budget_epochs_used"]),
                r["unique_low"],
                r["unique_high"],
                r["cpu_search_sec"],
                r["gpu_sim_hours"],
            )
            lines.append(
                "| **%s** | `#%d` `%s` | %s | %s | **%s** | %s / %s | %s | `%s` (`#%d`, Top `%.3f%%`) | %s | %s |"
                % (
                    disp.get(b, b),
                    r["selected_idx"],
                    _md_escape_code(r["selected_hash"]),
                    _fmt_f(r["final_obs_val"], 5),
                    trials_str,
                    _fmt_f(r["final_true_val"], 5),
                    _fmt_f(r["test_ori_true"], 5),
                    _fmt_f(r["test_x_true"], 5),
                    cross_str,
                    _fmt_f(r["regret"], 5),
                    r["rank"],
                    r["top_pct"],
                    found_str,
                    res_str,
                )
            )
        lines.append("")

    # 3. Internal Part — 1 Independent Seed (all 3 tasks)
    lines.append(
        "## 3. Phần \"Bên trong\" — 1 Seed Độc lập Riêng (`seed_internal_single = %d`, 3 Bài toán)"
        % int(single["seed_internal_single"])
    )
    lines.append("")
    for idx_t, (tid, block) in enumerate(single["internal_single"].items(), start=1):
        lines.append("### 3.%d. %s" % (idx_t, TASK_TITLES.get(tid, tid)))
        lines.append("")
        lines.append(
            "| Nhánh | `val_obs` | `val_trials_high` (`n`) | `val_true` | Winner's Curse | `test_ori` (Report) | "
            "Regret (Top%) | `AUAC` / `Conf-AUAC` | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | "
            "`Found @ ep` | `CPU s` / `GPU h` |"
        )
        lines.append("|---|---:|---|---:|---:|---:|---|---|---|---|---:|---|")
        for b in branches:
            r = block["rows_by_branch"][b]
            lines.append(
                "| **%s** | %s | %s (`n=%d`) | **%s** | %s | %s | `%s` (Top `%.3f%%`) | %s / %s | `%d/%d` (`%.1f%%`) | %s | `%s` | `%.2fs` / `%.2fh` |"
                % (
                    disp.get(b, b),
                    _fmt_f(r["final_obs_val"], 5),
                    _fmt_trials(r["val_trials_high"], r["observed_high_vals"]),
                    r["n_trials_high"],
                    _fmt_f(r["final_true_val"], 5),
                    _fmt_delta(r["winners_curse_gap"], 5),
                    _fmt_f(r["test_ori_true"], 5),
                    _fmt_f(r["regret"], 5),
                    r["top_pct"],
                    _fmt_f(r["auac"], 5),
                    _fmt_f(r["confirmed_high_auac"], 5),
                    r["unique_low"],
                    r["unique_high"],
                    100.0 * r["duplicate_rate"],
                    r["online_pool_spearman_label"],
                    r["found_at_cum_epochs"],
                    r["cpu_search_sec"],
                    r["gpu_sim_hours"],
                )
            )
        lines.append("")

    # 4. Internal Part — Multi-Seed Statistical Analysis (300 seeds or dry-run 2 seeds)
    lines.append("## 4. Phần \"Bên trong\" — Thống kê Ghép cặp (`n = %d` Seeds, 3 Bài toán)" % n_seeds)
    lines.append("")
    for idx_t, (tid, tsum) in enumerate(multi["results"].items(), start=1):
        lines.append("### 4.%d. %s" % (idx_t, TASK_TITLES.get(tid, tid)))
        lines.append("")
        lines.append(
            "- **Global Max `val_true`:** `%s` (`n_archs = %d`) | **Ngân sách Epoch:** `%de` | "
            "**Cắt Equal-Time (`median V3/D1`):** `%.1fs` (`%.2fh`) | **Tham chiếu `median Vanilla`:** `%.1fs` (`%.2fh`)"
            % (
                _fmt_f(tsum["global_max_val_true"], 5),
                tsum["n_archs"],
                tsum["budget_epochs_cap"],
                tsum["budget_time_cap_d1"] or 0.0,
                (tsum["budget_time_cap_d1"] or 0.0) / 3600.0,
                tsum["budget_time_cap_vanilla"] or 0.0,
                (tsum["budget_time_cap_vanilla"] or 0.0) / 3600.0,
            )
        )
        lines.append("")
        lines.append("#### A. Bảng Tổng hợp 6 Nhánh")
        lines.append("")
        lines.append(
            "| Nhánh | `val_true` (Mean ± SD) | `val_true` Equal-Time | Winner's Curse | `test_ori` (Report) | "
            "Regret (Top% Med) | `Conf-AUAC` (Ep / Time) | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | "
            "Speedup vs V3 (`tau_med` / `tau_q25`) | `CPU s` / `GPU h` |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        bsum = tsum["branch_summaries"]
        sp_med = tsum["speedups_vs_d1_epochs"].get("tau_med", {})
        sp_q25 = tsum["speedups_vs_d1_epochs"].get("tau_q25", {})
        for b in branches:
            s = bsum[b]
            lines.append(
                "| **%s** | **%s** ± %s | %s | %s | %s | `%s` (Top `%.3f%%`) | %s / %s | `%.1f / %.1f` (`%.1f%%`) | %s | %s / %s | `%.2fs` / `%.2fh` |"
                % (
                    disp.get(b, b),
                    _fmt_f(s["final_true_val_mean"], 5),
                    _fmt_f(s["final_true_val_sd"], 5),
                    _fmt_f(s["final_true_val_time_mean"], 5),
                    _fmt_delta(s["winners_curse_gap_mean"], 5),
                    _fmt_f(s["report_only_test_ori_mean"], 5),
                    _fmt_f(s["regret_mean"], 5),
                    s["top_pct_median"],
                    _fmt_f(s["confirmed_high_auac_mean"], 5),
                    _fmt_f(s["confirmed_high_auac_time_mean"], 5),
                    s["unique_low_mean"],
                    s["unique_high_mean"],
                    100.0 * s["duplicate_rate_mean"],
                    s["online_pool_spearman_label"],
                    _fmt_speedup(sp_med.get(b)),
                    _fmt_speedup(sp_q25.get(b)),
                    s["cpu_search_sec_mean"],
                    s["gpu_sim_hours_mean"],
                )
            )
        lines.append("")

        # Family 1 & Family 2 paired statistical contrasts
        for fam_title, fam_key in (
            ("B. Kiểm định Ghép cặp — Họ 1: So với `Vanilla` (`m = 5`, Holm-Bonferroni)", "family_1_vs_vanilla"),
            ("C. Kiểm định Ghép cặp — Họ 2: Bước nhảy `V3 → V4 → V5` (`m = 3`, Holm-Bonferroni)", "family_2_progression"),
        ):
            lines.append("#### %s" % fam_title)
            lines.append("")
            lines.append(
                "| Cặp so sánh (`A - B`) | Trục Equal-Epoch: `Δ Mean` [95% CI] | `Wilcoxon p` | **`Holm p`** | W/T/L | "
                "Trục Equal-Time: `Δ Mean` [95% CI] | **`Holm p` (Time)** | `Δ Test ori` (Report) |"
            )
            lines.append("|---|---|---|---|---|---|---|---|")
            ep_list = tsum[fam_key]["equal_epoch"]
            tm_map = {c["contrast"]: c for c in (tsum[fam_key].get("equal_time_d1") or [])}
            te_map = {c["contrast"]: c for c in (tsum[fam_key].get("report_only_test_ori") or [])}
            for c in ep_list:
                cname = c["contrast"]
                ct = tm_map.get(cname)
                cte = te_map.get(cname)
                tm_str = (
                    "%s [%s, %s]" % (_fmt_delta(ct["mean_diff"], 5), _fmt_delta(ct["ci95"][0], 5), _fmt_delta(ct["ci95"][1], 5))
                    if ct
                    else "N/A"
                )
                lines.append(
                    "| `%s` | **%s** [%s, %s] | %s | **%s** | %d/%d/%d | %s | **%s** | %s |"
                    % (
                        cname,
                        _fmt_delta(c["mean_diff"], 5),
                        _fmt_delta(c["ci95"][0], 5),
                        _fmt_delta(c["ci95"][1], 5),
                        _fmt_p(c["wilcoxon_p"]),
                        _fmt_p(c["holm_p"]),
                        c["wins"],
                        c["ties"],
                        c["losses"],
                        tm_str,
                        _fmt_p(ct["holm_p"]) if ct else "N/A",
                        _fmt_delta(cte["mean_diff"], 5) if cte else "N/A",
                    )
                )
            lines.append("")

    # 5. Notes on original V1 & V2 adaptations
    lines.append("## 5. Ghi chú Phương pháp & Tính Trung thực Cài đặt")
    lines.append("")
    lines.append(
        "- **Nhánh `v1_guided` (NB101 & NB201):** Bọc nguyên gốc `selfmade.nbcore.FeatureImportance` + `Guidance` và "
        "`guided_crossover` / `guided_mutation` từ `selfmade/nb101.py` & `selfmade/nb201.py` trên cùng khung công bằng (`pop=10`, `n_init=10`, `76 × E_high`). "
        "Trên NB101 giữ nguyên hành vi gốc của `selfmade/nb101.py` (không sửa mã đóng băng `selfmade/`). "
        "Online Surrogate Spearman của V1 được đo bằng mô hình RF toàn archive trên pool chẩn đoán thụ động tách RNG riêng (không ảnh hưởng quỹ đạo tìm kiếm)."
    )
    lines.append(
        "- **Nhánh `v2_screen` (NB101 & NB201):** Đại diện tốt nhất của V2 (`v2_screen_adapt@gini`, `screen_m=6`, `adaptive=True`). "
        "NB101 dùng trực tiếp `addons/guided_v2.py`; NB201 chạy adapter tương đương sạch trên 6 cạnh categorical (30-dim one-hot) trong `benchmark_v1_v5/` mà không đụng `addons/`."
    )
    lines.append(
        "- **Nhánh `vanilla`, `v3_d1`, `v4_verif`:** Không sử dụng surrogate, nên cột `Online Spearman (ρ)` được ghi rõ `"
        + NA_NO_SURROGATE
        + "`."
    )
    lines.append("")

    text = "\n".join(lines) + "\n"
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_md_path.with_name(out_md_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(str(tmp), str(out_md_path))
    return text


def build_html_dashboard(
    single: Dict[str, Any],
    multi: Dict[str, Any],
    audit: Dict[str, Any],
    plots: Dict[str, Path],
    out_html_path: Path,
) -> None:
    """Create a self-contained HTML dashboard with embedded PNG charts and interactive (?) metric tooltips."""
    import html as html_lib

    def _img_b64(p: Optional[Path]) -> str:
        if p is None or not p.exists():
            return ""
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")

    def _esc(val: Any) -> str:
        return html_lib.escape(str(val), quote=True)

    # Tooltip definitions keyed by short ID so every table header can attach a crisp (?) hover badge.
    tip_map: Dict[str, Dict[str, str]] = {
        "val_obs": {
            "title": "Điểm thuật toán nhìn thấy (val_obs)",
            "measures": "Điểm chính xác ở lần chạy thử của mạng được thuật toán chọn làm nhà vô địch.",
            "meaning": "Con số duy nhất thuật toán biết lúc tìm kiếm; đôi khi hơi 'ảo' nếu gặp may ở 1 lần train.",
        },
        "val_trials": {
            "title": "Điểm từng lần train thật (val_trials)",
            "measures": "Danh sách điểm của tất cả các lần train lặp lại (1–3 lần) của mạng đó trong dữ liệu gốc (dấu ★ là lần thuật toán bốc trúng).",
            "meaning": "Giúp xem mạng này chạy lại có ổn định không, hay chỉ ăn may đúng 1 lần cao vọt.",
        },
        "val_true": {
            "title": "Điểm thật trung bình (val_true)",
            "measures": "Điểm trung bình qua tất cả các lần train thật của mạng thắng cuộc.",
            "meaning": "Thước đo chất lượng thật công bằng nhất (đã gạt bỏ may rủi) — càng cao càng tốt.",
        },
        "equal_time": {
            "title": "Điểm khi cùng thời gian GPU (Equal-Time)",
            "measures": "Điểm thật đạt được khi bắt tất cả các phiên bản dừng lại ở cùng một mốc giờ chạy GPU (bằng thời gian trung vị của V3).",
            "meaning": "Đảm bảo phiên bản thắng không phải do 'ăn gian' bằng cách chọn toàn mạng nặng tốn nhiều giờ GPU hơn.",
        },
        "winners_curse": {
            "title": "Độ ảo do ăn may (Winner's Curse)",
            "measures": "Lấy điểm thuật toán tưởng là cao (val_obs) trừ đi điểm thật (val_true).",
            "meaning": "Số dương lớn nghĩa là bị nhiễu may mắn đánh lừa; càng gần 0 càng đáng tin (V4 được tạo ra để giảm độ ảo này).",
        },
        "test_ori": {
            "title": "Điểm thi thật trên tập Test (Report-Only)",
            "measures": "Độ chính xác trên tập dữ liệu kiểm thử giấu kín hoàn toàn trong suốt quá trình tìm kiếm.",
            "meaning": "Kiểm tra xem mạng tìm được có giỏi thật khi ra thực tế không, hay chỉ 'học vẹt' trên tập validation — càng cao càng tốt.",
        },
        "cross_test": {
            "title": "Thử chéo sang 3 bộ dữ liệu (Cross-Dataset)",
            "measures": "Đem đúng mạng thắng cuộc vừa tìm được sang kiểm tra điểm Test trên cả CIFAR-10, CIFAR-100 và ImageNet16-120.",
            "meaning": "Xem mạng đó có đa năng (giỏi trên nhiều bộ ảnh) hay chỉ hợp duy nhất 1 bộ dữ liệu.",
        },
        "regret": {
            "title": "Khoảng cách tới đỉnh (Regret & Top%)",
            "measures": "Mạng tìm được còn thua mạng số 1 toàn vũ trụ bao nhiêu điểm và đứng trong Top mấy % trên toàn không gian.",
            "meaning": "Càng nhỏ càng tốt (Regret = 0 nghĩa là tìm trúng mạng giỏi nhất tuyệt đối!).",
        },
        "auac": {
            "title": "Chất lượng suốt hành trình (AUAC)",
            "measures": "Điểm chất lượng trung bình xuyên suốt từ đầu đến cuối quá trình tìm kiếm (Conf-AUAC chỉ tính sau khi đã kiểm chứng ở mức epoch đầy đủ).",
            "meaning": "Thưởng cho thuật toán tìm ra mạng giỏi từ sớm chứ không chỉ ăn may ở phút cuối — càng cao càng tốt.",
        },
        "unique_dup": {
            "title": "Số mạng mới & Tỷ lệ thử trùng (U_L/U_H, Dup%)",
            "measures": "Số mạng khác nhau đã thử ở mức ngắn (U_L) / đầy đủ (U_H) và % số lần đánh giá bị lặp lại mạng cũ (Dup%).",
            "meaning": "Dup% cao (Vanilla, V1, V2) là lãng phí ngân sách vì thử lặp lại mạng cũ; Dup% = 0% (V3, V5) nghĩa là mỗi lần thử đều khám phá mạng mới.",
        },
        "spearman": {
            "title": "Độ tinh mắt của mô hình dự đoán (Spearman ρ)",
            "measures": "Độ khớp về thứ hạng (từ -1 đến +1) giữa điểm mà mô hình dự đoán nội bộ chấm so với điểm thật của các mạng ứng viên.",
            "meaning": "Càng gần +1 thì mô hình dự đoán càng giỏi chọn đúng mạng tốt để thử trước. Bản không dùng mô hình dự đoán (Vanilla, V3, V4) ghi N/A.",
        },
        "speedup": {
            "title": "Nhanh gấp mấy lần V3 (Speedup + Hit%)",
            "measures": "Tỉ số cho biết phiên bản này nhanh gấp mấy lần V3 để chạm cùng một mốc điểm mục tiêu (kèm % số lượt chạy chạm được đích).",
            "meaning": "Lớn hơn 1,0× là nhanh hơn (ví dụ 3× nghĩa là chỉ cần 1/3 ngân sách để đạt cùng chất lượng với V3).",
        },
        "found_at": {
            "title": "Tìm ra ở mốc nào (Found At)",
            "measures": "Tổng số epoch đã tiêu tốn (và bước thứ mấy) cho đến lúc thuật toán bắt gặp mạng thắng cuộc lần đầu tiên.",
            "meaning": "Càng nhỏ càng tốt — nghĩa là tìm ra lời giải tốt nhất từ rất sớm.",
        },
        "resources": {
            "title": "Tài nguyên tiêu tốn (CPU giây / GPU giờ)",
            "measures": "Tách riêng thời gian chạy code trên máy tính (CPU giây) và thời gian huấn luyện mạng trên GPU lấy từ benchmark (GPU giờ).",
            "meaning": "Cho thấy thuật toán chỉ mất vài giây CPU suy nghĩ nhưng giúp tiết kiệm hàng chục đến hàng trăm giờ GPU.",
        },
        "boot_ci": {
            "title": "Mức hơn/thua & Khoảng tin cậy 95%",
            "measures": "Chênh lệch trung bình (A − B) trên cùng bộ seed kèm khoảng dao động đáng tin cậy 95% (Bootstrap 20.000 lần).",
            "meaning": "Nếu cả hai đầu khoảng [thấp, cao] đều lớn hơn 0, A chắc chắn hơn B ổn định chứ không do ăn may vài lượt.",
        },
        "wilcoxon": {
            "title": "Kiểm định ngẫu nhiên (Wilcoxon p)",
            "measures": "Kiểm tra xác suất để sự chênh lệch lớn như thế này chỉ xảy ra do tình cờ may rủi.",
            "meaning": "p càng nhỏ càng chắc chắn (p < 0,05 là có ý nghĩa; p < 0,01 là rất vững chắc).",
        },
        "holm": {
            "title": "Mốc chốt thống kê khắt khe (Holm p)",
            "measures": "Giá trị p sau khi siết chặt tiêu chuẩn hơn vì ta so sánh nhiều cặp cùng lúc.",
            "meaning": "Cửa ải cuối cùng để chống kết luận nhầm — Holm p < 0,05 (hoặc < 0,01) mới công nhận thắng thuyết phục.",
        },
        "anytime_epochs": {
            "title": "Đường cong Anytime (theo số Epoch)",
            "measures": "Theo dõi điểm thật của mạng tốt nhất mà từng phiên bản tìm được tăng lên thế nào theo tổng số epoch đã dùng.",
            "meaning": "Đường nào vọt lên cao sớm hơn và nằm trên cùng thì phiên bản đó vừa nhanh hơn vừa giỏi hơn.",
        },
        "final_comparison": {
            "title": "So sánh Chất lượng Cuối cùng V1 → V5",
            "measures": "So sánh điểm thật cuối cùng (trung bình ± độ dao động) của 6 phiên bản, đặt cạnh đường chấm là đỉnh cao nhất có thể đạt được (Global Max).",
            "meaning": "Cột càng cao sát đường chấm và thanh sai số càng ngắn thì phiên bản đó càng giỏi và càng ổn định.",
        },
        "anytime_time": {
            "title": "Đường cong Anytime (theo giờ GPU thực tế)",
            "measures": "Giống biểu đồ trên nhưng trục ngang đổi sang số giờ chạy GPU thực tế (cắt chung tại mức thời gian của V3).",
            "meaning": "Kiểm chứng rằng phiên bản dẫn đầu thực sự tiết kiệm giờ chạy GPU chứ không chỉ đẹp số theo epoch.",
        },
        "holm_section": {
            "title": "Kiểm định Ghép cặp Holm-Bonferroni",
            "measures": "So trực tiếp trên cùng bộ seed giữa từng phiên bản với Vanilla (Họ 1) và giữa V3, V4, V5 với nhau (Họ 2).",
            "meaning": "Bằng chứng toán học chốt hạ xem sự tiến bộ qua từng phiên bản là thật sự vững chắc hay chỉ do dao động ngẫu nhiên.",
        },
    }

    def _help_btn(label: str, tip_key: str) -> str:
        t = tip_map[tip_key]
        return (
            '<button type="button" class="help-icon" aria-label="Giải thích %s" '
            'data-tip-title="%s" data-tip-measures="%s" data-tip-meaning="%s">?</button>'
            % (_esc(label), _esc(t["title"]), _esc(t["measures"]), _esc(t["meaning"]))
        )

    def _th(label: str, tip_key: Optional[str] = None) -> str:
        if not tip_key or tip_key not in tip_map:
            return "<th>%s</th>" % _esc(label)
        return '<th><span class="th-wrap">%s%s</span></th>' % (_esc(label), _help_btn(label, tip_key))

    def _heading_with_tip(tag: str, label: str, tip_key: str, extra_html: str = "", style: str = "") -> str:
        st_attr = (' style="%s"' % style) if style else ""
        return '<%s%s><span class="th-wrap">%s%s%s</span></%s>' % (
            tag,
            st_attr,
            _esc(label),
            _help_btn(label, tip_key),
            extra_html,
            tag,
        )

    def _genome_badge(idx_val: int, arch_hash: str) -> str:
        return (
            '<button type="button" class="genome-pill" aria-label="Xem mã genome #%d" '
            'data-tip-title="Mã Genome thắng cuộc (#%d)" data-tip-code="%s">#%d</button>'
            % (int(idx_val), int(idx_val), _esc(arch_hash), int(idx_val))
        )

    def _html_trials(trials: Optional[Sequence[float]], obs_vals: Optional[Sequence[float]] = None) -> str:
        if not trials:
            return "[]"
        obs_set = [round(float(x), 6) for x in (obs_vals or [])]
        parts = []
        for t in trials:
            rt = round(float(t), 6)
            s = "%.5f" % float(t)
            if rt in obs_set:
                parts.append('<b style="color:#0f766e;">%s★</b>' % s)
            else:
                parts.append(s)
        return "[" + ", ".join(parts) + "]"

    disp = multi.get("branch_display_names", {})
    branches = multi["branches"]
    n_seeds = int(multi["n_seeds"])
    is_dry = bool(multi.get("is_dry_run"))

    glossary_rows = "".join(
        "<tr><td><b>%s</b></td><td>%s</td><td>%s</td></tr>"
        % (_esc(g["metric"]), _esc(g["measures"]), _esc(g["meaning"]))
        for g in multi["metric_glossary"]
    )

    # Section: External 1-seed cards
    ext_cards = []
    for tid, block in single["external"].items():
        rows_html = []
        for b in branches:
            r = block["rows_by_branch"][b]
            hl = ' class="row-champ"' if b == "v5_struct_low" else ""
            rows_html.append(
                "<tr%s><td><b>%s</b></td><td>%s</td><td>%s</td><td>%s <span class='muted'>(n=%d, sd=%s)</span></td>"
                "<td><b>%s</b></td><td>%s / %s</td><td>%s / %s / %s</td><td>%s <span class='muted'>(#%d, Top %.3f%%)</span></td>"
                "<td>%se <span class='muted'>(step %s, high #%s)</span></td><td>%de · %d/%d · %.2fs / %.2fh</td></tr>"
                % (
                    hl,
                    _esc(disp.get(b, b)),
                    _genome_badge(r["selected_idx"], r["selected_hash"]),
                    _fmt_f(r["final_obs_val"], 5),
                    _html_trials(r["val_trials_high"], r["observed_high_vals"]),
                    r["n_trials_high"],
                    _fmt_f(r["trial_sd_high"], 5),
                    _fmt_f(r["final_true_val"], 5),
                    _fmt_f(r["test_ori_true"], 5),
                    _fmt_f(r["test_x_true"], 5),
                    _fmt_f(r.get("cross_cifar10_ori_test"), 4),
                    _fmt_f(r.get("cross_cifar100_ori_test"), 4),
                    _fmt_f(r.get("cross_imagenet16_120_ori_test"), 4),
                    _fmt_f(r["regret"], 5),
                    r["rank"],
                    r["top_pct"],
                    r["found_at_cum_epochs"],
                    r["found_at_eval_step"],
                    r["found_at_high_idx"],
                    int(r["budget_epochs_used"]),
                    r["unique_low"],
                    r["unique_high"],
                    r["cpu_search_sec"],
                    r["gpu_sim_hours"],
                )
            )
        ext_cards.append(
            """
            <div class="card">
              <h3>Bề ngoài (seed=%d) — %s <span class="muted">(Global Max = %s)</span></h3>
              <div class="tbl-scroll"><table>
                <thead><tr>%s%s%s%s%s%s%s%s%s%s</tr></thead>
                <tbody>%s</tbody>
              </table></div>
            </div>
            """
            % (
                int(single["seed_external"]),
                _esc(TASK_TITLES.get(tid, tid)),
                _fmt_f(block["global_max_val_true"], 5),
                _th("Nhánh"),
                _th("Genome (hơ #idx)"),
                _th("val_obs", "val_obs"),
                _th("val_trials_200e", "val_trials"),
                _th("val_true", "val_true"),
                _th("test ori / x-test", "test_ori"),
                _th("Cross ori-test (C10/C100/IN16)", "cross_test"),
                _th("Regret (Rank, Top%)", "regret"),
                _th("Tìm thấy tại", "found_at"),
                _th("Tài nguyên (Ep · U · CPU/GPU)", "resources"),
                "".join(rows_html),
            )
        )

    # Section: Internal 1-seed cards (all 3 tasks)
    int1_cards = []
    for tid, block in single["internal_single"].items():
        rows_html = []
        for b in branches:
            r = block["rows_by_branch"][b]
            hl = ' class="row-champ"' if b == "v5_struct_low" else ""
            rows_html.append(
                "<tr%s><td><b>%s</b></td><td>%s</td><td>%s <span class='muted'>(n=%d)</span></td><td><b>%s</b></td>"
                "<td>%s</td><td>%s</td><td>%s <span class='muted'>(Top %.3f%%)</span></td><td>%s / %s</td>"
                "<td>%d/%d <span class='muted'>(%.1f%%)</span></td><td>%s</td><td>%se</td><td>%.2fs / %.2fh</td></tr>"
                % (
                    hl,
                    _esc(disp.get(b, b)),
                    _fmt_f(r["final_obs_val"], 5),
                    _html_trials(r["val_trials_high"], r["observed_high_vals"]),
                    r["n_trials_high"],
                    _fmt_f(r["final_true_val"], 5),
                    _fmt_delta(r["winners_curse_gap"], 5),
                    _fmt_f(r["test_ori_true"], 5),
                    _fmt_f(r["regret"], 5),
                    r["top_pct"],
                    _fmt_f(r["auac"], 5),
                    _fmt_f(r["confirmed_high_auac"], 5),
                    r["unique_low"],
                    r["unique_high"],
                    100.0 * r["duplicate_rate"],
                    _esc(r["online_pool_spearman_label"]),
                    r["found_at_cum_epochs"],
                    r["cpu_search_sec"],
                    r["gpu_sim_hours"],
                )
            )
        int1_cards.append(
            """
            <div class="card">
              <h3>Bên trong 1 Seed (seed=%d) — %s</h3>
              <div class="tbl-scroll"><table>
                <thead><tr>%s%s%s%s%s%s%s%s%s%s%s%s</tr></thead>
                <tbody>%s</tbody>
              </table></div>
            </div>
            """
            % (
                int(single["seed_internal_single"]),
                _esc(TASK_TITLES.get(tid, tid)),
                _th("Nhánh"),
                _th("val_obs", "val_obs"),
                _th("val_trials_high", "val_trials"),
                _th("val_true", "val_true"),
                _th("Winner's Curse", "winners_curse"),
                _th("Test ori (Report)", "test_ori"),
                _th("Regret (Top%)", "regret"),
                _th("AUAC / Conf-AUAC", "auac"),
                _th("U_L / U_H (Dup%)", "unique_dup"),
                _th("Online Spearman (ρ)", "spearman"),
                _th("Found @ ep", "found_at"),
                _th("CPU s / GPU h", "resources"),
                "".join(rows_html),
            )
        )

    # Section: Internal 300-seed cards + Holm-Bonferroni tables
    task_cards = []
    for tid, tsum in multi["results"].items():
        bsum = tsum["branch_summaries"]
        sp_med = tsum["speedups_vs_d1_epochs"].get("tau_med", {})
        sp_q25 = tsum["speedups_vs_d1_epochs"].get("tau_q25", {})
        rows_html = []
        for b in branches:
            s = bsum[b]
            hl = ' class="row-champ"' if b == "v5_struct_low" else ""
            rows_html.append(
                "<tr%s><td><b>%s</b></td><td><b>%s</b> ± %s</td><td>%s</td><td>%s</td><td>%s</td>"
                "<td>%s <span class='muted'>(Top %.3f%%)</span></td><td>%s / %s</td>"
                "<td>%.1f / %.1f <span class='muted'>(%.1f%%)</span></td><td>%s</td><td>%s / %s</td><td>%.2fs / %.2fh</td></tr>"
                % (
                    hl,
                    _esc(disp.get(b, b)),
                    _fmt_f(s["final_true_val_mean"], 5),
                    _fmt_f(s["final_true_val_sd"], 5),
                    _fmt_f(s["final_true_val_time_mean"], 5),
                    _fmt_delta(s["winners_curse_gap_mean"], 5),
                    _fmt_f(s["report_only_test_ori_mean"], 5),
                    _fmt_f(s["regret_mean"], 5),
                    s["top_pct_median"],
                    _fmt_f(s["confirmed_high_auac_mean"], 5),
                    _fmt_f(s["confirmed_high_auac_time_mean"], 5),
                    s["unique_low_mean"],
                    s["unique_high_mean"],
                    100.0 * s["duplicate_rate_mean"],
                    _esc(s["online_pool_spearman_label"]),
                    _esc(_fmt_speedup(sp_med.get(b))),
                    _esc(_fmt_speedup(sp_q25.get(b))),
                    s["cpu_search_sec_mean"],
                    s["gpu_sim_hours_mean"],
                )
            )

        contrast_rows = []
        for fam_label, fam_key in (
            ("Họ 1 (vs Vanilla, m=5)", "family_1_vs_vanilla"),
            ("Họ 2 (V3→V4→V5, m=3)", "family_2_progression"),
        ):
            ep_list = tsum[fam_key]["equal_epoch"]
            tm_map = {c["contrast"]: c for c in (tsum[fam_key].get("equal_time_d1") or [])}
            te_map = {c["contrast"]: c for c in (tsum[fam_key].get("report_only_test_ori") or [])}
            for c in ep_list:
                cname = c["contrast"]
                ct = tm_map.get(cname)
                cte = te_map.get(cname)
                hl_c = ' class="row-champ"' if cname.startswith("v5_struct_low") else ""
                tm_str = (
                    "%s [%s, %s]"
                    % (_fmt_delta(ct["mean_diff"], 5), _fmt_delta(ct["ci95"][0], 5), _fmt_delta(ct["ci95"][1], 5))
                    if ct
                    else "N/A"
                )
                contrast_rows.append(
                    "<tr%s><td><span class='muted'>%s</span></td><td><code>%s</code></td>"
                    "<td><b>%s</b> [%s, %s]</td><td>%s</td><td><b>%s</b></td><td>%d/%d/%d</td>"
                    "<td>%s</td><td><b>%s</b></td><td>%s</td></tr>"
                    % (
                        hl_c,
                        _esc(fam_label),
                        _esc(cname),
                        _fmt_delta(c["mean_diff"], 5),
                        _fmt_delta(c["ci95"][0], 5),
                        _fmt_delta(c["ci95"][1], 5),
                        _fmt_p(c["wilcoxon_p"]),
                        _fmt_p(c["holm_p"]),
                        c["wins"],
                        c["ties"],
                        c["losses"],
                        tm_str,
                        _fmt_p(ct["holm_p"]) if ct else "N/A",
                        _fmt_delta(cte["mean_diff"], 5) if cte else "N/A",
                    )
                )

        task_cards.append(
            """
            <div class="card">
              <h3>%s <span class="muted">(Equal-Time cắt tại median V3/D1 = %.2fh)</span></h3>
              <div class="tbl-scroll"><table>
                <thead><tr>%s%s%s%s%s%s%s%s%s%s%s</tr></thead>
                <tbody>%s</tbody>
              </table></div>
              %s
              <div class="tbl-scroll"><table>
                <thead><tr>%s%s%s%s%s%s%s%s%s</tr></thead>
                <tbody>%s</tbody>
              </table></div>
            </div>
            """
            % (
                _esc(TASK_TITLES.get(tid, tid)),
                (tsum["budget_time_cap_d1"] or 0.0) / 3600.0,
                _th("Nhánh"),
                _th("Val True (Mean ± SD)", "val_true"),
                _th("Equal-Time Val", "equal_time"),
                _th("Winner's Curse", "winners_curse"),
                _th("Test ori (Report)", "test_ori"),
                _th("Regret (Top% Med)", "regret"),
                _th("Conf-AUAC (Ep / Time)", "auac"),
                _th("U_L / U_H (Dup%)", "unique_dup"),
                _th("Online Spearman (ρ)", "spearman"),
                _th("Speedup vs V3 (med / q25)", "speedup"),
                _th("CPU s / GPU h", "resources"),
                "".join(rows_html),
                _heading_with_tip(
                    "h4",
                    "Kiểm định Ghép cặp Holm-Bonferroni (n = %d seeds)" % n_seeds,
                    "holm_section",
                    style="margin:14px 0 8px;font-size:13.5px;color:#334155;",
                ),
                _th("Họ kiểm định"),
                _th("Cặp so sánh (A − B)"),
                _th("Equal-Epoch Δ Mean [95% CI]", "boot_ci"),
                _th("Wilcoxon p", "wilcoxon"),
                _th("Holm p", "holm"),
                _th("W/T/L"),
                _th("Equal-Time Δ Mean [95% CI]", "equal_time"),
                _th("Holm p (Time)", "holm"),
                _th("Δ Test ori (Report)", "test_ori"),
                "".join(contrast_rows),
            )
        )

    img_blocks = []
    for label, key in (
        ("Đường cong Anytime (Equal-Epoch)", "anytime_epochs"),
        ("So sánh Chất lượng Cuối cùng V1 → V5", "final_comparison"),
        ("Đường cong Anytime (Equal Simulated Wall-Clock Time)", "anytime_time"),
    ):
        b64 = _img_b64(plots.get(key))
        if b64:
            img_blocks.append(
                '<div class="card">%s<img src="%s" style="width:100%%;border-radius:8px;"/></div>'
                % (_heading_with_tip("h3", label, key), b64)
            )

    html = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Unified Benchmark Dashboard V1 → V5</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
    header { background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 22px 28px; }
    header h1 { margin: 0 0 6px 0; font-size: 22px; }
    header p { margin: 0; opacity: 0.92; font-size: 13px; }
    .nav-link { display: inline-block; margin-top: 10px; padding: 5px 12px; border-radius: 999px; background: rgba(255,255,255,0.16); color: #fff; text-decoration: none; font-size: 12.5px; font-weight: 600; }
    .nav-link:hover { background: rgba(255,255,255,0.28); }
    .wrap { max-width: 1480px; margin: 20px auto; padding: 0 20px 56px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #10b981; color: #fff; margin: 0 8px 6px 0; }
    .hint-bar { background: #eff6ff; border: 1px solid #bfdbfe; color: #1e40af; border-radius: 10px; padding: 10px 14px; font-size: 13px; margin-bottom: 16px; }
    .card { background: #fff; border-radius: 12px; box-shadow: 0 1px 4px rgba(15,23,42,0.08); padding: 16px 18px; margin-bottom: 18px; }
    .tbl-scroll { overflow-x: auto; }
    h2 { font-size: 18px; margin: 24px 0 10px; color: #1e293b; }
    h3 { font-size: 15px; margin: 0 0 10px; color: #0f172a; }
    .muted { color: #64748b; font-weight: 400; font-size: 11.5px; }
    table { width: 100%%; border-collapse: collapse; font-size: 12.5px; }
    th, td { border-bottom: 1px solid #e2e8f0; padding: 7px 8px; text-align: left; vertical-align: top; }
    th { background: #f1f5f9; font-weight: 600; color: #334155; white-space: nowrap; }
    .row-champ { background: #ecfdf5; }
    code { font-size: 11px; background: #f1f5f9; padding: 2px 4px; border-radius: 4px; }
    .th-wrap { display: inline-flex; align-items: center; gap: 5px; }
    .help-icon {
      display: inline-flex; align-items: center; justify-content: center;
      width: 16px; height: 16px; border-radius: 50%%;
      border: 1px solid #94a3b8; background: #fff; color: #334155;
      font-size: 10.5px; font-weight: 700; line-height: 1; padding: 0;
      cursor: help; transition: all 0.15s ease;
    }
    .help-icon:hover, .help-icon:focus {
      background: #2563eb; border-color: #2563eb; color: #fff; outline: none;
      transform: scale(1.08);
    }
    .genome-pill {
      display: inline-flex; align-items: center; gap: 4px;
      padding: 2px 8px; border-radius: 6px;
      border: 1px dashed #2563eb; background: #eff6ff; color: #1d4ed8;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px; font-weight: 700; cursor: help; white-space: nowrap;
      transition: all 0.15s ease;
    }
    .genome-pill:hover, .genome-pill:focus {
      background: #2563eb; border-style: solid; color: #fff; outline: none;
    }
    #metric-tooltip {
      position: fixed; z-index: 9999; max-width: 440px; pointer-events: none;
      background: #0f172a; color: #f8fafc; border-radius: 10px;
      padding: 11px 13px; box-shadow: 0 12px 28px rgba(15,23,42,0.32);
      border: 1px solid rgba(148,163,184,0.28); font-size: 12.5px; line-height: 1.48;
      opacity: 0; transform: translateY(4px); transition: opacity 0.12s ease, transform 0.12s ease;
    }
    #metric-tooltip.visible { opacity: 1; transform: translateY(0); }
    #metric-tooltip .tt-title { font-weight: 700; color: #93c5fd; margin-bottom: 6px; font-size: 13px; }
    #metric-tooltip .tt-row { margin-bottom: 4px; }
    #metric-tooltip .tt-lbl { font-weight: 600; color: #cbd5e1; }
    #metric-tooltip .tt-code {
      display: block; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px; background: rgba(255,255,255,0.08); color: #e2e8f0;
      padding: 7px 9px; border-radius: 6px; word-break: break-all; margin-top: 4px;
    }
    details.glossary-box summary { cursor: pointer; font-weight: 600; color: #1e40af; padding: 4px 0; }
  </style>
</head>
<body>
  <header>
    <h1>Dashboard Thực nghiệm Thống nhất V1 → V5 %s</h1>
    <p>6 nhánh (Vanilla + V1..V5) · 3 bài toán (NB101 CIFAR-10, NB201 CIFAR-100 &amp; ImageNet16-120) · n = %d seeds thống kê · Audit: %s (%d runs)</p>
    <a class="nav-link" href="v1_v5_feature_trends.html">Xem phân tích Xu hướng Đặc trưng (1 Seed &amp; 300 Seeds) →</a>
  </header>
  <div class="wrap">
    <div style="margin-bottom:10px;">
      <span class="badge">AUDIT: %s</span>
      <span class="badge" style="background:#2563eb;">V5 LOCK: %s (21/21)</span>
      <span class="badge" style="background:#7c3aed;">REPLAY BIT-EXACT: %s</span>
    </div>
    <div class="hint-bar">
      <b>Mẹo xem nhanh:</b> Di chuột (hoặc bấm) vào biểu tượng <span style="display:inline-flex;align-items:center;justify-content:center;width:16px;height:16px;border-radius:50%%;border:1px solid #3b82f6;background:#fff;color:#1d4ed8;font-size:10.5px;font-weight:700;">?</span> cạnh các độ đo / biểu đồ / tiêu đề kiểm định để xem giải thích, và hơ chuột vào mã <span style="display:inline-block;padding:1px 6px;border-radius:5px;border:1px dashed #2563eb;background:#fff;color:#1d4ed8;font-family:monospace;font-size:11.5px;font-weight:700;">#index</span> để xem trọn vẹn chuỗi mã Genome thắng cuộc.
    </div>

    <h2>1. Biểu đồ Tiến trình V1 → V5</h2>
    %s

    <h2>2. Phần "Bề ngoài" — 1 Seed Độc lập (seed = %d, NB201)</h2>
    %s

    <h2>3. Phần "Bên trong" — 1 Seed Độc lập Riêng (seed = %d, 3 Bài toán)</h2>
    %s

    <h2>4. Phần "Bên trong" — Thống kê Ghép cặp n = %d Seeds</h2>
    %s

    <div class="card">
      <details class="glossary-box">
        <summary>Mở rộng toàn bộ Bảng Chú thích 14 Độ đo (dạng đầy đủ để tra cứu / in ấn)</summary>
        <div class="tbl-scroll" style="margin-top:10px;"><table>
          <thead><tr><th>Độ đo</th><th>Dùng để đo cái gì?</th><th>Thể hiện điều gì?</th></tr></thead>
          <tbody>%s</tbody>
        </table></div>
      </details>
    </div>
  </div>

  <div id="metric-tooltip" role="tooltip" aria-hidden="true">
    <div class="tt-title" id="tt-title"></div>
    <div class="tt-row" id="tt-row-measures"><span class="tt-lbl">Đo cái gì:</span> <span id="tt-measures"></span></div>
    <div class="tt-row" id="tt-row-meaning" style="margin-bottom:0;"><span class="tt-lbl">Hiểu thế nào:</span> <span id="tt-meaning"></span></div>
    <code class="tt-code" id="tt-code" style="display:none;"></code>
  </div>

  <script>
    (function() {
      var tip = document.getElementById("metric-tooltip");
      var elTitle = document.getElementById("tt-title");
      var elRowM = document.getElementById("tt-row-measures");
      var elRowMean = document.getElementById("tt-row-meaning");
      var elMeasures = document.getElementById("tt-measures");
      var elMeaning = document.getElementById("tt-meaning");
      var elCode = document.getElementById("tt-code");
      var activeBtn = null;

      function positionTip(btn) {
        var r = btn.getBoundingClientRect();
        tip.style.left = "0px";
        tip.style.top = "0px";
        var tw = tip.offsetWidth;
        var th = tip.offsetHeight;
        var pad = 10;
        var left = r.left + r.width / 2 - tw / 2;
        if (left < pad) left = pad;
        if (left + tw > window.innerWidth - pad) left = window.innerWidth - tw - pad;
        var top = r.top - th - 10;
        if (top < pad) top = r.bottom + 10;
        tip.style.left = Math.round(left) + "px";
        tip.style.top = Math.round(top) + "px";
      }

      function showTip(btn) {
        activeBtn = btn;
        elTitle.textContent = btn.getAttribute("data-tip-title") || "";
        var codeText = btn.getAttribute("data-tip-code");
        if (codeText !== null) {
          elRowM.style.display = "none";
          elRowMean.style.display = "none";
          elCode.textContent = codeText;
          elCode.style.display = "block";
        } else {
          elCode.style.display = "none";
          elRowM.style.display = "block";
          elRowMean.style.display = "block";
          elMeasures.textContent = btn.getAttribute("data-tip-measures") || "";
          elMeaning.textContent = btn.getAttribute("data-tip-meaning") || "";
        }
        tip.setAttribute("aria-hidden", "false");
        tip.classList.add("visible");
        positionTip(btn);
      }

      function hideTip() {
        activeBtn = null;
        tip.classList.remove("visible");
        tip.setAttribute("aria-hidden", "true");
      }

      function findTrigger(target) {
        return target && target.closest ? target.closest(".help-icon, .genome-pill") : null;
      }

      document.addEventListener("mouseover", function(e) {
        var btn = findTrigger(e.target);
        if (btn) showTip(btn);
      });
      document.addEventListener("mouseout", function(e) {
        var btn = findTrigger(e.target);
        if (btn && activeBtn === btn) hideTip();
      });
      document.addEventListener("focusin", function(e) {
        var btn = findTrigger(e.target);
        if (btn) showTip(btn);
      });
      document.addEventListener("focusout", function(e) {
        var btn = findTrigger(e.target);
        if (btn && activeBtn === btn) hideTip();
      });
      document.addEventListener("click", function(e) {
        var btn = findTrigger(e.target);
        if (btn) {
          if (activeBtn === btn) hideTip(); else showTip(btn);
        } else if (activeBtn) {
          hideTip();
        }
      });
      window.addEventListener("scroll", function() { if (activeBtn) positionTip(activeBtn); }, true);
      window.addEventListener("resize", function() { if (activeBtn) positionTip(activeBtn); });
    })();
  </script>
</body>
</html>
""" % (
        "(DRY-RUN CỔNG 1)" if is_dry else "(CHÍNH THỨC 302 SEEDS)",
        n_seeds,
        _esc(audit["status"]),
        audit["total_runs_audited"],
        _esc(audit["status"]),
        _esc(audit["v5_preregistration_lock"]["status"]),
        _esc(str(audit["all_replays_bit_exact"])),
        "".join(img_blocks),
        int(single["seed_external"]),
        "".join(ext_cards),
        int(single["seed_internal_single"]),
        "".join(int1_cards),
        n_seeds,
        "".join(task_cards),
        glossary_rows,
    )

    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_html_path.with_name(out_html_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    os.replace(str(tmp), str(out_html_path))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", default=str(ROOT / "benchmark_v1_v5_runs"))
    p.add_argument("--out-md", default=str(ROOT / "docs" / "V1_TO_V5_UNIFIED_BENCHMARK_REPORT.md"))
    p.add_argument("--out-html", default=str(ROOT / "docs" / "htmls" / "v1_v5_benchmark_dashboard.html"))
    p.add_argument("--plots-dir", default=None)
    args = p.parse_args()

    in_dir = Path(args.in_dir)
    with open(in_dir / "single_seed_summary.json", "r", encoding="utf-8") as f:
        single = json.load(f)
    with open(in_dir / "benchmark_300_summary.json", "r", encoding="utf-8") as f:
        multi = json.load(f)
    with open(in_dir / "audit_report.json", "r", encoding="utf-8") as f:
        audit = json.load(f)

    plots_dir = Path(args.plots_dir) if args.plots_dir else (in_dir / "plots")
    plots = _build_plots(multi, plots_dir)
    build_markdown_report(single, multi, audit, Path(args.out_md))
    build_html_dashboard(single, multi, audit, plots, Path(args.out_html))
    print("[report] Markdown:", args.out_md)
    print("[report] HTML:", args.out_html)
    print("[report] Plots:", {k: str(v) for k, v in plots.items()})


if __name__ == "__main__":
    main()
