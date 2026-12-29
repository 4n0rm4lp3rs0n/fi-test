"""Unified evaluation metrics, per-trial diagnostics, Holm-Bonferroni stats, and metric glossary.

Strictly post-search: search/surrogate modules must NEVER import this module.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from v5.src.data import DEFAULT_CACHE_DIR, EDA_NB201_CSV, GATE01_DIR, TASK_SPECS, load_report_only_test
from v5.src.stats import (
    _as_event_dict,
    _get_field,
    apply_holm_to_contrasts,
    compute_hitting_budget,
    compute_pilot_targets,
    compute_run_diagnostics,
    compute_speedup_summary,
    sample_curve_on_grid,
    summarize_paired_contrast,
)

SURROGATE_BRANCHES = ("v1_guided", "v2_screen", "v5_struct_low")
NA_NO_SURROGATE = "N/A — không dùng surrogate"

METRIC_GLOSSARY: List[Dict[str, str]] = [
    {
        "metric": "Final Observed Val (`val_obs`)",
        "measures": "Điểm chính xác mà thuật toán nhìn thấy ở lần chạy thử của mạng được chọn làm nhà vô địch.",
        "meaning": "Con số duy nhất thuật toán biết lúc tìm kiếm; đôi khi hơi 'ảo' nếu gặp may ở 1 lần train.",
    },
    {
        "metric": "Val Trials (`val_trials_high`) & Final True Val (`val_true`)",
        "measures": "Điểm của tất cả các lần train lặp lại (1–3 lần) và điểm trung bình thật của mạng thắng cuộc trong dữ liệu gốc.",
        "meaning": "Thước đo chất lượng thật công bằng nhất (đã gạt bỏ may rủi) — **càng cao càng tốt**.",
    },
    {
        "metric": "Winner's Curse Gap (`val_obs - val_true`)",
        "measures": "Độ chênh giữa điểm thuật toán tưởng là cao (`val_obs`) trừ đi điểm thật (`val_true`).",
        "meaning": "Số dương lớn nghĩa là thuật toán bị đánh lừa bởi nhiễu may mắn; **càng gần 0 càng đáng tin** (V4 giúp giảm độ ảo này).",
    },
    {
        "metric": "Test Accuracy (Report-Only: `ori-test`, `x-test`, Cross-Dataset)",
        "measures": "Điểm thi thật trên tập kiểm thử giấu kín hoàn toàn lúc tìm kiếm (kèm thử chéo sang cả 3 bộ ảnh CIFAR-10 / CIFAR-100 / ImageNet16-120 trên NB201).",
        "meaning": "Kiểm tra xem mạng tìm được có giỏi thật khi ra thực tế và có đa năng xuyên bộ dữ liệu không — **càng cao càng tốt**.",
    },
    {
        "metric": "Regret (`global_max - val_true`) & Top Percentile (`rank / N`)",
        "measures": "Mạng thắng cuộc còn thua mạng giỏi nhất toàn vũ trụ bao nhiêu điểm và đứng trong Top mấy %.",
        "meaning": "Giúp nhìn nhanh xem mạng tìm được đã sát đỉnh tuyệt đối đến đâu — **càng nhỏ càng tốt** (`Regret = 0` là trúng mạng số 1).",
    },
    {
        "metric": "Found At (`found_at_cum_epochs`, `step`, `high#`)",
        "measures": "Tổng số epoch đã tiêu tốn (và bước thứ mấy) cho đến lúc bắt gặp mạng thắng cuộc lần đầu tiên.",
        "meaning": "Đo độ nhanh nhạy khi tìm lời giải tốt nhất — **càng nhỏ nghĩa là tìm ra càng sớm**.",
    },
    {
        "metric": "AUAC & Confirmed-High AUAC",
        "measures": "Điểm chất lượng trung bình suốt cả quá trình tìm kiếm từ đầu đến cuối (bản Confirmed-High chỉ tính sau khi mạng đã được kiểm chứng ở mức epoch đầy đủ).",
        "meaning": "Thưởng cho thuật toán tìm ra mạng giỏi từ sớm chứ không chỉ ăn may ở bước cuối — **càng cao càng tốt**.",
    },
    {
        "metric": "Speedup-to-Target (`tau_med / tau_q25 / tau_99pct`) + `Hit%`",
        "measures": "Nhanh gấp mấy lần so với Baseline để chạm tới cùng một mức điểm mục tiêu (kèm `% Hit`: tỷ lệ số lượt chạy chạm được đích).",
        "meaning": "**Lớn hơn 1,0× là nhanh hơn** (ví dụ `3×` nghĩa là chỉ tốn 1/3 ngân sách để đạt cùng chất lượng).",
    },
    {
        "metric": "Unique Explored (`U_L / U_H`) & Duplicate Rate (`Dup%`)",
        "measures": "Số mạng khác nhau đã thử ở mức ngắn / đầy đủ và tỷ lệ thử lặp lại mạng cũ.",
        "meaning": "`Dup%` cao (Vanilla, V1, V2) là lãng phí ngân sách vì thử lặp lại mạng cũ; `Dup% = 0%` (V3, V5) nghĩa là mỗi lần thử đều khám phá mạng mới.",
    },
    {
        "metric": "Online Surrogate Spearman (`rho`)",
        "measures": "Độ khớp về thứ hạng (từ -1 đến +1) giữa điểm mà mô hình dự đoán nội bộ chấm cho các ứng viên so với điểm thật của chúng.",
        "meaning": "**Càng gần +1 thì mô hình dự đoán càng tinh mắt** (biết ưu tiên mạng giỏi). Các nhánh không dùng mô hình dự đoán (`Vanilla`, `V3`, `V4`) ghi `N/A — không dùng surrogate`.",
    },
    {
        "metric": "Paired Bootstrap 95% CI (`20.000` resamples)",
        "measures": "Khoảng ước lượng 95% cho mức hơn/thua trung bình (`A - B`) khi so 2 thuật toán trên đúng cùng các lượt chạy.",
        "meaning": "Nếu **cả hai đầu khoảng `[thấp, cao]` đều > 0**, A chắc chắn hơn B một cách ổn định chứ không do ăn may vài lượt.",
    },
    {
        "metric": "Wilcoxon Signed-Rank p-value",
        "measures": "Phép kiểm tra xem mức hơn/thua giữa A và B có phải chỉ do ngẫu nhiên tình cờ hay không.",
        "meaning": "**p càng nhỏ càng chắc chắn** (`p < 0,05` là có ý nghĩa; `p < 0,01` là rất vững chắc).",
    },
    {
        "metric": "Holm-Bonferroni Adjusted p (`holm_p`)",
        "measures": "Giá trị `p` sau khi siết chặt tiêu chuẩn hơn vì ta so sánh nhiều cặp cùng lúc (Họ 1: 5 cặp vs Vanilla; Họ 2: 3 cặp V3/V4/V5).",
        "meaning": "Cửa ải thống kê khắt khe cuối cùng để tránh kết luận nhầm do so quá nhiều cặp — **`holm_p < 0,05` / `< 0,01`** mới chốt thắng thuyết phục.",
    },
    {
        "metric": "Equal-Epoch vs Equal Simulated Wall-Clock Time (`CPU s` & `GPU h`)",
        "measures": "So sánh khi dừng ở cùng số epoch vs dừng ở cùng số giờ chạy GPU, đồng thời tách riêng thời gian chạy code trên máy (`CPU s`) và giờ huấn luyện (`GPU h`).",
        "meaning": "Đảm bảo thuật toán thắng thật sự tiết kiệm giờ GPU chứ không chọn toàn mạng nặng chạy lâu.",
    },
]


def load_nb201_cross_dataset_ori_test(
    nb201_csv_path: Optional[Path] = None,
) -> Dict[str, Dict[str, float]]:
    """Load report-only hp=200 ori-test accuracies for CIFAR-10, CIFAR-100, and ImageNet16-120."""
    csv_path = Path(nb201_csv_path) if nb201_csv_path is not None else EDA_NB201_CSV
    cross: Dict[str, Dict[str, float]] = {}
    target_datasets = {"cifar10", "cifar100", "ImageNet16-120"}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["hp"] != "200" or row["split"] != "ori-test":
                continue
            ds = row["dataset"]
            if ds not in target_datasets:
                continue
            arch = row["architecture"]
            cross.setdefault(arch, {})[ds] = float(row["mean_accuracy_percent"]) / 100.0
    return cross


def create_posthoc_cache() -> Dict[str, Any]:
    """Load post-hoc report-only lookup caches once for aggregation."""
    return {
        "nb201_cross_map": load_nb201_cross_dataset_ori_test(),
        "nb101_test_trials": load_nb101_test_trials_map(),
    }


def load_nb101_test_trials_map(
    cache_dir: Optional[Path] = None,
) -> Dict[str, List[float]]:
    """Load report-only 3-trial NB101 test accuracies at 108e."""
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    p = cdir / "nb101_report_only_test.npz"
    out: Dict[str, List[float]] = {}
    if not p.exists():
        return out
    with np.load(str(p), allow_pickle=False) as z:
        hashes = z["hashes"].tolist()
        trials = z["test_108_trials"]
        for h, row in zip(hashes, trials):
            out[str(h)] = [float(x) for x in row if math.isfinite(float(x))]
    return out


def _compute_rank_and_global_max(space: Any) -> Tuple[float, np.ndarray]:
    """Return global_max and sorted descending array for exact fast rank lookup."""
    vals = np.asarray(space.val_true_high, dtype=np.float64)
    gmax = float(np.max(vals))
    return gmax, vals


def compute_unified_run_diagnostics(
    run_result: Any,
    space: Any,
    budget_epochs_cap: Optional[float] = None,
    budget_time_cap: Optional[float] = None,
    budget_time_cap_vanilla: Optional[float] = None,
    global_max: Optional[float] = None,
    all_val_true_high: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute full unified per-run diagnostics including individual trials & discovery epoch."""
    base = compute_run_diagnostics(
        run_result=run_result,
        space=space,
        budget_epochs_cap=budget_epochs_cap,
        budget_time_cap=budget_time_cap,
    )
    events = [_as_event_dict(ev) for ev in _get_field(run_result, "events", [])]
    cap_ep = float(base["budget_epochs_cap"])
    branch = str(base["branch"])
    sel_hash = base["selected_hash"]

    if all_val_true_high is None:
        gmax, val_arr = _compute_rank_and_global_max(space)
    else:
        val_arr = all_val_true_high
        gmax = float(global_max) if global_max is not None else float(np.max(val_arr))

    sel_idx = int(space.hash_to_idx[sel_hash]) if sel_hash is not None else -1
    if sel_idx >= 0:
        raw_trials = space.val_trials_high[sel_idx]
        val_trials = [float(x) for x in raw_trials if math.isfinite(float(x))]
        n_trials = len(val_trials)
        trial_sd = float(np.std(val_trials, ddof=1)) if n_trials > 1 else 0.0
        true_val = float(base["final_true_val"])
        regret = float(gmax - true_val)
        rank = int(1 + np.sum(val_arr > true_val + 1e-12))
        top_pct = float(100.0 * rank / float(space.n_archs))
    else:
        val_trials = []
        n_trials = 0
        trial_sd = 0.0
        regret = float("nan")
        rank = int(space.n_archs)
        top_pct = 100.0

    # Discovery point & observed E_high values for the selected winner
    found_cum_epochs: Optional[int] = None
    found_eval_step: Optional[int] = None
    found_high_idx: Optional[int] = None
    found_cum_time: Optional[float] = None
    observed_high_vals: List[float] = []
    high_counter = 0

    for ev in events:
        if float(ev["cum_epochs"]) > cap_ep + 1e-9:
            break
        if str(ev["fidelity"]) == "high":
            high_counter += 1
            if str(ev["hash"]) == str(sel_hash):
                observed_high_vals.append(float(ev["val_obs"]))
                if found_cum_epochs is None:
                    found_cum_epochs = int(ev["cum_epochs"])
                    found_eval_step = int(ev["step"]) + 1
                    found_high_idx = int(high_counter)
                    found_cum_time = float(ev["cum_time"]) if ev.get("cum_time") is not None else None

    evals_low = int(base["evals_low"])
    evals_high = int(base["evals_high"])
    unique_low = int(base["unique_low"])
    unique_high = int(base["unique_high"])
    total_evals = evals_low + evals_high
    dup_rate = 1.0 - float(unique_low + unique_high) / float(max(1, total_evals))
    dup_rate_high = 1.0 - float(unique_high) / float(max(1, evals_high))

    gpu_sec = float(base["budget_time_used"]) if base.get("budget_time_used") is not None else 0.0
    uses_surr = branch in SURROGATE_BRANCHES
    if not uses_surr:
        base["online_pool_spearman_mean"] = None
        base["online_pool_spearman_n20"] = None
        base["online_pool_spearman_n40"] = None
        base["online_pool_spearman_n80"] = None
        base["online_pool_spearman_n150"] = None

    final_true_val_time_van: Optional[float] = None
    if budget_time_cap_vanilla is not None and budget_time_cap_vanilla > 0:
        d_van = compute_run_diagnostics(
            run_result=run_result,
            space=space,
            budget_epochs_cap=cap_ep,
            budget_time_cap=budget_time_cap_vanilla,
        )
        final_true_val_time_van = d_van["final_true_val_time"]

    base.update(
        {
            "selected_idx": sel_idx,
            "val_trials_high": val_trials,
            "n_trials_high": n_trials,
            "trial_sd_high": trial_sd,
            "observed_high_vals": observed_high_vals,
            "global_max": gmax,
            "regret": regret,
            "rank": rank,
            "n_archs": int(space.n_archs),
            "top_pct": top_pct,
            "found_at_cum_epochs": found_cum_epochs,
            "found_at_eval_step": found_eval_step,
            "found_at_high_idx": found_high_idx,
            "found_at_cum_time": found_cum_time,
            "total_evals": total_evals,
            "duplicate_rate": float(dup_rate),
            "duplicate_rate_high": float(dup_rate_high),
            "gpu_sim_sec": gpu_sec,
            "gpu_sim_hours": float(gpu_sec / 3600.0),
            "uses_surrogate": bool(uses_surr),
            "online_pool_spearman_label": (
                ("%.4f" % float(base["online_pool_spearman_mean"]))
                if (uses_surr and base["online_pool_spearman_mean"] is not None)
                else (NA_NO_SURROGATE if not uses_surr else "N/A")
            ),
            "final_true_val_time_vs_vanilla": final_true_val_time_van,
        }
    )
    return base


def attach_unified_report_only_test(
    records: List[Dict[str, Any]],
    task_id: str,
    nb201_cross_map: Optional[Dict[str, Dict[str, float]]] = None,
    nb101_test_trials: Optional[Dict[str, List[float]]] = None,
) -> List[Dict[str, Any]]:
    """Strictly post-search attachment of report-only test labels and NB201 cross-dataset ori-test."""
    test_data = load_report_only_test(task_id)
    is_nb201 = TASK_SPECS[task_id]["benchmark"] == "nb201"
    if is_nb201 and nb201_cross_map is None:
        nb201_cross_map = load_nb201_cross_dataset_ori_test()
    if (not is_nb201) and nb101_test_trials is None:
        nb101_test_trials = load_nb101_test_trials_map()

    out: List[Dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        h = item.get("selected_hash")
        if h is not None:
            t_dict = test_data.get(str(h))
            item["test_ori_true"] = t_dict.get("ori_test")
            item["test_x_true"] = t_dict.get("x_test")
            if is_nb201 and nb201_cross_map is not None:
                cmap = nb201_cross_map.get(str(h), {})
                item["cross_cifar10_ori_test"] = cmap.get("cifar10")
                item["cross_cifar100_ori_test"] = cmap.get("cifar100")
                item["cross_imagenet16_120_ori_test"] = cmap.get("ImageNet16-120")
                item["test_trials_high"] = None
            else:
                item["cross_cifar10_ori_test"] = None
                item["cross_cifar100_ori_test"] = None
                item["cross_imagenet16_120_ori_test"] = None
                item["test_trials_high"] = nb101_test_trials.get(str(h)) if nb101_test_trials else None
        else:
            item["test_ori_true"] = None
            item["test_x_true"] = None
            item["cross_cifar10_ori_test"] = None
            item["cross_cifar100_ori_test"] = None
            item["cross_imagenet16_120_ori_test"] = None
            item["test_trials_high"] = None
        out.append(item)
    return out


def summarize_single_seed_runs(
    task_id: str,
    seed: int,
    raw_runs: Sequence[Dict[str, Any]],
    branches: Sequence[str],
    space: Any,
    budget_epochs_cap: int,
    nb201_cross_map: Optional[Dict[str, Dict[str, float]]] = None,
    nb101_test_trials: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Any]:
    """Summarize all 6 branches for a single seed (used for both External & Internal 1-seed)."""
    by_branch = {str(r["branch"]): r for r in raw_runs if int(r["seed"]) == int(seed)}
    gmax, val_arr = _compute_rank_and_global_max(space)

    d1_time = by_branch.get("v3_d1", {}).get("budget_time_used")
    van_time = by_branch.get("vanilla", {}).get("budget_time_used")
    rows: List[Dict[str, Any]] = []
    for b in branches:
        rr = by_branch[b]
        d = compute_unified_run_diagnostics(
            rr,
            space=space,
            budget_epochs_cap=budget_epochs_cap,
            budget_time_cap=float(d1_time) if d1_time and float(d1_time) > 0 else None,
            budget_time_cap_vanilla=float(van_time) if van_time and float(van_time) > 0 else None,
            global_max=gmax,
            all_val_true_high=val_arr,
        )
        rows.append(d)

    rows = attach_unified_report_only_test(
        rows,
        task_id=task_id,
        nb201_cross_map=nb201_cross_map,
        nb101_test_trials=nb101_test_trials,
    )
    return {
        "task_id": task_id,
        "seed": int(seed),
        "budget_epochs_cap": int(budget_epochs_cap),
        "global_max_val_true": gmax,
        "n_archs": int(space.n_archs),
        "time_cap_d1": float(d1_time) if d1_time else None,
        "time_cap_vanilla": float(van_time) if van_time else None,
        "rows_by_branch": {r["branch"]: r for r in rows},
        "rows": rows,
    }


def summarize_unified_300(
    task_id: str,
    budget_epochs_cap: int,
    raw_runs: Sequence[Dict[str, Any]],
    seeds: Sequence[int],
    branches: Sequence[str],
    space: Any,
    locked_targets_d1: Optional[Dict[str, float]] = None,
    family_1_pairs: Optional[Sequence[Sequence[str]]] = None,
    family_2_pairs: Optional[Sequence[Sequence[str]]] = None,
    n_boot: int = 20000,
    boot_seed: int = 0,
    nb201_cross_map: Optional[Dict[str, Dict[str, float]]] = None,
    nb101_test_trials: Optional[Dict[str, List[float]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute complete paired 300-seed statistical summary and per-seed records for one task."""
    by_branch_seed: Dict[str, Dict[int, Dict[str, Any]]] = {b: {} for b in branches}
    for r in raw_runs:
        b = str(r["branch"])
        s = int(r["seed"])
        if b in by_branch_seed:
            by_branch_seed[b][s] = r

    d1_branch = "v3_d1" if "v3_d1" in by_branch_seed else branches[0]
    van_branch = "vanilla" if "vanilla" in by_branch_seed else branches[0]

    d1_times = [
        float(by_branch_seed[d1_branch][s]["budget_time_used"])
        for s in seeds
        if by_branch_seed[d1_branch][s].get("budget_time_used") is not None
        and float(by_branch_seed[d1_branch][s]["budget_time_used"]) > 0.0
    ]
    van_times = [
        float(by_branch_seed[van_branch][s]["budget_time_used"])
        for s in seeds
        if by_branch_seed[van_branch][s].get("budget_time_used") is not None
        and float(by_branch_seed[van_branch][s]["budget_time_used"]) > 0.0
    ]
    time_cap_d1 = float(np.median(d1_times)) if len(d1_times) == len(seeds) and d1_times else None
    time_cap_van = float(np.median(van_times)) if len(van_times) == len(seeds) and van_times else None

    gmax, val_arr = _compute_rank_and_global_max(space)

    diag_by_branch_seed: Dict[str, Dict[int, Dict[str, Any]]] = {b: {} for b in branches}
    all_seed_rows: List[Dict[str, Any]] = []
    for b in branches:
        for s in seeds:
            d = compute_unified_run_diagnostics(
                by_branch_seed[b][s],
                space=space,
                budget_epochs_cap=budget_epochs_cap,
                budget_time_cap=time_cap_d1,
                budget_time_cap_vanilla=time_cap_van,
                global_max=gmax,
                all_val_true_high=val_arr,
            )
            diag_by_branch_seed[b][s] = d
            all_seed_rows.append(d)

    all_seed_rows = attach_unified_report_only_test(
        all_seed_rows,
        task_id=task_id,
        nb201_cross_map=nb201_cross_map,
        nb101_test_trials=nb101_test_trials,
    )
    for row in all_seed_rows:
        diag_by_branch_seed[row["branch"]][int(row["seed"])] = row

    if locked_targets_d1 is not None:
        targets_d1 = {str(k): float(v) for k, v in locked_targets_d1.items()}
        target_d1_source = "locked_from_v5_pilot"
    else:
        targets_d1 = compute_pilot_targets([diag_by_branch_seed[d1_branch][s]["final_true_val"] for s in seeds])
        target_d1_source = "computed_from_v3_d1"

    targets_van = compute_pilot_targets([diag_by_branch_seed[van_branch][s]["final_true_val"] for s in seeds])

    grid_ep = np.linspace(0.0, float(budget_epochs_cap), 21).tolist()
    grid_time = np.linspace(0.0, float(time_cap_d1), 21).tolist() if time_cap_d1 is not None else None

    branch_summaries: Dict[str, Any] = {}
    hits_d1_ep: Dict[str, Dict[str, List[Dict[str, Any]]]] = {t: {} for t in targets_d1}
    hits_d1_time: Dict[str, Dict[str, List[Dict[str, Any]]]] = {t: {} for t in targets_d1}
    hits_van_ep: Dict[str, Dict[str, List[Dict[str, Any]]]] = {t: {} for t in targets_van}

    for b in branches:
        rows_b = [diag_by_branch_seed[b][s] for s in seeds]
        uses_surr = b in SURROGATE_BRANCHES
        finals = [r["final_true_val"] for r in rows_b]
        obs_vals = [r["final_obs_val"] for r in rows_b if r["final_obs_val"] is not None]
        wc_gaps = [r["winners_curse_gap"] for r in rows_b if r["winners_curse_gap"] is not None]
        regrets = [r["regret"] for r in rows_b]
        top_pcts = [r["top_pct"] for r in rows_b]
        auacs = [r["auac"] for r in rows_b]
        conf_auacs = [r["confirmed_high_auac"] for r in rows_b]
        u_low = [r["unique_low"] for r in rows_b]
        u_high = [r["unique_high"] for r in rows_b]
        dup_rates = [r["duplicate_rate"] for r in rows_b]
        dup_high = [r["duplicate_rate_high"] for r in rows_b]
        found_ep = [r["found_at_cum_epochs"] for r in rows_b if r["found_at_cum_epochs"] is not None]
        sp_all = [r["online_pool_spearman_mean"] for r in rows_b if r["online_pool_spearman_mean"] is not None]
        cpus = [r["cpu_search_sec"] for r in rows_b]
        cpu_surrs = [r["cpu_surrogate_sec"] for r in rows_b]
        gpu_secs = [r["gpu_sim_sec"] for r in rows_b]
        test_ori = [r["test_ori_true"] for r in rows_b if r["test_ori_true"] is not None]
        test_x = [r["test_x_true"] for r in rows_b if r["test_x_true"] is not None]
        ft_time = [r["final_true_val_time"] for r in rows_b if r["final_true_val_time"] is not None]
        ft_time_van = [
            r["final_true_val_time_vs_vanilla"]
            for r in rows_b
            if r["final_true_val_time_vs_vanilla"] is not None
        ]
        cau_time = [r["confirmed_high_auac_time"] for r in rows_b if r["confirmed_high_auac_time"] is not None]

        c_prim, c_conf, c_time = [], [], []
        for s in seeds:
            evs = by_branch_seed[b][s]["events"]
            c_prim.append(sample_curve_on_grid(evs, budget_epochs_cap, grid_ep, "epochs", False))
            c_conf.append(sample_curve_on_grid(evs, budget_epochs_cap, grid_ep, "epochs", True))
            if grid_time is not None and time_cap_d1 is not None:
                ct = sample_curve_on_grid(evs, time_cap_d1, grid_time, "time", True)
                if ct is not None:
                    c_time.append(ct)

        for tname, tval in targets_d1.items():
            hits_d1_ep[tname][b] = [
                compute_hitting_budget(
                    by_branch_seed[b][s]["events"], budget_epochs_cap, tval, axis="epochs", confirmed_high_only=True
                )
                for s in seeds
            ]
            if time_cap_d1 is not None:
                ht = [
                    compute_hitting_budget(
                        by_branch_seed[b][s]["events"], time_cap_d1, tval, axis="time", confirmed_high_only=True
                    )
                    for s in seeds
                ]
                if all(x is not None for x in ht):
                    hits_d1_time[tname][b] = ht  # type: ignore[assignment]

        for tname, tval in targets_van.items():
            hits_van_ep[tname][b] = [
                compute_hitting_budget(
                    by_branch_seed[b][s]["events"], budget_epochs_cap, tval, axis="epochs", confirmed_high_only=True
                )
                for s in seeds
            ]

        branch_summaries[b] = {
            "n": len(rows_b),
            "uses_surrogate": uses_surr,
            "final_obs_val_mean": float(np.mean(obs_vals)) if obs_vals else None,
            "final_true_val_mean": float(np.mean(finals)),
            "final_true_val_sd": float(np.std(finals, ddof=1)) if len(finals) > 1 else 0.0,
            "final_true_val_median": float(np.median(finals)),
            "winners_curse_gap_mean": float(np.mean(wc_gaps)) if wc_gaps else None,
            "regret_mean": float(np.mean(regrets)),
            "top_pct_mean": float(np.mean(top_pcts)),
            "top_pct_median": float(np.median(top_pcts)),
            "auac_mean": float(np.mean(auacs)),
            "confirmed_high_auac_mean": float(np.mean(conf_auacs)),
            "final_true_val_time_mean": float(np.mean(ft_time)) if len(ft_time) == len(rows_b) else None,
            "final_true_val_time_vs_vanilla_mean": (
                float(np.mean(ft_time_van)) if len(ft_time_van) == len(rows_b) else None
            ),
            "confirmed_high_auac_time_mean": float(np.mean(cau_time)) if len(cau_time) == len(rows_b) else None,
            "unique_low_mean": float(np.mean(u_low)),
            "unique_high_mean": float(np.mean(u_high)),
            "duplicate_rate_mean": float(np.mean(dup_rates)),
            "duplicate_rate_high_mean": float(np.mean(dup_high)),
            "found_at_cum_epochs_mean": float(np.mean(found_ep)) if found_ep else None,
            "found_at_cum_epochs_median": float(np.median(found_ep)) if found_ep else None,
            "online_pool_spearman_mean": float(np.mean(sp_all)) if (uses_surr and sp_all) else None,
            "online_pool_spearman_label": (
                ("%.4f" % float(np.mean(sp_all)))
                if (uses_surr and sp_all)
                else (NA_NO_SURROGATE if not uses_surr else "N/A")
            ),
            "cpu_search_sec_mean": float(np.mean(cpus)),
            "cpu_surrogate_sec_mean": float(np.mean(cpu_surrs)),
            "gpu_sim_sec_mean": float(np.mean(gpu_secs)),
            "gpu_sim_hours_mean": float(np.mean(gpu_secs) / 3600.0),
            "report_only_test_ori_mean": float(np.mean(test_ori)) if test_ori else None,
            "report_only_test_x_mean": float(np.mean(test_x)) if test_x else None,
            "curve_epochs_grid": grid_ep,
            "curve_primary_mean": np.mean(c_prim, axis=0).tolist() if c_prim else None,
            "curve_confirmed_high_mean": np.mean(c_conf, axis=0).tolist() if c_conf else None,
            "curve_time_grid": grid_time if len(c_time) == len(seeds) and c_time else None,
            "curve_time_confirmed_mean": (
                np.mean(c_time, axis=0).tolist() if len(c_time) == len(seeds) and c_time else None
            ),
        }

    has_time = (
        time_cap_d1 is not None
        and all(branch_summaries[b]["final_true_val_time_mean"] is not None for b in branches)
    )

    speedups_vs_d1_ep: Dict[str, Dict[str, Any]] = {t: {} for t in targets_d1}
    speedups_vs_d1_time: Dict[str, Dict[str, Any]] = {t: {} for t in targets_d1}
    speedups_vs_van_ep: Dict[str, Dict[str, Any]] = {t: {} for t in targets_van}
    for tname in targets_d1:
        for b in branches:
            speedups_vs_d1_ep[tname][b] = compute_speedup_summary(
                hits_d1_ep[tname][d1_branch], hits_d1_ep[tname][b]
            )
            if has_time and d1_branch in hits_d1_time[tname] and b in hits_d1_time[tname]:
                speedups_vs_d1_time[tname][b] = compute_speedup_summary(
                    hits_d1_time[tname][d1_branch], hits_d1_time[tname][b]
                )
    for tname in targets_van:
        for b in branches:
            speedups_vs_van_ep[tname][b] = compute_speedup_summary(
                hits_van_ep[tname][van_branch], hits_van_ep[tname][b]
            )

    def _build_family(pairs: Sequence[Sequence[str]], metric_key: str) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for pair in pairs:
            x, y = str(pair[0]), str(pair[1])
            if x in diag_by_branch_seed and y in diag_by_branch_seed:
                vx = [diag_by_branch_seed[x][s][metric_key] for s in seeds]
                vy = [diag_by_branch_seed[y][s][metric_key] for s in seeds]
                if any(v is None for v in vx) or any(v is None for v in vy):
                    continue
                c = summarize_paired_contrast(vx, vy, n_boot=n_boot, boot_seed=boot_seed)
                c["contrast"] = "%s - %s" % (x, y)
                c["lhs"] = x
                c["rhs"] = y
                items.append(c)
        return apply_holm_to_contrasts(items)

    f1_pairs = family_1_pairs or [
        ("v1_guided", "vanilla"),
        ("v2_screen", "vanilla"),
        ("v3_d1", "vanilla"),
        ("v4_verif", "vanilla"),
        ("v5_struct_low", "vanilla"),
    ]
    f2_pairs = family_2_pairs or [
        ("v5_struct_low", "v3_d1"),
        ("v5_struct_low", "v4_verif"),
        ("v4_verif", "v3_d1"),
    ]

    summary = {
        "task_id": task_id,
        "budget_epochs_cap": int(budget_epochs_cap),
        "budget_time_cap_d1": time_cap_d1,
        "budget_time_cap_vanilla": time_cap_van,
        "has_wall_clock": has_time,
        "global_max_val_true": gmax,
        "n_archs": int(space.n_archs),
        "n_seeds": len(seeds),
        "branches": list(branches),
        "targets_d1": targets_d1,
        "targets_d1_source": target_d1_source,
        "targets_vanilla": targets_van,
        "branch_summaries": branch_summaries,
        "speedups_vs_d1_epochs": speedups_vs_d1_ep,
        "speedups_vs_d1_time": speedups_vs_d1_time if has_time else None,
        "speedups_vs_vanilla_epochs": speedups_vs_van_ep,
        "family_1_vs_vanilla": {
            "equal_epoch": _build_family(f1_pairs, "final_true_val"),
            "equal_time_d1": _build_family(f1_pairs, "final_true_val_time") if has_time else None,
            "equal_time_vanilla": (
                _build_family(f1_pairs, "final_true_val_time_vs_vanilla") if time_cap_van is not None else None
            ),
            "confirmed_high_auac": _build_family(f1_pairs, "confirmed_high_auac"),
            "report_only_test_ori": _build_family(f1_pairs, "test_ori_true"),
        },
        "family_2_progression": {
            "equal_epoch": _build_family(f2_pairs, "final_true_val"),
            "equal_time_d1": _build_family(f2_pairs, "final_true_val_time") if has_time else None,
            "confirmed_high_auac": _build_family(f2_pairs, "confirmed_high_auac"),
            "report_only_test_ori": _build_family(f2_pairs, "test_ori_true"),
        },
    }
    return summary, all_seed_rows
