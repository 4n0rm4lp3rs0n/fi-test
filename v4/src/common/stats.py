"""Paired statistics for V4 (same formulas as addons/exp_stats.py so V3 and V4 numbers are comparable) plus the
preregistered decision classification. numpy + scipy only. Python 3.7 / scipy 1.7.3 compatible."""
from __future__ import annotations

import numpy as np
from scipy import stats


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_stats(a, b, n_boot=20000, seed=0):
    """Statistics of d = a - b (aligned arrays). Wilcoxon drops zero differences; bootstrap CI of the mean."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    nz = d[np.abs(d) > 1e-12]
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
    w = stats.wilcoxon(nz).pvalue if len(nz) > 0 else 1.0
    wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    sign_p = stats.binomtest(wins, wins + losses, 0.5).pvalue if wins + losses > 0 else 1.0
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    return {"n": n, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "sd_diff": sd,
            "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975)),
            "wins": wins, "ties": int(n - wins - losses), "losses": losses, "wilcoxon_p": float(w),
            "sign_p": float(sign_p), "d_z": float(d.mean() / sd) if sd and sd > 0 else 0.0,
            "mde80": float(2.8 * sd / np.sqrt(n)) if n > 1 else float("nan")}


def classify(st, p_holm, margin=0.001, alpha=0.05):
    """Preregistration 03 section 8. st = paired_stats(D1, CachedVanilla); positive = D1 better.
    D1_better        : Holm p < alpha AND CI excludes 0 AND mean >= +margin   (Case A)
    cached_better    : Holm p < alpha AND CI excludes 0 AND mean <= -margin   (Case C)
    equivalent       : whole 95% CI inside [-margin, +margin]                 (Case B)
    inconclusive     : anything else (includes 'detectable but below the practical margin')"""
    excludes0 = st["ci_lo"] > 0 or st["ci_hi"] < 0
    if p_holm < alpha and excludes0 and st["mean_diff"] >= margin:
        return "D1_better"
    if p_holm < alpha and excludes0 and st["mean_diff"] <= -margin:
        return "cached_better"
    if st["ci_lo"] >= -margin and st["ci_hi"] <= margin:
        return "equivalent"
    return "inconclusive"
