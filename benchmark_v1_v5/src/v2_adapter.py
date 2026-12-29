"""V2 (`v2_screen_adapt`) adapter on the unified V1->V5 fair evaluation frame.

- NB101: Reuses `addons.guided_v2` directly (Archive, fit_signals, pop_diversity,
  adapt_factor, featurize) without modifying `addons/`.
- NB201: Clean equivalent adapter on the 6-edge categorical space (30-dim one-hot
  encoding = `space.raw`), identical GroupKFold CV Spearman confidence `c_t`,
  diversity adaptation `a_t`, and adaptive RF screening `m_eff`.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from v5.src.algorithms import AlgorithmConfig, RunResult, _select_incumbent_hash
from v5.src.budget import AnytimeLogger, BudgetAccountant
from v5.src.operators import Candidate, PopMember, SpaceOperators, init_common, tournament_select


@dataclass(frozen=True)
class V2Config:
    """Hyperparameters matching V2 champion `v2_screen_adapt@gini`."""

    source: str = "gini"
    alpha: float = 8.0
    beta: float = 8.0
    use_screen: bool = True
    screen_m: int = 6
    adaptive: bool = True
    rho: float = 0.5
    n0: float = 20.0
    min_n: int = 10
    cv_folds: int = 5
    rf_trees: int = 100
    refit_batches: int = 2


def _nb201_pop_diversity(pop: Sequence[PopMember]) -> float:
    """Mean pairwise normalized Hamming distance over NB201's 6 categorical edges."""
    n = len(pop)
    if n < 2:
        return 0.0
    vecs = [m.genome for m in pop]
    length = len(vecs[0])
    tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += sum(a != b for a, b in zip(vecs[i], vecs[j]))
    return float(tot) / float(length * n * (n - 1) / 2.0)


def _adapt_factor(d_now: float, d_ref: float, rho: float) -> float:
    if d_ref <= 0.0:
        return 1.0
    return float(np.clip(d_now / (float(rho) * d_ref), 0.0, 1.0))


@dataclass
class _ScreenSignal:
    c: float
    a: float
    n_archive: int
    cv_rho: float
    surrogate: Optional[RandomForestRegressor]


def _fit_v2_nb201_signal(
    history_rows: Sequence[Tuple[int, str, float]],
    space: Any,
    v2_cfg: V2Config,
    a_t: float,
) -> _ScreenSignal:
    """Exact NB201 equivalent of `addons.guided_v2.fit_signals` for `v2_screen_adapt`."""
    seen: Set[Tuple[str, float]] = set()
    indices: List[int] = []
    ys: List[float] = []
    groups: List[int] = []
    gmap: Dict[str, int] = {}

    for idx, h, fit in history_rows:
        key = (h, float(fit))
        if key in seen:
            continue
        seen.add(key)
        indices.append(int(idx))
        ys.append(float(fit))
        groups.append(gmap.setdefault(h, len(gmap)))

    n = len(ys)
    if n < int(v2_cfg.min_n):
        return _ScreenSignal(c=0.0, a=a_t, n_archive=n, cv_rho=0.0, surrogate=None)

    y_arr = np.asarray(ys, dtype=np.float64)
    s = float(np.std(y_arr, ddof=1)) if n > 1 else 0.0
    n_groups = len(gmap)
    k = min(int(v2_cfg.cv_folds), n_groups)
    if s < 1e-12 or k < 3:
        return _ScreenSignal(c=0.0, a=a_t, n_archive=n, cv_rho=0.0, surrogate=None)

    X = space.raw[indices].astype(np.float64)
    grp_arr = np.asarray(groups, dtype=int)
    oof = np.full(n, np.nan, dtype=np.float64)

    for tr, te in GroupKFold(n_splits=k).split(X, y_arr, grp_arr):
        m = RandomForestRegressor(
            n_estimators=int(v2_cfg.rf_trees),
            random_state=0,
            n_jobs=1,
        ).fit(X[tr], y_arr[tr])
        oof[te] = m.predict(X[te])

    rho = 0.0
    if np.nanstd(oof) > 1e-12:
        r = spearmanr(y_arr, oof)[0]
        rho = float(r) if np.isfinite(r) else 0.0
    c = max(0.0, rho) * float(n) / float(n + float(v2_cfg.n0))

    surrogate = RandomForestRegressor(
        n_estimators=int(v2_cfg.rf_trees),
        random_state=0,
        n_jobs=1,
    ).fit(X, y_arr)

    return _ScreenSignal(c=c, a=a_t, n_archive=n, cv_rho=rho, surrogate=surrogate)


def _fit_v2_nb101_signal(
    history_rows: Sequence[Tuple[Any, float]],
    nb101_space: Any,
    v2_cfg: V2Config,
    a_t: float,
) -> _ScreenSignal:
    """Delegate directly to `addons.guided_v2.fit_signals` for NB101."""
    from addons import guided_v2 as gv

    gv_cfg = gv.GuideConfig(
        name="v2_screen_adapt",
        source=v2_cfg.source,
        alpha=float(v2_cfg.alpha),
        beta=float(v2_cfg.beta),
        use_imm=False,
        use_mut=False,
        use_cut=False,
        use_screen=bool(v2_cfg.use_screen),
        screen_m=int(v2_cfg.screen_m),
        adaptive=bool(v2_cfg.adaptive),
        rho=float(v2_cfg.rho),
        n0=float(v2_cfg.n0),
        min_n=int(v2_cfg.min_n),
        cv_folds=int(v2_cfg.cv_folds),
        rf_trees=int(v2_cfg.rf_trees),
    )
    pop_data = {
        "representation": [g.representation for g, _ in history_rows],
        "fitness": [float(f) for _, f in history_rows],
    }
    arch = gv.build_archive(pop_data, nb101_space)
    sig = gv.fit_signals(arch, nb101_space, gv_cfg, a_t=a_t)
    return _ScreenSignal(
        c=float(sig.c),
        a=float(sig.a),
        n_archive=int(sig.n),
        cv_rho=float(sig.cv_rho),
        surrogate=sig.surrogate,
    )


def run_v2_screen(
    space: Any,
    seed: int,
    config: Optional[AlgorithmConfig] = None,
    v2_config: Optional[V2Config] = None,
) -> RunResult:
    """Execute one deterministic run of V2 (`v2_screen_adapt`) on the unified frame."""
    cfg = config if config is not None else AlgorithmConfig()
    v2_cfg = v2_config if v2_config is not None else V2Config()
    seed_i = int(seed)

    t_start = time.perf_counter()
    surrogate_sec = 0.0

    max_epochs = (
        int(cfg.max_epochs)
        if cfg.max_epochs is not None
        else int(cfg.budget_multiplier) * int(space.e_high)
    )
    budget = BudgetAccountant(max_epochs=max_epochs)
    logger = AnytimeLogger()
    ops = SpaceOperators(space)

    gv_mod = None
    nb101_space = None
    if space.benchmark == "nb101":
        from addons import guided_v2 as gv
        from selfmade import nb101 as nb101_mod

        gv_mod = gv
        nb101_space = nb101_mod.NASBench101Space()

    init_cands = init_common(space, seed_i, n_init=cfg.n_init)
    init_hashes = [c.arch_hash for c in init_cands]
    rng = random.Random(seed_i + 1000003)

    seen_dedup: Dict[str, Set[str]] = {"low": set(), "high": set()}
    visit_counts: Dict[Tuple[str, str], int] = {}
    obs_archive: Dict[str, Dict[str, List[float]]] = {"low": {}, "high": {}}
    first_step: Dict[Tuple[str, str], int] = {}
    pop: List[PopMember] = []
    history_nb101: List[Tuple[Any, float]] = []
    history_nb201: List[Tuple[int, str, float]] = []
    pool_diagnostics: List[Dict[str, Any]] = []
    step_counter = 0

    def evaluate(cand: Candidate, fidelity: str = "high") -> Optional[float]:
        nonlocal step_counter
        cost_epochs = int(space.e_low if fidelity == "low" else space.e_high)
        if not budget.can_afford(cost_epochs):
            return None
        key = (cand.arch_hash, fidelity)
        visit_idx = visit_counts.get(key, 0)
        visit_counts[key] = visit_idx + 1
        val_obs, time_obs = space.observe(cand.idx, fidelity, seed_i, visit_idx=visit_idx)
        cum_epochs, cum_time = budget.consume(fidelity, cost_epochs, time_obs)

        is_new = cand.dedup_key not in seen_dedup[fidelity]
        seen_dedup[fidelity].add(cand.dedup_key)
        obs_archive[fidelity].setdefault(cand.arch_hash, []).append(float(val_obs))
        if (fidelity, cand.arch_hash) not in first_step:
            first_step[(fidelity, cand.arch_hash)] = step_counter

        if space.benchmark == "nb101":
            history_nb101.append((cand.genome, float(val_obs)))
        else:
            history_nb201.append((cand.idx, cand.arch_hash, float(val_obs)))

        logger.record(
            step=step_counter,
            arch_hash=cand.arch_hash,
            dedup_key=cand.dedup_key,
            fidelity=fidelity,
            epochs_cost=cost_epochs,
            cum_epochs=cum_epochs,
            time_cost=time_obs,
            cum_time=cum_time,
            val_obs=float(val_obs),
            val_true_high=float(space.val_true(cand.idx, "high")),
            is_new_unique=is_new,
        )
        step_counter += 1
        return float(val_obs)

    def push_aging(cand: Candidate, val_obs: float) -> None:
        pop.append(
            PopMember(
                idx=cand.idx,
                arch_hash=cand.arch_hash,
                dedup_key=cand.dedup_key,
                genome=cand.genome,
                val_obs=float(val_obs),
            )
        )
        if len(pop) > cfg.pop_size:
            del pop[0]

    def current_diversity() -> float:
        if space.benchmark == "nb101":
            return float(gv_mod.pop_diversity([m.genome for m in pop]))
        return _nb201_pop_diversity(pop)

    for cand in init_cands:
        v = evaluate(cand, "high")
        if v is None:
            break
        push_aging(cand, v)

    d_ref = current_diversity()
    sig: Optional[_ScreenSignal] = None
    batch_idx = 0

    while budget.can_afford(space.e_high):
        batch_target = min(cfg.batch_size, budget.remaining_epochs // int(space.e_high))
        if batch_target <= 0:
            break

        if sig is None or (batch_idx % int(v2_cfg.refit_batches) == 0):
            t_s0 = time.perf_counter()
            d_now = current_diversity()
            a_t = _adapt_factor(d_now, d_ref, v2_cfg.rho) if v2_cfg.adaptive else 1.0
            if space.benchmark == "nb101":
                sig = _fit_v2_nb101_signal(history_nb101, nb101_space, v2_cfg, a_t)
            else:
                sig = _fit_v2_nb201_signal(history_nb201, space, v2_cfg, a_t)
            surrogate_sec += time.perf_counter() - t_s0
        batch_idx += 1

        m_eff = 1
        if v2_cfg.use_screen and sig is not None and sig.surrogate is not None:
            m_eff = 1 + int(round((int(v2_cfg.screen_m) - 1) * min(1.0, sig.c) * sig.a))

        if m_eff > 1 and sig is not None and sig.surrogate is not None:
            # Generate m_eff pairs (= 2*m_eff offspring) using vanilla operators (no D1 dedup, faithful to V2).
            pool: List[Candidate] = []
            pa = tournament_select(pop, cfg.tournament_size, rng)
            pb = tournament_select(pop, cfg.tournament_size, rng)
            attempts = 0
            target_pool = max(batch_target, 2 * m_eff)
            while len(pool) < target_pool and attempts < max(60, 6 * m_eff):
                attempts += 1
                if attempts > m_eff:
                    pa = tournament_select(pop, cfg.tournament_size, rng)
                    pb = tournament_select(pop, cfg.tournament_size, rng)
                for child_g in ops.crossover_and_mutate(pa.genome, pb.genome, rng, cfg.mutation_rate):
                    c = ops.resolve_genome(child_g)
                    if c is not None:
                        pool.append(c)
                        if len(pool) >= target_pool:
                            break

            if len(pool) > batch_target:
                t_s0 = time.perf_counter()
                if space.benchmark == "nb101":
                    X_pool = np.array([gv_mod.featurize(nb101_space, c.genome) for c in pool], dtype=np.float64)
                else:
                    X_pool = space.raw[[c.idx for c in pool]].astype(np.float64)
                preds = np.stack([est.predict(X_pool) for est in sig.surrogate.estimators_], axis=0)
                mu = preds.mean(axis=0)
                std = preds.std(axis=0)
                surrogate_sec += time.perf_counter() - t_s0

                pool_diagnostics.append(
                    {
                        "step": step_counter,
                        "stage": "high_v2_screen",
                        "n_archive": sig.n_archive,
                        "pool_hashes": [c.arch_hash for c in pool],
                        "pred_mu": mu.tolist(),
                        "pred_std": std.tolist(),
                        "pred_ucb": mu.tolist(),
                        "cf_used": False,
                        "m_eff": m_eff,
                        "c_t": sig.c,
                        "a_t": sig.a,
                    }
                )
                order = sorted(range(len(pool)), key=lambda i: (-float(mu[i]), i))
                chosen = [pool[i] for i in order[:batch_target]]
            else:
                chosen = pool[:batch_target]
        else:
            chosen = ops.generate_vanilla_batch(
                pop=pop,
                batch_size=batch_target,
                rng=rng,
                tournament_size=cfg.tournament_size,
                mutation_rate=cfg.mutation_rate,
            )

        if len(chosen) < batch_target:
            chosen.extend(
                ops.generate_vanilla_batch(
                    pop=pop,
                    batch_size=batch_target - len(chosen),
                    rng=rng,
                    tournament_size=cfg.tournament_size,
                    mutation_rate=cfg.mutation_rate,
                )
            )

        for cand in chosen:
            v = evaluate(cand, "high")
            if v is None:
                break
            push_aging(cand, v)

    selected_hash = _select_incumbent_hash(obs_archive["high"], obs_archive["low"], first_step)
    total_sec = time.perf_counter() - t_start

    return RunResult(
        seed=seed_i,
        task_id=str(space.task_id),
        branch="v2_screen",
        budget_epochs_cap=budget.max_epochs,
        budget_epochs_used=budget.used_epochs,
        budget_time_used=budget.used_time_sec,
        init_hashes=init_hashes,
        events=logger.events,
        pool_diagnostics=pool_diagnostics,
        selected_hash=selected_hash,
        cpu_search_sec=float(total_sec),
        cpu_surrogate_sec=float(surrogate_sec),
    )
