"""Unified runners for Vanilla, V3 (D1), V4 (V4.2 B_requery), V5 (v5b_struct_low), and dispatch."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from benchmark_v1_v5.src.v1_adapter import V1Config, run_v1_guided
from benchmark_v1_v5.src.v2_adapter import V2Config, run_v2_screen
from v5.src.algorithms import AlgorithmConfig, RunResult, _select_incumbent_hash, run_algorithm
from v5.src.budget import AnytimeLogger, BudgetAccountant
from v5.src.operators import Candidate, PopMember, SpaceOperators, init_common

UNIFIED_BRANCHES: Tuple[str, ...] = (
    "vanilla",
    "v1_guided",
    "v2_screen",
    "v3_d1",
    "v4_verif",
    "v5_struct_low",
)


@dataclass(frozen=True)
class V4Config:
    """Hyperparameters for V4.2 B_requery noise-aware finalist verification."""

    search_calls: int = 68
    finalists: int = 4
    verif_repeats_per_finalist: int = 2


def run_v4_verif(
    space: Any,
    seed: int,
    config: Optional[AlgorithmConfig] = None,
    v4_config: Optional[V4Config] = None,
) -> RunResult:
    """Execute V4.2 B_requery: 68 D1 search calls + 8 finalist re-query calls = 76 * E_high."""
    cfg = config if config is not None else AlgorithmConfig()
    v4_cfg = v4_config if v4_config is not None else V4Config()
    seed_i = int(seed)

    t_start = time.perf_counter()

    max_epochs = (
        int(cfg.max_epochs)
        if cfg.max_epochs is not None
        else int(cfg.budget_multiplier) * int(space.e_high)
    )
    total_calls = max_epochs // int(space.e_high)
    verif_calls = int(v4_cfg.finalists) * int(v4_cfg.verif_repeats_per_finalist)
    search_calls = min(int(v4_cfg.search_calls), max(cfg.n_init, total_calls - verif_calls))
    search_epochs_cap = search_calls * int(space.e_high)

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
        cand_by_hash[cand.arch_hash] = cand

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

    # Phase 1: Shared init + D1 search up to search_calls (68 * E_high).
    for cand in init_cands:
        if budget.used_epochs + int(space.e_high) > search_epochs_cap:
            break
        v = evaluate(cand, "high")
        if v is None:
            break
        push_aging(cand, v)

    while budget.used_epochs + int(space.e_high) <= search_epochs_cap:
        rem_search_calls = (search_epochs_cap - budget.used_epochs) // int(space.e_high)
        batch_target = min(cfg.batch_size, rem_search_calls)
        if batch_target <= 0:
            break
        pool = ops.generate_d1_pool(
            pop=pop,
            archive_dedup_keys=seen_dedup["high"],
            pool_size=cfg.pool_size,
            rng=rng,
            tournament_size=cfg.tournament_size,
            mutation_rate=cfg.mutation_rate,
        )
        if not pool:
            break
        for cand in pool[:batch_target]:
            v = evaluate(cand, "high")
            if v is None:
                break
            push_aging(cand, v)

    # Phase 2: V4.2 B_requery verification — top-K finalists re-queried R times each.
    ranked_hashes = sorted(
        obs_archive["high"].keys(),
        key=lambda h: (-float(np.mean(obs_archive["high"][h])), first_step[("high", h)], h),
    )
    finalists = ranked_hashes[: int(v4_cfg.finalists)]
    for h in finalists:
        cand = cand_by_hash[h]
        for _ in range(int(v4_cfg.verif_repeats_per_finalist)):
            if not budget.can_afford(space.e_high):
                break
            evaluate(cand, "high")

    selected_hash = _select_incumbent_hash(obs_archive["high"], obs_archive["low"], first_step)
    total_sec = time.perf_counter() - t_start

    return RunResult(
        seed=seed_i,
        task_id=str(space.task_id),
        branch="v4_verif",
        budget_epochs_cap=budget.max_epochs,
        budget_epochs_used=budget.used_epochs,
        budget_time_used=budget.used_time_sec,
        init_hashes=init_hashes,
        events=logger.events,
        pool_diagnostics=[],
        selected_hash=selected_hash,
        cpu_search_sec=float(total_sec),
        cpu_surrogate_sec=0.0,
    )


def run_unified_branch(
    space: Any,
    branch: str,
    seed: int,
    algo_cfg: Optional[AlgorithmConfig] = None,
    v1_cfg: Optional[V1Config] = None,
    v2_cfg: Optional[V2Config] = None,
    v4_cfg: Optional[V4Config] = None,
) -> RunResult:
    """Unified dispatcher for all 6 benchmark branches."""
    if branch not in UNIFIED_BRANCHES:
        raise ValueError("Unknown unified branch %r; expected one of %s" % (branch, UNIFIED_BRANCHES))

    cfg = algo_cfg if algo_cfg is not None else AlgorithmConfig()
    if branch == "vanilla":
        res = run_algorithm(space, "vanilla", int(seed), cfg)
        res.branch = "vanilla"
        return res
    if branch == "v1_guided":
        return run_v1_guided(space, int(seed), cfg, v1_cfg)
    if branch == "v2_screen":
        return run_v2_screen(space, int(seed), cfg, v2_cfg)
    if branch == "v3_d1":
        res = run_algorithm(space, "d1", int(seed), cfg)
        res.branch = "v3_d1"
        return res
    if branch == "v4_verif":
        return run_v4_verif(space, int(seed), cfg, v4_cfg)
    if branch == "v5_struct_low":
        res = run_algorithm(space, "v5b_struct_low", int(seed), cfg)
        res.branch = "v5_struct_low"
        return res
    raise AssertionError("Unreachable branch: %r" % (branch,))
