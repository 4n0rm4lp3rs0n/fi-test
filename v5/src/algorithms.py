"""Core V5 search algorithms covering all Pilot and Confirmatory branches."""
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from v5.src.budget import AnytimeLogger, BudgetAccountant, EvalEvent
from v5.src.operators import Candidate, PopMember, SpaceOperators, init_common
from v5.src.surrogate import CrossFidelityResidualSurrogate, OnlineEnsembleSurrogate

BRANCHES: Tuple[str, ...] = (
    "vanilla",
    "d1",
    "random_mf",
    "v5a_raw",
    "v5a_struct",
    "v5b_2stage",
    "v5b_interleaved",
    "v5b_struct_low",
    "v5c",
)


@dataclass(frozen=True)
class AlgorithmConfig:
    """Locked Pilot/Confirmatory hyperparameter configuration."""

    budget_multiplier: int = 76
    max_epochs: Optional[int] = None
    n_init: int = 10
    pop_size: int = 10
    tournament_size: int = 3
    mutation_rate: float = 0.05
    batch_size: int = 2
    pool_size: int = 24
    n_estimators: int = 100
    min_samples_leaf: int = 2
    n_warmup: int = 16
    beta: float = 0.5
    v5a_model_type: str = "et"
    v5c_low_model_type: str = "et"
    v5c_high_model_type: str = "rf"
    v5c_low_refit_batches: int = 2
    n_min_cf: int = 16
    oof_folds: int = 5
    r_low_nb201: float = 0.30
    r_low_nb101: float = 0.50
    k_init: int = 2
    l_low_nb201: int = 14
    l_low_nb101: int = 6
    k_prom: int = 2


@dataclass
class RunResult:
    """Complete deterministic trace and diagnostics from a single algorithm run."""

    seed: int
    task_id: str
    branch: str
    budget_epochs_cap: int
    budget_epochs_used: int
    budget_time_used: float
    init_hashes: List[str]
    events: List[EvalEvent]
    pool_diagnostics: List[Dict[str, Any]]
    selected_hash: str
    cpu_search_sec: float
    cpu_surrogate_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "task_id": self.task_id,
            "branch": self.branch,
            "budget_epochs_cap": self.budget_epochs_cap,
            "budget_epochs_used": self.budget_epochs_used,
            "budget_time_used": self.budget_time_used,
            "init_hashes": list(self.init_hashes),
            "events": [e.to_dict() for e in self.events],
            "pool_diagnostics": list(self.pool_diagnostics),
            "selected_hash": self.selected_hash,
            "cpu_search_sec": self.cpu_search_sec,
            "cpu_surrogate_sec": self.cpu_surrogate_sec,
        }


def _select_hybrid_batch(
    pool: Sequence[Candidate],
    ucb: np.ndarray,
    batch_size: int,
    rng: random.Random,
) -> List[Candidate]:
    """Pick `(batch_size - 1)` top-UCB candidates plus 1 random explore candidate."""
    n_pool = len(pool)
    k = min(int(batch_size), n_pool)
    if k <= 0:
        return []
    if k == n_pool:
        return list(pool)
    order = sorted(range(n_pool), key=lambda i: (-float(ucb[i]), i))
    if k == 1:
        return [pool[order[0]]]
    exploit_indices = order[: k - 1]
    exploit_set = set(exploit_indices)
    remaining = [i for i in range(n_pool) if i not in exploit_set]
    explore_idx = rng.choice(remaining)
    return [pool[i] for i in exploit_indices] + [pool[explore_idx]]


def _select_incumbent_hash(
    obs_high: Dict[str, List[float]],
    obs_low: Dict[str, List[float]],
    first_step: Dict[Tuple[str, str], int],
) -> str:
    """Select incumbent strictly by observed validation accuracy (High preferred)."""
    if obs_high:
        return min(
            obs_high.keys(),
            key=lambda h: (-float(np.mean(obs_high[h])), first_step[("high", h)], h),
        )
    if obs_low:
        return min(
            obs_low.keys(),
            key=lambda h: (-float(np.mean(obs_low[h])), first_step[("low", h)], h),
        )
    raise RuntimeError("No evaluations recorded to select incumbent")


def run_algorithm(
    space: Any,
    branch: str,
    seed: int,
    config: Optional[AlgorithmConfig] = None,
) -> RunResult:
    """Execute one deterministic run of `branch` on `space` for `seed`."""
    if branch not in BRANCHES:
        raise ValueError(f"Unknown branch {branch!r}; expected one of {BRANCHES}")
    cfg = config if config is not None else AlgorithmConfig()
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

    init_cands = init_common(space, seed_i, n_init=cfg.n_init)
    init_hashes = [c.arch_hash for c in init_cands]
    rng = random.Random(seed_i + 1000003)

    seen_dedup: Dict[str, Set[str]] = {"low": set(), "high": set()}
    visit_counts: Dict[Tuple[str, str], int] = {}
    obs_archive: Dict[str, Dict[str, List[float]]] = {"low": {}, "high": {}}
    first_step: Dict[Tuple[str, str], int] = {}
    cand_by_hash: Dict[str, Candidate] = {}
    pop: List[PopMember] = []
    pool_diagnostics: List[Dict[str, Any]] = []
    step_counter = 0

    def evaluate(cand: Candidate, fidelity: str) -> Optional[float]:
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

        # val_true_high is passed solely to the passive AnytimeLogger post-evaluation.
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

    def run_low_ga_batch(
        batch_target: int,
        use_surrogate: bool,
        surrogate_cache: Dict[str, Any],
    ) -> int:
        nonlocal surrogate_sec
        if batch_target <= 0:
            return 0
        pool = ops.generate_d1_pool(
            pop=pop,
            archive_dedup_keys=seen_dedup["low"],
            pool_size=cfg.pool_size,
            rng=rng,
            tournament_size=cfg.tournament_size,
            mutation_rate=cfg.mutation_rate,
        )
        if not pool:
            return 0

        if use_surrogate and len(obs_archive["low"]) >= cfg.n_warmup and len(pool) > batch_target:
            t_s0 = time.perf_counter()
            mdl: Optional[OnlineEnsembleSurrogate] = surrogate_cache.get("model")
            batch_idx = surrogate_cache.get("batch_idx", 0)
            if mdl is None or (batch_idx % cfg.v5c_low_refit_batches == 0):
                tr_hashes = list(obs_archive["low"].keys())
                tr_indices = [cand_by_hash[h].idx for h in tr_hashes]
                y_tr = np.array([np.mean(obs_archive["low"][h]) for h in tr_hashes], dtype=np.float64)
                mdl = OnlineEnsembleSurrogate(
                    model_type=cfg.v5c_low_model_type,
                    n_estimators=cfg.n_estimators,
                    min_samples_leaf=cfg.min_samples_leaf,
                    random_state=seed_i + step_counter,
                ).fit(space.struct[tr_indices], y_tr)
                surrogate_cache["model"] = mdl
            surrogate_cache["batch_idx"] = batch_idx + 1

            pool_indices = [c.idx for c in pool]
            mu, std, ucb = mdl.score_ucb(space.struct[pool_indices], beta=cfg.beta)
            surrogate_sec += time.perf_counter() - t_s0

            pool_diagnostics.append(
                {
                    "step": step_counter,
                    "stage": "low",
                    "n_archive": len(obs_archive["low"]),
                    "pool_hashes": [c.arch_hash for c in pool],
                    "pred_mu": mu.tolist(),
                    "pred_std": std.tolist(),
                    "pred_ucb": ucb.tolist(),
                    "cf_used": False,
                }
            )
            chosen = _select_hybrid_batch(pool, ucb, batch_target, rng)
        else:
            chosen = pool[:batch_target]

        evals_done = 0
        for cand in chosen:
            v = evaluate(cand, "low")
            if v is None:
                break
            push_aging(cand, v)
            evals_done += 1
        return evals_done

    def promote_candidates(k_do: int, use_cf: bool) -> int:
        nonlocal surrogate_sec
        if k_do <= 0:
            return 0
        cands = [h for h in obs_archive["low"] if h not in obs_archive["high"]]
        if not cands:
            return 0
        k_actual = min(int(k_do), len(cands), budget.remaining_epochs // int(space.e_high))
        if k_actual <= 0:
            return 0

        if use_cf:
            t_s0 = time.perf_counter()
            paired = [h for h in obs_archive["high"] if h in obs_archive["low"]]
            cands_indices = [cand_by_hash[h].idx for h in cands]
            cands_vlow = np.array([np.mean(obs_archive["low"][h]) for h in cands], dtype=np.float64)

            cf = CrossFidelityResidualSurrogate(
                model_type=cfg.v5c_high_model_type,
                n_estimators=cfg.n_estimators,
                min_samples_leaf=cfg.min_samples_leaf,
                n_min_cf=cfg.n_min_cf,
                oof_folds=cfg.oof_folds,
                random_state=seed_i + step_counter,
            )
            if len(paired) >= cfg.n_min_cf:
                p_indices = [cand_by_hash[h].idx for h in paired]
                p_vlow = np.array([np.mean(obs_archive["low"][h]) for h in paired], dtype=np.float64)
                p_vhigh = np.array([np.mean(obs_archive["high"][h]) for h in paired], dtype=np.float64)
                cf.fit(space.struct[p_indices], p_vlow, p_vhigh)

            mu, std, ucb, cf_used = cf.score_candidates(
                space.struct[cands_indices],
                cands_vlow,
                beta=cfg.beta,
            )
            surrogate_sec += time.perf_counter() - t_s0

            pool_diagnostics.append(
                {
                    "step": step_counter,
                    "stage": "high_prom",
                    "n_archive": len(paired),
                    "pool_hashes": list(cands),
                    "pred_mu": mu.tolist(),
                    "pred_std": std.tolist(),
                    "pred_ucb": ucb.tolist(),
                    "cf_used": bool(cf_used),
                }
            )
            order = sorted(
                range(len(cands)),
                key=lambda i: (-float(ucb[i]), first_step[("low", cands[i])], cands[i]),
            )
            selected_hashes = [cands[i] for i in order[:k_actual]]
        else:
            selected_hashes = sorted(
                cands,
                key=lambda h: (-float(np.mean(obs_archive["low"][h])), first_step[("low", h)], h),
            )[:k_actual]

        promoted = 0
        for h in selected_hashes:
            if evaluate(cand_by_hash[h], "high") is None:
                break
            promoted += 1
        return promoted

    # ------------------------------------------------------------------
    # Branch Dispatch
    # ------------------------------------------------------------------
    if branch in ("vanilla", "d1", "v5a_raw", "v5a_struct"):
        for cand in init_cands:
            v = evaluate(cand, "high")
            if v is None:
                break
            push_aging(cand, v)

        while budget.can_afford(space.e_high):
            batch_target = min(cfg.batch_size, budget.remaining_epochs // int(space.e_high))
            if batch_target <= 0:
                break
            if branch == "vanilla":
                chosen = ops.generate_vanilla_batch(
                    pop=pop,
                    batch_size=batch_target,
                    rng=rng,
                    tournament_size=cfg.tournament_size,
                    mutation_rate=cfg.mutation_rate,
                )
            else:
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
                if (
                    branch in ("v5a_raw", "v5a_struct")
                    and len(obs_archive["high"]) >= cfg.n_warmup
                    and len(pool) > batch_target
                ):
                    t_s0 = time.perf_counter()
                    tr_hashes = list(obs_archive["high"].keys())
                    tr_indices = [cand_by_hash[h].idx for h in tr_hashes]
                    pool_indices = [c.idx for c in pool]
                    feat_mat = space.raw if branch == "v5a_raw" else space.struct
                    y_tr = np.array(
                        [np.mean(obs_archive["high"][h]) for h in tr_hashes],
                        dtype=np.float64,
                    )
                    mdl = OnlineEnsembleSurrogate(
                        model_type=cfg.v5a_model_type,
                        n_estimators=cfg.n_estimators,
                        min_samples_leaf=cfg.min_samples_leaf,
                        random_state=seed_i + step_counter,
                    ).fit(feat_mat[tr_indices], y_tr)
                    mu, std, ucb = mdl.score_ucb(feat_mat[pool_indices], beta=cfg.beta)
                    surrogate_sec += time.perf_counter() - t_s0

                    pool_diagnostics.append(
                        {
                            "step": step_counter,
                            "stage": "high",
                            "n_archive": len(tr_hashes),
                            "pool_hashes": [c.arch_hash for c in pool],
                            "pred_mu": mu.tolist(),
                            "pred_std": std.tolist(),
                            "pred_ucb": ucb.tolist(),
                            "cf_used": False,
                        }
                    )
                    chosen = _select_hybrid_batch(pool, ucb, batch_target, rng)
                else:
                    chosen = pool[:batch_target]

            for cand in chosen:
                v = evaluate(cand, "high")
                if v is None:
                    break
                push_aging(cand, v)

    elif branch in ("random_mf", "v5b_2stage"):
        r_low = cfg.r_low_nb201 if space.benchmark == "nb201" else cfg.r_low_nb101
        low_cap = int(float(r_low) * float(budget.max_epochs))
        low_cap = min(low_cap, budget.max_epochs)

        for cand in init_cands:
            if budget.used_epochs + int(space.e_low) > low_cap:
                break
            v = evaluate(cand, "low")
            if v is None:
                break
            push_aging(cand, v)

        if branch == "random_mf":
            # Random uniform unseen architectures at E_low up to low_cap.
            attempts = 0
            while budget.used_epochs + int(space.e_low) <= low_cap and len(seen_dedup["low"]) < space.n_archs:
                idx = rng.randrange(int(space.n_archs))
                dk = str(space.dedup_keys[idx])
                if dk in seen_dedup["low"]:
                    attempts += 1
                    if attempts > space.n_archs * 4:
                        break
                    continue
                attempts = 0
                cand = ops.candidate_from_idx(idx)
                if evaluate(cand, "low") is None:
                    break
        else:
            dummy_cache: Dict[str, Any] = {}
            while budget.used_epochs + int(space.e_low) <= low_cap and len(seen_dedup["low"]) < space.n_archs:
                max_low_batch = (low_cap - budget.used_epochs) // int(space.e_low)
                n_batch = min(cfg.batch_size, max_low_batch)
                if n_batch <= 0:
                    break
                if run_low_ga_batch(n_batch, use_surrogate=False, surrogate_cache=dummy_cache) == 0:
                    break

        # Stage 2: Promote top candidates by val_obs_low to E_high until budget exhausted.
        max_prom = budget.remaining_epochs // int(space.e_high)
        promote_candidates(max_prom, use_cf=False)

    elif branch in ("v5b_interleaved", "v5b_struct_low", "v5c"):
        use_cf = branch == "v5c"
        use_low_surr = branch in ("v5b_struct_low", "v5c")
        l_low = cfg.l_low_nb201 if space.benchmark == "nb201" else cfg.l_low_nb101
        cycle_cost = int(l_low) * int(space.e_low) + int(cfg.k_prom) * int(space.e_high)
        low_surr_cache: Dict[str, Any] = {}

        for cand in init_cands:
            v = evaluate(cand, "low")
            if v is None:
                break
            push_aging(cand, v)

        promote_candidates(cfg.k_init, use_cf=False)

        while budget.can_afford(cycle_cost) and len(seen_dedup["low"]) < space.n_archs:
            low_done = 0
            while low_done < int(l_low):
                n_batch = min(cfg.batch_size, int(l_low) - low_done)
                did = run_low_ga_batch(n_batch, use_surrogate=use_low_surr, surrogate_cache=low_surr_cache)
                if did == 0:
                    break
                low_done += did
            promote_candidates(cfg.k_prom, use_cf=use_cf)

        # Tail-fill any remaining E_high capacity from unpromoted Low-Archive.
        tail_prom = budget.remaining_epochs // int(space.e_high)
        if tail_prom > 0:
            promote_candidates(tail_prom, use_cf=use_cf)

    selected_hash = _select_incumbent_hash(obs_archive["high"], obs_archive["low"], first_step)
    total_sec = time.perf_counter() - t_start

    return RunResult(
        seed=seed_i,
        task_id=str(space.task_id),
        branch=branch,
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
