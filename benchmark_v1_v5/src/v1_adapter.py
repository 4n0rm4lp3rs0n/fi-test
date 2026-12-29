"""V1 (Guided GA gốc) adapter on the unified V1->V5 fair evaluation frame.

Wraps the original `selfmade.nbcore.FeatureImportance` + `Guidance` and
`selfmade.nb101` / `selfmade.nb201` guided crossover & mutation operators,
reading observations strictly from `v5.src.data.SearchSpaceData` (never loads
the 5 GB NB201 `.pth` file and never touches report-only test labels).
"""
from __future__ import annotations

import contextlib
import io
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from v5.src.algorithms import AlgorithmConfig, RunResult, _select_incumbent_hash
from v5.src.budget import AnytimeLogger, BudgetAccountant
from v5.src.operators import Candidate, PopMember, SpaceOperators, init_common, tournament_select


@dataclass(frozen=True)
class V1Config:
    """Hyperparameters for V1 Guided GA adapter."""

    n_warmup: int = 16
    refit_batches: int = 4
    n_estimators: int = 100
    alpha: float = 4.0
    beta: float = 4.0
    eps: float = 1e-3
    diag_pool_size: int = 24


def _build_v1_space(space: Any) -> Any:
    """Instantiate the original selfmade search space cleanly (silencing stdout)."""
    with contextlib.redirect_stdout(io.StringIO()):
        if space.benchmark == "nb101":
            from selfmade import nb101 as nb101_mod

            return nb101_mod.NASBench101Space()
        if space.benchmark == "nb201":
            from selfmade import nb201 as nb201_mod

            ds = "cifar100" if "cifar100" in str(space.task_id).lower() else "ImageNet16-120"
            return nb201_mod.NASBench201Space(dataset=ds)
    raise ValueError("Unsupported benchmark for V1 adapter: %r" % (space.benchmark,))


def _to_v1_genome(space: Any, cand: Candidate, val_obs: Optional[float] = None) -> Any:
    """Convert unified Candidate into an original selfmade Genome with `.fitness`."""
    if space.benchmark == "nb101":
        from selfmade import nb101 as nb101_mod

        g = nb101_mod.GenomeNB101(cand.genome.code, list(cand.genome.operations))
    else:
        from selfmade import nb201 as nb201_mod

        g = nb201_mod.GenomeNB201(list(cand.genome))
    if val_obs is not None:
        g.fitness = float(val_obs)
    return g


def _from_v1_genome(space: Any, ops: SpaceOperators, g: Any) -> Optional[Candidate]:
    """Resolve an original selfmade Genome back into a unified Candidate."""
    if space.benchmark == "nb101":
        return ops.resolve_genome(g)
    return ops.resolve_genome(tuple(int(x) for x in g.operations))


def _guidance_is_finite(gui: Any) -> bool:
    """Verify Guidance arrays contain no NaN/Inf values before applying."""
    if gui is None or not getattr(gui, "guides", None):
        return False
    for group in gui.guides.values():
        for field in ("mutation_prob", "importance_share"):
            if field in group:
                arr = np.asarray(group[field], dtype=float)
                if not np.all(np.isfinite(arr)):
                    return False
    return True


def _fit_v1_guidance_and_surrogate(
    v1_space: Any,
    history_data: Dict[str, List[Any]],
    mutation_rate: float,
    v1_cfg: V1Config,
    random_state: int,
) -> Tuple[Optional[Any], Optional[RandomForestRegressor], Optional[List[str]], Optional[Dict[str, Any]]]:
    """Run original V1 FeatureImportance + Guidance pipeline plus a full-archive RF for passive pool diagnostics."""
    from selfmade import nbcore

    fi = nbcore.FeatureImportance(v1_space)
    rf_fi = RandomForestRegressor(
        n_estimators=int(v1_cfg.n_estimators),
        random_state=int(random_state),
        n_jobs=1,
    )
    try:
        imp = fi.pipeline(history_data, rf_fi)
        gui = nbcore.Guidance(
            v1_space,
            imp,
            {"mutation_rate": float(mutation_rate)},
            alpha=float(v1_cfg.alpha),
            beta=float(v1_cfg.beta),
            eps=float(v1_cfg.eps),
        )
        gui.calculate_guidance()
        if not _guidance_is_finite(gui):
            gui = None
    except Exception:
        gui = None

    # Fit passive full-archive RF on the exact encoded V1 feature matrix for Online Surrogate Spearman diagnostics.
    diag_model: Optional[RandomForestRegressor] = None
    feature_cols: Optional[List[str]] = None
    encoders: Optional[Dict[str, Any]] = None
    try:
        if fi.data is not None and len(fi.data) >= 5:
            feature_cols = [c for c in fi.data.columns if c != "fitness"]
            X_full = fi.data[feature_cols].to_numpy(dtype=np.float64)
            y_full = fi.data["fitness"].to_numpy(dtype=np.float64)
            if np.std(y_full) > 1e-12:
                diag_model = RandomForestRegressor(
                    n_estimators=int(v1_cfg.n_estimators),
                    random_state=int(random_state),
                    n_jobs=1,
                ).fit(X_full, y_full)
                encoders = getattr(fi, "encoders", None)
    except Exception:
        diag_model = None
    return gui, diag_model, feature_cols, encoders


def _encode_candidates_v1(
    space: Any,
    cands: Sequence[Candidate],
    feature_cols: Sequence[str],
    encoders: Optional[Dict[str, Any]],
) -> Optional[np.ndarray]:
    """Encode candidate genomes into the exact V1 FeatureImportance column layout."""
    from selfmade import nbcore

    rows: List[Dict[str, Any]] = []
    dummy_fi = nbcore.FeatureImportance(None)
    for c in cands:
        g = _to_v1_genome(space, c)
        row: Dict[str, Any] = {}
        dummy_fi._extract_rep(g.representation, row)
        rows.append(row)

    X = np.zeros((len(cands), len(feature_cols)), dtype=np.float64)
    enc_map = encoders or {}
    for j, col in enumerate(feature_cols):
        le = enc_map.get(col)
        if le is not None:
            cls_to_id = {str(lbl): idx for idx, lbl in enumerate(le.classes_)}
            for i, row in enumerate(rows):
                val_s = str(row.get(col, ""))
                X[i, j] = float(cls_to_id.get(val_s, -1))
        else:
            for i, row in enumerate(rows):
                v = row.get(col, 0.0)
                X[i, j] = float(v) if isinstance(v, (int, float, np.integer, np.floating)) else 0.0
    return X


def run_v1_guided(
    space: Any,
    seed: int,
    config: Optional[AlgorithmConfig] = None,
    v1_config: Optional[V1Config] = None,
) -> RunResult:
    """Execute one deterministic run of V1 (Guided GA gốc) on the unified frame."""
    cfg = config if config is not None else AlgorithmConfig()
    v1_cfg = v1_config if v1_config is not None else V1Config()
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
    v1_space = _build_v1_space(space)

    init_cands = init_common(space, seed_i, n_init=cfg.n_init)
    init_hashes = [c.arch_hash for c in init_cands]
    rng = random.Random(seed_i + 1000003)
    # Isolated diagnostic RNG so passive Online Spearman measurement NEVER perturbs search.
    diag_rng = random.Random(seed_i + 9999991)

    seen_dedup: Dict[str, Set[str]] = {"low": set(), "high": set()}
    visit_counts: Dict[Tuple[str, str], int] = {}
    obs_archive: Dict[str, Dict[str, List[float]]] = {"low": {}, "high": {}}
    first_step: Dict[Tuple[str, str], int] = {}
    pop: List[PopMember] = []
    v1_history: Dict[str, List[Any]] = {"representation": [], "fitness": []}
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

        v1_g = _to_v1_genome(space, cand, val_obs)
        v1_history["representation"].append(v1_g.representation)
        v1_history["fitness"].append(float(val_obs))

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

    for cand in init_cands:
        v = evaluate(cand, "high")
        if v is None:
            break
        push_aging(cand, v)

    gui: Optional[Any] = None
    batch_idx = 0

    while budget.can_afford(space.e_high):
        batch_target = min(cfg.batch_size, budget.remaining_epochs // int(space.e_high))
        if batch_target <= 0:
            break

        if len(v1_history["fitness"]) >= int(v1_cfg.n_warmup):
            if gui is None or (batch_idx % int(v1_cfg.refit_batches) == 0):
                t_s0 = time.perf_counter()
                gui, diag_model, feat_cols, encoders = _fit_v1_guidance_and_surrogate(
                    v1_space=v1_space,
                    history_data=v1_history,
                    mutation_rate=cfg.mutation_rate,
                    v1_cfg=v1_cfg,
                    random_state=seed_i + step_counter,
                )
                surrogate_sec += time.perf_counter() - t_s0

                # Passive pool diagnostic for comparable Online Surrogate Spearman (zero effect on search).
                if diag_model is not None and feat_cols:
                    diag_pool = ops.generate_d1_pool(
                        pop=pop,
                        archive_dedup_keys=seen_dedup["high"],
                        pool_size=int(v1_cfg.diag_pool_size),
                        rng=diag_rng,
                        tournament_size=cfg.tournament_size,
                        mutation_rate=cfg.mutation_rate,
                    )
                    if len(diag_pool) >= 3:
                        X_diag = _encode_candidates_v1(space, diag_pool, feat_cols, encoders)
                        if X_diag is not None:
                            preds = np.stack([est.predict(X_diag) for est in diag_model.estimators_], axis=0)
                            mu = preds.mean(axis=0)
                            std = preds.std(axis=0)
                            pool_diagnostics.append(
                                {
                                    "step": step_counter,
                                    "stage": "high_v1_passive",
                                    "n_archive": len(obs_archive["high"]),
                                    "pool_hashes": [c.arch_hash for c in diag_pool],
                                    "pred_mu": mu.tolist(),
                                    "pred_std": std.tolist(),
                                    "pred_ucb": mu.tolist(),
                                    "cf_used": False,
                                }
                            )
            batch_idx += 1

        chosen: List[Candidate] = []
        if gui is not None:
            sub_seed = rng.getrandbits(32)
            prev_py = random.getstate()
            prev_np = np.random.get_state()
            try:
                random.seed(sub_seed)
                np.random.seed(sub_seed)
                attempts = 0
                while len(chosen) < batch_target and attempts < 100:
                    attempts += 1
                    pa = tournament_select(pop, cfg.tournament_size, rng)
                    pb = tournament_select(pop, cfg.tournament_size, rng)
                    ga = _to_v1_genome(space, ops.candidate_from_idx(pa.idx), pa.val_obs)
                    gb = _to_v1_genome(space, ops.candidate_from_idx(pb.idx), pb.val_obs)
                    c1, c2 = v1_space.guided_crossover(ga, gb, gui)
                    if c1 is None and c2 is None:
                        continue
                    for child_raw in (c1, c2):
                        if child_raw is None:
                            continue
                        child_mut = v1_space.guided_mutation(child_raw, v1_space.operations, gui)
                        resolved = _from_v1_genome(space, ops, child_mut)
                        if resolved is not None:
                            chosen.append(resolved)
                            if len(chosen) >= batch_target:
                                break
            finally:
                random.setstate(prev_py)
                np.random.set_state(prev_np)

        if len(chosen) < batch_target:
            fallback = ops.generate_vanilla_batch(
                pop=pop,
                batch_size=batch_target - len(chosen),
                rng=rng,
                tournament_size=cfg.tournament_size,
                mutation_rate=cfg.mutation_rate,
            )
            chosen.extend(fallback)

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
        branch="v1_guided",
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
