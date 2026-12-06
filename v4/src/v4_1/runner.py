"""V4.1 runner: Original Vanilla vs Cached Vanilla vs D1 (preregistration: v4/reports/03_preregistration.md).

Run from the REPOSITORY ROOT inside venv37 (needs the real nasbench/TF, like the V3 runners):

  python v4/src/v4_1/runner.py regress --config v4/configs/v4_1.yaml --records ./datas/nasbench_only108.tfrecord \
         --v3-dir results/confirm_v3 --n 3 --out v4/experiments/v4_1/regress --allow-draft
  python v4/src/v4_1/runner.py run --config v4/configs/v4_1.yaml --records ./datas/nasbench_only108.tfrecord \
         --seeds pilot --cached-max-generations 3000 --cached-proposal-limit 12000 \
         --out v4/experiments/v4_1/pilot --allow-draft
  python v4/src/v4_1/runner.py pilot-report --out v4/experiments/v4_1/pilot
  python v4/src/v4_1/runner.py run --config v4/configs/v4_1.yaml --records ... --seeds confirmatory \
         --out v4/experiments/v4_1/confirmatory            # only after the config is '*-frozen' with no TBD
  python v4/src/v4_1/runner.py status --out v4/experiments/v4_1/confirmatory

Design: one run per (arm, seed); Condition 2 (76 calls) is the PREFIX of the Condition 1 run (deterministic), so nothing is
re-run. Nothing here reads test accuracy for any decision. V3 code is imported unchanged. Python 3.7.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "v4" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np                                                       # noqa: E402

from selfmade import nb101, nbcore                                       # noqa: E402
from addons import exp_runner as R                                       # noqa: E402
from addons import guided_v2 as gv                                       # noqa: E402
from addons import v3_ops                                                # noqa: E402
from common import metrics as M                                          # noqa: E402
from common.canon import make_key_fn                                     # noqa: E402
from common.jsonl import write_json_atomic, write_jsonl_atomic   # noqa: E402
from common.proposals import ProposalRecorder                            # noqa: E402
from common.protocol import cell_name, compare_histories, freeze_problems, resolve_caps   # noqa: E402
from common.tracking import TrackedEvaluator, seeded_from_common        # noqa: E402

ARMS = ("original_vanilla", "cached_vanilla", "d1")
V3_SPEC = {"original_vanilla": "vanilla", "d1": "v3_dedup:k=1,m=6"}
EXPERIMENT_ID = "v4_1"


# ---------------------------------------------------------------------------------------------------- config / env
def load_config(path):
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML is required to read the config (pure-Python; `pip install PyYAML==6.0.1`). "
                 "It is NOT in requirements.txt: install it only with your approval.")
    raw = Path(path).read_bytes()
    return yaml.safe_load(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def check_config_matches_v3(cfg, space):
    ga = cfg["ga"]
    want = (ga["population_size"], ga["total_generations"], ga["warmup_generations"], ga["elite_size"],
            ga["tournament_size"], ga["survivors"], ga["mutation_rate"], cfg["search_space"]["layer_limit"],
            cfg["search_space"]["edge_limit"])
    got = (R.POP_SIZE, R.TOTAL_GENS, R.WARMUP, R.POP_KW["elite_size"], R.POP_KW["candidates_per_round"],
           R.POP_KW["survivors"], 0.05, space.layer_limit, space.edge_limit)
    if want != got:
        sys.exit("config does not match the V3 implementation: config=%s V3=%s" % (want, got))


def d1_params(cfg):
    b = [x for x in cfg["branches"] if x["id"] == "d1"][0]
    return int(b["k"]), int(b["m"])


def env_info(records, hash_records):
    info = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("pandas", "sklearn", "scipy", "tensorflow", "yaml"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    info["records"] = records
    if hash_records and records and os.path.exists(records):
        h = hashlib.sha256()
        with open(records, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        info["records_sha256"] = h.hexdigest()
    return info


def append_event(out, **kw):
    kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(os.path.join(out, "progress.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(kw) + "\n")


# ---------------------------------------------------------------------------------------------------- one branch
def run_branch(arm, seed, common, space, cev, key_fn, cfg, caps):
    cached = arm == "cached_vanilla"
    k, m = d1_params(cfg)
    pop = common.copy()
    seeded = seeded_from_common(common, key_fn, nb101.GenomeNB101)
    shared_events = [{"canonical_hash": key, "validation": float(r["validation_accuracy"]),
                      "test": None if r["test_accuracy"] is None else float(r["test_accuracy"])} for key, r in seeded]
    tracker = TrackedEvaluator(cev, key_fn, use_cache=cached, seeded=seeded,
                               proposal_limit=caps["cached_proposal_limit"] if cached else None)
    counter = None
    if arm == "d1":
        counter = v3_ops.ArchCounter(tracker, space, v3_ops.common_counts(common, space),
                                     v3_ops.common_descs(common, space))
        pop.evaluator = counter
    else:
        pop.evaluator = tracker
    rec = ProposalRecorder(key_fn, k=k)
    max_gens = {"original_vanilla": caps["c2_calls"] // (R.POP_SIZE - R.POP_KW["elite_size"]),
                "cached_vanilla": caps["cached_max_generations"], "d1": caps["d1_max_generations"]}[arm]
    nbcore.set_seed(R.branch_seed(seed))                    # identical to V3 run_cell*: reset right before the loop
    evals0, t0 = cev.n, time.perf_counter()
    gen_rows, reason, g = [], "running", 0
    with gv.count_validity() as vc, R.quiet():
        while True:
            g += 1
            tot0, bad0 = vc.snapshot()
            st = {}
            tracker.set_context(generation=pop.current_generation + 1)
            rec.set_generation(pop.current_generation + 1)
            ops = v3_ops.dedup_operators(pop, space, counter, k, m, st) if arm == "d1" else gv.vanilla_operators(pop)
            rec.attach(ops, counter)
            gv.evolve_with(pop, ops, st)
            tot1, bad1 = vc.snapshot()
            gen_rows.append({"generation": pop.current_generation, "branch_gen": g, "calls": tracker.n_calls,
                             "unique_new": tracker.n_unique_new, "cache_hits": tracker.n_hits,
                             "best_so_far": pop.best_history[-1]["best_so_far"], "validity_checks": tot1 - tot0,
                             "invalid": bad1 - bad0, "fallback": st.get("fallback", 0),
                             "pool_total": st.get("pool_total"), "pool_unique": st.get("pool_unique")})
            if arm == "original_vanilla":
                if g >= max_gens:
                    reason = "fixed_branch_generations"
                    break
            else:
                reason = M.termination_reason(tracker, caps["target"], g, max_gens)
                if reason != "running":
                    break
    wall = time.perf_counter() - t0

    events, shared_max = tracker.events, max(common.data["validation_accuracy"])
    ev2, ok2 = M.prefix_calls(events, caps["c2_calls"])
    ev1, ok1 = M.truncate_at_unique(events, caps["target"]) if arm != "original_vanilla" else ([], False)

    def endpoint(evs, ok):
        if not ok:
            return None
        sel = M.selected(shared_events + evs)
        return {"best_val": M.best_so_far(shared_max, evs), "n_calls": len(evs),
                "unique_new": sum(1 for e in evs if e["new_unique"]), "dup_fraction": M.duplicate_fraction(evs),
                "selected_val": sel["validation"], "selected_test": sel["test"], "selected_hash": sel["canonical_hash"]}

    hist = [{"generation": h["generation"], "best_so_far": h["best_so_far"]} for h in pop.best_history]
    flags = []
    h20 = [h["best_so_far"] for h in hist if h["generation"] == R.TOTAL_GENS]
    if ok2 and h20 and abs(h20[0] - M.best_so_far(shared_max, ev2)) > 1e-12:
        flags.append("best_gen20_differs_from_event_log")
    if cev.n - evals0 != tracker.n_benchmark_calls:
        flags.append("benchmark_calls_differ_from_CountingEvaluator")
    if abs(shared_max - common.best_so_far) > 1e-12:
        flags.append("shared_max_differs_from_common_best_so_far")
    cell = {
        "experiment_id": EXPERIMENT_ID, "method_id": arm, "seed": int(seed), "status": "ok",
        "termination_reason": reason, "branch_generations": g, "common_hash": R.common_hash(common),
        "summary": tracker.summary(), "c1_unique76": endpoint(ev1, ok1), "c2_calls76": endpoint(ev2, ok2),
        "c1_reached": bool(ok1), "c2_reached": bool(ok2), "history": hist, "generations": gen_rows,
        "d1_fallbacks": int(sum(r["fallback"] or 0 for r in gen_rows)),
        "valid_rate": float(1 - sum(r["invalid"] for r in gen_rows) / float(max(1, sum(r["validity_checks"] for r in gen_rows)))),
        "wall_time_s": wall, "integrity_flags": flags, "caps": caps,
    }
    meta = {"experiment_id": EXPERIMENT_ID, "method_id": arm, "seed": int(seed)}
    evals_rows = [dict(meta, **e) for e in events]
    prop_rows = [dict(meta, **r) for r in rec.rows]
    return cell, evals_rows, prop_rows


# ---------------------------------------------------------------------------------------------------- run
def make_evaluator(kind, records, space):
    if kind == "synthetic":
        from addons.synthetic_eval import SyntheticNB101Evaluator
        return SyntheticNB101Evaluator(space)
    return nb101.NASBench101Evaluator(records, space)


def seeds_for(cfg, which, seeds_list):
    if seeds_list:
        return [int(s) for s in seeds_list]
    key = {"pilot": "debug_pilot", "confirmatory": "confirmatory"}[which]
    return [int(s) for s in cfg["seeds"][key]["values"]]


def execute(cfg, cfg_sha, caps, seeds, arms, out, evaluator_kind, records, hash_records, force=False, quiet_progress=False):
    for sub in ("cells", "common", "raw"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    space = nb101.NASBench101Space()
    check_config_matches_v3(cfg, space)
    want_sha = cfg["benchmark"].get("tfrecord_sha256")
    check_sha = evaluator_kind == "nb101" and isinstance(want_sha, str) and not want_sha.startswith("TBD")
    env = env_info(records, hash_records or check_sha)
    if check_sha and env.get("records_sha256") != want_sha:
        msg = "tfrecord sha256 %s differs from config %s" % (env.get("records_sha256"), want_sha)
        if not freeze_problems(cfg):
            sys.exit("REFUSED (frozen config): " + msg)
        print("WARNING (draft config): " + msg, flush=True)
    manifest = {"experiment_id": EXPERIMENT_ID, "config_sha256": cfg_sha, "config_version": cfg.get("version"),
                "evaluator": evaluator_kind, "seeds": seeds, "caps": caps, "env": env}
    mpath = os.path.join(out, "manifest.json")
    if os.path.exists(mpath):
        old = json.load(open(mpath, encoding="utf-8"))
        if (old["config_sha256"], old["seeds"], old["caps"], old["evaluator"]) != \
                (manifest["config_sha256"], manifest["seeds"], manifest["caps"], manifest["evaluator"]) and not force:
            sys.exit("manifest mismatch with existing results (config/seeds/caps/evaluator); use a fresh --out or --force")
        manifest["arms_seen"] = sorted(set(old.get("arms_seen", [])) | set(arms))
    else:
        manifest["arms_seen"] = sorted(arms)
    write_json_atomic(mpath, manifest, overwrite=True)

    cev = R.CountingEvaluator(make_evaluator(evaluator_kind, records, space))
    key_fn = make_key_fn(space)
    todo = [(s, a) for s in seeds for a in arms
            if not os.path.exists(os.path.join(out, "cells", cell_name(a, s) + ".json"))]
    print("%d cells to run (%d already done)" % (len(todo), len(seeds) * len(arms) - len(todo)))
    append_event(out, event="start", todo=len(todo))
    cache_seed, common = None, None
    for n, (seed, arm) in enumerate(todo, 1):
        try:
            if cache_seed != seed:
                common, cache_seed = R.build_common(seed, space, cev), seed
                h = R.common_hash(common)
                cpath = os.path.join(out, "common", "%d.json" % seed)
                if os.path.exists(cpath):
                    if json.load(open(cpath, encoding="utf-8"))["hash"] != h:
                        sys.exit("common population for seed %d differs from checkpoint (env/evaluator changed?)" % seed)
                else:
                    write_json_atomic(cpath, {"seed": seed, "hash": h, "members": [
                        {"code": x.code, "ops": x.operations, "val": x.fitness} for x in common.members]})
            cell, evals_rows, prop_rows = run_branch(arm, seed, common, space, cev, key_fn, cfg, caps)
            stem = os.path.join(out, "raw", cell_name(arm, seed))
            # raw files only pre-exist if an earlier run crashed BEFORE its cell was written (cell absent => incomplete)
            write_jsonl_atomic(stem + ".evals.jsonl", evals_rows, overwrite=True)
            write_jsonl_atomic(stem + ".props.jsonl", prop_rows, overwrite=True)
            write_json_atomic(os.path.join(out, "cells", cell_name(arm, seed) + ".json"), cell)
            append_event(out, event="done", arm=arm, seed=seed, reason=cell["termination_reason"],
                         gens=cell["branch_generations"], unique=cell["summary"]["unique_new"],
                         calls=cell["summary"]["calls"], flags=cell["integrity_flags"])
            c2 = cell["c2_calls76"]
            print("[%d/%d] %-17s seed=%d gens=%d calls=%d unique_new=%d %s best@76calls=%s %.1fs %s" % (
                n, len(todo), arm, seed, cell["branch_generations"], cell["summary"]["calls"],
                cell["summary"]["unique_new"], cell["termination_reason"],
                "%.5f" % c2["best_val"] if c2 else "n/a", cell["wall_time_s"],
                ("FLAGS=%s" % cell["integrity_flags"]) if cell["integrity_flags"] else ""), flush=True)
        except KeyboardInterrupt:
            append_event(out, event="interrupted")
            print("interrupted: finished cells are saved; rerun to resume")
            return 130
        except SystemExit:
            raise
        except Exception as e:                                   # keep going; error cells are retried on resume
            write_json_atomic(os.path.join(out, "cells", cell_name(arm, seed) + ".error.json"),
                              {"arm": arm, "seed": seed, "status": "error", "error": repr(e),
                               "traceback": traceback.format_exc()}, overwrite=True)
            append_event(out, event="error", arm=arm, seed=seed, error=repr(e))
            print("[%d/%d] %s seed=%d ERROR %r" % (n, len(todo), arm, seed, e), flush=True)
    return 0


def cmd_run(a):
    cfg, sha = load_config(a.config)
    problems = freeze_problems(cfg)
    if a.seeds == "confirmatory" and problems and not a.allow_draft:
        sys.exit("REFUSED: config not frozen for confirmatory runs: " + "; ".join(problems))
    if a.seeds == "confirmatory" and a.allow_draft:
        sys.exit("REFUSED: --allow-draft cannot be combined with --seeds confirmatory")
    if a.seeds != "confirmatory" and problems and not a.allow_draft:
        sys.exit("config is a draft (%s); pass --allow-draft for pilot/debug runs" % "; ".join(problems))
    try:
        caps = resolve_caps(cfg, a.cached_max_generations, a.cached_proposal_limit)
    except ValueError as e:
        sys.exit(str(e))
    arms = a.arms or list(ARMS)
    return execute(cfg, sha, caps, seeds_for(cfg, a.seeds, a.seeds_list), arms, a.out, a.evaluator, a.records,
                   a.hash_records, force=a.force)


# ---------------------------------------------------------------------------------------------------- regression gate
def cmd_regress(a):
    """Gate 9.2: V4 original_vanilla and d1 must reproduce V3 cells bit-for-bit over generations 1..20."""
    cfg, sha = load_config(a.config)
    if not a.allow_draft and freeze_problems(cfg):
        sys.exit("use --allow-draft for the regression gate on a draft config")
    caps = resolve_caps(cfg, a.cached_max_generations or 1, a.cached_proposal_limit or 1)   # cached arm not run here
    v3m = json.load(open(os.path.join(a.v3_dir, "manifest.json"), encoding="utf-8"))
    pairs = []
    for s in v3m["seeds"]:
        if all(os.path.exists(os.path.join(a.v3_dir, "cells", R.cell_name(V3_SPEC[x], s) + ".json")) for x in V3_SPEC):
            pairs.append(s)
        if len(pairs) >= a.n:
            break
    if not pairs:
        sys.exit("no seed in %s has both V3 cells (vanilla, v3_dedup:k=1,m=6)" % a.v3_dir)
    rc = execute(cfg, sha, caps, pairs, ["original_vanilla", "d1"], a.out, a.evaluator, a.records, False, force=True)
    if rc:
        return rc
    ok = True
    for s in pairs:
        for arm, spec in V3_SPEC.items():
            c3 = json.load(open(os.path.join(a.v3_dir, "cells", R.cell_name(spec, s) + ".json"), encoding="utf-8"))
            p4 = os.path.join(a.out, "cells", cell_name(arm, s) + ".json")
            if not os.path.exists(p4):
                print("seed %d %-17s MISSING V4 cell (error cell?)" % (s, arm)); ok = False; continue
            c4 = json.load(open(p4, encoding="utf-8"))
            bad = compare_histories(c3["history"], c4["history"], R.TOTAL_GENS)
            same_common = c3["common_hash"] == c4["common_hash"]
            same_n = c3["n_evals"] == (c4["c2_calls76"] or {}).get("n_calls")
            same_final = c4["c2_calls76"] is not None and c3["final_best_so_far_val"] == c4["c2_calls76"]["best_val"]
            good = (not bad) and same_common and same_n and same_final
            ok = ok and good
            print("seed %-11d %-17s %s  (history mismatches=%d, common_hash=%s, n_evals=%s, final=%s)" % (
                s, arm, "IDENTICAL" if good else "DIFFERENT", len(bad), same_common, same_n, same_final))
            if bad:
                print("   first mismatches (gen, v3, v4):", bad[:3])
    print("\nREGRESSION GATE:", "PASS - V4 reproduces V3 bit-for-bit" if ok else
          "FAIL - do not run the confirmatory experiment (check tfrecord/env, A13)")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------- reports
def load_cells(out):
    cells = []
    for fn in sorted(os.listdir(os.path.join(out, "cells"))):
        if fn.endswith(".json") and not fn.endswith(".error.json"):
            cells.append(json.load(open(os.path.join(out, "cells", fn), encoding="utf-8")))
    return cells


def cmd_status(a):
    cells = os.listdir(os.path.join(a.out, "cells"))
    done = [c for c in cells if c.endswith(".json") and not c.endswith(".error.json")]
    errs = [c for c in cells if c.endswith(".error.json")]
    mp = json.load(open(os.path.join(a.out, "manifest.json"), encoding="utf-8"))
    print("done %d/%d  errors %d  config=%s  version=%s" % (len(done), len(mp["seeds"]) * len(mp["arms_seen"]),
                                                          len(errs), mp["config_sha256"][:12], mp["config_version"]))
    flagged = [c for c in load_cells(a.out) if c["integrity_flags"]]
    print("cells with integrity flags: %d" % len(flagged))
    return 0


def cmd_pilot_report(a):
    """Descriptive only: how many generations / calls Cached Vanilla needs for 76 unique-new. Use to set the TBD caps."""
    cells = load_cells(a.out)
    for arm in ARMS:
        cs = [c for c in cells if c["method_id"] == arm]
        if not cs:
            continue
        gens = np.array([c["branch_generations"] for c in cs])
        calls = np.array([c["summary"]["calls"] for c in cs])
        uniq = np.array([c["summary"]["unique_new"] for c in cs])
        reached = sum(1 for c in cs if c["c1_reached"])
        reasons = {}
        for c in cs:
            reasons[c["termination_reason"]] = reasons.get(c["termination_reason"], 0) + 1
        print("%-17s n=%d | generations min/median/max = %d/%d/%d | calls min/median/max = %d/%d/%d | "
              "unique_new min/median/max = %d/%d/%d | reached 76 unique: %d/%d | %s" % (
                  arm, len(cs), gens.min(), np.median(gens), gens.max(), calls.min(), np.median(calls), calls.max(),
                  uniq.min(), np.median(uniq), uniq.max(), reached, len(cs), reasons))
        if arm == "d1":
            print("   D1 fallbacks per seed:", [c["d1_fallbacks"] for c in cs])
    print("\nThese numbers calibrate the caps ONLY; pilot seeds are not used for any conclusion.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_args(s):
        s.add_argument("--config", default="v4/configs/v4_1.yaml")
        s.add_argument("--records", default="./datas/nasbench_only108.tfrecord")
        s.add_argument("--evaluator", choices=["nb101", "synthetic"], default="nb101")
        s.add_argument("--allow-draft", action="store_true")
        s.add_argument("--cached-max-generations", type=int)
        s.add_argument("--cached-proposal-limit", type=int)
        s.add_argument("--out", required=True)

    r = sub.add_parser("run"); common_args(r)
    r.add_argument("--seeds", choices=["pilot", "confirmatory"], required=True)
    r.add_argument("--seeds-list", nargs="*"); r.add_argument("--arms", nargs="*", choices=ARMS)
    r.add_argument("--hash-records", action="store_true"); r.add_argument("--force", action="store_true")
    g = sub.add_parser("regress"); common_args(g)
    g.add_argument("--v3-dir", required=True); g.add_argument("--n", type=int, default=3)
    s = sub.add_parser("status"); s.add_argument("--out", required=True)
    pr = sub.add_parser("pilot-report"); pr.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return {"run": cmd_run, "regress": cmd_regress, "status": cmd_status, "pilot-report": cmd_pilot_report}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
