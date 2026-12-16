"""V4.2 runner: noise-aware finalist selection (design: v4/reports/05_v4_2_design.md, preregistration: 06).

Per seed it runs ONE D1 search (reusing the V4.1 code unchanged) and derives four final selections from prefixes of it:
  A  search 68 calls, argmax observed validation        C  search 76 calls, argmax observed validation
  B_distinct  68 calls + <=8 verification calls on not-yet-observed repetitions of the 4 finalists
  B_requery   68 calls + 8 verification calls drawn WITH replacement (repeating `query()`)
Run from the repository root inside venv37 (needs the real nasbench + TF). Outputs go OUTSIDE v4/ by default.

  python v4/src/v4_2/runner.py run --config v4/configs/v4_2.yaml --records ./datas/nasbench_only108.tfrecord \
         --stage dev --out v4_runs/v4_2/dev15 --allow-draft
  python v4/src/v4_2/analyze.py --exp v4_runs/v4_2/dev15 --records ./datas/nasbench_only108.tfrecord --results-dir v4_runs/v4_2/dev15_results
  (confirmatory: --stage confirmatory, only with a '*-frozen' config)

The runner never reads test accuracy. It reads validation values of stored repetitions only through verify.py.
Python 3.7.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "v4" / "src"), str(ROOT / "v4" / "src" / "v4_2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_v41():
    spec = importlib.util.spec_from_file_location("v41_runner", str(ROOT / "v4" / "src" / "v4_1" / "runner.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r41 = _load_v41()
from selfmade import nb101, nbcore                                       # noqa: E402
from addons import exp_runner as R                                       # noqa: E402
from common import selection as S                                        # noqa: E402
from common.canon import make_key_fn                                     # noqa: E402
from common.jsonl import write_json_atomic, write_jsonl_atomic           # noqa: E402
from common.protocol import cell_name, freeze_problems                   # noqa: E402
from common.tracking import seeded_from_common                           # noqa: E402
import verify                                                            # noqa: E402

EXPERIMENT_ID = "v4_2"

# The frozen V4.1 runner calls nb101.set_seed, while the current V3 code keeps
# the same implementation in nbcore. Expose a runtime-only compatibility alias
# for this runner process without changing the frozen runner or V3 source files.
if not hasattr(nb101, "set_seed") and hasattr(nbcore, "set_seed"):
    nb101.set_seed = nbcore.set_seed


def d1_caps(cfg):
    sel = cfg["selection"]
    return {"target": sel["search_calls_c"], "d1_max_generations": 100, "cached_max_generations": 1,
            "cached_proposal_limit": 1, "c2_calls": sel["search_calls_c"]}


def clear_stale_errors(out, seeds):
    """Remove an old error marker only when the corresponding success cell exists."""
    for seed in seeds:
        stem = cell_name("seed", seed)
        success_path = os.path.join(out, "cells", stem + ".json")
        error_path = os.path.join(out, "cells", stem + ".error.json")
        if os.path.exists(success_path) and os.path.exists(error_path):
            os.remove(error_path)


def incomplete_seeds(out, seeds):
    """Return requested seeds with an error marker or without a success cell."""
    failed = []
    for seed in seeds:
        stem = cell_name("seed", seed)
        success_path = os.path.join(out, "cells", stem + ".json")
        error_path = os.path.join(out, "cells", stem + ".error.json")
        if os.path.exists(error_path) or not os.path.exists(success_path):
            failed.append(seed)
    return failed


def run_seed(seed, space, cev, key_fn, bench, cfg, caps):
    sel = cfg["selection"]
    common = R.build_common(seed, space, cev)
    cell, evals_rows, prop_rows = r41.run_branch("d1", seed, common, space, cev, key_fn, cfg, caps)
    seeded = seeded_from_common(common, key_fn, nb101.GenomeNB101)
    shared = [(k, float(r["validation_accuracy"])) for k, r in seeded]
    if len(evals_rows) < sel["search_calls_c"]:
        raise RuntimeError("D1 run produced %d < %d calls" % (len(evals_rows), sel["search_calls_c"]))
    out = S.select_all(shared, evals_rows, bench.validation, finalists_k=sel["finalists"],
                       search_calls_b=sel["search_calls_a_and_b"], search_calls_c=sel["search_calls_c"],
                       verify_calls=sel["verification_calls"], key=sel["key_template"].format(seed=seed))
    flags = list(cell["integrity_flags"])
    # Draws equal to >1 stored repetition (ties in validation) are NOT an integrity problem: equal values are interchangeable,
    # so the multiset of values still to be revealed is identical whichever repetition the search actually saw. Counted in
    # selections.B_distinct.ambiguous_matches for transparency.
    meta = {"experiment_id": EXPERIMENT_ID, "seed": int(seed)}
    new_cell = {"experiment_id": EXPERIMENT_ID, "seed": int(seed), "status": "ok", "common_hash": R.common_hash(common),
                "search": {"calls_total": len(evals_rows), "unique_new_total": cell["summary"]["unique_new"],
                           "branch_generations": cell["branch_generations"], "d1_fallbacks": cell["d1_fallbacks"]},
                "selections": out, "integrity_flags": flags}
    return new_cell, [dict(meta, **e) for e in evals_rows], [dict(meta, **p) for p in prop_rows]


def execute(cfg, sha, seeds, stage, out, records, hash_records, force=False):
    for sub in ("cells", "raw"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    space = nb101.NASBench101Space()
    r41.check_config_matches_v3(cfg, space)
    want = cfg["benchmark"].get("tfrecord_sha256")
    check_sha = isinstance(want, str) and not want.startswith("TBD")
    env = r41.env_info(records, hash_records or check_sha)
    if check_sha and env.get("records_sha256") != want:
        msg = "tfrecord sha256 %s differs from config %s" % (env.get("records_sha256"), want)
        if not freeze_problems(cfg):
            sys.exit("REFUSED (frozen config): " + msg)
        print("WARNING (draft config): " + msg, flush=True)
    manifest = {"experiment_id": EXPERIMENT_ID, "stage": stage, "config_sha256": sha, "config_version": cfg.get("version"),
                "seeds": seeds, "env": env}
    mpath = os.path.join(out, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            old = json.load(f)
        if (old["config_sha256"], old["seeds"], old["stage"]) != (sha, seeds, stage) and not force:
            sys.exit("manifest mismatch with existing results (config/seeds/stage); use a fresh --out or --force")
    write_json_atomic(mpath, manifest, overwrite=True)

    # A successful cell supersedes a stale error artifact from an earlier attempt.
    clear_stale_errors(out, seeds)

    cev = R.CountingEvaluator(nb101.NASBench101Evaluator(records, space))
    key_fn = make_key_fn(space)
    bench = verify.BenchmarkRepeats(cev.inner.nasbench)
    caps = d1_caps(cfg)
    todo = [s for s in seeds if not os.path.exists(os.path.join(out, "cells", cell_name("seed", s) + ".json"))]
    print("%d seeds to run (%d already done), stage=%s" % (len(todo), len(seeds) - len(todo), stage), flush=True)
    for n, seed in enumerate(todo, 1):
        try:
            t0 = time.time()
            cell, evals_rows, prop_rows = run_seed(seed, space, cev, key_fn, bench, cfg, caps)
            stem = os.path.join(out, "raw", cell_name("seed", seed))
            write_jsonl_atomic(stem + ".evals.jsonl", evals_rows, overwrite=True)
            write_jsonl_atomic(stem + ".props.jsonl", prop_rows, overwrite=True)
            write_json_atomic(os.path.join(out, "cells", cell_name("seed", seed) + ".json"), cell)
            error_path = os.path.join(out, "cells", cell_name("seed", seed) + ".error.json")
            if os.path.exists(error_path):
                os.remove(error_path)
            s = cell["selections"]
            print("[%d/%d] seed=%d search calls=%d | B_distinct picks a different architecture than C: %s | verification calls used distinct/requery: %d/%d | %.1fs %s" % (
                n, len(todo), seed, cell["search"]["calls_total"], s["B_distinct"]["chosen"] != s["C"]["chosen"],
                s["B_distinct"]["calls_used"], s["B_requery"]["calls_used"], time.time() - t0,
                ("FLAGS=%s" % cell["integrity_flags"]) if cell["integrity_flags"] else ""), flush=True)
        except KeyboardInterrupt:
            print("interrupted: finished seeds are saved; rerun to resume")
            return 130
        except SystemExit:
            raise
        except Exception as e:
            write_json_atomic(os.path.join(out, "cells", cell_name("seed", seed) + ".error.json"),
                              {"seed": seed, "status": "error", "error": repr(e), "traceback": traceback.format_exc()}, overwrite=True)
            print("[%d/%d] seed=%d ERROR %r" % (n, len(todo), seed, e), flush=True)
    failed = incomplete_seeds(out, seeds)
    if failed:
        print("RUN INCOMPLETE: %d/%d seed(s) failed or missing: %s" %
              (len(failed), len(seeds), failed[:10]), flush=True)
        return 1
    print("RUN COMPLETE: %d/%d seed(s) succeeded" % (len(seeds), len(seeds)), flush=True)
    return 0


def cmd_run(a):
    cfg, sha = r41.load_config(a.config)
    problems = freeze_problems(cfg)
    if a.stage == "confirmatory" and (problems or a.allow_draft):
        sys.exit("REFUSED: confirmatory runs need a frozen config and no --allow-draft: " + "; ".join(problems or ["--allow-draft given"]))
    if a.stage == "dev" and problems and not a.allow_draft:
        sys.exit("config is a draft (%s); pass --allow-draft for the dev stage" % "; ".join(problems))
    seeds = [int(s) for s in a.seeds_list] if (a.seeds_list and a.stage == "dev") else \
        [int(s) for s in cfg["seeds"][a.stage]["values"]]
    return execute(cfg, sha, seeds, a.stage, a.out, a.records, a.hash_records, force=a.force)


def cmd_status(a):
    cells = os.listdir(os.path.join(a.out, "cells"))
    done = [c for c in cells if c.endswith(".json") and not c.endswith(".error.json")]
    with open(os.path.join(a.out, "manifest.json"), encoding="utf-8") as f:
        mp = json.load(f)
    print("done %d/%d errors %d stage=%s config=%s version=%s" % (
        len(done), len(mp["seeds"]), len(cells) - len(done), mp["stage"], mp["config_sha256"][:12], mp["config_version"]))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default="v4/configs/v4_2.yaml")
    r.add_argument("--records", default="./datas/nasbench_only108.tfrecord")
    r.add_argument("--stage", choices=["dev", "confirmatory"], required=True)
    r.add_argument("--seeds-list", nargs="*")
    r.add_argument("--out", required=True)
    r.add_argument("--allow-draft", action="store_true")
    r.add_argument("--hash-records", action="store_true")
    r.add_argument("--force", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return {"run": cmd_run, "status": cmd_status}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
