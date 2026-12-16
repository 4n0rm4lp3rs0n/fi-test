"""V4.3 paired search comparing raw Vanilla, raw D1, and canonical mutation bundle."""
from __future__ import print_function

import argparse, copy, hashlib, importlib.util, json, os, platform, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "v4" / "src"), str(ROOT / "v4" / "src" / "v4_3")):
    if p not in sys.path: sys.path.insert(0, p)

from selfmade import nb101, nbcore
from addons import exp_runner as R
from addons import guided_v2 as gv
from addons import v3_ops
from common import selection as S
from common.canon import make_key_fn
from common.jsonl import write_json_atomic, write_jsonl_atomic
from common.protocol import cell_name, freeze_problems
from common.tracking import TrackedEvaluator, seeded_from_common
from canonical import canonical_genome, canonical_key, active_mutation

spec = importlib.util.spec_from_file_location("v41_runner", str(ROOT / "v4" / "src" / "v4_1" / "runner.py"))
r41 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r41)
from v4_2 import verify

if not hasattr(nb101, "set_seed") and hasattr(nbcore, "set_seed"):
    nb101.set_seed = nbcore.set_seed

ARMS = ("raw_vanilla", "raw_d1", "canonical_mut")


def _canonical_branch(seed, common, space, cev, key_fn, cfg):
    seeded = seeded_from_common(common, key_fn, nb101.GenomeNB101)
    tracker = TrackedEvaluator(cev, key_fn, seeded=seeded)
    pop = copy.deepcopy(common)
    pop.evaluator = tracker
    pop.members = [canonical_genome(space, g) for g in pop.members]
    for g, old in zip(pop.members, common.members):
        g.fitness, g.metrics = old.fitness, copy.deepcopy(old.metrics)
    counts = {}
    for key, _ in seeded: counts[key] = counts.get(key, 0) + 1
    events, proposals, gens = [], [], 0
    nb101.set_seed(R.branch_seed(seed))
    target, max_gens, cap = 68, 100, 12000
    with R.quiet():
        while tracker.n_calls < target and gens < max_gens and len(proposals) < cap:
            gens += 1
            tracker.set_context(generation=pop.current_generation + 1)
            pool_rows = []
            def mutate(g):
                before = key_fn(g); stats={}
                out = active_mutation(space, g, stats)
                after = key_fn(out)
                proposals.append({"type":"active_mutation", "proposal_idx":len(proposals)+1,"gen":gens,
                                  "parent_hash":before,"canonical_hash":after,"valid":not bool(stats.get("invalid")),
                                  "changed":before != after})
                pool_rows.append(after)
                return out
            ops = gv.Operators(cross=lambda a,b:(copy.deepcopy(a),copy.deepcopy(b)), mutate=mutate)
            # Generate six mutation candidates per child slot; screen to two unique candidates when possible.
            def screen(pool):
                keys = [canonical_key(space, g) for g in pool]
                hashes = [key_fn(g) for g in pool]
                chosen, virtual = [], {}
                for i,k in enumerate(keys):
                    h = hashes[i]
                    if h not in virtual and counts.get(h, 0) < 1:
                        chosen.append(i); virtual[h] = 1
                        if len(chosen) == 2: break
                if len(chosen) < 2:
                    for i in sorted((z for z in range(len(pool)) if z not in chosen),
                                    key=lambda z:(counts.get(hashes[z],0)+virtual.get(hashes[z],0),z)):
                        chosen.append(i); virtual[hashes[i]]=virtual.get(hashes[i],0)+1
                        if len(chosen)==2: break
                for i in chosen:
                    h=hashes[i]; counts[h]=counts.get(h,0)+1
                return pool[chosen[0]], pool[chosen[1]]
            ops.screen, ops.screen_pairs = screen, 6
            gv.evolve_with(pop, ops)
            for e in tracker.events[len(events):]:
                events.append(e)
            # Keep only the exact 68-call prefix; finish a generation consistently, truncate analysis prefix.
        events = tracker.events[:target]
    shared = [(k,float(r["validation_accuracy"])) for k,r in seeded]
    bench = verify.BenchmarkRepeats(cev.inner.nasbench)
    selections = S.select_all(shared, events, bench.validation, finalists_k=4, search_calls_b=68,
                               search_calls_c=68, verify_calls=8, key="%s|v4_3" % seed)
    true_out = {"selected_hash": selections["B_requery"]["chosen"],
                "true_validation": float(sum(bench.validation(selections["B_requery"]["chosen"])) /
                                          len(bench.validation(selections["B_requery"]["chosen"]))) }
    return {"status":"ok", "seed":seed, "search_calls":len(events), "generations":gens,
            "common_hash":R.common_hash(common), "selection":selections["B_requery"], "outcome":true_out,
            "proposal_count":len(proposals), "unique_new":sum(int(x["new_unique"]) for x in events),
            "integrity_flags":[]}, events, proposals


def run(config, stage, out, records, seed_override=None):
    cfg, sha = r41.load_config(config)
    problems=freeze_problems(cfg)
    if stage == "confirmatory" and (problems or "draft" in cfg.get("version", "")):
        raise SystemExit("confirmatory refused: config is not frozen")
    if seed_override is not None and stage != "dev":
        raise SystemExit("seed overrides are allowed only for dev smoke checks")
    seeds=[int(x) for x in seed_override] if seed_override is not None else cfg["statistics"][stage]["seeds"]
    os.makedirs(out,exist_ok=True)
    for d in ("cells","raw","common"): os.makedirs(os.path.join(out,d),exist_ok=True)
    space=nb101.NASBench101Space()
    ga=cfg["ga"]
    if (ga["population_size"],ga["elite_size"],ga["tournament_size"],ga["survivors"],
        ga["mutation_rate_raw"],ga["common_warmup_generations"],space.layer_limit,space.edge_limit) != \
       (R.POP_SIZE,R.POP_KW["elite_size"],R.POP_KW["candidates_per_round"],R.POP_KW["survivors"],0.05,R.WARMUP,7,9):
        raise SystemExit("V4.3 GA/search space parameters differ from the pinned V3/common implementation")
    cev=R.CountingEvaluator(nb101.NASBench101Evaluator(records,space)); key_fn=make_key_fn(space)
    rec_hash=hashlib.sha256(Path(records).read_bytes()).hexdigest()
    manifest={"experiment_id":"v4_3","stage":stage,"config_sha256":sha,"config_version":cfg.get("version"),
              "seeds":seeds,"records_sha256":rec_hash,"code_sha256":{},"python":platform.python_version(),"packages":{}}
    for f in ("selfmade/nb101.py","selfmade/nbcore.py","addons/exp_runner.py","addons/v3_ops.py",
              "v4/src/v4_1/runner.py","v4/src/v4_2/verify.py","v4/src/common/selection.py",
              "v4/src/v4_3/canonical.py","v4/src/v4_3/runner.py"):
        manifest["code_sha256"][f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    for package in ("numpy","scipy","sklearn","tensorflow","yaml"):
        try: manifest["packages"][package]=__import__(package).__version__
        except Exception: manifest["packages"][package]=None
    write_json_atomic(os.path.join(out,"manifest.json"),manifest,overwrite=True)
    for seed in seeds:
        common=R.build_common(seed,space,cev)
        write_json_atomic(os.path.join(out,"common",str(seed)+".json"),{"hash":R.common_hash(common),
            "members":[{"code":g.code,"ops":g.operations,"val":g.fitness} for g in common.members]},overwrite=True)
        for arm in ARMS:
            name=cell_name(arm,seed); cell_path=os.path.join(out,"cells",name+".json")
            if os.path.exists(cell_path): continue
            if arm=="canonical_mut":
                cell,events,props=_canonical_branch(seed,common,space,cev,key_fn,cfg)
            else:
                caps={"target":76,"d1_max_generations":100,"cached_max_generations":1,
                      "cached_proposal_limit":1,"c2_calls":68}
                v41arm="original_vanilla" if arm=="raw_vanilla" else "d1"
                cell,events,props=r41.run_branch(v41arm,seed,common,space,cev,key_fn,cfg,caps)
                seeded=seeded_from_common(common,key_fn,nb101.GenomeNB101)
                shared=[(k,float(r["validation_accuracy"])) for k,r in seeded]
                bench=verify.BenchmarkRepeats(cev.inner.nasbench)
                sel=S.select_all(shared,events,bench.validation,finalists_k=4,search_calls_b=68,
                                 search_calls_c=68,verify_calls=8,key="%s|v4_3"%seed)["B_requery"]
                h=sel["chosen"]; vals=bench.validation(h)
                prefix_gen=events[67].get("generation") if len(events)>67 else None
                prefix_props=[p for p in props if prefix_gen is None or p.get("gen",p.get("generation"))<=prefix_gen]
                events=events[:68]
                cell={"status":"ok","seed":seed,"common_hash":R.common_hash(common),"selection":sel,
                      "outcome":{"selected_hash":h,"true_validation":sum(vals)/len(vals)},
                      "search_calls":len(events),"unique_new":sum(int(x["new_unique"]) for x in events),
                      "proposal_count":sum(1 for p in prefix_props if p.get("type")=="mutation"),"integrity_flags":cell["integrity_flags"]}
            write_json_atomic(cell_path,cell)
            write_jsonl_atomic(os.path.join(out,"raw",name+".evals.jsonl"),events,overwrite=True)
            write_jsonl_atomic(os.path.join(out,"raw",name+".props.jsonl"),props,overwrite=True)
            print(stage,arm,seed,cell.get("search_calls"),cell.get("proposal_count"),flush=True)
    return 0


def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="v4/configs/v4_3.yaml"); p.add_argument("--stage",choices=["dev","confirmatory"],required=True)
    p.add_argument("--out",required=True); p.add_argument("--records",default="datas/nasbench_only108.tfrecord")
    p.add_argument("--seeds",nargs="*",help="dev-only subset for smoke checks")
    a=p.parse_args(); return run(a.config,a.stage,a.out,a.records,a.seeds)

if __name__=="__main__": sys.exit(main() or 0)
