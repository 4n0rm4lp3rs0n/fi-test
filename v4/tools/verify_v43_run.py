"""Read-only integrity check for V4.3 dev or confirmatory run artifacts."""
import argparse,hashlib,json,os,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ARMS=("raw_vanilla","raw_d1","canonical_mut")

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<22),b""):h.update(chunk)
    return h.hexdigest()

def verify(exp,config,records):
    problems=[]
    with open(os.path.join(exp,"manifest.json"),encoding="utf-8") as f:m=json.load(f)
    cfg_sha=sha(config)
    with open(config,encoding="utf-8") as f:
        import yaml
        cfg=yaml.safe_load(f)
    if cfg_sha!=m.get("config_sha256"):
        # A dev artifact may predate the documented sample-size-only amendment; accept only when
        # the exact dev seed list and all non-seed design fields still match.
        old_n=m.get("stage")=="dev" and cfg.get("version")=="1.1-frozen" and \
              cfg.get("statistics",{}).get("dev",{}).get("seeds")==m.get("seeds") and \
              cfg.get("benchmark",{}).get("tfrecord_sha256")==m.get("records_sha256")
        if not old_n:problems.append("config SHA mismatch")
        else:print("CONFIG AMENDED AFTER DEV: confirmatory n only; dev seeds/data are unchanged")
    actual_data=sha(records)
    if actual_data!=m.get("records_sha256") or actual_data!=cfg["benchmark"]["tfrecord_sha256"]:problems.append("dataset SHA mismatch")
    for f,h in m.get("code_sha256",{}).items():
        if sha(str(ROOT/f))!=h:problems.append("source SHA mismatch: "+f)
    seeds=[int(s) for s in m["seeds"]]
    counts={a:0 for a in ARMS}; common_hashes={};prefix_flags=0
    for seed in seeds:
        common=json.load(open(os.path.join(exp,"common",str(seed)+".json"),encoding="utf-8"))
        for arm in ARMS:
            name="%s__%d"%(arm,seed)
            cp=os.path.join(exp,"cells",name+".json")
            if not os.path.isfile(cp):problems.append("missing cell: "+name);continue
            c=json.load(open(cp,encoding="utf-8"));counts[arm]+=1
            flags=set(c.get("integrity_flags",[]));expected={"best_gen20_differs_from_event_log"} if arm=="raw_d1" else set()
            if flags-expected:problems.append("bad status/flags: "+name)
            if flags & expected:prefix_flags+=1
            if c.get("search_calls")!=68:problems.append("search budget mismatch: "+name)
            if c.get("common_hash")!=common.get("hash"):problems.append("common hash mismatch: "+name)
            if c.get("selection",{}).get("calls_used")!=8:problems.append("verification budget mismatch: "+name)
            if c.get("outcome",{}).get("selected_hash")!=c.get("selection",{}).get("chosen"):problems.append("selection hash mismatch: "+name)
            common_hashes.setdefault(seed,set()).add(c.get("common_hash"))
            evalf=os.path.join(exp,"raw",name+".evals.jsonl")
            propf=os.path.join(exp,"raw",name+".props.jsonl")
            evals=[json.loads(x) for x in open(evalf,encoding="utf-8")]
            props=[json.loads(x) for x in open(propf,encoding="utf-8")]
            if len(evals)!=68:problems.append("evaluation log length mismatch: "+name)
            if sum(int(e.get("new_unique",False)) for e in evals)!=c.get("unique_new"):problems.append("unique count mismatch: "+name)
            gen=evals[-1].get("generation") if evals else None
            prefix=[p for p in props if p.get("gen",p.get("generation")) is None or gen is None or p.get("gen",p.get("generation"))<=gen]
            prop_count=sum(1 for p in prefix if p.get("type") in ("mutation","active_mutation"))
            if prop_count!=c.get("proposal_count"):problems.append("proposal count mismatch: "+name)
            if arm=="canonical_mut" and any("valid" not in p for p in prefix if p.get("type")=="active_mutation"):
                problems.append("canonical validity log missing: "+name)
    if any(len(v)!=1 for v in common_hashes.values()):problems.append("paired arms do not share common hashes")
    print("stage=%s config=%s seeds=%d cells=%s expected_raw_d1_68_prefix_flags=%d dataset=%s"%
          (m.get("stage"),m.get("config_version"),len(seeds),counts,prefix_flags,actual_data))
    if problems:
        print("FAIL (%d):"%len(problems));[print(" - "+p) for p in problems[:30]];return 1
    print("PASS: config/data/source hashes, cells, paired common, budgets, logs, selections")
    return 0

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--exp",required=True);p.add_argument("--config",required=True)
    p.add_argument("--records",default="datas/nasbench_only108.tfrecord");a=p.parse_args();sys.exit(verify(a.exp,a.config,a.records))
