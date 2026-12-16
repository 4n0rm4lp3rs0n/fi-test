"""Gate 0 post-hoc replay on historical D1 proposal pools.

Two-phase contract: `score` writes predictions without target labels; `analyze`
joins the frozen predictions to benchmark outcomes and computes Gate 0 metrics.
This does not alter any V4 confirmatory result.
"""
from __future__ import print_function
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[3]
for p in (str(ROOT),str(ROOT/"v4"/"src"),str(ROOT/"v4"/"src"/"v4_4")):
    if p not in sys.path: sys.path.insert(0,p)

import analyze as v44

SEED=20261209
CUTOFF=0.0028620205218006767
ELITE_THRESHOLD=0.933259904384613
HIGH_REGION=0.93
N_CALLS=68
K=1
M=6

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def norm_hash(x):
    if isinstance(x,bytes): return x.decode("ascii")
    if hasattr(x,"decode"):
        try:return x.decode("ascii")
        except Exception:pass
    return str(x)

def read_jsonl(path):
    with open(path,encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def fit_external_models(exp):
    z=np.load(os.path.join(exp,"features.npz"),allow_pickle=False)
    hashes=[norm_hash(x) for x in z["hashes"]]
    h2i={h:i for i,h in enumerate(hashes)}
    raw=z["raw"].astype(float); structural=z["structural"].astype(float)
    target=z["target"].astype(float); bucket=z["bucket"]
    train=np.where(bucket<=7)[0]; hold=np.where(bucket==9)[0]
    threshold=float(np.quantile(target[train],.90)); labels=(target>=threshold).astype(int)
    fit_hashes=[x.strip() for x in open(os.path.join(exp,"results","train_fit_hashes.txt"),encoding="utf-8") if x.strip()]
    fit_idx=np.asarray([h2i[x] for x in fit_hashes],dtype=int)
    saved=np.load(os.path.join(exp,"results","holdout_predictions.npz"),allow_pickle=False)
    models={}; scores={}
    for kind,X in (("structural",structural),("raw",raw)):
        est=v44.model("random_forest","class",kind)
        est.fit(X[fit_idx],labels[fit_idx])
        models[kind]=est
        pred=est.predict_proba(X[hold])[:,1]
        key=kind+"__random_forest__class"
        maxdiff=float(np.max(np.abs(pred-saved[key])))
        if maxdiff>1e-12:
            raise RuntimeError("reconstructed %s holdout scores differ: %.17g"%(kind,maxdiff))
        scores[kind+"_holdout_max_abs_diff"]=maxdiff
    # Reproduce the frozen structural OOF q30 cutoff; this is an integrity check.
    from sklearn.model_selection import StratifiedKFold
    Xfit=structural[fit_idx]; yfit=labels[fit_idx]; oof=np.zeros(len(fit_idx))
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for tr,va in cv.split(np.zeros(len(yfit)),yfit):
        m=v44.model("random_forest","class","structural")
        m.fit(Xfit[tr],yfit[tr]); oof[va]=m.predict_proba(Xfit[va])[:,1]
    cutoff=float(np.quantile(oof,.30)); scores["reconstructed_oof_q30"]=cutoff
    if abs(cutoff-CUTOFF)>1e-12:
        raise RuntimeError("reconstructed V4.4 q30 cutoff differs: %.17g vs %.17g"%(cutoff,CUTOFF))
    scores.update({"dataset_threshold":threshold,"train_fit_rows":len(fit_idx),"holdout_rows":len(hold)})
    return z,h2i,models,scores

def pools_from_events(rows):
    """Rebuild the 12-child D1 screen pools from the ordered 6-pair m=6 log."""
    # Current V4 logs also persist the fully materialized pool and chosen slots.
    # Prefer this audit record; the ordered operator events are retained as the
    # source for proposal provenance and as a fallback for older logs.
    markers=[r for r in rows if r.get("type")=="d1_pool"]
    if markers:
        out=[]
        for slot,r in enumerate(markers):
            candidates=[]
            for c in r.get("pool",[]):
                candidates.append({"hash":str(c["hash"]),"proposal_idx":int(c.get("idx",-1)),"event":c})
            out.append({"generation":int(r.get("gen",-1)),"slot":slot,"candidates":candidates,
                        "logged_chosen":list(r.get("chosen",[]))})
        return out
    bygen={}
    for r in rows: bygen.setdefault(int(r.get("gen",-1)),[]).append(r)
    out=[]
    for gen,events in sorted(bygen.items()):
        i=0; slot=0
        while i<len(events):
            candidates=[]; attempts=0
            while attempts<M:
                if i>=len(events) or events[i].get("type")!="crossover":
                    raise RuntimeError("cannot reconstruct D1 pool: expected crossover at gen=%s row=%d"%(gen,i))
                cross=events[i]; i+=1; attempts+=1
                if cross.get("failed"):
                    continue
                for _ in range(2):
                    if i>=len(events) or events[i].get("type")!="mutation":
                        raise RuntimeError("missing mutation following successful crossover gen=%s"%gen)
                    r=events[i]; i+=1
                    h=r.get("after_hash")
                    if h is None: raise RuntimeError("mutation has no after_hash")
                    candidates.append({"hash":str(h),"proposal_idx":int(r.get("proposal_idx",-1)),"event":r})
            out.append({"generation":gen,"slot":slot,"candidates":candidates})
            slot+=1
    return out

def d1_screen(pool,counts):
    keys=[c["hash"] for c in pool]
    virtual={};chosen=[]
    for i,h in enumerate(keys):
        if counts.get(h,0)+virtual.get(h,0)<K:
            chosen.append(i);virtual[h]=virtual.get(h,0)+1
            if len(chosen)==2:break
    if len(chosen)<2:
        rest=sorted((i for i in range(len(pool)) if i not in chosen),
                    key=lambda i:(counts.get(keys[i],0)+virtual.get(keys[i],0),i))
        for i in rest:
            chosen.append(i);virtual[keys[i]]=virtual.get(keys[i],0)+1
            if len(chosen)==2:break
    for i in chosen:
        h=keys[i];counts[h]=counts.get(h,0)+1
    return chosen

def stream_specs():
    v41=ROOT/"v4"/"experiments"/"v4_1"/"confirmatory"
    v43=ROOT/"v4_runs"/"v4_3"/"confirmatory180"
    out=[]
    for cell in sorted((v41/"cells").glob("d1__*.json")):
        seed=int(cell.stem.split("__")[-1]); stem="d1__"+str(seed)
        out.append({"stream":"v4_1","seed":seed,"root":str(v41),"props":str(v41/"raw"/(stem+".props.jsonl")),
                    "evals":str(v41/"raw"/(stem+".evals.jsonl")),"cell":str(cell),"common":str(v41/"common"/(str(seed)+".json"))})
    for cell in sorted((v43/"cells").glob("raw_d1__*.json")):
        seed=int(cell.stem.split("__")[-1]); stem="raw_d1__"+str(seed)
        out.append({"stream":"v4_3","seed":seed,"root":str(v43),"props":str(v43/"raw"/(stem+".props.jsonl")),
                    "evals":str(v43/"raw"/(stem+".evals.jsonl")),"cell":str(cell),"common":str(v43/"common"/(str(seed)+".json"))})
    return out

def replay_common(seed,common_path,cev,space,R,v3_ops):
    stored=json.load(open(common_path,encoding="utf-8"))
    common=R.build_common(seed,space,cev)
    ch=R.common_hash(common)
    expected=stored.get("hash",stored.get("common_hash"))
    if ch!=expected: raise RuntimeError("common replay mismatch seed=%d: %s != %s"%(seed,ch,expected))
    counts=v3_ops.common_counts(common,space)
    return common,counts,ch

def score_stage(exp,out,records):
    os.makedirs(out,exist_ok=True)
    z,h2i,models,mmeta=fit_external_models(exp)
    # Load the benchmark once solely to replay the shared initialization and D1 counters.
    from selfmade import nb101
    from addons import exp_runner as R
    from addons import v3_ops
    space=nb101.NASBench101Space()
    cev=R.CountingEvaluator(nb101.NASBench101Evaluator(records,space))
    score_rows=[]; prediction_hashes=set(); stream_meta=[]; pool_id_global=0
    for spec in stream_specs():
        if not all(os.path.exists(spec[k]) for k in ("props","evals","cell","common")):
            raise RuntimeError("missing input for %s seed %s"%(spec["stream"],spec["seed"]))
        common,counts,common_hash=replay_common(spec["seed"],spec["common"],cev,space,R,v3_ops)
        props=read_jsonl(spec["props"]); evals=read_jsonl(spec["evals"])
        evals=[e for e in evals if int(e.get("call_idx",999999))<=N_CALLS]
        pools=pools_from_events(props)
        eval_idx=0; pools_used=0; selected_total=0
        for pool in pools:
            if eval_idx>=len(evals): break
            cand=pool["candidates"]
            # evolve_with skips screening if the crossover pool has fewer than two children.
            if len(cand)<2:
                continue
            pre_counts=dict(counts)
            chosen=d1_screen(cand,counts)
            if pool.get("logged_chosen") is not None and chosen!=pool["logged_chosen"]:
                raise RuntimeError("D1 logged choice replay mismatch stream=%s seed=%d gen=%d slot=%d: %s != %s"%
                    (spec["stream"],spec["seed"],pool["generation"],pool["slot"],chosen,pool["logged_chosen"]))
            if not chosen:
                continue
            take=min(len(chosen),len(evals)-eval_idx)
            actual=[str(evals[eval_idx+j]["canonical_hash"]) for j in range(take)]
            expected=[cand[i]["hash"] for i in chosen[:take]]
            if actual!=expected:
                raise RuntimeError("D1 pool replay mismatch stream=%s seed=%d gen=%d slot=%d call=%d: %s != %s"%
                    (spec["stream"],spec["seed"],pool["generation"],pool["slot"],eval_idx+1,expected,actual))
            # Candidate eligibility is evaluated against the true pre-screen state.
            eligible=[];seen=set()
            for c in cand:
                h=c["hash"]
                if h in seen or pre_counts.get(h,0)>=K: continue
                seen.add(h); eligible.append(c)
            eligible_positions={int(c["proposal_idx"]) for c in eligible}
            for c in cand:
                prediction_hashes.add(c["hash"])
            cell=json.load(open(spec["cell"],encoding="utf-8"))
            selection=cell.get("selection",{})
            for f in selection.get("finalists",[]): prediction_hashes.add(str(f.get("hash")))
            for fkey in ("c1_unique76","c2_calls76"):
                f=cell.get(fkey,{})
                if f.get("selected_hash"): prediction_hashes.add(str(f["selected_hash"]))
            for j,cidx in enumerate(chosen[:take]):
                evalrow=evals[eval_idx+j]; h=cand[cidx]["hash"]
                prediction_hashes.add(h)
                score_rows.append({"stream":spec["stream"],"seed":spec["seed"],"generation":pool["generation"],
                    "pool_slot":pool["slot"],"pool_id":pool_id_global,"proposal_hash":h,"proposal_position":cidx,
                    "call_idx":eval_idx+j+1,"selected_by_d1":True,"eligible_unique_count":len(eligible),
                    "d1_eligible":cidx in eligible_positions})
            # Non-selected candidates in this screen pool have scores too, for rank and replacement diagnostics.
            for cidx,c in enumerate(cand):
                row={"stream":spec["stream"],"seed":spec["seed"],"generation":pool["generation"],
                    "pool_slot":pool["slot"],"pool_id":pool_id_global,"proposal_hash":c["hash"],
                    "proposal_position":cidx,"call_idx":None,"selected_by_d1":False,
                    "eligible_unique_count":len(eligible),"d1_eligible":cidx in eligible_positions}
                score_rows.append(row); prediction_hashes.add(c["hash"])
            eval_idx+=take; pools_used+=1; selected_total+=take; pool_id_global+=1
        if eval_idx!=len(evals): raise RuntimeError("only replayed %d/%d D1 calls for %s seed %d"%(eval_idx,len(evals),spec["stream"],spec["seed"]))
        stream_meta.append({"stream":spec["stream"],"seed":spec["seed"],"common_hash":common_hash,
                            "search_calls_replayed":eval_idx,"pools_used":pools_used,"selected_count":selected_total,
                            "proposal_log_sha256":sha(spec["props"]),"eval_log_sha256":sha(spec["evals"])})
        if len(stream_meta)%20==0: print("replayed streams",len(stream_meta),"of",len(stream_specs()),flush=True)
    # Add finalists and selected hashes from all cells, including candidates absent from a truncated proposal tail.
    for spec in stream_specs():
        cell=json.load(open(spec["cell"],encoding="utf-8")); sel=cell.get("selection",{})
        for f in sel.get("finalists",[]): prediction_hashes.add(str(f.get("hash")))
        for key in ("c1_unique76","c2_calls76"):
            if cell.get(key,{}).get("selected_hash"): prediction_hashes.add(str(cell[key]["selected_hash"]))
        if cell.get("outcome",{}).get("selected_hash"): prediction_hashes.add(str(cell["outcome"]["selected_hash"]))
    missing=sorted(h for h in prediction_hashes if h not in h2i)
    matched=sorted(h for h in prediction_hashes if h in h2i)
    if len(matched)/float(max(1,len(prediction_hashes)))<.95:
        raise RuntimeError("feature hash coverage below 95%%: %d/%d"%(len(matched),len(prediction_hashes)))
    scored_hashes=[]; raw_scores=[];struct_scores=[]
    idx=np.asarray([h2i[h] for h in matched],dtype=int)
    for start in range(0,len(idx),10000):
        part=idx[start:start+10000]
        raw_scores.extend(models["raw"].predict_proba(z["raw"][part].astype(float))[:,1].tolist())
        struct_scores.extend(models["structural"].predict_proba(z["structural"][part].astype(float))[:,1].tolist())
        scored_hashes.extend(matched[start:start+10000])
    pred_path=os.path.join(out,"predictions.jsonl")
    with open(pred_path,"w",encoding="utf-8",newline="\n") as f:
        for h,rs,ss in zip(scored_hashes,raw_scores,struct_scores):
            f.write(json.dumps({"hash":h,"raw_rf_score":float(rs),"structural_rf_score":float(ss)},sort_keys=True)+"\n")
    predmap={r["hash"]:r for r in (json.loads(x) for x in open(pred_path,encoding="utf-8"))}
    score_path=os.path.join(out,"proposal_scores.jsonl")
    with open(score_path,"w",encoding="utf-8",newline="\n") as f:
        for row in score_rows:
            h=row["proposal_hash"]
            row.update(predmap.get(h,{}))
            f.write(json.dumps(row,sort_keys=True)+"\n")
    manifest={"gate0_prereg_sha256":sha(ROOT/"v4"/"reports"/"09_gate0_preregistration.md"),
      "feature_archive_sha256":sha(Path(exp)/"features.npz"),"v4_4_analysis_manifest_sha256":sha(Path(exp)/"results"/"analysis_manifest.json"),
      "gate0_code_sha256":sha(__file__),"records_sha256":sha(records),"python":sys.version,
      "reconstruction":mmeta,"proposal_score_sha256":sha(score_path),"prediction_score_sha256":sha(pred_path),
      "unique_proposal_hashes":len(prediction_hashes),"scored_hashes":len(matched),"missing_hashes":len(missing),
      "missing_hash_sample":missing[:20],"streams":stream_meta,"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    with open(os.path.join(out,"score_manifest.json"),"w",encoding="utf-8") as f: json.dump(manifest,f,indent=2,sort_keys=True)
    print("SCORES_WRITTEN streams=%d proposal_rows=%d unique_hashes=%d coverage=%.4f"%
          (len(stream_meta),len(score_rows),len(matched),len(matched)/float(max(1,len(prediction_hashes)))))

def analyze_stage(exp,out):
    z=np.load(os.path.join(exp,"features.npz"),allow_pickle=False)
    hashes=[norm_hash(x) for x in z["hashes"]]; h2i={h:i for i,h in enumerate(hashes)}
    target=z["target"].astype(float)
    pred={}
    with open(os.path.join(out,"predictions.jsonl"),encoding="utf-8") as f:
        for line in f:
            x=json.loads(line);pred[x["hash"]]=x
    proposals=[json.loads(x) for x in open(os.path.join(out,"proposal_scores.jsonl"),encoding="utf-8") if x.strip()]
    # Verify score file is unchanged before opening outcome labels for analysis.
    m=json.load(open(os.path.join(out,"score_manifest.json"),encoding="utf-8"))
    if sha(os.path.join(out,"proposal_scores.jsonl"))!=m["proposal_score_sha256"] or sha(os.path.join(out,"predictions.jsonl"))!=m["prediction_score_sha256"]:
        raise RuntimeError("prediction artifact hash mismatch; refusing to join outcomes")
    pools={}
    for p in proposals:
        pools.setdefault((p["stream"],int(p["seed"]),int(p["pool_id"])),[]).append(p)
    pool_metrics=[]; call_rows=[]
    for key,rows in pools.items():
        allrows=rows
        unique={}
        for r in sorted(rows,key=lambda a:a["proposal_position"]):
            h=r["proposal_hash"]
            if h not in h2i or h in unique or not r.get("d1_eligible",False): continue
            unique[h]=r
        rows=list(unique.values())
        eligible=[]
        # Eligibility is encoded from the D1 pool counter reconstruction below: candidates repeated
        # in the pool remain represented once; feature coverage and evaluated labels are checked here.
        # The score-stage pool's selected proposals are the empirical D1 anchors.
        for r in rows:
            i=h2i[r["proposal_hash"]]
            r["target_mean_val"]=float(target[i])
            r["elite"]=bool(target[i]>=ELITE_THRESHOLD)
            r["high_region"]=bool(target[i]>=HIGH_REGION)
            eligible.append(r)
        if len(eligible)>=2:
            t=target[[h2i[r["proposal_hash"]] for r in eligible]]
            sm=spearmanr([r["structural_rf_score"] for r in eligible],t).correlation if len(eligible)>=4 else np.nan
            rm=spearmanr([r["raw_rf_score"] for r in eligible],t).correlation if len(eligible)>=4 else np.nan
            hs=[r for r in eligible if r["high_region"]]
            sh=spearmanr([r["structural_rf_score"] for r in hs],[r["target_mean_val"] for r in hs]).correlation if len(hs)>=4 else None
            rh=spearmanr([r["raw_rf_score"] for r in hs],[r["target_mean_val"] for r in hs]).correlation if len(hs)>=4 else None
            labels=np.asarray([int(r["elite"]) for r in eligible])
            auc_s=roc_auc_score(labels,[r["structural_rf_score"] for r in eligible]) if len(set(labels.tolist()))==2 else None
            auc_r=roc_auc_score(labels,[r["raw_rf_score"] for r in eligible]) if len(set(labels.tolist()))==2 else None
            pool_metrics.append({"stream":key[0],"seed":key[1],"pool_id":key[2],"n_unique":len(eligible),
              "structural_spearman":float(sm) if np.isfinite(sm) else None,"raw_spearman":float(rm) if np.isfinite(rm) else None,
              "structural_high_region_spearman":float(sh) if sh is not None and np.isfinite(sh) else None,
              "raw_high_region_spearman":float(rh) if rh is not None and np.isfinite(rh) else None,
              "structural_within_pool_auc":float(auc_s) if auc_s is not None else None,
              "raw_within_pool_auc":float(auc_r) if auc_r is not None else None,
              "elite_count":int(sum(r["elite"] for r in eligible))})
        for r in allrows:
            if r.get("selected_by_d1"):
                i=h2i.get(r["proposal_hash"])
                if i is not None:
                    call_rows.append({"stream":r["stream"],"seed":r["seed"],"call_idx":r["call_idx"],
                      "pool_id":r["pool_id"],"hash":r["proposal_hash"],"score":r["structural_rf_score"],
                      "target_mean_val":float(target[i]),"elite":bool(target[i]>=ELITE_THRESHOLD)})
    recoverable_by_seed={}
    for key,allrows in pools.items():
        unique={}
        for r in sorted(allrows,key=lambda a:a["proposal_position"]):
            unique.setdefault(r["proposal_hash"],r)
        poolrows=list(unique.values())
        selected=[r for r in poolrows if r.get("selected_by_d1")]
        recoverable=0
        for r in selected:
            if r["structural_rf_score"]>=CUTOFF: continue
            if any(q.get("d1_eligible") and q["structural_rf_score"]>=CUTOFF and
                   q["proposal_hash"]!=r["proposal_hash"] and not q.get("selected_by_d1") for q in poolrows):
                recoverable+=1
        entry=recoverable_by_seed.setdefault((key[0],key[1]),{"calls":0,"recoverable":0})
        entry["calls"]+=len(selected); entry["recoverable"]+=recoverable
    per_seed={}
    for stream in sorted(set(r["stream"] for r in call_rows)):
        seeds=sorted(set(r["seed"] for r in call_rows if r["stream"]==stream))
        for seed in seeds:
            rows=[r for r in call_rows if r["stream"]==stream and r["seed"]==seed]
            low=sum(r["score"]<CUTOFF for r in rows)
            rec=recoverable_by_seed.get((stream,seed),{"calls":len(rows),"recoverable":0})
            per_seed[(stream,seed)]={"calls":len(rows),"below_cutoff":low,"below_share":low/float(max(1,len(rows))),
              "recoverable_calls":rec["recoverable"],"recoverable_share":rec["recoverable"]/float(N_CALLS)}
    # Pool association summarized equally by seed, then equally across seeds.
    seed_rho={}
    for stream in ("v4_1","v4_3"):
        for seed in sorted(set(p["seed"] for p in pool_metrics if p["stream"]==stream)):
            vals=[p["structural_spearman"] for p in pool_metrics if p["stream"]==stream and p["seed"]==seed and p["structural_spearman"] is not None]
            if vals: seed_rho[(stream,seed)]=float(np.mean(vals))
    summary={}
    for stream in ("v4_1","v4_3"):
        cs=[v["below_share"] for (s,_),v in per_seed.items() if s==stream]
        recs=[v["recoverable_share"] for (s,_),v in per_seed.items() if s==stream]
        rs=[v for (s,_),v in seed_rho.items() if s==stream]
        high_r=[]; seed_auc=[]; auc_pools=[]
        for seed in sorted(set(p["seed"] for p in pool_metrics if p["stream"]==stream)):
            rows=[p for p in pool_metrics if p["stream"]==stream and p["seed"]==seed]
            hv=[p["structural_high_region_spearman"] for p in rows if p["structural_high_region_spearman"] is not None]
            av=[p["structural_within_pool_auc"] for p in rows if p["structural_within_pool_auc"] is not None]
            if hv: high_r.append(float(np.mean(hv)))
            if av: seed_auc.append(float(np.mean(av)))
        auc_pools=[p["structural_within_pool_auc"] for p in pool_metrics if p["stream"]==stream and p["structural_within_pool_auc"] is not None]
        summary[stream]={"n_seeds":len(cs),"mean_below_cutoff_call_share":float(np.mean(cs)) if cs else None,
          "median_below_cutoff_call_share":float(np.median(cs)) if cs else None,
          "mean_recoverable_call_share":float(np.mean(recs)) if recs else None,
          "median_recoverable_call_share":float(np.median(recs)) if recs else None,
          "mean_within_pool_spearman_by_seed":float(np.mean(rs)) if rs else None,
          "median_within_pool_spearman_by_seed":float(np.median(rs)) if rs else None,
          "mean_high_region_spearman_by_seed":float(np.mean(high_r)) if high_r else None,
          "mean_within_pool_auc_by_seed":float(np.mean(seed_auc)) if seed_auc else None,
          "eligible_pools_with_both_elite_classes":len(auc_pools),
          "mean_within_pool_auc_over_eligible_pools":float(np.mean(auc_pools)) if auc_pools else None,
          "pools_with_spearman":sum(1 for p in pool_metrics if p["stream"]==stream and p["structural_spearman"] is not None),
          "pools_high_region_spearman":sum(1 for p in pool_metrics if p["stream"]==stream and p["structural_high_region_spearman"] is not None)}
    # Finalist outcomes: V4.3 stores four B_requery finalists; V4.1 reports selected architecture only.
    finalists=[]; v43root=ROOT/"v4_runs"/"v4_3"/"confirmatory180"/"cells"; v41root=ROOT/"v4"/"experiments"/"v4_1"/"confirmatory"/"cells"
    for cellpath in list(v43root.glob("raw_d1__*.json"))+list(v41root.glob("d1__*.json")):
        c=json.load(open(cellpath,encoding="utf-8")); stream="v4_3" if c.get("search_calls")==68 else "v4_1"
        fs=c.get("selection",{}).get("finalists",[])
        if fs:
            items=[(str(f.get("hash")),"finalist") for f in fs]
        else:
            h=c.get("c2_calls76",{}).get("selected_hash")
            items=[(str(h),"selected_only")] if h else []
        for h,role in items:
            if h not in h2i or h not in pred: continue
            y=float(target[h2i[h]]);score=float(pred[h]["structural_rf_score"])
            finalists.append({"stream":stream,"seed":int(c["seed"]),"hash":h,"role":role,"target_mean_val":y,
              "elite":bool(y>=ELITE_THRESHOLD),"score":score,"veto":bool(score<CUTOFF)})
    elitefs=[r for r in finalists if r["elite"] and r["role"]=="finalist"]
    # Bootstrap over per-seed means for descriptive uncertainty.
    rng=np.random.RandomState(0); boot={}; recoverable_boot={}
    for stream in ("v4_1","v4_3"):
        vals=[v["below_share"] for (s,_),v in per_seed.items() if s==stream]
        if vals:
            arr=np.asarray(vals); ix=rng.randint(0,len(arr),(2000,len(arr))); boot[stream]=[float(np.quantile(np.mean(arr[ix],axis=1),.025)),float(np.quantile(np.mean(arr[ix],axis=1),.975))]
        vals=[v["recoverable_share"] for (s,_),v in per_seed.items() if s==stream]
        if vals:
            arr=np.asarray(vals); ix=rng.randint(0,len(arr),(2000,len(arr))); recoverable_boot[stream]=[float(np.quantile(np.mean(arr[ix],axis=1),.025)),float(np.quantile(np.mean(arr[ix],axis=1),.975))]
    outdata={"n_predictions":len(pred),"score_manifest_sha256":sha(os.path.join(out,"score_manifest.json")),
      "cutoff":CUTOFF,"elite_threshold":ELITE_THRESHOLD,"high_region_threshold":HIGH_REGION,
      "summary_by_stream":summary,"below_cutoff_call_share_ci95":boot,
      "recoverable_call_share_ci95":recoverable_boot,
      "call_counts_by_stream":{s:sum(v["calls"] for (st,_),v in per_seed.items() if st==s) for s in ("v4_1","v4_3")},
      "finalist_false_veto":{"n_true_elite_finalists":len(elitefs),"false_vetoes":sum(r["veto"] for r in elitefs),
        "rate":float(np.mean([r["veto"] for r in elitefs])) if elitefs else None},
      "selected_architecture_false_veto":{"n":sum(r["role"]=="selected_only" for r in finalists),
        "vetoes":sum(r["veto"] for r in finalists if r["role"]=="selected_only")},
      "pool_coverage":len(pool_metrics),"pool_metrics":pool_metrics,"finalists":finalists,
      "call_rows":call_rows}
    with open(os.path.join(out,"gate0_results.json"),"w",encoding="utf-8") as f: json.dump(outdata,f,indent=2,sort_keys=True)
    print(json.dumps({k:v for k,v in outdata.items() if k not in ("pool_metrics","finalists","call_rows")},indent=2,sort_keys=True))

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="stage",required=True)
    s=sub.add_parser("score");s.add_argument("--exp",default="v4_runs/v4_4");s.add_argument("--out",default="v4_runs/gate0")
    s.add_argument("--records",default="datas/nasbench_only108.tfrecord")
    a=sub.add_parser("analyze");a.add_argument("--exp",default="v4_runs/v4_4");a.add_argument("--out",default="v4_runs/gate0")
    args=p.parse_args()
    if args.stage=="score": score_stage(args.exp,args.out,args.records)
    else: analyze_stage(args.exp,args.out)
if __name__=="__main__": main()
