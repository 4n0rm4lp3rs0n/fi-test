"""Analyze V4.3 paired endpoints and emit dev/confirmatory report artifacts."""
from __future__ import print_function
import argparse, json, math, os
import numpy as np
from scipy.stats import wilcoxon, norm

ARMS=("raw_vanilla","raw_d1","canonical_mut")

def _ci(x, seed=0, n=20000):
    x=np.asarray(x,dtype=float); rng=np.random.RandomState(seed)
    b=np.mean(x[rng.randint(0,len(x),(n,len(x)))],axis=1)
    return [float(np.quantile(b,.025)),float(np.quantile(b,.975))]

def _p(x):
    try: return float(wilcoxon(np.asarray(x,dtype=float),zero_method="wilcox",alternative="two-sided").pvalue)
    except ValueError: return 1.0

def _holm(ps):
    order=np.argsort(ps); adj=np.empty(len(ps)); carry=0.0; n=len(ps)
    for rank,i in enumerate(order):
        carry=max(carry,(n-rank)*ps[i]); adj[i]=min(1.0,carry)
    return adj.tolist()

def analyze(exp,out):
    cells=os.path.join(exp,"cells"); data={a:{} for a in ARMS}
    for arm in ARMS:
        for fn in os.listdir(cells):
            if not fn.startswith(arm+"__") or not fn.endswith(".json"): continue
            with open(os.path.join(cells,fn),encoding="utf-8") as f: c=json.load(f)
            seed=int(c["seed"])
            flags=set(c.get("integrity_flags",[]))
            allowed={"best_gen20_differs_from_event_log"} if arm=="raw_d1" else set()
            if c.get("status")!="ok" or (flags-allowed): raise ValueError("bad cell: "+fn)
            if c["search_calls"]!=68 or c["proposal_count"]<=0: raise ValueError("budget mismatch: "+fn)
            data[arm][seed]=c
    seeds=sorted(set.intersection(*[set(data[a]) for a in ARMS]))
    if not seeds: raise ValueError("no complete paired seeds")
    eff={a:np.array([data[a][s]["unique_new"]/float(data[a][s]["proposal_count"]) for s in seeds]) for a in ARMS}
    qual={a:np.array([data[a][s]["outcome"]["true_validation"] for s in seeds]) for a in ARMS}
    contrasts={"efficiency":eff["canonical_mut"]-eff["raw_d1"],"quality":qual["canonical_mut"]-qual["raw_d1"]}
    rawp=[_p(contrasts[k]) for k in ("efficiency","quality")]; holm=_holm(rawp)
    summary={"n":len(seeds),"seeds":seeds,"primary":{"efficiency":{},"quality":{}},"arms":{},"decision":{},"mde80":{},"projected_power_n75":{},"projected_power_n180":{},
             "integrity":{"expected_raw_d1_prefix_flags":int(sum("best_gen20_differs_from_event_log" in data["raw_d1"][s].get("integrity_flags",[]) for s in seeds))}}
    for key,arr in (("efficiency",eff),("quality",qual)):
        for arm,x in arr.items():
            summary["arms"].setdefault(arm,{})[key]={"mean":float(np.mean(x)),"sd":float(np.std(x,ddof=1)),"median":float(np.median(x))}
    for i,k in enumerate(("efficiency","quality")):
        x=contrasts[k]
        summary["primary"][k]={"contrast":"canonical_mut - raw_d1","mean":float(np.mean(x)),"ci95":_ci(x),
            "wilcoxon_p":rawp[i],"holm_p":holm[i],"wins":int(np.sum(x>0)),"ties":int(np.sum(x==0)),
            "losses":int(np.sum(x<0)),"wilcoxon_effective_n":int(np.sum(x!=0))}
        if len(x)>1:
            sd=float(np.std(x,ddof=1)); alpha_crit=norm.ppf(.9875)  # conservative two-endpoint Bonferroni proxy for Holm
            summary["mde80"][k]=float((alpha_crit+norm.ppf(.8))*sd/math.sqrt(len(x)))
            delta=float(np.mean(x))
            for nproj,keyout in ((75,"projected_power_n75"),(180,"projected_power_n180")):
                lam=abs(delta)*math.sqrt(nproj)/sd if sd else float("inf")
                summary[keyout][k]=float(1-norm.cdf(alpha_crit-lam)+norm.cdf(-alpha_crit-lam)) if sd else 1.0
        else:
            summary["mde80"][k]=None; summary["projected_power_n75"][k]=None;summary["projected_power_n180"][k]=None
    lower=summary["primary"]["quality"]["ci95"][0]
    if len(contrasts["quality"])>1:
        qsd=float(np.std(contrasts["quality"],ddof=1)); qshift=float(np.mean(contrasts["quality"])-(-0.0005))
        qlambda=qshift*math.sqrt(75)/qsd if qsd else float("inf")
        summary["projected_power_n75"]["quality_noninferiority"]=float(norm.cdf(qlambda-norm.ppf(.975))) if qsd else 1.0
        qlambda180=qshift*math.sqrt(180)/qsd if qsd else float("inf")
        summary["projected_power_n180"]["quality_noninferiority"]=float(norm.cdf(qlambda180-norm.ppf(.975))) if qsd else 1.0
    summary["decision"]={"quality_noninferiority_margin":-0.0005,"quality_noninferiority_pass":bool(lower>-0.0005),
        "efficiency_improved":bool(summary["primary"]["efficiency"]["ci95"][0]>0 and holm[0]<.05),
        "both_primary_tests_holm_below_0_05":bool(max(holm)<.05)}
    summary["decision"]["supported_bundle_hypothesis"]=bool(summary["decision"]["quality_noninferiority_pass"] and summary["decision"]["efficiency_improved"] and max(holm)<.05)
    os.makedirs(out,exist_ok=True)
    with open(os.path.join(out,"analysis.json"),"w",encoding="utf-8") as f: json.dump(summary,f,indent=2,sort_keys=True)
    lines=["# V4.3 paired analysis","","Seeds: %d"%len(seeds),"","Paired bootstrap 95% CIs use 20,000 draws and seed 0.","",
      "| Primary endpoint | Mean difference (canonical_mut − raw_d1) | 95% CI | Wilcoxon p | Holm p |","|---|---:|---:|---:|---:|"]
    for k in ("efficiency","quality"):
        z=summary["primary"][k]; lines.append("| %s | %.6g | [%.6g, %.6g] | %.6g | %.6g |"%(k,z["mean"],z["ci95"][0],z["ci95"][1],z["wilcoxon_p"],z["holm_p"]))
    lines += ["","Quality non-inferiority: %s (lower CI %.6g; margin −0.0005)."%("PASS" if summary["decision"]["quality_noninferiority_pass"] else "NOT ESTABLISHED",lower),
      "", "MDE80 by endpoint (Holm-conservative normal approximation): efficiency %.6g; quality %.6g."%(summary["mde80"].get("efficiency",float("nan")),summary["mde80"].get("quality",float("nan"))),
      "Projected power at n=75: efficiency %.3f; quality superiority %.3f; quality NI %.3f. At n=180: efficiency %.3f; quality superiority %.3f; quality NI %.3f."%
      (summary["projected_power_n75"].get("efficiency",float("nan")),summary["projected_power_n75"].get("quality",float("nan")),summary["projected_power_n75"].get("quality_noninferiority",float("nan")),
       summary["projected_power_n180"].get("efficiency",float("nan")),summary["projected_power_n180"].get("quality",float("nan")),summary["projected_power_n180"].get("quality_noninferiority",float("nan"))),
      "", "Expected V4.1 prefix flag on raw_d1: %d seeds; V4.3 verifier allowed only this known 68-call-prefix flag."%summary["integrity"]["expected_raw_d1_prefix_flags"],
      "","This estimates the canonical mutation operator bundle; it does not isolate representation from operator effects.",""]
    with open(os.path.join(out,"analysis.md"),"w",encoding="utf-8") as f: f.write("\n".join(lines))
    print("paired seeds=%d efficiency=%+.6g quality=%+.6g"%(len(seeds),summary["primary"]["efficiency"]["mean"],summary["primary"]["quality"]["mean"]))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--exp",required=True);p.add_argument("--out",required=True);a=p.parse_args();analyze(a.exp,a.out)
