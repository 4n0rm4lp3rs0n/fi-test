from __future__ import print_function
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[3]
G0=ROOT/'v4_runs'/'gate0'
EXP=ROOT/'v4_runs'/'v4_4'
OUT=G0/'audit'
CUTOFF=0.0028620205218006767
ELITE=0.933259904384613
HIGH=0.93
N_CALLS=68
TIERS=('N_union_H','H','ALL')
STREAMS=('v4_1','v4_3')
MODELS=('structural','raw')
METRICS=('spearman','high_region_spearman','auc')

def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def load_jsonl(p):
    with open(str(p),encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]

def boot_mean(values,seed=0,B=2000):
    arr=np.asarray(values,dtype=float)
    arr=arr[np.isfinite(arr)]
    if not len(arr):return {'n':0,'mean':None,'median':None,'ci95':None}
    rng=np.random.RandomState(seed)
    ix=rng.randint(0,len(arr),(B,len(arr)))
    means=np.mean(arr[ix],axis=1)
    return {'n':int(len(arr)),'mean':float(np.mean(arr)),'median':float(np.median(arr)),
      'ci95':[float(np.quantile(means,.025)),float(np.quantile(means,.975))]}

def category(h,bucket,fit):
    if h in fit:return 'F'
    b=int(bucket[h])
    if b==8:return 'T'
    if b==9:return 'H'
    if b<=7:return 'N'
    raise ValueError('invalid bucket '+h)

def tier_ok(h,tier,bucket,fit):
    c=category(h,bucket,fit)
    return tier=='ALL' or (tier=='H' and c=='H') or (tier=='N_union_H' and c in ('N','H'))

def safe_spearman(x,y):
    if len(x)<4:return None
    v=spearmanr(x,y).correlation
    return float(v) if np.isfinite(v) else None

def summarize_pool_metrics(pool_rows,tier,stream):
    out={}
    subset=[r for r in pool_rows if r['tier']==tier and r['stream']==stream]
    for model in MODELS:
        out[model]={}
        for metric in METRICS:
            by_seed=defaultdict(list)
            for r in subset:
                v=r['metrics'][model].get(metric)
                if v is not None:by_seed[int(r['seed'])].append(float(v))
            seedmeans={str(s):float(np.mean(v)) for s,v in by_seed.items() if v}
            res=boot_mean(list(seedmeans.values()))
            res.update({'eligible_pools':sum(len(v) for v in by_seed.values()),'per_seed_mean':seedmeans})
            out[model][metric]=res
    out['raw_minus_structural']={}
    for metric in METRICS:
        by_seed=defaultdict(list); nmatched=0
        for r in subset:
            a=r['metrics']['raw'].get(metric);b=r['metrics']['structural'].get(metric)
            if a is not None and b is not None:
                by_seed[int(r['seed'])].append(float(a)-float(b));nmatched+=1
        seedmeans={str(s):float(np.mean(v)) for s,v in by_seed.items() if v}
        res=boot_mean(list(seedmeans.values()))
        res.update({'paired_pools':nmatched,'per_seed_mean_difference':seedmeans})
        out['raw_minus_structural'][metric]=res
    return out

def main():
    manifest=json.loads((G0/'score_manifest.json').read_text(encoding='utf-8'))
    proposal_path=G0/'proposal_scores.jsonl'; prediction_path=G0/'predictions.jsonl'
    if sha(proposal_path)!=manifest['proposal_score_sha256']:
        raise RuntimeError('proposal-score SHA mismatch; refusing label join')
    if sha(prediction_path)!=manifest['prediction_score_sha256']:
        raise RuntimeError('prediction-score SHA mismatch; refusing label join')
    preds=load_jsonl(prediction_path)
    pred={x['hash']:x for x in preds}
    if len(pred)!=len(preds):raise RuntimeError('duplicate prediction hash')
    # Outcome labels are opened only after both score artifact hashes have passed.
    z=np.load(str(EXP/'features.npz'),allow_pickle=False)
    hashes=[x.decode('ascii') if isinstance(x,bytes) else str(x) for x in z['hashes']]
    if len(hashes)!=len(set(hashes)):raise RuntimeError('non-unique feature hashes')
    bucket={h:int(b) for h,b in zip(hashes,z['bucket'].tolist())}
    target={h:float(y) for h,y in zip(hashes,z['target'].astype(float).tolist())}
    fit={x.strip() for x in (EXP/'results'/'train_fit_hashes.txt').read_text(encoding='utf-8').splitlines() if x.strip()}
    rows=load_jsonl(proposal_path)
    candidate_rows=[r for r in rows if not r.get('selected_by_d1')]
    selected_rows=[r for r in rows if r.get('selected_by_d1')]
    if (len(rows),len(candidate_rows),len(selected_rows))!=(121380,104040,17340):
        raise RuntimeError('score-file row composition mismatch')
    for r in candidate_rows+selected_rows:
        if r['proposal_hash'] not in pred or r['proposal_hash'] not in target:
            raise RuntimeError('candidate hash missing score/outcome join')

    pools=defaultdict(lambda:{'candidates':[],'selected':[]})
    for r in candidate_rows:
        key=(r['stream'],int(r['seed']),int(r['pool_id']))
        pools[key]['candidates'].append(r)
    for r in selected_rows:
        key=(r['stream'],int(r['seed']),int(r['pool_id']))
        pools[key]['selected'].append(r)
    if len(pools)!=8670:raise RuntimeError('expected 8670 scored pools; got %d'%len(pools))

    pool_metrics=[]; call_by_seed={t:{s:defaultdict(lambda:{'scored_calls':0,'below_cutoff':0,'recoverable':0,
       'pools':0,'pool_calls':0,'eligible_unique_candidates':0}) for s in STREAMS} for t in TIERS}
    for key,block in pools.items():
        stream,seed,poolid=key
        cand=sorted(block['candidates'],key=lambda x:int(x['proposal_position']))
        selected=block['selected']
        selected_hashes={r['proposal_hash'] for r in selected}
        selected_positions={int(r['proposal_position']) for r in selected}
        for tier in TIERS:
            unique={}
            for r in cand:
                h=r['proposal_hash']
                if not r.get('d1_eligible') or h in unique or not tier_ok(h,tier,bucket,fit):continue
                unique[h]=r
            metrics={}; n=len(unique)
            ys=[target[h] for h in unique]
            elite=[int(y>=ELITE) for y in ys]
            for model,score_key in (('structural','structural_rf_score'),('raw','raw_rf_score')):
                scores=[float(pred[h][score_key]) for h in unique]
                metrics[model]={
                  'spearman':safe_spearman(scores,ys),
                  'high_region_spearman':safe_spearman([float(pred[h][score_key]) for h in unique if target[h]>=HIGH],
                                                       [target[h] for h in unique if target[h]>=HIGH]),
                  'auc':float(roc_auc_score(elite,scores)) if len(set(elite))==2 else None}
            pool_metrics.append({'tier':tier,'stream':stream,'seed':seed,'pool_id':poolid,
              'n_d1_eligible_unique':n,'elite_count':int(sum(elite)),
              'high_region_n':int(sum(target[h]>=HIGH for h in unique)),
              'metrics':metrics})

            cstats=call_by_seed[tier][stream][seed]
            cstats['pools']+=1;cstats['pool_calls']+=len(selected);cstats['eligible_unique_candidates']+=n
            # Structural cutoff is frozen only for the structural RF. No raw veto threshold was registered.
            scored=[r for r in selected if tier_ok(r['proposal_hash'],tier,bucket,fit)]
            cstats['scored_calls']+=len(scored)
            unused=[]
            seen=set()
            for r in cand:
                h=r['proposal_hash'];pos=int(r['proposal_position'])
                if not r.get('d1_eligible') or pos in selected_positions or h in selected_hashes or h in seen:continue
                if not tier_ok(h,tier,bucket,fit):continue
                seen.add(h)
                unused.append((h,float(pred[h]['structural_rf_score'])))
            for call in scored:
                h=call['proposal_hash'];score=float(pred[h]['structural_rf_score'])
                if score>=CUTOFF:continue
                cstats['below_cutoff']+=1
                if any(other_h!=h and other_score>=CUTOFF for other_h,other_score in unused):
                    cstats['recoverable']+=1

    # Finalist/selected-only cohorts are counted as occurrences, not deduplicated hashes.
    finalist_records=[]
    sources=[('v4_3',ROOT/'v4_runs'/'v4_3'/'confirmatory180'/'cells','raw_d1__*.json'),
             ('v4_1',ROOT/'v4'/'experiments'/'v4_1'/'confirmatory'/'cells','d1__*.json')]
    for stream,cell_dir,pattern in sources:
        for cp in sorted(cell_dir.glob(pattern)):
            c=json.loads(cp.read_text(encoding='utf-8'))
            fs=c.get('selection',{}).get('finalists',[])
            if fs:
                items=[(str(f.get('hash')),'finalist') for f in fs]
            else:
                h=c.get('c2_calls76',{}).get('selected_hash')
                items=[(str(h),'selected_only')] if h else []
            for h,role in items:
                if h not in pred or h not in target:continue
                finalist_records.append({'stream':stream,'seed':int(c['seed']),'hash':h,'role':role,
                  'target':target[h],'elite':bool(target[h]>=ELITE),'structural_score':float(pred[h]['structural_rf_score']),
                  'veto':bool(pred[h]['structural_rf_score']<CUTOFF),'bucket':bucket[h],
                  'overlap_group':category(h,bucket,fit)})
    finalist_summary={}
    for tier in TIERS:
        finalist_summary[tier]={}
        for stream in STREAMS:
            rs=[r for r in finalist_records if r['stream']==stream and tier_ok(r['hash'],tier,bucket,fit)]
            elite=[r for r in rs if r['elite']]
            finalist_summary[tier][stream]={
              'n_finalist_occurrences':len([r for r in rs if r['role']=='finalist']),
              'n_selected_only_occurrences':len([r for r in rs if r['role']=='selected_only']),
              'n_true_elite_finalists':len([r for r in elite if r['role']=='finalist']),
              'false_vetoes_true_elite_finalists':sum(r['veto'] for r in elite if r['role']=='finalist'),
              'rate_true_elite_finalists':float(np.mean([r['veto'] for r in elite if r['role']=='finalist'])) if any(r['role']=='finalist' for r in elite) else None,
              'n_true_elite_selected_only':len([r for r in elite if r['role']=='selected_only']),
              'false_vetoes_true_elite_selected_only':sum(r['veto'] for r in elite if r['role']=='selected_only'),
              'rate_true_elite_selected_only':float(np.mean([r['veto'] for r in elite if r['role']=='selected_only'])) if any(r['role']=='selected_only' for r in elite) else None,
              'records':rs}

    call_summary={}
    all_seeds={s:sorted(set(int(r['seed']) for r in selected_rows if r['stream']==s)) for s in STREAMS}
    for tier in TIERS:
        call_summary[tier]={}
        for stream in STREAMS:
            per_seed={}
            for seed in all_seeds[stream]:
                x=call_by_seed[tier][stream][seed]
                per_seed[str(seed)]={**x,
                  'conditional_below_share':x['below_cutoff']/float(x['scored_calls']) if x['scored_calls'] else None,
                  'conditional_recoverable_share':x['recoverable']/float(x['scored_calls']) if x['scored_calls'] else None,
                  'below_full_68_budget_share':x['below_cutoff']/float(N_CALLS),
                  'recoverable_full_68_budget_share':x['recoverable']/float(N_CALLS)}
            cond_low=[r['conditional_below_share'] for r in per_seed.values() if r['conditional_below_share'] is not None]
            cond_rec=[r['conditional_recoverable_share'] for r in per_seed.values() if r['conditional_recoverable_share'] is not None]
            full_low=[r['below_full_68_budget_share'] for r in per_seed.values()]
            full_rec=[r['recoverable_full_68_budget_share'] for r in per_seed.values()]
            call_summary[tier][stream]={'n_seeds':len(per_seed),'per_seed':per_seed,
              'conditional_below_share_by_seed':boot_mean(cond_low),
              'conditional_recoverable_share_by_seed':boot_mean(cond_rec),
              'below_share_over_68_call_budget_by_seed':boot_mean(full_low),
              'recoverable_share_over_68_call_budget_by_seed':boot_mean(full_rec),
              'total_scored_calls':sum(r['scored_calls'] for r in per_seed.values()),
              'total_recoverable_calls':sum(r['recoverable'] for r in per_seed.values()),
              'total_below_cutoff_calls':sum(r['below_cutoff'] for r in per_seed.values()),
              'seeds_with_scored_calls':sum(r['scored_calls']>0 for r in per_seed.values())}

    summaries={t:{s:summarize_pool_metrics(pool_metrics,t,s) for s in STREAMS} for t in TIERS}
    out={'protocol_sha256':sha(ROOT/'v4'/'reports'/'10_gate0_sensitivity_protocol.md'),
      'p1_overlap_sha256':sha(OUT/'train_overlap.json'),'p1_code_sha256':sha(ROOT/'v4'/'src'/'v4_4'/'gate0_overlap_audit.py'),
      'code_sha256':sha(__file__),'score_manifest_sha256':sha(G0/'score_manifest.json'),
      'proposal_score_sha256':sha(proposal_path),'prediction_score_sha256':sha(prediction_path),
      'feature_archive_sha256':sha(EXP/'features.npz'),'fit_hashes_sha256':sha(EXP/'results'/'train_fit_hashes.txt'),
      'gate0_prereg_sha256':manifest['gate0_prereg_sha256'],'cutoff_structural_only':CUTOFF,
      'elite_threshold':ELITE,'high_region_threshold':HIGH,'tier_order':['N_union_H','H','ALL'],
      'candidate_pool_rows':len(candidate_rows),'selected_call_audit_rows':len(selected_rows),
      'pool_count':len(pools),'scored_hash_count':len(pred),'metrics_by_tier_stream':summaries,
      'structural_call_metrics_by_tier_stream':call_summary,
      'finalist_metrics_by_tier_stream':finalist_summary,'pool_metrics':pool_metrics}
    dst=OUT/'tiered_sensitivity.json'
    dst.write_text(json.dumps(out,indent=2,sort_keys=True),encoding='utf-8')
    compact={}
    for tier in TIERS:
        compact[tier]={}
        for stream in STREAMS:
            compact[tier][stream]={
             'n_eligible_pools_spearman':summaries[tier][stream]['structural']['spearman']['eligible_pools'],
             'structural_spearman':{k:v for k,v in summaries[tier][stream]['structural']['spearman'].items() if k!='per_seed_mean'},
             'raw_spearman':{k:v for k,v in summaries[tier][stream]['raw']['spearman'].items() if k!='per_seed_mean'},
             'raw_minus_structural_spearman':{k:v for k,v in summaries[tier][stream]['raw_minus_structural']['spearman'].items() if k!='per_seed_mean_difference'},
             'structural_auc':{k:v for k,v in summaries[tier][stream]['structural']['auc'].items() if k!='per_seed_mean'},
             'raw_auc':{k:v for k,v in summaries[tier][stream]['raw']['auc'].items() if k!='per_seed_mean'},
             'call_metrics':{k:v for k,v in call_summary[tier][stream].items() if k!='per_seed'},
             'finalists':{k:v for k,v in finalist_summary[tier][stream].items() if k!='records'}}
    print(json.dumps({'output':str(dst),'summary':compact},indent=2,sort_keys=True))
if __name__=='__main__':main()
