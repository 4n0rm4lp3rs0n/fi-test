from __future__ import print_function
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'v4_runs'/'v4_4'
G0=ROOT/'v4_runs'/'gate0'
OUT=G0/'audit'

def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def jread(p):
    with open(str(p),encoding='utf-8') as f: return [json.loads(x) for x in f if x.strip()]

def norm(x):
    return x.decode('ascii') if isinstance(x,bytes) else str(x)

def cat(h,bucket,fit):
    if h in fit:return 'F'
    b=int(bucket[h])
    if b==8:return 'T'
    if b==9:return 'H'
    if b<=7:return 'N'
    raise ValueError('invalid split bucket for '+h)

def cohort_stats(name,hs,bucket,decile,fit,ntrain,nfit,rng):
    hs=set(hs)
    missing=sorted(x for x in hs if x not in bucket)
    if missing: raise RuntimeError('%s has %d hashes absent from feature archive'%(name,len(missing)))
    counts={k:0 for k in ('F','T','N','H')}
    bydec={d:{'N':0,'n':0,'M':0,'observed_F':0} for d in range(10)}
    for h in hs:
        group=cat(h,bucket,fit); counts[group]+=1
        b=int(bucket[h])
        if b<=7:
            d=int(decile[h]);bydec[d]['M']+=1
            if h in fit:bydec[d]['observed_F']+=1
    expected=variance=0.0
    samples=np.zeros(10000,dtype=np.int32)
    for d in range(10):
        row=bydec[d];N=int(ntrain[d]);n=int(nfit[d]);M=int(row['M'])
        row['N']=N;row['n']=n
        if N:
            prob=n/float(N);expected+=M*prob
            if N>1:variance+=M*prob*(1-prob)*(N-M)/float(N-1)
            if M and n: samples+=rng.hypergeometric(n,N-n,M,size=10000).astype(np.int32)
    obs=counts['F']
    return {'name':name,'n_unique_hashes':len(hs),'membership':counts,
      'train_decile_strata':bydec,'fit_overlap_expected_under_sampling_design':expected,
      'fit_overlap_observed':obs,'fit_overlap_expected_sd':float(np.sqrt(variance)),
      'fit_overlap_standardized_residual':(obs-expected)/np.sqrt(variance) if variance>0 else None,
      'fit_overlap_95pct_predictive_interval':[float(np.quantile(samples,.025)),float(np.quantile(samples,.975))],
      'non_fit_tune_holdout_count':counts['N']+counts['H']}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    z=np.load(str(EXP/'features.npz'),allow_pickle=False)
    hashes=[norm(x) for x in z['hashes']]
    if len(hashes)!=len(set(hashes)):raise RuntimeError('feature hashes are not unique')
    bucket={h:int(b) for h,b in zip(hashes,z['bucket'].tolist())}
    target=z['target'].astype(float); ids=np.where(z['bucket']<=7)[0]
    # Exact target-rank deciles used by v4/src/v4_4/analyze.py::_split_train.
    rank=np.argsort(np.argsort(target[ids],kind='mergesort'),kind='mergesort')
    bins=np.minimum(9,(rank*10)//len(ids))
    decile={hashes[int(i)]:int(d) for i,d in zip(ids,bins)}
    fit_path=EXP/'results'/'train_fit_hashes.txt'
    fit={x.strip() for x in fit_path.read_text(encoding='utf-8').splitlines() if x.strip()}
    if len(fit)!=100000:raise RuntimeError('expected 100000 unique fit hashes; got %d'%len(fit))
    if len(fit)!=len(set(fit)) or not fit.issubset(bucket):raise RuntimeError('fit hashes duplicate or absent from features')
    ntrain={d:int(np.sum(bins==d)) for d in range(10)}
    fit_bins=[decile[h] for h in fit]
    nfit={d:int(sum(x==d for x in fit_bins)) for d in range(10)}
    if sum(nfit.values())!=len(fit):raise RuntimeError('fit-decile counts do not sum to fit sample')
    props=jread(G0/'proposal_scores.jsonl')
    if len(props)!=121380:raise RuntimeError('proposal row count mismatch: %d'%len(props))
    selected_audit_rows=sum(bool(r.get('selected_by_d1')) for r in props)
    candidate_rows=len(props)-selected_audit_rows
    if (selected_audit_rows,candidate_rows)!=(17340,104040):
        raise RuntimeError('score-file row composition mismatch: candidate=%d selected_audit=%d'%(candidate_rows,selected_audit_rows))
    pool_positions={}
    for r in props:
        if r.get('selected_by_d1'):continue
        key=(r['stream'],int(r['seed']),int(r['pool_id']))
        pool_positions.setdefault(key,set()).add(int(r['proposal_position']))
    if len(pool_positions)!=8670 or any(len(v)!=12 for v in pool_positions.values()):
        raise RuntimeError('pool candidate row/position audit mismatch: pools=%d'%(len(pool_positions)))
    preds=jread(G0/'predictions.jsonl')
    if any(x['hash'] not in bucket for x in preds):raise RuntimeError('prediction hash missing feature join')
    result={'protocol_sha256':sha(ROOT/'v4'/'reports'/'10_gate0_sensitivity_protocol.md'),
      'code_sha256':sha(__file__),'feature_sha256':sha(EXP/'features.npz'),
      'fit_hashes_sha256':sha(fit_path),'proposal_scores_sha256':sha(G0/'proposal_scores.jsonl'),
      'prediction_scores_sha256':sha(G0/'predictions.jsonl'),'n_feature_hashes':len(bucket),
      'n_fit_hashes':len(fit),'split_counts':{str(b):sum(v==b for v in bucket.values()) for b in range(10)},
      'train_decile_population':ntrain,'train_decile_fit_sample':nfit,
      'proposal_score_file_rows':len(props),'candidate_pool_rows':candidate_rows,
      'selected_call_audit_rows':selected_audit_rows,'reconstructed_pools':len(pool_positions),
      'unique_prediction_hashes':len(preds),'streams':{},'row_counts':[],'unique_cohorts':[]}
    csvrows=[]
    for stream in ('v4_1','v4_3'):
        sr=[r for r in props if r['stream']==stream]
        cohorts={
          'all_pool_unique':{r['proposal_hash'] for r in sr},
          'eligible_unique':{r['proposal_hash'] for r in sr if r.get('d1_eligible')},
          'selected_unique':{r['proposal_hash'] for r in sr if r.get('selected_by_d1')}}
        rowcounts={}
        candidate_pool_rows=[r for r in sr if not r.get('selected_by_d1')]
        rowcohorts={
          'all_candidate_rows':[r['proposal_hash'] for r in candidate_pool_rows],
          'eligible_candidate_rows':[r['proposal_hash'] for r in candidate_pool_rows if r.get('d1_eligible')],
          'selected_call_rows':[r['proposal_hash'] for r in sr if r.get('selected_by_d1')]}
        for name,seq in rowcohorts.items():
            counts={k:0 for k in ('F','T','N','H')}
            for h in seq:counts[cat(h,bucket,fit)]+=1
            rowcounts[name]={'n_rows':len(seq),'membership':counts}
            csvrows.append({'stream':stream,'cohort':name,'unit':'row','n_total':len(seq),**counts})
        cell_dir=ROOT/(Path('v4/experiments/v4_1/confirmatory/cells') if stream=='v4_1' else Path('v4_runs/v4_3/confirmatory180/cells'))
        pattern='d1__*.json' if stream=='v4_1' else 'raw_d1__*.json'
        finalists=set();selected_arch=set()
        for cp in sorted(cell_dir.glob(pattern)):
            c=json.loads(cp.read_text(encoding='utf-8'))
            for f in c.get('selection',{}).get('finalists',[]):
                h=str(f.get('hash'))
                if h and h!='None':finalists.add(h)
            if stream=='v4_1':
                h=c.get('c2_calls76',{}).get('selected_hash')
            else:
                h=c.get('outcome',{}).get('selected_hash')
            if h:selected_arch.add(str(h))
        cohorts['finalists_unique']=finalists
        cohorts['selected_architecture_unique']=selected_arch
        stats=[]
        for name,hs in cohorts.items():
            if isinstance(hs,list): hs=set(hs)
            rng=np.random.RandomState(0)
            st=cohort_stats(name,hs,bucket,decile,fit,ntrain,nfit,rng)
            st['stream']=stream;stats.append(st)
            csvrows.append({'stream':stream,'cohort':name,'unit':'unique_hash','n_total':st['n_unique_hashes'],
              **st['membership'],'fit_expected':st['fit_overlap_expected_under_sampling_design'],
              'fit_sd':st['fit_overlap_expected_sd'],'fit_z':st['fit_overlap_standardized_residual'],
              'fit_pi95_low':st['fit_overlap_95pct_predictive_interval'][0],
              'fit_pi95_high':st['fit_overlap_95pct_predictive_interval'][1]})
        result['streams'][stream]={'row_counts':rowcounts,'unique_cohorts':stats}
    result['n_prediction_hashes_in_fit']=len(set(x['hash'] for x in preds)&fit)
    outjson=OUT/'train_overlap.json'
    outjson.write_text(json.dumps(result,indent=2,sort_keys=True),encoding='utf-8')
    outcsv=OUT/'train_overlap.csv'
    with outcsv.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in csvrows for k in r}));w.writeheader();w.writerows(csvrows)
    print(json.dumps({'proposal_score_file_rows':len(props),'candidate_pool_rows':candidate_rows,
      'selected_call_audit_rows':selected_audit_rows,'reconstructed_pools':len(pool_positions),'split_counts':result['split_counts'],
      'train_decile_population':ntrain,'train_decile_fit_sample':nfit,
      'streams':{s:[{'cohort':x['name'],'n':x['n_unique_hashes'],'membership':x['membership'],
        'expected_F':x['fit_overlap_expected_under_sampling_design'],'observed_F':x['fit_overlap_observed'],
        'z':x['fit_overlap_standardized_residual'],'PI95':x['fit_overlap_95pct_predictive_interval']}
        for x in result['streams'][s]['unique_cohorts']] for s in result['streams']},
      'n_prediction_hashes_in_fit':result['n_prediction_hashes_in_fit']},indent=2,sort_keys=True))
if __name__=='__main__':main()
