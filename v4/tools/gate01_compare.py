#!/usr/bin/env python
"""Fit task-specific SAFI models and compare D1 pools with Gate 0 metrics.

Inputs are one task's V4-style feature archive (.npz) and D1 pool JSONL.
This deliberately does not load either benchmark API; prepare the archive and
generate the D1 pool log with the benchmark-specific runner first.
"""
from __future__ import print_function
import argparse, csv, hashlib, json, os
from collections import OrderedDict

import numpy as np
import joblib
import yaml
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DEFAULT_FIT={'train_buckets':[0,1,2,3,4,5,6,7],'tune_buckets':[8],'holdout_buckets':[9],
             'elite_quantile':.90,'oof_folds':5,'cutoff_quantile':.30,'random_seed':0,
             'rf':{'n_estimators':200,'max_depth':12,'min_samples_leaf':5}}
DEFAULT_METRICS={'bootstrap_resamples':2000,'bootstrap_seed':0,'gate0_reference':
 {'recoverable_go':.15,'recoverable_no_go_below':.10,'spearman_go':.30,'spearman_no_go_below':.15,
  'elite_finalist_false_veto_go_max':.02,'elite_finalist_false_veto_no_go_above':.02}}

def _hash(x):
    return x.decode('ascii') if isinstance(x,bytes) else str(x)

def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def _rf(params,seed):
    return RandomForestClassifier(n_estimators=int(params['n_estimators']),max_depth=int(params['max_depth']),
        min_samples_leaf=int(params['min_samples_leaf']),random_state=int(seed),n_jobs=-1,class_weight=None)

def _ci(values, rng, n_boot):
    values=np.asarray(values,dtype=float)
    if not len(values): return None
    ix=rng.randint(0,len(values),(n_boot,len(values)))
    means=values[ix].mean(axis=1)
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]

def _read_jsonl(path):
    with open(path,encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def fit_models(npz_path,fit_cfg=None):
    fit_cfg=dict(DEFAULT_FIT,**(fit_cfg or {}));rf_cfg=fit_cfg['rf'];seed=int(fit_cfg['random_seed'])
    z=np.load(npz_path,allow_pickle=False)
    required=('hashes','raw','structural','target','bucket')
    missing=[k for k in required if k not in z]
    if missing: raise ValueError('feature archive missing keys: '+', '.join(missing))
    hashes=[_hash(x) for x in z['hashes']]
    if len(set(hashes))!=len(hashes): raise ValueError('hashes must be unique (aggregate repeat labels first)')
    raw=z['raw'].astype(float);struct=z['structural'].astype(float)
    y=z['target'].astype(float);bucket=z['bucket'].astype(int)
    if not (len(y)==len(raw)==len(struct)==len(bucket)==len(hashes)):
        raise ValueError('feature/target/split row count mismatch')
    eligible_train=np.isin(bucket,fit_cfg['train_buckets'])
    frac=float(fit_cfg.get('fit_sample_fraction',1.0)); salt=str(fit_cfg.get('fit_sample_salt','gate01_fit_v2|'))
    fit_mask=np.asarray([int(hashlib.sha256((salt+h).encode('ascii')).hexdigest()[:8],16)%int(round(1.0/frac))==0 for h in hashes]) if frac<1 else np.ones(len(hashes),dtype=bool)
    train=np.flatnonzero(eligible_train & fit_mask);tune=np.flatnonzero(np.isin(bucket,fit_cfg['tune_buckets']))
    hold=np.flatnonzero(np.isin(bucket,fit_cfg['holdout_buckets']))
    elite_q=float(fit_cfg['elite_quantile'])
    if not len(train) or len(np.unique(y[train]>=np.quantile(y[train],elite_q)))<2:
        raise ValueError('training split lacks both elite classes')
    elite_cut=float(np.quantile(y[train],elite_q));labels=(y>=elite_cut).astype(int)
    fit={};scores={};cutoffs={}
    skf=StratifiedKFold(n_splits=int(fit_cfg['oof_folds']),shuffle=True,random_state=seed)
    for name,X in (('structural',struct),('raw',raw)):
        model=_rf(rf_cfg,seed);model.fit(X[train],labels[train]);fit[name]=model
        oof=np.zeros(len(train),dtype=float)
        for tr,va in skf.split(np.zeros(len(train)),labels[train]):
            m=_rf(rf_cfg,seed);m.fit(X[train[tr]],labels[train[tr]])
            oof[va]=m.predict_proba(X[train[va]])[:,1]
        cutoffs[name]=float(np.quantile(oof,float(fit_cfg['cutoff_quantile'])))
        scores[name]=model.predict_proba(X)[:,1]
    return {'hashes':hashes,'h2i':{h:i for i,h in enumerate(hashes)},'y':y,'bucket':bucket,'fit_mask':fit_mask & eligible_train,
      'labels':labels,'elite_threshold':elite_cut,'models':fit,'scores':scores,'cutoffs':cutoffs,
      'split_counts':{str(k):int(np.sum(bucket==k)) for k in range(10)},
      'train':train,'tune':tune,'hold':hold,'raw_dim':int(raw.shape[1]),'structural_dim':int(struct.shape[1])}

def _analyze_cohort(npz_path,pools_path,out_dir,task,call_cap=68,experiment_cfg=None,cohort='N_union_H',fitted=None):
    experiment_cfg=experiment_cfg or {}
    fit_cfg=dict(DEFAULT_FIT,**experiment_cfg.get('fit',{}));
    if 'rf' in experiment_cfg.get('fit',{}): fit_cfg['rf']=dict(DEFAULT_FIT['rf'],**experiment_cfg['fit']['rf'])
    metrics_cfg=dict(DEFAULT_METRICS,**experiment_cfg.get('metrics',{}))
    if 'gate0_reference' in experiment_cfg.get('metrics',{}):
        metrics_cfg['gate0_reference']=dict(DEFAULT_METRICS['gate0_reference'],**experiment_cfg['metrics']['gate0_reference'])
    n_boot=int(metrics_cfg['bootstrap_resamples']);boot_seed=int(metrics_cfg['bootstrap_seed'])
    gate=metrics_cfg['gate0_reference']
    d=fitted if fitted is not None else fit_models(npz_path,fit_cfg); rows=_read_jsonl(pools_path)
    if not rows: raise ValueError('pool JSONL is empty')
    # One JSON line per candidate. Required fields: seed,pool_id,position,hash,
    # eligible,selected,call_idx,role. role is normally "candidate" or "finalist".
    required=('seed','pool_id','position','hash','eligible','selected')
    for i,r in enumerate(rows):
        absent=[k for k in required if k not in r]
        if absent: raise ValueError('pool row %d missing %s'%(i,','.join(absent)))
    pools=OrderedDict()
    for r in rows: pools.setdefault((int(r['seed']),str(r['pool_id'])),[]).append(r)
    cutoff=d['cutoffs']['structural'];elite=d['elite_threshold'];h2i=d['h2i']
    pool_stats=[];calls_by_seed={};finalists=[];selected_final=[];missing=set();excluded_fit_tune=0
    for (seed,pid),group in pools.items():
        group=sorted(group,key=lambda r:int(r['position']))
        # Keep one canonical hash per pool; ignore unseen-to-D1 duplicates in ranking.
        unique=[];seen=set()
        for r in group:
            h=str(r['hash'])
            if h in seen: continue
            seen.add(h)
            if h not in h2i: missing.add(h);continue
            ix=h2i[h]
            b=int(d['bucket'][ix]); is_fit=bool(d['fit_mask'][ix]); is_tune=b in fit_cfg['tune_buckets']; is_hold=b in fit_cfg['holdout_buckets']
            keep=(cohort=='ALL' or (cohort=='H_only' and is_hold) or (cohort=='N_union_H' and not is_fit and not is_tune))
            if not keep:
                excluded_fit_tune+=1;continue
            rr=dict(r);rr['_i']=ix;rr['_hash']=h
            rr['_ss']=float(d['scores']['structural'][ix]);rr['_rs']=float(d['scores']['raw'][ix])
            rr['_y']=float(d['y'][ix]);rr['_elite']=bool(d['y'][ix]>=elite)
            unique.append(rr)
        eligible=[r for r in unique if bool(r['eligible'])]
        if len(eligible)>=4:
            y=np.asarray([r['_y'] for r in eligible]);s=np.asarray([r['_ss'] for r in eligible]);raw=np.asarray([r['_rs'] for r in eligible])
            hi=y>=elite
            def rho(a,b):
                x=spearmanr(a,b).correlation
                return float(x) if np.isfinite(x) else None
            pool_stats.append({'seed':seed,'pool_id':pid,'n_eligible':len(eligible),
              'structural_spearman':rho(s,y),'raw_spearman':rho(raw,y),
              'structural_elite_spearman':rho(s[hi],y[hi]) if hi.sum()>=4 else None,
              'raw_elite_spearman':rho(raw[hi],y[hi]) if hi.sum()>=4 else None,
              'structural_auc':float(roc_auc_score(hi.astype(int),s)) if len(set(hi.tolist()))==2 else None,
              'raw_auc':float(roc_auc_score(hi.astype(int),raw)) if len(set(hi.tolist()))==2 else None})
        selected=[r for r in unique if bool(r['selected'])]
        ent=calls_by_seed.setdefault(seed,{'calls':0,'below':0,'recoverable':0})
        ent['calls']+=len(selected)
        for c in selected:
            low=c['_ss']<cutoff
            ent['below']+=int(low)
            if low and any(q['_hash']!=c['_hash'] and bool(q['eligible']) and not bool(q['selected']) and q['_ss']>=cutoff for q in unique):
                ent['recoverable']+=1
        for r in unique:
            if r.get('role')=='finalist':
                finalists.append({'seed':seed,'hash':r['_hash'],'true_elite':r['_y']>=elite,
                                  'veto':r['_ss']<cutoff,'score':r['_ss']})
            if r.get('role') in ('selected_final','selected_architecture'):
                selected_final.append({'seed':seed,'hash':r['_hash'],'veto':r['_ss']<cutoff,'score':r['_ss']})
    rng=np.random.RandomState(boot_seed)
    per_seed=[]
    for seed,v in sorted(calls_by_seed.items()):
        n=max(1,v['calls'])
        per_seed.append({'seed':seed,'calls':v['calls'],'below_cutoff_share':v['below']/float(n),
                         'recoverable_call_share':v['recoverable']/float(call_cap),
                         'recoverable_call_share_in_cohort':v['recoverable']/float(n)})
    def mean_metric(key):
        vals=[]
        byseed={}
        for r in pool_stats:
            if r[key] is not None: byseed.setdefault(r['seed'],[]).append(r[key])
        vals=[float(np.mean(v)) for v in byseed.values()]
        return {'mean':float(np.mean(vals)) if vals else None,'ci95':_ci(vals,rng,n_boot)}
    true_elite=[f for f in finalists if f['true_elite']]
    share_below=[r['below_cutoff_share'] for r in per_seed]
    share_recover=[r['recoverable_call_share'] for r in per_seed]
    share_recover_cohort=[r['recoverable_call_share_in_cohort'] for r in per_seed]
    rho=mean_metric('structural_spearman');auc=mean_metric('structural_auc')
    rec=float(np.mean(share_recover)) if share_recover else None
    rec_cohort=float(np.mean(share_recover_cohort)) if share_recover_cohort else None
    min_pools=int(metrics_cfg.get('min_eligible_pools',100))
    coverage_status='adequate' if len(pool_stats)>=min_pools else 'insufficient coverage'
    summary={'task':task,'cohort':cohort,'cohort_coverage_status':coverage_status,'eligible_pools':len(pool_stats),'minimum_eligible_pools':min_pools,'fit_sample_fraction':float(fit_cfg.get('fit_sample_fraction',1.0)),'fit_sample_salt':fit_cfg.get('fit_sample_salt',''), 'n_seeds':len(per_seed),'selected_calls':sum(x['calls'] for x in per_seed),
      'cutoff_structural_oof_q30':cutoff,'elite_threshold_train_q90':elite,
      'below_cutoff_call_share':{'mean':float(np.mean(share_below)) if share_below else None,'ci95':_ci(share_below,rng,n_boot)},
      'recoverable_call_share':{'mean':rec,'ci95':_ci(share_recover,rng,n_boot)},
      'd1_eligible_within_pool_spearman':rho,
      'elite_region_spearman':mean_metric('structural_elite_spearman'),
      'within_pool_auc':auc,
      'elite_finalist_false_veto':{'n_true_elite_finalists':len(true_elite),
        'false_vetoes':sum(f['veto'] for f in true_elite),
        'rate':float(np.mean([f['veto'] for f in true_elite])) if true_elite else None},
      'selected_architecture_veto':{'n':len(selected_final),'vetoes':sum(r['veto'] for r in selected_final),
        'rate':float(np.mean([r['veto'] for r in selected_final])) if selected_final else None},
      'raw_baseline':{'spearman':mean_metric('raw_spearman'),'elite_region_spearman':mean_metric('raw_elite_spearman'),
                      'within_pool_auc':mean_metric('raw_auc')},
      'recoverable_call_share_in_cohort':{'mean':rec_cohort,'ci95':_ci(share_recover_cohort,rng,n_boot)},
      'gate0_reference_rules':dict({'call_cap_denominator':call_cap},**metrics_cfg['gate0_reference']),
      'per_seed':per_seed,'pool_metrics':pool_stats,'fit_split_counts':d['split_counts'],
      'raw_feature_count':d['raw_dim'],'structural_feature_count':d['structural_dim'],
      'feature_archive_sha256':_sha(npz_path),'pool_log_sha256':_sha(pools_path),
      'model_parameters':dict({'family':'RandomForestClassifier','random_state':fit_cfg['random_seed']},**fit_cfg['rf']),
      'input_hashes_not_in_feature_archive':len(missing),'pool_rows_excluded_fit_or_tune_overlap':excluded_fit_tune,
      'method_difference_vs_gate0':'Gate01 fits on deterministic 25% sample of hash buckets 0-7; evaluates N∪H primary, H-only sensitivity, and ALL descriptive. Gate0 split/scoring is not reproduced exactly.',
      'warning':'Gate01 task-specific external-prior replay; not a causal online SAFI intervention. Do not interpret ranking metrics below coverage minimum.'}
    os.makedirs(out_dir,exist_ok=True)
    joblib.dump(d['models']['structural'],os.path.join(out_dir,'safi_structural_rf.joblib'))
    joblib.dump(d['models']['raw'],os.path.join(out_dir,'raw_rf_baseline.joblib'))
    with open(os.path.join(out_dir,'gate01_results.json'),'w',encoding='utf-8') as f:json.dump(summary,f,indent=2,sort_keys=True)
    with open(os.path.join(out_dir,'gate01_summary.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['metric','SAFI_structural','raw_RF_baseline','Gate0_rule'])
        w.writerow(['below-cutoff call share',summary['below_cutoff_call_share']['mean'],'',''])
        w.writerow(['recoverable-call share',rec,'','GO >= %.3f; NO-GO < %.3f'%(gate['recoverable_go'],gate['recoverable_no_go_below'])])
        w.writerow(['D1-eligible within-pool Spearman',rho['mean'],summary['raw_baseline']['spearman']['mean'],
                    'GO >= %.3f; NO-GO < %.3f'%(gate['spearman_go'],gate['spearman_no_go_below'])])
        w.writerow(['elite-region Spearman',summary['elite_region_spearman']['mean'],summary['raw_baseline']['elite_region_spearman']['mean'],'descriptive'])
        w.writerow(['within-pool AUC',auc['mean'],summary['raw_baseline']['within_pool_auc']['mean'],'descriptive'])
        w.writerow(['elite finalist false-veto',summary['elite_finalist_false_veto']['rate'],'',
                    'GO <= %.3f; NO-GO > %.3f'%(gate['elite_finalist_false_veto_go_max'],gate['elite_finalist_false_veto_no_go_above'])])
    with open(os.path.join(out_dir,'gate01_report.md'),'w',encoding='utf-8') as f:
        f.write('# Gate01 results: %s\n\n'%task)
        f.write('Cohort: %s (%s; %d qualifying pools, minimum %d). Gate0 thresholds are reference values; this F/N/H design differs from Gate0. Raw-feature RF is the baseline.\n\n'%(cohort,coverage_status,len(pool_stats),min_pools))
        f.write('| Metric | SAFI structural RF | Raw RF | Gate0 reference |\n|---|---:|---:|---|\n')
        sr=summary['raw_baseline']['spearman']['mean'];rs=summary['raw_baseline']['within_pool_auc']['mean']
        f.write('| Recoverable-call share | %s | — | GO ≥ %.1f%%; NO-GO < %.1f%% |\n'%(_fmt(rec),gate['recoverable_go']*100,gate['recoverable_no_go_below']*100))
        f.write('| Within-pool Spearman | %s | %s | GO ≥ %.2f; NO-GO < %.2f |\n'%(_fmt(rho['mean']),_fmt(sr),gate['spearman_go'],gate['spearman_no_go_below']))
        f.write('| Elite-region Spearman | %s | %s | descriptive |\n'%(_fmt(summary['elite_region_spearman']['mean']),_fmt(summary['raw_baseline']['elite_region_spearman']['mean'])))
        f.write('| Within-pool AUC | %s | %s | descriptive |\n'%(_fmt(auc['mean']),_fmt(rs)))
        f.write('| Elite finalist false-veto | %s | — | GO ≤ %.1f%%; NO-GO > %.1f%% |\n'%(_fmt(summary['elite_finalist_false_veto']['rate']),gate['elite_finalist_false_veto_go_max']*100,gate['elite_finalist_false_veto_no_go_above']*100))
        f.write('\nCutoff: %.8g (structural OOF q30). Elite threshold: %.8g (training q90). Seeds: %d. Pools with eligible Spearman: %d.\n'%
                (cutoff,elite,len(per_seed),len(pool_stats)))
        f.write('\nBootstrap: %d seed-level resamples, random seed %d. See `gate01_results.json` for intervals and per-pool detail.\n'%(n_boot,boot_seed))
        f.write('\nExcluded fit/tune-overlap pool candidates: %d. Unmatched pool hashes: %d.\n'%(excluded_fit_tune,len(missing)))
        f.write('\nThis analysis is external-prior pool replay. It does not establish a causal effect on GA trajectories.\n')
    print('Wrote',os.path.join(out_dir,'gate01_report.md'))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('pool_metrics','per_seed')},indent=2))

def analyze(npz_path,pools_path,out_dir,task,call_cap=68,experiment_cfg=None):
    cfg=experiment_cfg or {}; fit_cfg=dict(DEFAULT_FIT,**cfg.get('fit',{}))
    if 'rf' in cfg.get('fit',{}): fit_cfg['rf']=dict(DEFAULT_FIT['rf'],**cfg['fit']['rf'])
    fitted=fit_models(npz_path,fit_cfg)
    cohorts=cfg.get('metrics',{}).get('cohorts',['N_union_H','H_only','ALL'])
    for cohort in cohorts:
        _analyze_cohort(npz_path,pools_path,os.path.join(out_dir,cohort),task,call_cap,experiment_cfg,cohort,fitted)

def _fmt(v): return 'NA' if v is None else '%.4f'%v

def _run_config(path,out_override=None,only_task=None,call_cap_override=None):
    cfg=yaml.safe_load(open(path,encoding='utf-8'))
    root=os.path.abspath(os.path.join(os.path.dirname(path),'..','..'))
    default_out=cfg.get('out_dir','v4_runs/gate01')
    if not os.path.isabs(default_out): default_out=os.path.join(root,default_out)
    tasks=cfg.get('tasks',[])
    if only_task: tasks=[t for t in tasks if t.get('id')==only_task]
    if not tasks: raise ValueError('config contains no selected tasks: '+str(only_task))
    missing=[]
    for t in tasks:
        for key in ('features','pools'):
            if not os.path.isabs(t[key]): t[key]=os.path.join(root,t[key])
        absent=[k for k in ('features','pools') if not os.path.isfile(t[k])]
        if absent: missing.append('%s missing %s'%(t['id'],','.join(absent)))
    if missing:
        raise SystemExit('Required prepared inputs are missing:\n  '+'\n  '.join(missing)+
          '\nCreate the task feature archive and D1 pool JSONL first; see docs/GATE01_MANUAL_RUN.md.')
    for t in tasks:
        dest=os.path.join(out_override,t['id']) if out_override else os.path.join(default_out,t['id'])
        analyze(t['features'],t['pools'],dest,t['id'],call_cap_override or t.get('call_cap',cfg.get('call_cap',68)),cfg)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='v4/configs/gate01.yaml',help='multi-task YAML; default: v4/configs/gate01.yaml')
    p.add_argument('--features',help='single-task feature archive .npz')
    p.add_argument('--pools',help='single-task D1 pool JSONL')
    p.add_argument('--task',help='single-task id, or select this id from --config')
    p.add_argument('--out',help='single-task output directory; for config mode, common output root')
    p.add_argument('--call-cap',type=int,help='D1 search-call denominator; default: 68')
    a=p.parse_args()
    if a.features or a.pools:
        if not all((a.features,a.pools,a.task,a.out)):
            p.error('single-task mode requires all of --features, --pools, --task, --out')
        analyze(a.features,a.pools,a.out,a.task,a.call_cap or 68)
    else:
        _run_config(a.config,a.out,a.task,a.call_cap)

if __name__=='__main__': main()
