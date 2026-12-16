from __future__ import print_function
import json,os
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'v4_runs'/'v4_3'/'confirmatory180';OUT=ROOT/'v4_runs'/'v4_3'/'prefix_flag_sensitivity'
def ci(x,seed=0,n=20000):
 x=np.asarray(x,dtype=float);rng=np.random.RandomState(seed);b=x[rng.randint(0,len(x),(n,len(x)))].mean(axis=1)
 return [float(np.quantile(b,.025)),float(np.quantile(b,.975))]
def main():
 data={'raw_d1':{},'canonical_mut':{}};flags=[]
 for fn in os.listdir(str(BASE/'cells')):
  if not fn.endswith('.json'):continue
  c=json.loads((BASE/'cells'/fn).read_text(encoding='utf-8'));arm=fn.split('__')[0]
  if arm not in data:continue
  seed=int(c['seed']);data[arm][seed]=c
  if arm=='raw_d1' and 'best_gen20_differs_from_event_log' in c.get('integrity_flags',[]):flags.append(seed)
 seeds=sorted(set(data['raw_d1'])&set(data['canonical_mut']));remain=[s for s in seeds if s not in flags];metrics={}
 for key,fn in [('efficiency',lambda c:c['unique_new']/float(c['proposal_count'])),('quality',lambda c:c['outcome']['true_validation'])]:
  d=np.array([fn(data['canonical_mut'][s])-fn(data['raw_d1'][s]) for s in remain]);p=float(wilcoxon(d,zero_method='wilcox',alternative='two-sided').pvalue)
  metrics[key]={'contrast':'canonical_mut - raw_d1','mean':float(d.mean()),'ci95':ci(d),'wilcoxon_p':p,'wins':int((d>0).sum()),'ties':int((d==0).sum()),'losses':int((d<0).sum())}
 ps=[metrics[k]['wilcoxon_p'] for k in ('efficiency','quality')];order=np.argsort(ps);adj=[0.,0.];carry=0.
 for rank,i in enumerate(order):carry=max(carry,(2-rank)*ps[i]);adj[i]=min(1.,carry)
 for i,k in enumerate(('efficiency','quality')):metrics[k]['holm_p']=adj[i]
 res={'n_original_pairs':len(seeds),'n_excluded_flagged_seeds':len(flags),'excluded_seeds':sorted(flags),'n_remaining_pairs':len(remain),'remaining_seeds':remain,'primary':metrics,'decision':{'quality_noninferiority_margin':-0.0005,'quality_noninferiority_pass':metrics['quality']['ci95'][0]>-0.0005,'efficiency_improved':metrics['efficiency']['ci95'][0]>0 and metrics['efficiency']['holm_p']<.05,'both_primary_tests_holm_below_0_05':max(adj)<.05}}
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'prefix_flag_sensitivity.json').write_text(json.dumps(res,indent=2,sort_keys=True),encoding='utf-8');print(json.dumps({k:v for k,v in res.items() if k not in ('remaining_seeds',)},indent=2))
if __name__=='__main__':main()
