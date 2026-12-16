from __future__ import print_function
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score,mean_squared_error
ROOT=Path(__file__).resolve().parents[3]; EXP=ROOT/'v4_runs'/'v4_4'; OUT=EXP/'results'/'supplementary_bootstrap_ci.json'
MODELS=('ridge_logistic','random_forest','gradient_boosting_depth2','gradient_boosting_depth3','sparse_limited_interactions'); FEATURES=('raw','structural'); TASKS=('reg','class'); B=2000; SEED=0
def sha(p):
 h=hashlib.sha256()
 with open(str(p),'rb') as f:
  for x in iter(lambda:f.read(1<<20),b''): h.update(x)
 return h.hexdigest()
def qci(v):return [float(np.quantile(v,.025)),float(np.quantile(v,.975))]
def tie_codes(x):return np.unique(x,return_inverse=True)[1]
def weighted_auc_ap(ix, score_codes, label, n_scores):
 w=np.bincount(ix,minlength=len(label)).astype(float)
 pos=np.bincount(score_codes,weights=w*label,minlength=n_scores)
 neg=np.bincount(score_codes,weights=w*(1-label),minlength=n_scores)
 total_pos=pos.sum();total_neg=neg.sum()
 if total_pos==0 or total_neg==0:return None,None
 # score_codes increase with score; process low-to-high for AUC, high-to-low for AP.
 auc=float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(total_pos*total_neg))
 p=pos[::-1];q=neg[::-1];cp=np.cumsum(p);cq=np.cumsum(q)
 mask=p>0;ap=float(np.sum((p[mask]/total_pos)*(cp[mask]/(cp[mask]+cq[mask]))))
 return auc,ap

def weighted_spearman(ix,xc,yc,nx,ny):
 w=np.bincount(ix,minlength=len(xc)).astype(float); cx=np.bincount(xc,weights=w,minlength=nx); cy=np.bincount(yc,weights=w,minlength=ny)
 rx=np.cumsum(cx)-.5*cx+.5; ry=np.cumsum(cy)-.5*cy+.5; a=rx[xc];b=ry[yc];n=w.sum();ma=np.dot(w,a)/n;mb=np.dot(w,b)/n
 va=np.dot(w,(a-ma)**2)/n;vb=np.dot(w,(b-mb)**2)/n
 return float(np.dot(w,(a-ma)*(b-mb))/n/np.sqrt(va*vb))
def main():
 z=np.load(str(EXP/'results'/'holdout_predictions.npz'),allow_pickle=False); y=z['true_mean_validation'].astype(float); lab=z['true_high_quality'].astype(int);n=len(y)
 rng=np.random.RandomState(SEED);samples=rng.randint(0,n,(B,n));yc=tie_codes(y);lc=tie_codes(lab);unique_y=len(np.unique(y));unique_l=len(np.unique(lab));result={'n_architectures':n,'bootstrap_replicates':B,'seed':SEED,'ci_method':'architecture bootstrap; shared sample indices for paired raw-minus-structural; one-class classification replicates omitted','input_sha256':{'holdout_predictions.npz':sha(EXP/'results'/'holdout_predictions.npz'),'analysis.json':sha(EXP/'results'/'analysis.json')},'metrics':{},'paired_raw_minus_structural':{}}
 scores={};codes={};unique_counts={};class_codes={}
 for f in FEATURES:
  for m in MODELS:
   for t in TASKS:
    key=f+'__'+m+'__'+t;s=z[key].astype(float);scores[f,m,t]=s;unique_counts[f,m,t]=len(np.unique(s))
    if t=='reg':
     xc=tie_codes(s);codes[f,m,t]=xc; vals_r=[];vals_e=[]
     for ix in samples:
      vals_r.append(weighted_spearman(ix,xc,yc,unique_counts[f,m,t],unique_y)); vals_e.append(float(mean_squared_error(y[ix],s[ix])**.5))
     point={'spearman':float(spearmanr(y,s).correlation),'rmse':float(mean_squared_error(y,s)**.5)}; ci={'spearman':qci(vals_r),'rmse':qci(vals_e)};valid={'spearman':B,'rmse':B}
    else:
     class_codes[f,m,t]=tie_codes(s);vals_a=[];vals_ap=[]
     for ix in samples:
      a,ap=weighted_auc_ap(ix,class_codes[f,m,t],lab,unique_counts[f,m,t])
      if a is not None:vals_a.append(a);vals_ap.append(ap)
     point={'auc':float(roc_auc_score(lab,s)),'average_precision':float(average_precision_score(lab,s))};ci={'auc':qci(vals_a),'average_precision':qci(vals_ap)};valid={'auc':len(vals_a),'average_precision':len(vals_ap)}
    result['metrics'][f+'/'+m+'/'+t]={'point':point,'ci95':ci,'valid_bootstrap_replicates':valid}
 for m in MODELS:
  for t in TASKS:
   raw=scores['raw',m,t];st=scores['structural',m,t]
   if t=='reg':
    rc=codes['raw',m,t];sc=codes['structural',m,t];d_r=[];d_e=[]
    for ix in samples:
     d_r.append(weighted_spearman(ix,rc,yc,unique_counts['raw',m,t],unique_y)-weighted_spearman(ix,sc,yc,unique_counts['structural',m,t],unique_y))
     d_e.append(float(mean_squared_error(y[ix],raw[ix])**.5-mean_squared_error(y[ix],st[ix])**.5))
    point={'spearman':float(spearmanr(y,raw).correlation-spearmanr(y,st).correlation),'rmse':float(mean_squared_error(y,raw)**.5-mean_squared_error(y,st)**.5)};ci={'spearman':qci(d_r),'rmse':qci(d_e)};valid={'spearman':B,'rmse':B}
   else:
    da=[];dp=[];raw_codes=class_codes['raw',m,t];st_codes=class_codes['structural',m,t]
    for ix in samples:
     ra,rp=weighted_auc_ap(ix,raw_codes,lab,unique_counts['raw',m,t]);sa,sp=weighted_auc_ap(ix,st_codes,lab,unique_counts['structural',m,t])
     if ra is not None and sa is not None:da.append(ra-sa);dp.append(rp-sp)
    point={'auc':float(roc_auc_score(lab,raw)-roc_auc_score(lab,st)),'average_precision':float(average_precision_score(lab,raw)-average_precision_score(lab,st))};ci={'auc':qci(da),'average_precision':qci(dp)};valid={'auc':len(da),'average_precision':len(dp)}
   result['paired_raw_minus_structural'][m+'/'+t]={'point_difference':point,'ci95':ci,'valid_bootstrap_replicates':valid}
 result['script_sha256']=sha(Path(__file__));OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2,sort_keys=True),encoding='utf-8');print('WROTE',OUT,'sha256',sha(OUT))
if __name__=='__main__':main()
