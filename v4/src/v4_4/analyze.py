"""Train/evaluate the preregistered V4.4 models on hash-disjoint architecture splits."""
from __future__ import print_function
import argparse,json,os,hashlib,platform,sklearn,scipy
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge,LogisticRegression,Lasso
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,GradientBoostingRegressor,GradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,mean_squared_error
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

SEED=20261209

def matrices(X,kind,interaction=False):
    X=np.asarray(X,dtype=float)
    cats=list(range(21,26)) if kind=="raw" else list(range(5,10))
    categories=[np.array([0,1,2]) if kind=="raw" else np.array([0,1,2,3]) for _ in cats]
    enc=OneHotEncoder(categories=categories,handle_unknown="ignore",sparse=False)
    base=ColumnTransformer([("cat",enc,cats)],remainder="passthrough")
    z=base.fit_transform(X)
    if not interaction:return z
    # Fixed, limited interactions only: connection-to-output x active operation, skip x non-skip path,
    # and two-edge path products. The raw adjacency layout follows nb101.flatten_code.
    out=[]
    if kind=="raw":
        # one-hot categories occupy the first 15 columns; edge bits are the remaining 21 columns.
        edge=z[:,15:36]
        for node in range(5):
            to_out=edge[:,16+node]
            for op in range(3):out.append(z[:,node*3+op]*to_out)
        alt=[]
        for r in range(len(X)):
            bits=[int(v) for v in X[r,:21]]
            mat=np.zeros((7,7),dtype=int);p=0
            for dst in range(1,7):
                for src in range(dst):mat[src,dst]=bits[p];p+=1
            reach=mat.copy()
            for k in range(7):
                for i in range(7):
                    for j in range(7):reach[i,j]=int(bool(reach[i,j] or (reach[i,k] and reach[k,j])))
            alt.append(float(bool(reach[0,6]) and not bool(mat[0,6])))
        out.append(edge[:,15]*np.asarray(alt))
        for a in range(7):
            for b in range(a+1,7):
                for c in range(b+1,7):
                    ia=b*(b-1)//2+a; ib=c*(c-1)//2+b
                    out.append(edge[:,ia]*edge[:,ib])
        inter=np.column_stack(out) if out else np.zeros((len(X),0))
    else:
        # one-hot structural operation states (20 columns), then the 14 numeric structural fields.
        for node in range(5):
            for op in range(4):out.append(z[:,node*4+op]*X[:,node])
        numeric=z[:,20:]
        for a,b in ((13,12),(11,10),(14,16),(15,17)):
            out.append(X[:,a]*X[:,b])
        inter=np.column_stack(out)
    return np.column_stack([z,inter])

def model(name,task,kind):
    if name=="ridge_logistic":return make_pipeline(preprocess(kind),StandardScaler(),LogisticRegression(C=1.0,max_iter=500,random_state=SEED)) if task=="class" else make_pipeline(preprocess(kind),StandardScaler(),Ridge(alpha=1.0))
    if name=="random_forest":return make_pipeline(preprocess(kind),RandomForestClassifier(n_estimators=200,max_depth=12,min_samples_leaf=5,n_jobs=-1,random_state=SEED)) if task=="class" else make_pipeline(preprocess(kind),RandomForestRegressor(n_estimators=200,max_depth=12,min_samples_leaf=5,n_jobs=-1,random_state=SEED))
    if name in ("gradient_boosting_depth2","gradient_boosting_depth3"):
        d=2 if name.endswith("2") else 3
        return make_pipeline(preprocess(kind),GradientBoostingClassifier(n_estimators=200,learning_rate=.05,max_depth=d,random_state=SEED)) if task=="class" else make_pipeline(preprocess(kind),GradientBoostingRegressor(n_estimators=200,learning_rate=.05,max_depth=d,random_state=SEED))
    if name=="sparse_limited_interactions":
        return make_pipeline(StandardScaler(),LogisticRegression(C=.05,penalty="l1",solver="liblinear",max_iter=500,random_state=SEED)) if task=="class" else make_pipeline(StandardScaler(),Lasso(alpha=.001,max_iter=10000,tol=1e-4,random_state=SEED))
    raise KeyError(name)

def preprocess(kind):
    cats=list(range(21,26)) if kind=="raw" else list(range(5,10))
    catspec=[np.array([0,1,2]) if kind=="raw" else np.array([0,1,2,3]) for _ in cats]
    return ColumnTransformer([("cat",OneHotEncoder(categories=catspec,handle_unknown="ignore",sparse=False),cats)],remainder="passthrough")

def interaction_names(kind):
    if kind=="structural":
        names=["opeff%d=%d"%(i,o) for i in range(1,6) for o in range(4)]
        names += ["live%d"%i for i in range(1,6)]+["n_live","n_edges","depth","skip","n_into_out","n_from_in","n_conv3","n_conv1","n_pool"]
        names += ["live%d_x_opeff%d=%d"%(i,i,o) for i in range(1,6) for o in range(4)]
        names += ["skip_x_depth","n_edges_x_n_live","n_into_out_x_n_conv3","n_from_in_x_n_conv1"]
    else:
        names=["operation%d=%d"%(i,o) for i in range(1,6) for o in range(3)]
        names += ["edge_%02d"%i for i in range(1,22)]
        names += ["operation%d=%d_x_edge%d_to_output"%(i,o,i) for i in range(1,6) for o in range(3)]
        names += ["skip_x_alternative_path"]
        names += ["edge_%d_%d_x_edge_%d_%d"%(a,b,b,c) for a in range(7) for b in range(a+1,7) for c in range(b+1,7)]
    return names

def _scores(est,X,task):
    return est.predict_proba(X)[:,1] if task=="class" and hasattr(est,"predict_proba") else est.decision_function(X) if task=="class" else est.predict(X)

def _auc_ci(y,s,seed=0,B=2000):
    rng=np.random.RandomState(seed); n=len(y); vals=[]
    for _ in range(B):
        ix=rng.randint(0,n,n)
        if len(np.unique(y[ix]))<2:continue
        vals.append(roc_auc_score(y[ix],s[ix]))
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]

def _ci(y,s,metric,seed=0,B=2000):
    rng=np.random.RandomState(seed);n=len(y);vals=[]
    for _ in range(B):
        ix=rng.randint(0,n,n)
        if metric in ("auc","ap") and len(np.unique(y[ix]))<2:continue
        if metric=="auc":v=roc_auc_score(y[ix],s[ix])
        elif metric=="ap":v=average_precision_score(y[ix],s[ix])
        elif metric=="rmse":v=mean_squared_error(y[ix],s[ix])**.5
        else:v=spearmanr(y[ix],s[ix]).correlation
        if np.isfinite(v):vals.append(v)
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]

def _split_train(X,y,ids,seed=SEED,max_n=100000):
    if len(ids)<=max_n:return ids
    rng=np.random.RandomState(seed); rank=np.argsort(np.argsort(y[ids],kind="mergesort"),kind="mergesort")
    bins=np.minimum(9,(rank*10)//len(ids)); chosen=[]
    for b in range(10):
        ix=ids[bins==b]; n=int(round(max_n*len(ix)/len(ids)))
        chosen.extend(rng.choice(ix,size=min(n,len(ix)),replace=False).tolist())
    return np.asarray(sorted(chosen[:max_n]),dtype=int)

def main():
    p=argparse.ArgumentParser();p.add_argument("--exp",default="v4_runs/v4_4");p.add_argument("--out",default="v4_runs/v4_4/results");a=p.parse_args()
    z=np.load(os.path.join(a.exp,"features.npz"),allow_pickle=False)
    raw=z["raw"].astype(float);struct=z["structural"].astype(float);y=z["target"].astype(float);bucket=z["bucket"]
    train=np.where(bucket<=7)[0];tune=np.where(bucket==8)[0];hold=np.where(bucket==9)[0]
    threshold=float(np.quantile(y[train],.90)); label=(y>=threshold).astype(int)
    train_fit=_split_train(raw,y,train)
    results={"n":{"all":len(y),"train":len(train),"train_fit":len(train_fit),"tune":len(tune),"holdout":len(hold)},"elite_threshold":threshold,"models":{},"selected":{}}
    fitted={}; tune_score={}
    for kind,Xall in (("raw",raw),("structural",struct)):
        X=Xall.copy(); candidates=("ridge_logistic","random_forest","gradient_boosting_depth2","gradient_boosting_depth3","sparse_limited_interactions")
        for name in candidates:
            if name=="sparse_limited_interactions":Xfit=matrices(X[train_fit],kind,True);Xtune=matrices(X[tune],kind,True);Xhold=matrices(X[hold],kind,True)
            else:Xfit=X[train_fit];Xtune=X[tune];Xhold=X[hold]
            for task,target in (("reg",y),("class",label)):
                est=model(name,task,kind);est.fit(Xfit,target[train_fit])
                pred_t=_scores(est,Xtune,task);pred_h=_scores(est,Xhold,task)
                key=kind+"/"+name+"/"+task
                if task=="class":
                    met={"tune_auc":float(roc_auc_score(label[tune],pred_t)),"holdout_auc":float(roc_auc_score(label[hold],pred_h)),
                         "holdout_average_precision":float(average_precision_score(label[hold],pred_h))}
                else:
                    met={"tune_spearman":float(spearmanr(y[tune],pred_t).correlation),"holdout_spearman":float(spearmanr(y[hold],pred_h).correlation),
                         "holdout_rmse":float(mean_squared_error(y[hold],pred_h)**.5)}
                results["models"][key]=met
                if task=="class":fitted[key]=(est,pred_h);tune_score[key]=met["tune_auc"]
                else:fitted[key]=(est,pred_h);tune_score[key]=met["tune_spearman"]
    # Choose the structural classifier by tune AUC only; holdout is evaluated once for the gate.
    names=[k for k in results["models"] if k.startswith("structural/") and k.endswith("/class")]
    selected=max(names,key=lambda k:tune_score[k]);results["selected"]["gate_model"]=selected
    reg_selected={}
    for kind in ("raw","structural"):
        candidates=[k for k in results["models"] if k.startswith(kind+"/") and k.endswith("/reg")]
        best=max(candidates,key=lambda k:tune_score[k]);reg_selected[kind]=best
        pred=fitted[best][1];results["selected"][kind+"_regression_model"]=best
        results["models"][best]["holdout_spearman_ci95"]=_ci(y[hold],pred,"spearman")
        results["models"][best]["holdout_rmse_ci95"]=_ci(y[hold],pred,"rmse")
    for kind in ("raw","structural"):
        candidates=[k for k in results["models"] if k.startswith(kind+"/") and k.endswith("/class")]
        best=max(candidates,key=lambda k:tune_score[k]);pred=fitted[best][1];results["selected"][kind+"_classification_model"]=best
        results["models"][best]["holdout_auc_ci95"]=_ci(label[hold],pred,"auc")
        results["models"][best]["holdout_average_precision_ci95"]=_ci(label[hold],pred,"ap")
    # OOF threshold for selected model; use five architecture-stratified folds from training sample only.
    name=selected.split("/")[1]; Xfit=struct[train_fit]; yy=label[train_fit];oof=np.zeros(len(train_fit))
    if name=="sparse_limited_interactions":Xfit=matrices(Xfit,"structural",True)
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for tr,va in skf.split(np.zeros(len(yy)),yy):
        est=model(name,"class","structural");est.fit(Xfit[tr],yy[tr]);oof[va]=_scores(est,Xfit[va],"class")
    cutoff=float(np.quantile(oof,.30)); holdscore=fitted[selected][1];false_veto=float(np.mean(holdscore[label[hold]==1]<cutoff))
    pos_scores=holdscore[label[hold]==1];rng=np.random.RandomState(SEED);boot=[float(np.mean(rng.choice(pos_scores,size=len(pos_scores),replace=True)<cutoff)) for _ in range(2000)]
    results["selected"].update({"oof_score_cutoff_q30":cutoff,"holdout_false_veto_rate":false_veto,
      "holdout_false_veto_rate_ci95":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],
      "auc_gate":results["models"][selected]["holdout_auc"],"auc_gate_pass":results["models"][selected]["holdout_auc"]>=.60,
      "false_veto_gate_pass":false_veto<=.20,"both_gates_pass":bool(results["models"][selected]["holdout_auc"]>=.60 and false_veto<=.20)})
    # Grouped permutation on untouched holdout; resample architectures to show rank stability.
    est=fitted[selected][0];chosen_family=selected.split("/")[1]
    groups={"active_nodes_and_operations":list(range(10))+[16,17,18],
            "graph_size_and_depth":[10,11,12],"input_output_connectivity":[13,14,15]}
    Xh=struct[hold]; yh=label[hold];base=fitted[selected][1]
    rng=np.random.RandomState(SEED);drops={g:[] for g in groups}
    def predict_grouped(x):
        xx=matrices(x,"structural",True) if chosen_family=="sparse_limited_interactions" else x
        return _scores(est,xx,"class")
    for _ in range(200):
        ix=rng.randint(0,len(yh),len(yh)); yb=yh[ix]
        if len(np.unique(yb))<2:continue
        base_auc=roc_auc_score(yb,base[ix])
        for group,cols in groups.items():
            src=rng.permutation(ix); xp=Xh[ix].copy(); xp[:,cols]=Xh[src][:,cols]
            drops[group].append(float(base_auc-roc_auc_score(yb,predict_grouped(xp))))
    results["importance"]={g:{"mean_auc_drop":float(np.mean(v)),"ci95":[float(np.quantile(v,.025)),float(np.quantile(v,.975))],"rank1_fraction":0.0} for g,v in drops.items()}
    n_imp=min(len(v) for v in drops.values())
    for i in range(n_imp):
        ranked=sorted(groups,key=lambda g:drops[g][i] if i<len(drops[g]) else -float("inf"))
        if ranked:results["importance"][ranked[-1]]["_top_count"]=results["importance"][ranked[-1]].get("_top_count",0)+1
    for v in results["importance"].values():
        v["rank1_fraction"]=float(v.pop("_top_count",0))/max(1,n_imp)
    # Drop-group refits: replace each complete, preregistered feature group with its train mode, then refit.
    drop_groups={"active_nodes_and_operations":list(range(10))+[16,17,18],
                 "graph_size_and_depth":[10,11,12],"input_output_connectivity":[13,14,15]}
    results["drop_group_refit"]={}
    for group,cols in drop_groups.items():
        xtr=struct[train_fit].copy();xt=struct[tune].copy();xh=struct[hold].copy()
        for col in cols:
            vals,counts=np.unique(xtr[:,col],return_counts=True);mode=vals[np.argmax(counts)]
            xtr[:,col]=mode;xt[:,col]=mode;xh[:,col]=mode
        if chosen_family=="sparse_limited_interactions":
            xtr=matrices(xtr,"structural",True);xt=matrices(xt,"structural",True);xh=matrices(xh,"structural",True)
        ab=model(chosen_family,"class","structural");ab.fit(xtr,label[train_fit]);
        results["drop_group_refit"][group]={"tune_auc":float(roc_auc_score(label[tune],_scores(ab,xt,"class"))),
          "holdout_auc":float(roc_auc_score(label[hold],_scores(ab,xh,"class"))),
          "holdout_auc_change_vs_full":float(roc_auc_score(label[hold],_scores(ab,xh,"class"))-results["models"][selected]["holdout_auc"])}
    interaction_est=fitted.get("structural/sparse_limited_interactions/class",(None,None))[0]
    if interaction_est is not None:
        co=np.asarray(interaction_est[-1].coef_).reshape(-1)
        names=interaction_names("structural")
        results["interaction_model"]={"nonzero_coefficients":int(np.sum(np.abs(co)>1e-8)),
          "top_absolute_coefficient_indices":np.argsort(np.abs(co))[-20:][::-1].astype(int).tolist(),
          "top_absolute_feature_names":[names[i] for i in np.argsort(np.abs(co))[-20:][::-1]],
          "top_absolute_coefficients":co[np.argsort(np.abs(co))[-20:][::-1]].astype(float).tolist()}
    os.makedirs(a.out,exist_ok=True)
    pred_path=os.path.join(a.out,"holdout_predictions.npz")
    pred_payload={"architecture_hash":z["hashes"][hold],"true_mean_validation":y[hold],"true_high_quality":label[hold]}
    for key,(est,pred) in fitted.items():pred_payload[key.replace("/","__")]=np.asarray(pred)
    np.savez_compressed(pred_path,**pred_payload)
    sample_path=os.path.join(a.out,"train_fit_hashes.txt")
    with open(sample_path,"w",encoding="utf-8",newline="\n") as f:
        f.write("\n".join(str(x) for x in z["hashes"][train_fit])+"\n")
    with open(os.path.join(a.out,"analysis.json"),"w",encoding="utf-8") as f:json.dump(results,f,indent=2,sort_keys=True)
    cfgpath=Path("v4/configs/v4_4.yaml")
    manifest={"experiment_id":"v4_4","feature_archive_sha256":hashlib.sha256(Path(a.exp,"features.npz").read_bytes()).hexdigest(),
      "prediction_archive_sha256":hashlib.sha256(Path(pred_path).read_bytes()).hexdigest(),
      "analysis_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      "train_fit_hashes_sha256":hashlib.sha256(Path(sample_path).read_bytes()).hexdigest(),
      "config_sha256":hashlib.sha256(cfgpath.read_bytes()).hexdigest(),"python":platform.python_version(),
      "numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,
      "holdout_rows":int(len(hold)),"target_threshold":threshold,
      "train_fit_rows":int(len(train_fit)),"labels_include_test":False}
    with open(os.path.join(a.out,"analysis_manifest.json"),"w",encoding="utf-8") as f:json.dump(manifest,f,indent=2,sort_keys=True)
    print("selected=%s AUC=%.4f false_veto=%.4f both=%s"%(selected,results["selected"]["auc_gate"],false_veto,results["selected"]["both_gates_pass"]))
if __name__=="__main__":main()
