"""Build task-isolated Gate01 feature archives from the local benchmark APIs.

This phase reads validation labels only. It does not generate D1 pools or read
test labels. NAS-Bench-201's upstream API loads the full .pth file into RAM.
"""
from __future__ import print_function
import argparse, hashlib, os, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'v4'/'src'),str(ROOT/'v4'/'src'/'v4_4')]

def _bucket(h): return int(hashlib.sha256(h.encode('ascii')).hexdigest()[:8],16)%10

def _save(path,hashes,raw,struct,target,raw_names,struct_names,meta,target_trials=None):
    hashes=np.asarray(hashes,dtype='U128');raw=np.asarray(raw,dtype=np.int16)
    struct=np.asarray(struct,dtype=np.float32);target=np.asarray(target,dtype=np.float32)
    bucket=np.asarray([_bucket(str(h)) for h in hashes],dtype=np.int8)
    if len(set(hashes.tolist()))!=len(hashes): raise ValueError('duplicate canonical hash')
    os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
    payload=dict(hashes=hashes,raw=raw,structural=struct,target=target,bucket=bucket,
       raw_names=np.asarray(raw_names,dtype='U64'),structural_names=np.asarray(struct_names,dtype='U64'))
    if target_trials is not None:
        width=max(len(v) for v in target_trials);a=np.full((len(target_trials),width),np.nan,dtype=np.float32)
        for i,vals in enumerate(target_trials):a[i,:len(vals)]=vals
        payload['target_trials']=a
    np.savez_compressed(path,**payload)
    print('%s: n=%d raw=%s structural=%s task=%s'%(path,len(hashes),raw.shape,struct.shape,meta),flush=True)

def prepare_nb101(records,out_dir,budgets=(4,12,36,108)):
    import base64,json,tensorflow as tf
    from nasbench.lib import model_metrics_pb2
    from features import _genome
    from addons.v3_struct import struct_features, NAMES as NB101_STRUCT_NAMES
    from selfmade import nb101
    space=nb101.NASBench101Space()
    # Stream TFRecord rows directly; the NASBench convenience API holds all
    # 5.08M records as Python dictionaries and is unnecessarily memory-heavy.
    data={};n=0
    for serialized in tf.python_io.tf_record_iterator(records):
        h,epoch,adj,ops,raw_metrics=json.loads(serialized.decode('utf-8'));epoch=int(epoch)
        if epoch not in budgets:continue
        entry=data.get(h)
        if entry is None:
            dim=int(np.sqrt(len(adj)));matrix=np.asarray([int(x) for x in adj],dtype=np.int8).reshape((dim,dim))
            operations=ops.split(',');genome=_genome(matrix,operations,space)
            rv=[int(x) for x in genome.code.replace('-','')]+[space.operations.index(o) for o in genome.operations[1:-1]]
            entry=data[h]={'raw':rv,'structural':struct_features(space,genome),'trials':{int(b):[] for b in budgets}}
        metrics=model_metrics_pb2.ModelMetrics.FromString(base64.b64decode(raw_metrics))
        entry['trials'][epoch].append(float(metrics.evaluation_data[2].validation_accuracy))
        n+=1
        if n%500000==0:print('NB101 TFRecord rows streamed',n,flush=True)
    raw_names=['edge_%02d'%i for i in range(1,22)]+['operation_%d'%i for i in range(1,6)]
    print('NB101 unique architectures',len(data),flush=True)
    for b in budgets:
        h=[];r=[];s=[];y=[];trials=[]
        for key,e in data.items():
            vals=e['trials'][int(b)]
            if not vals:continue
            if len(vals)!=3:raise ValueError('expected 3 repeats for hash %s at budget %s, got %d'%(key,b,len(vals)))
            h.append(key);r.append(e['raw']);s.append(e['structural']);y.append(float(np.mean(vals)));trials.append(vals)
        _save(os.path.join(out_dir,'nb101_cifar10_%d'%b,'features.npz'),h,r,s,y,raw_names,NB101_STRUCT_NAMES,
              {'benchmark':'nasbench101','budget':b,'target':'mean final_validation_accuracy over available repeats'},trials)

def _nb201_pct_to_frac(value):
    # NAS-Bench-201 valid-accuracy is always reported on the [0, 100] percentage
    # scale; unconditionally divide by 100.0 so <=1.0% models (e.g. 1.0% on
    # CIFAR-100 or 0.8333% on ImageNet16-120) are not left unscaled as 1.0/0.833.
    return float(value) / 100.0

def prepare_nb201(records,out_dir,tasks):
    sys.path.insert(0,str(ROOT/'nb201_api'))
    from nas_201_api.api_201 import NASBench201API
    from v4_5.nb201_features import (op_ids_from_arch,raw_onehot,structural_features,
        STRUCTURAL_NAMES as NB201_STRUCT_NAMES)
    print('Loading NAS-Bench-201 API; this deserializes the complete file into memory.',flush=True)
    api=NASBench201API(records,verbose=False)
    for task in tasks:
        dataset=task['dataset'];epochs=int(task['budget']);hp=str(epochs);iepoch=epochs-1
        hashes=[];raw=[];struct=[];target=[];trials=[]
        for idx,arch in enumerate(api.meta_archs):
            try:
                meta=api.query_meta_info_by_index(idx,hp=hp)
                available=meta.get_dataset_seeds(dataset)
                vals=[]
                for trial_seed in available:
                    info=api.get_more_info(idx,dataset,iepoch=iepoch,hp=hp,is_random=int(trial_seed))
                    value=info.get('valid-accuracy')
                    if value is not None:vals.append(_nb201_pct_to_frac(value))
            except Exception: continue
            if not vals: continue
            hashes.append(str(arch));ops=op_ids_from_arch(str(arch));raw.append(raw_onehot(ops))
            struct.append(structural_features(ops));target.append(float(np.mean(vals)));trials.append(vals)
            if (idx+1)%2500==0: print(task['id'],'architectures visited',idx+1,flush=True)
        if not hashes: raise RuntimeError('no validation labels available for '+task['id'])
        _save(os.path.join(out_dir,task['id'],'features.npz'),hashes,raw,struct,target,
              ['edge%d_op%d'%(e,o) for e in range(6) for o in range(5)],NB201_STRUCT_NAMES,
              {'benchmark':'nasbench201','dataset':dataset,'budget':epochs,'valid_only':True},trials)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='benchmark',required=True)
    a=sub.add_parser('nb101');a.add_argument('--records',default='datas/nasbench_full.tfrecord');a.add_argument('--out',default='v4_runs/gate01')
    b=sub.add_parser('nb201');b.add_argument('--records',default='datas/NAS-Bench-201-v1_1-096897.pth');b.add_argument('--out',default='v4_runs/gate01');b.add_argument('--tasks-json',required=True)
    x=p.parse_args()
    if x.benchmark=='nb101': prepare_nb101(x.records,x.out)
    else:
        import json
        prepare_nb201(x.records,x.out,json.load(open(x.tasks_json,encoding='utf-8')))
if __name__=='__main__': main()
