"""Build one offline, label-free feature row per NAS-Bench-101 architecture hash."""
from __future__ import print_function
import hashlib
import numpy as np
from nasbench import api
from selfmade import nb101
from addons.v3_struct import struct_features, NAMES as STRUCT_NAMES

RAW_NAMES=["edge_%02d"%i for i in range(1,22)]+["operation_%d"%i for i in range(1,6)]

def _embed(matrix, n=7):
    matrix=np.asarray(matrix,dtype=int); old=matrix.shape[0]
    if old==n:return matrix.copy()
    out=np.zeros((n,n),dtype=int); mp={0:0,old-1:n-1}
    for i in range(1,old-1):mp[i]=i
    for i in range(old):
        for j in range(old):
            if matrix[i,j]:out[mp[i],mp[j]]=1
    return out

def _genome(matrix, operations, space):
    m=_embed(matrix,space.layer_limit)
    ops=list(operations)
    if len(ops)!=space.layer_limit:
        active=ops[1:-1]
        ops=["input"]+active+[space.operations[0]]*(space.layer_limit-len(active)-2)+["output"]
    rows=["".join(str(int(m[src,dst])) for src in range(dst)) for dst in range(1,space.layer_limit)]
    return nb101.GenomeNB101("-".join(rows),ops)

def build(records, out_npz):
    bench=api.NASBench(records)
    space=nb101.NASBench101Space()
    hashes=[]; raw=[]; structural=[]; target=[]
    for h in bench.hash_iterator():
        fixed,computed=bench.get_metrics_from_hash(h)
        genome=_genome(fixed["module_adjacency"],fixed["module_operations"],space)
        raw.append([int(x) for x in genome.code.replace("-","")]+
                   [space.operations.index(o) for o in genome.operations[1:-1]])
        structural.append(struct_features(space,genome))
        reps=computed.get(108)
        if reps is None or len(reps)!=3:raise ValueError("expected 3 epoch-108 repetitions for "+str(h))
        target.append(float(np.mean([x["final_validation_accuracy"] for x in reps])))
        hashes.append(str(h))
    raw=np.asarray(raw,dtype=np.int16); structural=np.asarray(structural,dtype=np.float32); target=np.asarray(target,dtype=np.float32)
    hashes=np.asarray(hashes,dtype="U64")
    if raw.shape[1]!=26 or structural.shape[1]!=19:raise AssertionError("feature dimensions differ from preregistered schema")
    # Split assignment is hash-only and independent of all labels/features.
    buckets=np.asarray([int(hashlib.sha256(h.encode("ascii")).hexdigest()[:8],16)%10 for h in hashes],dtype=np.int8)
    np.savez_compressed(out_npz,hashes=hashes,raw=raw,structural=structural,target=target,bucket=buckets,
                        raw_names=np.asarray(RAW_NAMES,dtype="U32"),structural_names=np.asarray(STRUCT_NAMES,dtype="U32"))
    print("architectures=%d raw=%s structural=%s split=%s"%(len(hashes),raw.shape,structural.shape,
          {int(i):int((buckets==i).sum()) for i in range(10)}),flush=True)
    return hashes,raw,structural,target,buckets

