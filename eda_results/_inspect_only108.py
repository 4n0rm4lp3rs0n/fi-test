# -*- coding: utf-8 -*-
"""Streaming NASBench-101 TFRecord inspection; no TensorFlow runtime needed.

TFRecords in the official NASBench101 repository store a JSON tuple in each
TFRecord binary frame, with ModelMetrics encoded as a protobuf/base64 field.
This script scans the full only108 file, without materializing every record.
"""
from pathlib import Path
from collections import Counter, defaultdict
import struct, json, base64, math, time, sys, csv
from nasbench.lib import model_metrics_pb2

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'datas'/'nasbench_only108.tfrecord'
OUT=Path(__file__).resolve().parent

class RunningStats:
    def __init__(self):
        self.n=0
        self.s=0.0
        self.ss=0.0
        self.minimum=float("inf")
        self.maximum=float("-inf")
    def push(self,v):
        x=float(v)
        if not math.isfinite(x): return
        self.n+=1
        self.s+=x
        self.ss+=x*x
        if x<self.minimum:self.minimum=x
        if x>self.maximum:self.maximum=x
    def as_dict(self):
        return dict(count=self.n,mean=(self.s/self.n if self.n else None),
                    std=(math.sqrt(max((self.ss-self.s*self.s/self.n)/(self.n-1),0)) if self.n>1 else None),
                    min=(self.minimum if self.n else None), max=(self.maximum if self.n else None))

def tfrecord_bytes(path):
    with open(str(path),'rb') as f:
        while True:
            length=f.read(8)
            if not length:break
            if len(length)!=8:raise ValueError("Truncated TFRecord length")
            n=struct.unpack('<Q',length)[0]
            if n>100*1024*1024:raise ValueError("Unexpected record size")
            if len(f.read(4))!=4:raise ValueError("Truncated length CRC")
            payload=f.read(n)
            if len(payload)!=n:raise ValueError("Truncated data")
            if len(f.read(4))!=4:raise ValueError("Truncated data CRC")
            yield payload

print("Reading",DATA,"bytes",DATA.stat().st_size,flush=True)
started=time.time()
counts=Counter()
hash_trials=Counter()
epochs=Counter()
node_counts=Counter()
edges=Counter()
operation_counts=Counter()
stats={k:RunningStats() for k in ("train_accuracy","validation_accuracy","test_accuracy","training_time_seconds","trainable_parameters")}
sample=[]
for row,payload in enumerate(tfrecord_bytes(DATA),start=1):
    arch, epoch, adjacency, operations, raw_metrics=json.loads(payload.decode('utf-8'))
    metrics=model_metrics_pb2.ModelMetrics.FromString(base64.b64decode(raw_metrics))
    hash_trials[arch]+=1
    epochs[int(epoch)]+=1
    ev=metrics.evaluation_data[-1]
    stats["train_accuracy"].push(ev.train_accuracy)
    stats["validation_accuracy"].push(ev.validation_accuracy)
    stats["test_accuracy"].push(ev.test_accuracy)
    stats["training_time_seconds"].push(ev.training_time)
    stats["trainable_parameters"].push(metrics.trainable_parameters)
    if hash_trials[arch]==1:
        ops=operations.split(',')
        node_counts[len(ops)]+=1
        edges[adjacency.count('1')]+=1
        for operation in ops[1:-1]: operation_counts[operation]+=1
    if len(sample)<3:
        sample.append(dict(hash=arch,epoch=epoch,node_count=len(operations.split(',')),n_edges=adjacency.count('1'),
            parameters=metrics.trainable_parameters,training_time=ev.training_time,
            validation_accuracy=ev.validation_accuracy,test_accuracy=ev.test_accuracy))
    if row%300000==0:
        print('read',row,'rows in',round(time.time()-started,1),'s',flush=True)
output={"source_file":DATA.name,"source_bytes":DATA.stat().st_size,"total_tfrecord_records":row,
    "unique_architectures":len(hash_trials),"epoch_counts":dict(epochs),
    "trial_counts_per_architecture":dict(Counter(hash_trials.values())),
    "node_counts_architectures":dict(node_counts),"edge_counts_architectures":dict(edges),
    "operation_counts_architectures":dict(operation_counts),
    "stats_full":{k:v.as_dict() for k,v in stats.items()},"sample":sample,
    "elapsed_seconds":round(time.time()-started,2),"tfrecord_checksum_validated":False}
target=OUT/"only108_inspection.json"
target.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding="utf-8")
print("DONE",json.dumps({k:output[k] for k in ("total_tfrecord_records","unique_architectures","epoch_counts","trial_counts_per_architecture","stats_full","elapsed_seconds")},indent=2),flush=True)
print("SAVED",target,flush=True)
