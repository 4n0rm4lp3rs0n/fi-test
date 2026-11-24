# -*- coding: utf-8 -*-
"""Sample final evaluation-accuracy floats from legacy NASBench-201 pickle WITHOUT torch.load.

This streams pickle opcodes and extracts only scalar metric entries. It does not
execute pickle constructors; sampling uses FIRST_N architectures in file order.
Not a benchmark-wide statistic. Unpickling from untrusted files is unsafe;
this opcode parser is read-only and intentionally limited to scalar fields.
"""
import pickle,pickletools,json
from pathlib import Path
from collections import defaultdict
PTH=Path(__file__).resolve().parent.parent/'datas'/'NAS-Bench-201-v1_1-096897.pth'
OUT=Path(__file__).resolve().parent/'nb201_metric_sample.json'
LIMIT=100
meta={}
budget=None
dataset=None
section=None
arch=None
pending_key=None
memo={}
prev_semantic=None
rows=[]
seen=set()
with PTH.open('rb') as f:
 for _ in range(3):pickle.load(f)
 in_data=False
 for op,arg,pos in pickletools.genops(f):
    op_name=op.name
    if not in_data:
        if arg=='arch2infos':in_data=True
        continue
    semantic=None
    if op_name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE'):
        semantic=arg
    elif op_name in ('BINGET','LONG_BINGET','GET'):
        semantic=memo.get(arg)
    elif op_name in ('BINPUT','LONG_BINPUT','PUT'):
        memo[arg]=prev_semantic
    if isinstance(semantic,str):
        if semantic.startswith('|') and '~' in semantic and semantic!=arch:
            if arch is not None and len(seen)>=LIMIT:break
            arch=semantic
            seen.add(arch)
            dataset=None;section=None
        if semantic in ('full','less'):
            budget='200' if semantic=='full' else '12'
            section=None
        elif semantic in ('cifar10-valid','cifar10','cifar100','ImageNet16-120'):
            dataset=semantic
            section=None
        elif semantic in ('train_acc1es','train_losses','eval_acc1es','eval_losses','eval_times','train_times','seed'):
            section=semantic
        if '@' in semantic and section=='eval_acc1es':
            label,epoch=semantic.rsplit('@',1)
            if label in ('x-valid','ori-test','x-test') and epoch in ('11','199'):
                pending_key=(arch,budget,dataset,label,epoch)
            else:pending_key=None
        elif semantic not in ('seed','train_acc1es','eval_acc1es','eval_losses','eval_times','train_losses','train_times'):
            if '@' not in semantic:pending_key=None
    if op_name=='BINFLOAT' and pending_key is not None:
        arch_name,budget_name,dataset_name,label,epoch=pending_key
        if budget_name is not None and dataset_name is not None:
            key=(arch_name,budget_name,dataset_name,label,epoch)
            if key not in meta:
                meta[key]=float(arg)
        pending_key=None
    if op_name not in ('BINPUT','LONG_BINPUT','PUT'):
        prev_semantic=semantic
    if len(seen)>=LIMIT and len(meta)>LIMIT*5 and pos>60000000:break
for (a,b,d,l,e),v in meta.items():
    rows.append(dict(arch=a,hp=b,dataset=d,split=l,epoch=int(e)+1,accuracy_percent=v))
summary={'source':PTH.name,'method':'opcode scan without torch.load; first 100 architectures in file order, not representative sampling','sample_unique_architectures':len(seen),'records':rows,'metric_count':len(rows)}
OUT.write_text(json.dumps(summary,ensure_ascii=False,indent=1),encoding='utf-8')
print('SAVED',OUT,'unique architectures',len(seen),'metrics',len(rows))
print('First ten metrics',rows[:10])
