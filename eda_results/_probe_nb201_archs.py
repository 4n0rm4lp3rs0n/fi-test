# -*- coding: utf-8 -*-
"""Bounded metadata inspection: stop before 5GB NASBench201 metric payload."""
from pathlib import Path
import collections,json,pickle,pickletools,os,time
p=Path(__file__).resolve().parent.parent / 'datas' / 'NAS-Bench-201-v1_1-096897.pth'
arches=[]
start=time.time()
with p.open('rb') as f:
    for _ in range(3): pickle.load(f)
    start_offset=f.tell()
    found=False
    for op,arg,pos in pickletools.genops(f):
        if op.name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE'):
            if arg=='meta_archs':
                found=True
                continue
            if arg=='arch2infos':
                print('stopped_at', pos,'elapsed_sec',round(time.time()-start,2))
                break
            if found and isinstance(arg,str) and arg.startswith('|') and '~' in arg:
                arches.append(arg)
print('file',str(p),'bytes',p.stat().st_size)
print('architecture_count',len(arches),'unique',len(set(arches)), 'first',arches[:2])
op_counts=collections.Counter()
for arch in arches:
    for segment in arch.split('|'):
        if '~' in segment: op_counts[segment.split('~')[0]] += 1
print('operations',dict(op_counts))
out={'file':p.name,'file_bytes':p.stat().st_size,'architecture_count':len(arches),'unique_architectures':len(set(arches)),'sample_architectures':arches[:5],'operation_counts':dict(op_counts),'method':'pickle opcode parse of meta_archs only; architecture list verified; performance metrics not loaded'}
dest=Path(__file__).parent / 'nb201_inspection.json'
dest.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
print('SAVED',str(dest))
