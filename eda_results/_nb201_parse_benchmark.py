import pickle,pickletools,time,collections
from pathlib import Path
p=Path('datas/NAS-Bench-201-v1_1-096897.pth'); f=p.open('rb')
for _ in range(3):pickle.load(f)
start=time.time(); count=collections.Counter(); limit=80_000_000
for op,arg,pos in pickletools.genops(f):
    count[op.name]+=1
    if pos>limit:break
print('ops',sum(count.values()),'time',round(time.time()-start,2),'MBps',round(limit/1e6/(time.time()-start),2));print('counts',count.most_common(30))
