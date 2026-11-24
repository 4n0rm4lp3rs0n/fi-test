import csv,mmap
from pathlib import Path
p=Path('datas/NAS-Bench-201-v1_1-096897.pth')
archs={}
with open('eda_results/nb201_full_accuracy_by_arch.csv',encoding='utf-8') as f:
 for r in csv.DictReader(f):
  idx=int(r['architecture_index'])
  if idx in (14162,14163,14164): archs[idx]=r['architecture']
print(archs)
with p.open('rb') as f:
 m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
 for idx,arch in archs.items():
  needle=arch.encode('utf-8');offset=m.find(needle,4_300_000_000)
  starts=[]
  for i in range(6):
   if offset<0:break
   starts.append(offset)
   offset=m.find(needle,offset+len(needle))
  print('idx',idx,'occurrences',starts)
 m.close()
