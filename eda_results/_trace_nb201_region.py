import pickletools,mmap,pickle,collections
from pathlib import Path
p=Path('datas/NAS-Bench-201-v1_1-096897.pth')
needle=b'|none~0|+|none~0|none~1|+|none~0|skip_connect~1|nor_conv_1x1~2|'
with p.open('rb') as f:
 m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
 start=m.find(needle,4_300_000_000)-5
 print('start',start)
 m.close()
with p.open('rb') as f:
 f.seek(start)
 ct=collections.Counter();tokens=collections.Counter();gets=collections.Counter()
 for op,arg,pos in pickletools.genops(f):
  if pos-start>=400000:break
  ct[op.name]+=1
  if op.name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE'):
   if isinstance(arg,str) and ('acc1es' in arg or arg in ('cifar100','cifar10-valid','ImageNet16-120','cifar10','full','less') or '@199' in arg or '@11' in arg):
    tokens[arg]+=1
  if op.name=='LONG_BINGET': gets[arg]+=1
 print('opcounts',ct.most_common(15))
 print('string tokens',tokens.most_common(40))
 print('most common memo gets',gets.most_common(35))
