# -*- coding: utf-8 -*-
"""Recover one architecture metrics after ignoring non-architecture pickle string."""
import csv,pickle,pickletools,mmap,math,collections
from pathlib import Path
from _extract_nb201_full_accuracy import keep,SPLITS
p=Path(__file__).resolve().parent.parent/"datas/NAS-Bench-201-v1_1-096897.pth"
csvfile=Path(__file__).resolve().parent/"nb201_full_accuracy_by_arch.csv"
arches={}
with csvfile.open(encoding="utf-8") as f:
 for r in csv.DictReader(f):
  idx=int(r["architecture_index"])
  if idx in (14162,14163,14164):arches[idx]=r["architecture"]
target=arches[14163]
next_arch=arches[14164]
with p.open("rb") as f:
 m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
 start=m.find(target.encode("utf-8"),4_300_000_000)-5
 end=m.find(next_arch.encode("utf-8"),start+5)-5
 print("SOURCE RANGE:",start,end,end-start)
 print("OPCODE AT START",list(m[start:start+20]),flush=True)
 m.close()

# read meta_archs + first few model records to map interned names:
memo={};prev=None
with p.open("rb") as f:
 for i in range(3):pickle.load(f)
 for op,arg,pos in pickletools.genops(f):
  name=op.name; sem=None
  if name in ("BINUNICODE","SHORT_BINUNICODE","UNICODE") and isinstance(arg,str) and keep(arg):
   sem=arg
  elif name in ("BINGET","LONG_BINGET","GET"): sem=memo.get(arg)
  elif name in ("BINPUT","LONG_BINPUT","PUT"):
   if prev is not None: memo[arg]=prev
  if name not in ("BINPUT","LONG_BINPUT","PUT"): prev=sem
  if pos>2_800_000:break
print("WARMED MEMO:",len(memo),[(k,memo.get(k)) for k in (15632,15639,15688,15684,17118,18145,15659)],flush=True)

prev=None
budget="200"
dataset=None
section=None
pending=None
in_acc=False
aggregates={}
trial_groups={'200':0,'12':0}
count=0
with p.open("rb") as f:
 f.seek(start)
 for op,arg,pos in pickletools.genops(f):
  if pos>=end:break
  name=op.name;sem=None
  if name in ("BINUNICODE","SHORT_BINUNICODE","UNICODE") and isinstance(arg,str) and keep(arg):
   sem=arg
  elif name in ("BINGET","LONG_BINGET","GET"):sem=memo.get(arg)
  elif name in ("BINPUT","LONG_BINPUT","PUT"):
   if prev is not None:memo[arg]=prev
  if sem in ('eval_acc1es','cifar100','ImageNet16-120','cifar10-valid','cifar10','less','full'):
   print('DEBUG FIELD',pos,repr(sem),'ds',dataset,'hp',budget,'section',section)
  if sem is not None:
   if sem.startswith('|') and '~' in sem:
    if sem==next_arch:break
    if sem!=target:
     print('IGNORED INVALID ARCH TOKEN',repr(sem)[:110],flush=True)
   elif sem in ('full','less'):
    budget='200' if sem=='full' else '12';section=None;dataset=None
   elif sem in ('cifar10','cifar10-valid','cifar100','ImageNet16-120'):
    dataset=sem;section=None
   elif sem in ('eval_acc1es','eval_losses','eval_times','train_acc1es','train_losses','train_times','seed'):
    section=sem
    if sem=='eval_acc1es':
     in_acc=True
     block=trial_groups[budget];trial_groups[budget]+=1
     if budget=='200':
      dataset=('cifar10-valid','cifar10','cifar100','ImageNet16-120')[block%4]
     else:
      dataset=('cifar10-valid','cifar10-valid','cifar10','cifar100','ImageNet16-120')[block]
     print('RECOVERY GROUP',budget,block,dataset,flush=True)
   if section=='eval_acc1es' and in_acc and '@' in sem:
    which, ep=sem.rsplit('@',1)
    if which in SPLITS and ((budget=='12' and ep=='11') or (budget=='200' and ep=='199')):
     pending=(budget,dataset,which)
    else:pending=None
   elif '@' not in sem and sem!='eval_acc1es':pending=None
  if name=='SETITEMS' and in_acc:
   in_acc=False
   pending=None
   section=None
  if name=='BINFLOAT' and pending is not None:
   print('SCALAR',budget,trial_groups[budget]-1,pending,round(float(arg),5))
   if pending[1] is not None:
    aggregates.setdefault(pending,[]).append(float(arg));count+=1
   pending=None
  if name not in ("BINPUT","LONG_BINPUT","PUT"):prev=sem
print('RECOVERED',len(aggregates),'metric groups',count,'scalar values')
for key,vals in sorted(aggregates.items()):
 print(key,'n',len(vals),'mean',round(sum(vals)/len(vals),5))
out=Path(__file__).resolve().parent/"nb201_recovered_14163.csv"
with out.open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f);w.writerow(['architecture_index','architecture','hp','dataset','split','epoch','n_trials','mean_accuracy_percent','std_accuracy_percent','min_accuracy_percent','max_accuracy_percent'])
 for (hp,ds,sp),v in sorted(aggregates.items()):
  n=len(v);mean=sum(v)/n
  std=(math.sqrt(max(0,sum((x-mean)**2 for x in v)/(n-1))) if n>1 else float('nan'))
  w.writerow([14163,target,hp,ds,sp,hp,n,mean,std,min(v),max(v)])
print('SAVED',out,flush=True)
