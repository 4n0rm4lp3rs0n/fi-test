import pickle,pickletools
from collections import Counter,deque
from pathlib import Path
from _extract_nb201_full_accuracy import keep,SPLITS
f=Path(__file__).resolve().parent.parent.joinpath('datas','NAS-Bench-201-v1_1-096897.pth').open('rb')
for _ in range(3):pickle.load(f)
memo={};prev=None;budget=None;dataset=None;section=None;arch=None; pending=None
seen=False; interesting=0
for op,arg,pos in pickletools.genops(f):
 name=op.name
 sem=None
 if name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE') and isinstance(arg,str) and keep(arg):
  sem=arg
 elif name in ('BINGET','LONG_BINGET','GET'):
  sem=memo.get(arg)
 elif name in ('BINPUT','LONG_BINPUT','PUT'):
  if prev is not None:memo[arg]=prev
 if not seen:
  if sem=='arch2infos':seen=True
  if name not in ('BINPUT','LONG_BINPUT','PUT'): prev=sem
  continue
 if sem is not None:
  if sem.startswith('|') and '~' in sem:
   if sem!=arch:arch=sem;print('ARCH',pos)
   dataset=None;section=None
  elif sem in ('full','less'):
   budget='200' if sem=='full' else '12';section=None;dataset=None
  elif sem in ('cifar10','cifar10-valid','cifar100','ImageNet16-120'):
   dataset=sem;section=None
  elif sem in ('eval_acc1es','eval_losses','eval_times','train_acc1es','train_losses','train_times','seed'):
   section=sem
  if sem in ('eval_acc1es','cifar10-valid','full'):
   print('FIELD',pos,sem,'hp',budget,'ds',dataset,'section',section)
  if section=='eval_acc1es' and '@' in sem:
   which,ep=sem.rsplit('@',1)
   if which in SPLITS and ((budget=='12' and ep=='11') or (budget=='200' and ep=='199')):
    pending=(budget,dataset,which)
    print('PENDING',pos,pending)
   else:pending=None
  elif '@' not in sem and sem not in ('eval_acc1es',):pending=None
 if name=='BINFLOAT' and pending is not None:
  print('CAPTURE',pos,pending,arg)
  pending=None
 if name not in ('BINPUT','LONG_BINPUT','PUT'): prev=sem
 if pos>1560000:break
