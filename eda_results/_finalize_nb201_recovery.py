# -*- coding: utf-8 -*-
"""Validate and merge recovered 12 groups into benchmark-wide extraction."""
from pathlib import Path
import csv,os,json,math,collections
HERE=Path(__file__).resolve().parent
MAIN=HERE/'nb201_full_accuracy_by_arch.csv'
RECOVER=HERE/'nb201_recovered_14163.csv'
STATUS=HERE/'nb201_full_accuracy_status.json'
with MAIN.open(encoding='utf-8',newline='') as f:
    original=list(csv.DictReader(f))
with RECOVER.open(encoding='utf-8',newline='') as f:
    recovered=list(csv.DictReader(f))
def key(r):
    return (int(r['architecture_index']),r['hp'],r['dataset'],r['split'])
bykey={key(r):r for r in original}
assert len(bykey)==len(original)==281238, (len(bykey),len(original))
assert len(recovered)==18 and all(int(r['architecture_index'])==14163 for r in recovered)
matched=0;added=0
for r in recovered:
    k=key(r)
    if k in bykey:
        a=bykey[k]
        for name in ('n_trials','mean_accuracy_percent','min_accuracy_percent','max_accuracy_percent'):
            assert math.isclose(float(r[name]),float(a[name]),abs_tol=1e-6,rel_tol=0), (k,name,r[name],a[name])
        matched+=1
    else:
        bykey[k]=r;added+=1
assert matched==6 and added==12,(matched,added)
counts=collections.Counter(k[0] for k in bykey)
assert len(counts)==15625 and set(counts.values())=={18},collections.Counter(counts.values())
categories=collections.Counter((k[1],k[2],k[3]) for k in bykey)
assert len(categories)==18 and set(categories.values())=={15625},categories
assert all(0<=float(r['mean_accuracy_percent'])<=100 and 0<float(r['n_trials'])<=3 for r in bykey.values())
tmp=MAIN.with_suffix('.csv.tmp')
with tmp.open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(original[0]))
    w.writeheader()
    for k in sorted(bykey):w.writerow(bykey[k])
os.replace(str(tmp),str(MAIN))
status=json.loads(STATUS.read_text(encoding='utf-8'))
status.update(status='complete_validated',n_accuracy_groups=len(bykey),
              n_architectures=len(counts),recovered_architecture_index=14163,
              recovered_added_groups=added,recovered_existing_groups_crosschecked=matched,
              validation='Every architecture has exactly 18 valid final-epoch metric groups; all 18 (hp,dataset,split) combinations have 15,625 architectures.',
              trial_count_distribution={str(k):v for k,v in collections.Counter(int(r['n_trials']) for r in bykey.values()).items()},
              categories={str(k):v for k,v in categories.items()})
STATUS.write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
print('VALIDATED rows',len(bykey),'architectures',len(counts),'per architecture',set(counts.values()),
      'category count',len(categories),'matched',matched,'added',added,flush=True)
