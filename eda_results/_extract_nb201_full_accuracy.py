# -*- coding: utf-8 -*-
"""Low-memory, checkpointed full NASBench-201 final-accuracy extraction.

Parse pickle opcodes as data only; NEVER torch.load the 5GB file.
One-pass streaming; checkpoint/resume after every ~800MB or ~105 seconds.
Values: one evaluation accuracy per trial, final epoch per training budget.
Do not load/unpickle arbitrary objects. In particular, memo refs are only retained
for a tiny subset of string tokens, so RAM stays bounded.
"""
import pickle, pickletools, sys, time, math, json, csv, collections
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/"datas"/"NAS-Bench-201-v1_1-096897.pth"
DEST=ROOT/"eda_results"
CK=DEST/"nb201_accuracy_extract_checkpoint.pkl"
DONE=DEST/"nb201_full_accuracy_by_arch.csv"
REPORT=DEST/"nb201_full_accuracy_status.json"
CHUNK_BYTES=750_000_000
MAX_SECONDS=100.0

SPECIAL={'full','less','cifar10','cifar10-valid','cifar100','ImageNet16-120',
         'eval_acc1es','eval_losses','eval_times','train_acc1es','train_losses',
         'train_times','seed','arch_str','all_results','dataset_seed','arch2infos'}
SPLITS={'x-valid','x-test','ori-test'}
def keep(s):
    if s in SPECIAL: return True
    if s.startswith('|') and '~' in s and len(s)<200:return True
    if '@' in s:
        a,b=s.rsplit('@',1)
        return a in SPLITS and b in ('11','199')
    return False

def initial():
    return dict(offset=0, memo={}, prev=None, pending=None, seen_dict={}, arch_idx=None,
                budget=None,dataset=None,section=None, aggregates={}, scalar_count=0,
                first_row_samples=[],source_size=SRC.stat().st_size)

def process():
    if DONE.exists() and REPORT.exists() and not CK.exists():
        try:
            prior=json.loads(REPORT.read_text(encoding='utf-8'))
            if (prior.get('status')=='complete_validated' and
                prior.get('size_bytes')==SRC.stat().st_size and
                prior.get('n_accuracy_groups')==281250):
                print('ALREADY VERIFIED: reuse full accuracy CSV:',DONE,flush=True)
                return
        except (ValueError,OSError):
            pass
    # Accept only topology strings present in canonical meta_archs (reject
    # binary/text fragments that happen to contain | and ~).
    canonical=set()
    with SRC.open('rb') as sf:
        for _ in range(3):pickle.load(sf)
        in_list=False
        for op,arg,pos in pickletools.genops(sf):
            if op.name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE'):
                if arg=='meta_archs':in_list=True
                elif arg=='arch2infos':break
                elif in_list and isinstance(arg,str) and arg.startswith('|') and '~' in arg:
                    canonical.add(arg)
    if len(canonical)!=15625:raise AssertionError('Invalid number of canonical architectures')
    if CK.exists():
        with CK.open('rb') as f: state=pickle.load(f)
        if state['source_size']!=SRC.stat().st_size: raise ValueError("file changed")
        print('RESUME:',state['offset']/1e9,'GB','architecture count',len(state['seen_dict']),'acc scalars',state['scalar_count'],flush=True)
    else: state=initial()
    memo=state['memo']
    prev=state['prev']
    arch_map=state['seen_dict']
    arch_idx=state['arch_idx']
    budget=state['budget']
    dataset=state['dataset']
    section=state['section']
    pending=state['pending']
    aggs=state['aggregates']
    scalar_count=state['scalar_count']
    start=time.monotonic()
    first_offset=state['offset']
    last_print=start
    with SRC.open('rb') as f:
        if first_offset == 0:
            for i in range(3): pickle.load(f)
            offset=f.tell()
            # Need to find arch2infos and skip large list of initial arch descriptors.
            in_data=False
        else:
            f.seek(first_offset)
            in_data=True
        for op_index,(op,arg,pos) in enumerate(pickletools.genops(f)):
            name=op.name
            semantic=None
            if name=='BINUNICODE' or name=='SHORT_BINUNICODE' or name=='UNICODE':
                if isinstance(arg,str) and keep(arg):
                    semantic=arg
            elif name=='BINGET' or name=='LONG_BINGET' or name=='GET':
                semantic=memo.get(arg)
            elif name=='BINPUT' or name=='LONG_BINPUT' or name=='PUT':
                if prev is not None: memo[arg]=prev
            if not in_data:
                if semantic=='all_results': pass
                if semantic=='arch2infos': in_data=True
                if name not in ('BINPUT','LONG_BINPUT','PUT'):prev=semantic
                continue
            if semantic is not None:
                if semantic in canonical:
                    if semantic not in arch_map:
                        arch_map[semantic]=len(arch_map)
                    next_idx=arch_map[semantic]
                    if next_idx != arch_idx:
                        dataset=None
                        section=None
                    arch_idx=next_idx
                elif semantic in ('full','less'):
                    budget='200' if semantic=='full' else '12'
                    section=None
                    dataset=None
                elif semantic in ('cifar10','cifar10-valid','cifar100','ImageNet16-120'):
                    dataset=semantic
                    section=None
                elif semantic in ('eval_acc1es','eval_losses','eval_times','train_acc1es','train_losses','train_times','seed'):
                    section=semantic
                if section=='eval_acc1es' and '@' in semantic:
                    which, ep=semantic.rsplit('@',1)
                    if which in SPLITS and ((budget=='12' and ep=='11') or (budget=='200' and ep=='199')):
                        pending=(arch_idx,budget,dataset,which)
                    else:
                        pending=None
                elif '@' not in semantic and semantic not in ('eval_acc1es',):
                    pending=None
            if name=='BINFLOAT' and pending is not None:
                key=pending
                if key[0] is not None and key[1] is not None and key[2] is not None:
                    datum=aggs.get(key)
                    if datum is None:aggs[key]=[1,float(arg),float(arg)*float(arg),float(arg),float(arg)]
                    else:
                        val=float(arg)
                        datum[0]+=1;datum[1]+=val;datum[2]+=val*val
                        if val<datum[3]:datum[3]=val
                        if val>datum[4]:datum[4]=val
                    scalar_count+=1
                pending=None
            if name not in ('BINPUT','LONG_BINPUT','PUT'):
                prev=semantic
            if op_index % 100_000 == 0:
                now=time.monotonic()
                if now-last_print>35:
                    print('PROGRESS:',round(pos/1e9,3),'GB',
                          'archs',len(arch_map),'aggregates',len(aggs),
                          'accuracy scalar count',scalar_count,'seconds',round(now-start,1),
                          flush=True)
                    last_print=now
            if op_index % 100_000 == 0 and ((pos-first_offset)>=CHUNK_BYTES or (now-start)>=MAX_SECONDS) and name!='STOP':
                state=dict(offset=f.tell(),memo=memo,prev=prev,pending=pending,
                           seen_dict=arch_map,arch_idx=arch_idx,budget=budget,
                           dataset=dataset,section=section,aggregates=aggs,
                           scalar_count=scalar_count,first_row_samples=[],
                           source_size=SRC.stat().st_size)
                with CK.open('wb') as g: pickle.dump(state,g,protocol=4)
                print('CHECKPOINT',round(state['offset']/1e9,3),'GB',
                      'archs',len(arch_map),'accuracy scalar count',scalar_count,
                      'elapsed',round(now-start,1),'seconds',flush=True)
                return
            if name=='STOP':
                break
    # Validate against the canonical meta_archs list (15,625 configurations).
    # Strings outside this list can occur in trailing pickle metadata and must
    # never be counted as evaluated architectures.
    from pathlib import Path
    reference_arches=[]
    with SRC.open('rb') as sf:
        for _ in range(3): pickle.load(sf)
        in_list=False
        for op,arg,pos in pickletools.genops(sf):
            if op.name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE'):
                if arg=='meta_archs':
                    in_list=True
                elif arg=='arch2infos':
                    break
                elif in_list and isinstance(arg,str) and arg.startswith('|') and '~' in arg:
                    reference_arches.append(arg)
    standard=set(reference_arches)
    extras=set(arch_map)-standard
    missing=standard-set(arch_map)
    print('CANONICAL CHECK:',len(reference_arches),'meta_archs;',len(arch_map),
          'observed strings; extra',len(extras),'missing',len(missing),flush=True)
    if extras:
        print('UNRECOGNIZED ARCH STRINGS:', list(extras)[:3],flush=True)
    if missing: raise AssertionError('Canonical architectures missing: '+str(len(missing)))
    if len(reference_arches)!=15625: raise AssertionError('Invalid canonical count')
    headers=['architecture_index','architecture','hp','dataset','split','epoch','n_trials','mean_accuracy_percent','std_accuracy_percent','min_accuracy_percent','max_accuracy_percent']
    reverse={v:k for k,v in arch_map.items()}
    canonical_idx={k:i for i,k in enumerate(reference_arches)}
    with DONE.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(headers)
        for (idx,hp,ds,split), (n,total,ss,mn,mx) in sorted(aggs.items()):
            arch=reverse[idx]
            if arch not in standard:continue
            std=math.sqrt(max(0,(ss-total*total/n)/(n-1))) if n>1 else float('nan')
            w.writerow([canonical_idx[arch],arch,hp,ds,split,hp,n,total/n,std,mn,mx])
    valid_aggs={k:v for k,v in aggs.items() if reverse[k[0]] in standard}
    if len(valid_aggs)!=281250:
        raise AssertionError('Incomplete accuracy extraction: {} / 281250'.format(len(valid_aggs)))
    counts=collections.Counter(v[0] for v in valid_aggs.values())
    by_category=collections.Counter((k[1],k[2],k[3]) for k in valid_aggs)
    report=dict(status='complete',source=str(SRC),size_bytes=SRC.stat().st_size,
        n_architectures=len(reference_arches),n_extra_architecture_tokens=len(extras),
        n_accuracy_groups=len(valid_aggs),
        n_accuracy_scalars=scalar_count,
        trial_count_distribution=dict(counts),
        categories={str(k):v for k,v in by_category.items()},
        output_file=str(DONE),
        method='streaming pickle opcode BINFLOAT under eval_acc1es of all trials; no torch.load')
    REPORT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    if CK.exists(): CK.unlink()
    print('FINISHED:',json.dumps(report,ensure_ascii=False)[:4000],flush=True)
if __name__=="__main__": process()
