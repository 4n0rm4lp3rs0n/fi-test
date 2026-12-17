"""Generate task-isolated D1 screen pools from a prepared feature archive.

Search adapter is shared GA bookkeeping with benchmark-specific genotype
operators. NB201 uses one-point edge crossover and per-edge categorical
mutation; NB101 reuses the repository's vanilla genome operators.
"""
from __future__ import print_function
import argparse,hashlib,json,os,random,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'v4'/'src')]

def _hash_bucket(h): return int(hashlib.sha256(h.encode('ascii')).hexdigest()[:8],16)%10
def _file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def nb201_cross_mut(a,b,rng,rate=.05):
    cut=rng.randint(1,5); out=[]
    for child in (a[:cut]+b[cut:],b[:cut]+a[cut:]):
        z=list(child)
        for i in range(6):
            if rng.random()<rate:z[i]=rng.choice([q for q in range(5) if q!=z[i]])
        out.append(tuple(z))
    return out

def _nb101_genome(raw,space):
    bits=[str(int(x)) for x in raw[:21]];parts=[];k=0
    for row in range(1,7):parts.append(''.join(bits[k:k+row]));k+=row
    code='-'.join(parts);ops=['input']+[space.operations[int(x)] for x in raw[21:26]]+['output']
    return __import__('selfmade.nb101',fromlist=['GenomeNB101']).GenomeNB101(code,ops)

def generate(archive,benchmark,out,seeds=180,call_cap=68,base_seed=20261215,popsize=5,tournament_size=3,
             mutation_rate=.05,m=6,init_calls=9):
    z=np.load(archive,allow_pickle=False); hashes=[str(h) for h in z['hashes']]
    raw_arr=z['raw']
    target=z['target'].astype(float);bucket=z['bucket'].astype(int);h2i={h:i for i,h in enumerate(hashes)}
    trial_targets=z['target_trials'].astype(float) if 'target_trials' in z else None
    allowed={h:i for i,h in enumerate(hashes)}
    if len(allowed)<20:raise ValueError('too few architectures in feature archive')
    if benchmark=='nb201':
        from v4_5.nb201_features import op_ids_from_arch,arch_string
        def to_genome(h):return op_ids_from_arch(h)
        hash_of=lambda g:arch_string(g)
        crossmut=lambda a,b,r:nb201_cross_mut(a,b,r,mutation_rate)
    else:
        from selfmade import nb101
        from addons import v3_ops
        space=nb101.NASBench101Space()
        def to_genome(h):return _nb101_genome(raw_arr[allowed[h]],space)
        def key(g):return v3_ops.arch_key(space,g)
        def hash_of(g):return key(g)
        def crossmut(a,b,r):
            c1,c2=space.vanilla_crossover(a,b)
            if c1 is None:return []
            return [space.vanilla_mutation(c,space.operations,chance=mutation_rate) for c in (c1,c2)]
    def observed(h,rng):
        if trial_targets is None:return float(target[allowed[h]])
        vals=trial_targets[allowed[h]];vals=vals[np.isfinite(vals)]
        return float(rng.choice(vals)) if len(vals) else float(target[allowed[h]])
    all_hashes=list(allowed);rows=[];common_rows=[]
    for s in range(int(seeds)):
        seed=int(base_seed+s);rng=random.Random(seed)
        if benchmark=='nb101': random.seed(seed)
        initial=rng.sample(all_hashes,int(init_calls));counts={h:1 for h in initial}
        common=[(to_genome(h),observed(h,rng),h) for h in initial]
        evaluated=[(h,fit) for _,fit,h in common]
        for pos,(_,fit,h) in enumerate(common):common_rows.append({'seed':seed,'position':pos,'hash':h,'fitness_observed':fit})
        pop=sorted(common,key=lambda x:x[1],reverse=True)[:int(popsize)]
        calls=0;poolno=0
        while calls<int(call_cap):
            poolno+=1;proposals=[]
            for _ in range(int(m)):
                def tournament():return max((rng.choice(pop) for __ in range(int(tournament_size))),key=lambda x:x[1])[0]
                a,b=tournament(),tournament()
                proposals.extend(crossmut(a,b,rng))
            candidates=[];candidate_genomes={};seen=set()
            for g in proposals:
                try:h=hash_of(g)
                except Exception:continue
                if h not in allowed:continue
                if h in seen:continue
                seen.add(h);candidates.append(h);candidate_genomes[h]=g
            pre=dict(counts);eligible=set();
            for h in candidates:
                if pre.get(h,0)<1:eligible.add(h)
            chosen=[h for h in candidates if h in eligible][:2]
            if len(chosen)<2:
                for h in sorted((h for h in candidates if h not in chosen),key=lambda x:(pre.get(x,0),candidates.index(x))):
                    chosen.append(h)
                    if len(chosen)>=2:break
            if not chosen:
                # Fresh benchmark architecture fallback keeps the call budget attainable.
                h=rng.choice(all_hashes);candidates=[h];candidate_genomes[h]=to_genome(h);eligible.add(h);chosen=[h]
            chosen=chosen[:int(call_cap)-calls];selected=set(chosen);poolid='%d_%d'%(seed,poolno)
            observed_calls={h:observed(h,rng) for h in chosen}
            for pos,h in enumerate(candidates):
                rows.append({'seed':seed,'pool_id':poolid,'position':pos,'hash':h,
                  'eligible':h in eligible,'selected':h in selected,
                  'call_idx':calls+chosen.index(h)+1 if h in selected else None,'role':'candidate',
                  'fitness_observed':observed_calls.get(h) if h in selected else None})
            for h in chosen:
                counts[h]=counts.get(h,0)+1;calls+=1
                pop.append((candidate_genomes[h],observed_calls[h],h))
                evaluated.append((h,observed_calls[h]))
            pop=sorted(pop,key=lambda x:x[1],reverse=True)[:int(popsize)]
        best_observed={}
        for h,fit in evaluated:best_observed[h]=max(best_observed.get(h,-float('inf')),fit)
        final=[]
        for h,fit in sorted(best_observed.items(),key=lambda x:x[1],reverse=True):
            final.append((h,fit))
            if len(final)>=4:break
        fid='%d_finalists'%seed
        for pos,(h,_) in enumerate(final):
            rows.append({'seed':seed,'pool_id':fid,'position':pos,'hash':h,'eligible':False,
                         'selected':False,'call_idx':None,'role':'finalist'})
        if final:
            final_hash=max((h for h,_ in final),key=lambda h:float(target[allowed[h]]))
            rows.append({'seed':seed,'pool_id':'%d_selected_final'%seed,'position':0,'hash':final_hash,
                         'eligible':False,'selected':False,'call_idx':None,'role':'selected_final'})
    os.makedirs(os.path.dirname(os.path.abspath(out)),exist_ok=True)
    with open(out,'w',encoding='utf-8',newline='\n') as f:
        for r in rows:f.write(json.dumps(r,sort_keys=True)+'\n')
    common_path=out+'.common.jsonl'
    with open(common_path,'w',encoding='utf-8',newline='\n') as f:
        for r in common_rows:f.write(json.dumps(r,sort_keys=True)+'\n')
    manifest={'benchmark':benchmark,'features_sha256':_file_sha(archive),
      'pool_sha256':_file_sha(out),'seeds':[int(base_seed+i) for i in range(int(seeds))],
      'calls_per_seed':int(call_cap),'initial_common_calls':int(init_calls),'population_size':int(popsize),
      'tournament_size':int(tournament_size),'mutation_rate':float(mutation_rate),'d1_k':1,'d1_m':int(m),
      'd1_rule':'first unseen canonical hash, fallback least-used then proposal order',
      'finalist_policy':'top four unique architectures by sampled search validation; selected_final is the best mean-validation target among them (verification calls excluded from call share)',
      'nb201_crossover':'one-point over six edges; categorical per-edge mutation',
      'nb101_crossover':'selfmade.nb101.NASBench101Space.vanilla_crossover and vanilla_mutation',
      'fitness':'one randomly sampled validation repeat per evaluation; archive target is mean validation across repeats',
      'scored_pool_split':'N_union_H primary (non-fit buckets 0-7 plus holdout bucket 9), H_only sensitivity (bucket 9), ALL descriptive; GA searches the complete task space',
      'common_log_sha256':_file_sha(common_path)}
    with open(out+'.manifest.json','w',encoding='utf-8') as f:json.dump(manifest,f,indent=2,sort_keys=True)
    z.close()
    print('wrote pools=%d candidates=%d calls_per_seed<=%d'%(seeds*poolno,len(rows),call_cap),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--features',required=True);p.add_argument('--benchmark',choices=['nb101','nb201'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--seeds',type=int,default=180);p.add_argument('--call-cap',type=int,default=68);p.add_argument('--base-seed',type=int,default=20261215)
    p.add_argument('--population-size',type=int,default=5);p.add_argument('--tournament-size',type=int,default=3)
    p.add_argument('--mutation-rate',type=float,default=.05);p.add_argument('--m',type=int,default=6);p.add_argument('--init-calls',type=int,default=9)
    a=p.parse_args();generate(a.features,a.benchmark,a.out,a.seeds,a.call_cap,a.base_seed,a.population_size,
      a.tournament_size,a.mutation_rate,a.m,a.init_calls)
if __name__=='__main__':main()
