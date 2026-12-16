"""One-command Gate01 pipeline: task archives -> D1 pools -> SAFI comparison.

The run is resumable by stage: existing feature archives/pool logs are reused.
Use --stage prepare|pools|compare to run a single phase.
"""
from __future__ import print_function
import argparse,json,os,subprocess,sys,tempfile
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[2]
def _abs(p):return str((ROOT/p).resolve()) if not Path(p).is_absolute() else str(p)
def _run(args):
    print('RUN:',subprocess.list2cmdline([sys.executable]+args),flush=True)
    subprocess.check_call([sys.executable]+args,cwd=str(ROOT))

def _available_ram_gib():
    try:
        import ctypes
        class M(ctypes.Structure):_fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),
            ('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),('ullTotalPageFile',ctypes.c_ulonglong),
            ('ullAvailPageFile',ctypes.c_ulonglong),('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
        x=M();x.dwLength=ctypes.sizeof(M);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x))
        return x.ullAvailPhys/float(1024**3)
    except Exception:return None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='v4/configs/gate01.yaml')
    p.add_argument('--stage',choices=['all','prepare','pools','compare'],default='all')
    p.add_argument('--benchmark',choices=['nb101','nb201','all'],default='all')
    p.add_argument('--skip-prepare',action='store_true',help='reuse existing features.npz; run pools and compare')
    p.add_argument('--seeds',type=int,help='dev override only; default is configured confirmatory count')
    p.add_argument('--allow-low-memory',action='store_true',help='override NB201 RAM guard after closing other applications')
    a=p.parse_args();cfg_path=Path(a.config);cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    if not cfg_path.is_absolute():cfg_path=ROOT/cfg_path
    tasks=cfg['tasks'];selected=[t for t in tasks if a.benchmark=='all' or t['benchmark']==('nasbench101' if a.benchmark=='nb101' else 'nasbench201')]
    if int(cfg.get('pool',{}).get('d1_k',1))!=1:
        raise SystemExit('this Gate01 D1 adapter currently implements canonical first-unseen k=1 only')
    if a.seeds is not None and a.seeds>=int(cfg.get('seeds',{}).get('confirmatory_count',180)):
        raise SystemExit('--seeds override must be smaller than configured confirmatory seed count')
    out=_abs(cfg['out_dir']);Path(out).mkdir(parents=True,exist_ok=True)
    if a.skip_prepare and a.stage=='prepare':raise SystemExit('--skip-prepare cannot be used with --stage prepare')
    if a.stage in ('all','prepare') and not a.skip_prepare:
        nb201=[t for t in selected if t['benchmark']=='nasbench201']
        if nb201:
            avail=_available_ram_gib();need=float(cfg.get('nb201_min_available_ram_gib',12))
            if avail is not None and avail<need and not a.allow_low_memory:
                raise SystemExit('NB201 API load refused: only %.1f GiB RAM available; config requires %.1f GiB. Use a higher-RAM machine.'%(avail,need))
        if any(t['benchmark']=='nasbench101' for t in selected):
            _run(['v4/tools/gate01_prepare_features.py','nb101','--records',cfg['benchmarks']['nb101_records'],'--out',out])
        if nb201:
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',suffix='.json',delete=False) as f:
                json.dump(nb201,f);task_file=f.name
            try:_run(['v4/tools/gate01_prepare_features.py','nb201','--records',cfg['benchmarks']['nb201_records'],'--out',out,'--tasks-json',task_file])
            finally:os.unlink(task_file)
    if a.stage in ('all','pools'):
        n=int(a.seeds or cfg.get('seeds',{}).get('confirmatory_count',180))
        base=int(cfg.get('seeds',{}).get('base_seed',20261215))
        for t in selected:
            features=os.path.join(out,t['id'],'features.npz')
            pool=os.path.join(out,t['id'],'pools.jsonl')
            if not os.path.isfile(features):raise SystemExit('feature archive missing: '+features+' (run --stage prepare)')
            pcfg=cfg.get('pool',{})
            _run(['v4/tools/gate01_generate_pools.py','--features',features,'--benchmark',
                  'nb101' if t['benchmark']=='nasbench101' else 'nb201','--out',pool,'--seeds',str(n),
                  '--call-cap',str(t.get('call_cap',cfg.get('call_cap',68))),'--base-seed',str(base),
                  '--population-size',str(pcfg.get('population_size',5)),'--tournament-size',str(pcfg.get('tournament_size',3)),
                  '--mutation-rate',str(pcfg.get('mutation_rate',.05)),'--m',str(pcfg.get('d1_m',6)),
                  '--init-calls',str(pcfg.get('initial_common_calls',9))])
    if a.stage in ('all','compare'):
        if a.benchmark=='all':_run(['v4/tools/gate01_compare.py','--config',str(cfg_path)])
        else:
            for t in selected:
                _run(['v4/tools/gate01_compare.py','--features',os.path.join(out,t['id'],'features.npz'),
                  '--pools',os.path.join(out,t['id'],'pools.jsonl'),'--task',t['id'],
                  '--out',os.path.join(out,t['id'],'comparison'),'--call-cap',str(t.get('call_cap',68))])
if __name__=='__main__':main()
