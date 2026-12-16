import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v4'/'src'))

from v4.tools.gate01_generate_pools import generate
from v4_5.nb201_features import arch_string, raw_onehot, structural_features


class Gate01PoolTests(unittest.TestCase):
    def test_nb201_d1_emits_bounded_selected_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=[];r=[];s=[];y=[];b=[]
            for i in range(15625):
                n=i;ops=[]
                for _ in range(6):ops.append(n%5);n//=5
                arch=arch_string(ops);bucket=int(hashlib.sha256(arch.encode('ascii')).hexdigest()[:8],16)%10
                h.append(arch);r.append(raw_onehot(ops));s.append(structural_features(ops));y.append(float(i)/20000);b.append(bucket)
            fp=Path(tmp)/'features.npz';out=Path(tmp)/'pools.jsonl'
            np.savez_compressed(fp,hashes=np.asarray(h),raw=np.asarray(r),structural=np.asarray(s),target=np.asarray(y),bucket=np.asarray(b))
            generate(str(fp),'nb201',str(out),seeds=2,call_cap=6,base_seed=100)
            import json
            rows=[json.loads(x) for x in out.read_text(encoding='utf-8').splitlines()]
            for seed in (100,101):
                chosen=[x for x in rows if x['seed']==seed and x['selected']]
                self.assertEqual(len(chosen),6)
                nf=sum(x['role']=='finalist' for x in rows if x['seed']==seed)
                self.assertGreaterEqual(nf,1);self.assertLessEqual(nf,4)


if __name__=='__main__':unittest.main()
