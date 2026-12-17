import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from v4.tools.gate01_compare import analyze


class Gate01CompareTests(unittest.TestCase):
    def test_writes_gate0_comparison_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); features=root/'features.npz'; pools=root/'pools.jsonl'; out=root/'out'
            hashes=np.asarray(['arch-%03d'%i for i in range(100)])
            bucket=np.asarray([int(__import__('hashlib').sha256(h.encode()).hexdigest()[:8],16)%10 for h in hashes])
            x=np.arange(100,dtype=float)
            raw=np.column_stack([x%7,x%5]);struct=np.column_stack([x%11,x%3])
            target=.5+(x/1000.0)+((x%7)/1000.0)
            np.savez_compressed(features,hashes=hashes,raw=raw,structural=struct,target=target,bucket=bucket)
            selected=[]
            for i,h in enumerate(hashes):
                if bucket[i]==9 and len(selected)<4:selected.append((i,h))
            self.assertEqual(len(selected),4)
            lines=[]
            for pos,(i,h) in enumerate(selected):
                lines.append({'seed':1,'pool_id':'p0','position':pos,'hash':str(h),
                  'eligible':True,'selected':pos==0,'call_idx':1 if pos==0 else None,
                  'role':'finalist' if pos==0 else 'candidate'})
            pools.write_text('\n'.join(json.dumps(x) for x in lines)+'\n',encoding='utf-8')
            analyze(str(features),str(pools),str(out),'synthetic_test',call_cap=1)
            for cohort in ('N_union_H','H_only','ALL'):
                cdir=out/cohort
                result=json.loads((cdir/'gate01_results.json').read_text(encoding='utf-8'))
                self.assertEqual(result['task'],'synthetic_test')
                self.assertEqual(result['cohort'],cohort)
                self.assertTrue((cdir/'gate01_report.md').exists())
                self.assertTrue((cdir/'gate01_summary.csv').exists())
                self.assertTrue((cdir/'safi_structural_rf.joblib').exists())


if __name__=='__main__': unittest.main()
