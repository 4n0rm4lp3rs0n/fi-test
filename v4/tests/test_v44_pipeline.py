import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"v4"/"src"),str(ROOT/"v4"/"src"/"v4_4")]
from selfmade import nb101
from addons.v3_struct import struct_features
from features import _genome, RAW_NAMES
from analyze import matrices, interaction_names, _split_train


class SafiV44PipelineTests(unittest.TestCase):
    def test_raw_and_structural_feature_shapes_and_interactions(self):
        space=nb101.NASBench101Space(); gs=[space.random_genome() for _ in range(12)]
        raw=np.asarray([[int(x) for x in g.code.replace("-","")]+[space.operations.index(o) for o in g.operations[1:-1]] for g in gs])
        structural=np.asarray([struct_features(space,g) for g in gs])
        self.assertEqual(raw.shape,(12,26));self.assertEqual(structural.shape,(12,19));self.assertEqual(len(RAW_NAMES),26)
        self.assertEqual(matrices(raw,"raw",True).shape,(12,87))
        self.assertEqual(matrices(structural,"structural",True).shape,(12,58))
        self.assertEqual(len(interaction_names("raw")),87)
        self.assertEqual(len(interaction_names("structural")),58)

    def test_train_sample_is_deterministic_and_bounded(self):
        y=np.linspace(0,1,1200);ids=np.arange(1200)
        a=_split_train(None,y,ids,seed=17,max_n=300);b=_split_train(None,y,ids,seed=17,max_n=300)
        np.testing.assert_array_equal(a,b);self.assertEqual(len(a),300);self.assertEqual(len(set(a.tolist())),300)


if __name__=="__main__":unittest.main()
