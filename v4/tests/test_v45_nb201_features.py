import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"v4"/"src"))
from v4_5.nb201_features import OPS, STRUCTURAL_NAMES, arch_string, op_ids_from_arch, raw_onehot, structural_features

class NB201FeatureTests(unittest.TestCase):
    def test_architecture_roundtrip_and_dimensions(self):
        x=(0,1,2,3,4,1);s=arch_string(x)
        self.assertEqual(op_ids_from_arch(s),x)
        self.assertEqual(len(raw_onehot(x)),30)
        self.assertEqual(len(structural_features(x)),19)
        self.assertEqual(len(STRUCTURAL_NAMES),19)

    def test_empty_graph_has_no_active_paths(self):
        f=structural_features((0,0,0,0,0,0))
        self.assertEqual(f[:5],(6,0,0,0,0))
        self.assertEqual(f[5:9],(0,0,0,0))
        self.assertEqual(sum(f[9:]),0)

    def test_complete_graph_has_four_input_output_paths(self):
        f=structural_features((1,1,1,1,1,1))
        self.assertEqual(f[8],4)
        self.assertEqual(f[9],3)
        self.assertEqual(f[5:8],(1,1,1))

    def test_invalid_genotype_rejected(self):
        with self.assertRaises(ValueError): structural_features((0,1,2))
        with self.assertRaises(ValueError): arch_string((0,1,2,3,4,5))

    def test_nb201_percent_scaling_handles_sub_one_percent(self):
        from v4.tools.gate01_prepare_features import _nb201_pct_to_frac
        self.assertAlmostEqual(_nb201_pct_to_frac(1.0), 0.01, places=8)
        self.assertAlmostEqual(_nb201_pct_to_frac(0.833333), 0.00833333, places=8)
        self.assertAlmostEqual(_nb201_pct_to_frac(73.49), 0.7349, places=8)

if __name__=="__main__":unittest.main()
