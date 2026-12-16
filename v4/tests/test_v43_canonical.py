import random
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"v4"/"src"),str(ROOT/"v4"/"src"/"v4_3")]

from selfmade import nb101
from addons import v3_ops
from canonical import canonical_genome, active_mutation, _encode_matrix


class CanonicalV43Tests(unittest.TestCase):
    def test_isomorphic_internal_vertex_permutation_has_same_canonical_form(self):
        space = nb101.NASBench101Space()
        matrix = __import__("numpy").zeros((7, 7), dtype=int)
        for a, b in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 6)):
            matrix[a, b] = 1
        ops = ["input", space.operations[0], space.operations[1], space.operations[2],
               space.operations[0], space.operations[0], "output"]
        first = nb101.GenomeNB101(_encode_matrix(matrix, 7), ops)
        perm = [0, 2, 1, 3, 4, 5, 6]
        second = nb101.GenomeNB101(_encode_matrix(matrix[perm][:, perm], 7), [ops[i] for i in perm])
        a, b = canonical_genome(space, first), canonical_genome(space, second)
        self.assertEqual((a.code, tuple(a.operations)), (b.code, tuple(b.operations)))
        self.assertEqual(v3_ops.arch_key(space, first), v3_ops.arch_key(space, second))

    def test_roundtrip_hash_and_valid_mutation(self):
        space = nb101.NASBench101Space()
        random.seed(90210)
        for _ in range(20):
            source = space.random_genome()
            normalized = canonical_genome(space, source)
            self.assertEqual(v3_ops.arch_key(space, source), v3_ops.arch_key(space, normalized))
            mutated = active_mutation(space, normalized)
            self.assertFalse(v3_ops.arch_key(space, mutated).startswith("invalid:"))
            self.assertEqual(v3_ops.arch_key(space, mutated),
                             v3_ops.arch_key(space, canonical_genome(space, mutated)))


if __name__ == "__main__":
    unittest.main()
