from nb201_api.nas_201_api import NASBench201API as API
from pathlib import Path
import numpy as np
import random
import pandas as pd
from collections import Counter
import json
import selfmade.abstract as abstract
from selfmade.nbcore import Population, Guidance, FeatureImportance
import re

NB201_OPS = ["none",
    "skip_connect","nor_conv_1x1",
    "nor_conv_3x3","avg_pool_3x3"]

NB201_EDGES = [(0, 1),(0, 2),(1, 2),
                (0, 3),(1, 3),(2, 3)]

class GenomeNB201(abstract.Genome):
    # def __init__(self, code, operations):
    def __init__(self, operations):
        representation = {"operations" : operations}
        super().__init__(representation)
    
    # @property
    # def code(self):
    #     return self.representation["code"]
    
    @property
    def operations(self):
        return self.representation["operations"]
    
class NASBench201Evaluator(abstract.Evaluator):
    def __init__(self, data_path, search_space, hp=12):
        self.api = API(Path(data_path))
        self.space = search_space
        self.hp = hp
    
    def evaluate(self, genome):
        decoded = self.space.decode(genome)
        idx = self.api.query_index_by_arch(decoded)

        info = self.api.get_more_info(idx, self.space, self.hp)

        return info["valid-accuracy"]

class NASBench201Space(abstract.SearchSpace):
    def __init__(self, operations = None):
        if operations is None:
            operations = NB201_OPS
            self.operations = operations
        
    def random_genome(self):
        ops = random_operation(self.operation)
        return GenomeNB201(ops)

    def guided_genome(self, guidance):
        pass

    def vanilla_crossover(self, parent1, parent2):
        """
        One-point crossover for NAS-Bench-201.

        Args:
            parent1: NAS-Bench-201 architecture string
            parent2: NAS-Bench-201 architecture string

        Returns:
            child1, child2: architecture strings
        """

        # Decode architecture strings into operation IDs
        genes1 = decode_operations(parent1)
        genes2 = decode_operations(parent2)

        if len(genes1) != len(genes2):
            raise ValueError("Parents must have the same number of genes")

        # Random crossover point
        cut = random.randint(1, len(genes1) - 1)

        # Exchange genes after the crossover point
        child1_genes = genes1[:cut] + genes2[cut:]
        child2_genes = genes2[:cut] + genes1[cut:]

        # Encode back into architecture strings
        child1 = encode_operations(child1_genes)
        child2 = encode_operations(child2_genes)

        return child1, child2

    def vanilla_mutation(self, genome, avail_ops = None, chance=0.05):
        """
        Random-reset mutation for NAS-Bench-201.

        Args:
            genome: NAS-Bench-201 architecture string
            avail_ops: Available operation IDs
            chance: Probability of mutating each gene

        Returns:
            Mutated architecture string
        """

        if avail_ops is None:
            avail_ops = list(range(len(NB201_OPS)))

        genes = decode_operations(genome)

        for i in range(len(genes)):
            if random.random() < chance:

                # Exclude the current operation
                choices = [
                    op for op in avail_ops
                    if op != genes[i]
                ]

                if not choices:
                    raise ValueError("No alternative operations available")

                genes[i] = random.choice(choices)

        return encode_operations(genes)

    def decode(self, genome):
        return decode_operations(genome)

    def validate(self, genome):
        return super().validate(genome)

    def feature_data(self, genome):
        return super().feature_data(genome)

    def feature_schema(self):
        return super().feature_schema()

def encode_operations(operations):
    """
    Convert 6 operation IDs into a NAS-Bench-201
    architecture string.
    """
    if len(operations) != 6:
        raise ValueError("NAS-Bench-201 requires 6 operations")

    for op_id in operations:
        if not isinstance(op_id, int) or not 0 <= op_id < len(NB201_OPS):
            raise ValueError(f"Invalid operation ID: {op_id}")

    parts = []
    edge_groups = [
        [0],[0, 1],
        [0, 1, 2]]

    idx = 0
    for group in edge_groups:
        group_parts = []

        for source in group:
            op = NB201_OPS[operations[idx]]
            group_parts.append(f"{op}~{source}")
            idx += 1

        parts.append("|" + "|".join(group_parts) + "|")

    return "+".join(parts)

def decode_operations(arch):
    """
    Convert a NAS-Bench-201 architecture string
    into a list of operation IDs.
    """

    op_to_id = {
        op: i for i, op in enumerate(NB201_OPS)
    }

    matches = re.findall(r"\|([^|~]+)~\d+", arch)

    operations = []

    for op in matches:
        if op not in op_to_id:
            raise ValueError(f"Unknown operation: {op}")

        operations.append(op_to_id[op])

    if len(operations) != 6:
        raise ValueError(
            f"Expected 6 operations, got {len(operations)}"
        )

    return operations

def random_operation():
    # Generate one random operation for each edge
    ops = [random.choice([0,1,2,3,4]) 
           for _ in range(len(NB201_EDGES))]

    architecture = encode_operations(ops)
    return architecture


# TESTING GROUND

parent1 = encode_operations([1, 2, 3, 4, 0, 1])
parent2 = encode_operations([2, 3, 1, 0, 4, 2])

space = NASBench201Space()
evaluator = NASBench201Evaluator(Path("./datas/NAS-Bench-201-v1_1-096897.pth"), 
                                 "cifar100")
# Crossover
child1, child2 = space.vanilla_crossover(parent1, parent2)
print(evaluator.evaluate)

print("Parent 1:", parent1)
print("Parent 2:", parent2)
print("Child 1: ", child1)
print("Child 2: ", child2)

# Mutation
mutated = space.vanilla_mutation(child1, chance=0.2)

print("Mutated:", mutated)
print("Decoded:", decode_operations(mutated))

print(evaluator.evaluate(mutated))
