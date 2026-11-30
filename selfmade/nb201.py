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
    def __init__(self, architecture):
        representation = {"architecture" : architecture}
        super().__init__(representation)
    
    # @property
    # def code(self):
    #     return self.representation["code"]
    
    @property
    def architecture(self):
        return self.representation["architecture"]

    @property
    def operations(self):
        return decode_operations(self.architecture)
    
class NASBench201Evaluator(abstract.Evaluator):

    def __init__(self, data_path, dataset, hp=12):

        self.api = API(Path(data_path))
        self.dataset = dataset
        self.hp = str(hp)

    def evaluate(self, genome):

        architecture = self.space.decode(genome)
        idx = self.api.query_index_by_arch(architecture)
        info = self.api.get_more_info(idx,self.dataset,hp=self.hp)

        return info["valid-accuracy"]

class NASBench201Space(abstract.SearchSpace):

    def __init__(self, operations=None):

        if operations is None:
            operations = NB201_OPS

        self.operations = operations

    def random_genome(self):
        architecture = random_operation()
        return GenomeNB201(architecture)

    def guided_genome(self, guidance):
        return super().guided_genome(guidance)

    def vanilla_crossover(self, parent1, parent2):
        genes1 = decode_operations(parent1)
        genes2 = decode_operations(parent2)

        if len(genes1) != len(genes2):
            raise ValueError("Parents must have the same number of genes")

        cut = random.randint(1, len(genes1) - 1)

        child1_genes = genes1[:cut] + genes2[cut:]
        child2_genes = genes2[:cut] + genes1[cut:]

        child1 = encode_operations(child1_genes)
        child2 = encode_operations(child2_genes)

        return child1, child2

    def decode(self, genome):
        return genome

    def vanilla_mutation(self, genome, avail_ops=None, chance=0.05):

        if avail_ops is None:
            avail_ops = list(range(len(self.operations)))

        genes = decode_operations(genome.architecture)

        for i in range(len(genes)):

            if random.random() < chance:

                choices = [
                    op for op in avail_ops
                    if op != genes[i]
                ]

                if not choices:
                    raise ValueError("No alternative operations available")

                genes[i] = random.choice(choices)

        mutated = encode_operations(genes)

        return GenomeNB201(mutated)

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
