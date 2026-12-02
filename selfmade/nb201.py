from logging import info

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
        representation = {"operations" : list(architecture)}
        super().__init__(representation)
    
    @property
    def operations(self):
        return self.representation["operations"]

    @property
    def architecture(self):
        return encode_operations(self.operations)

class NASBench201Space(abstract.SearchSpace):
    def __init__(self, dataset, operations=None):

        if operations is None:
            operations = NB201_OPS

        self.operations = operations
        self.dataset = dataset
        self.config = {
            "operations": self.operations.copy(),
            "dataset": self.dataset
        }

        print("Space created")
        
    @property
    def sparsity_rate(self):
        if not self.operations:
            return 0.5

        none_count = self.operations.count("none")
        return none_count / len(self.operations)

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

        return GenomeNB201(child1_genes), GenomeNB201(child2_genes)

    def decode(self, genome):
        return genome

    def vanilla_mutation(self, genome, avail_ops=None, chance=0.05):

        # given ops should be numericalized in nb201
        if avail_ops is None:
            avail_ops = list(range(len(self.operations)))
        else:
            avail_ops = [
                self.operations.index(op) if isinstance(op, str) else op for op in avail_ops
            ]

        genes = decode_operations(genome)

        for i in range(len(genes)):
            if random.random() < chance:
                choices = [
                    op for op in avail_ops
                    if op != genes[i]
                ]
                if not choices:
                    raise ValueError("No alternative operations available")
                genes[i] = random.choice(choices)

        return GenomeNB201(genes)

    def decode(self, genome):
        return decode_operations(genome)

    def validate(self, genome):
        return super().validate(genome)

    def feature_data(self, genome):
        data = {}
        for i, operation in enumerate(genome.operations, start=1):
            data[f"operations{i}"] = operation
        return data

    def feature_schema(self):
        schema = []
        for i in range(1, len(NB201_EDGES) + 1):
            schema.append({
                "name": f"operations{i}",
                "type": "categorical",
                "states": list(range(len(self.operations)))
            })
        return schema
    
    def get_feature_metadata(self, feature):
        match = re.fullmatch(r"operations(\d+)", feature)
        if match is None:
            return None
        index = int(match.group(1))
        if not 1 <= index <= len(NB201_EDGES):
            return None
        return {
            "family": "operations",
            "type": "categorical",
            "states": list(range(len(self.operations))),
            "index": index,
            "mutable": True
        }

class NASBench201Evaluator(abstract.Evaluator):

    def __init__(self, data_path, space : NASBench201Space, hp=12):

        self.api = API(Path(data_path))
        self.space = space
        self.hp = str(hp)

    def evaluate(self, genome):
        
        architecture = genome.architecture
        
        idx = self.api.query_index_by_arch(architecture)
        info = self.api.get_more_info(idx,self.space.dataset,hp=self.hp)
        
        return {
            "fitness": info["valid-accuracy"],
            "validation_accuracy": info["valid-accuracy"],
            "test_accuracy": info["test-accuracy"],
        }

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

def decode_operations(genome):
    """
    Convert a NAS-Bench-201 architecture string
    into a list of operation IDs.
    """

    op_to_id = {
        op: i for i, op in enumerate(NB201_OPS)
    }

    matches = re.findall(r"\|([^|~]+)~\d+", genome.architecture)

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
    arch = [random.choice([0,1,2,3,4]) 
           for _ in range(len(NB201_EDGES))]
    
    return arch
