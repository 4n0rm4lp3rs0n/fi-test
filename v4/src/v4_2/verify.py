"""V4.2 verification stage: the ONLY module (with outcomes.py) allowed to read repetitions of the benchmark.

It exposes VALIDATION values of the stored repetitions of an architecture and nothing else: no test accuracy, no
parameters, no per-architecture means. The selection logic (common/selection.py) receives `BenchmarkRepeats.validation`
as an injected callable. Python 3.7.
"""
from __future__ import annotations


class BenchmarkRepeats(object):
    def __init__(self, nasbench_obj, epochs=108):
        self._nb, self._epochs = nasbench_obj, epochs

    def validation(self, canonical_hash):
        """Validation accuracy of each stored repetition (in file order); test accuracy is deliberately not exposed."""
        runs = self._nb.computed_statistics[canonical_hash][self._epochs]
        return [float(r["final_validation_accuracy"]) for r in runs]
