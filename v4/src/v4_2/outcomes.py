"""V4.2 POST-HOC outcomes: true quality (mean over the stored repetitions) of the architectures that were SELECTED.
Used only by analyze.py after every selection is fixed; never during search or selection. Reads validation and test means
(test is report-only). Python 3.7."""
from __future__ import annotations

import numpy as np


class Outcomes(object):
    def __init__(self, records, epochs=108):
        from nasbench import api
        self._nb, self._epochs, self._cache = api.NASBench(records), epochs, {}

    def val_test_means(self, canonical_hash):
        if canonical_hash not in self._cache:
            runs = self._nb.computed_statistics[canonical_hash][self._epochs]
            self._cache[canonical_hash] = (float(np.mean([r["final_validation_accuracy"] for r in runs])),
                                           float(np.mean([r["final_test_accuracy"] for r in runs])))
        return self._cache[canonical_hash]

    @property
    def nasbench(self):
        return self._nb
