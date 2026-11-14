"""Structure-aware (pruning-aware) features of an architecture, computed ONLY from the decoded genome (no labels, no benchmark
ground truth). 19 features:
  live1..live5     : layer j lies on some input->output path (0/1)
  opeff1..opeff5   : operation of layer j (0 conv1x1, 1 conv3x3, 2 maxpool) if the layer is live, else 3 ("pruned away")
  n_live           : number of live inner layers
  n_edges          : number of edges among live nodes (input/output included)
  depth            : longest input->output path (edges)
  skip             : direct input->output edge
  n_into_out       : edges into the output node, n_from_in: edges out of the input node
  n_conv3, n_conv1, n_pool : counts of each operation among LIVE layers
(Recreated after a sandbox reset from the version verified against the earlier experiment features: 0/3000 mismatches.
 Re-run that equivalence check after rebuilding the workspace.) Python >= 3.7."""
from __future__ import annotations

import numpy as np

OP_INDEX = {"conv1x1-bn-relu": 0, "conv3x3-bn-relu": 1, "maxpool3x3": 2}
NAMES = (["live%d" % j for j in range(1, 6)] + ["opeff%d" % j for j in range(1, 6)] +
         ["n_live", "n_edges", "depth", "skip", "n_into_out", "n_from_in", "n_conv3", "n_conv1", "n_pool"])


def struct_features(space, genome):
    d = space.decode(genome)
    M = (np.array(d["matrix"]) != 0).astype(np.int64)
    ops = list(d["operations"])
    n = M.shape[0]                                     # 7 = input + 5 layers + output
    fw = np.zeros(n, bool); fw[0] = True
    for j in range(1, n):
        fw[j] = bool((M[:j, j].astype(bool) & fw[:j]).any())
    bw = np.zeros(n, bool); bw[n - 1] = True
    for j in range(n - 2, -1, -1):
        bw[j] = bool((M[j, j + 1:].astype(bool) & bw[j + 1:]).any())
    live = fw & bw
    Ml = M * np.outer(live, live)
    live_in = live[1:n - 1]
    opi = [OP_INDEX[o] for o in ops[1:n - 1]]
    opeff = [opi[j] if live_in[j] else 3 for j in range(n - 2)]
    depth = np.zeros(n, int)
    for j in range(1, n):
        c = [depth[i] + 1 for i in range(j) if Ml[i, j]]
        depth[j] = max(c) if c else 0
    cnt = lambda v: int(sum(1 for j in range(n - 2) if live_in[j] and opi[j] == v))
    return np.array(list(live_in.astype(int)) + opeff +
                    [int(live_in.sum()), int(Ml.sum()), int(depth[n - 1]), int(Ml[0, n - 1]), int(Ml[:, n - 1].sum()),
                     int(Ml[0, :].sum()), cnt(1), cnt(0), cnt(2)], dtype=float)