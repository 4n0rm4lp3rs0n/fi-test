"""Structure-aware feature extractors for V5 (NB201 struct_active & NB101 9-dim invariant)."""
from typing import Sequence, Tuple

import numpy as np

NB201_OPS = ("none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3")
NB201_EDGE_ORDER = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
NB201_STRUCTURAL_NAMES = (
    "op_none_count",
    "op_skip_count",
    "op_conv1_count",
    "op_conv3_count",
    "op_pool_count",
    "active_node_1",
    "active_node_2",
    "active_node_3",
    "input_output_path_count",
    "longest_path_edges",
    "active_indegree_1",
    "active_indegree_2",
    "active_indegree_3",
    "active_outdegree_0",
    "active_outdegree_1",
    "active_outdegree_2",
    "paths_through_node_1",
    "paths_through_node_2",
    "paths_through_node_3",
)

NB101_OP_INDEX = {"conv1x1-bn-relu": 0, "conv3x3-bn-relu": 1, "maxpool3x3": 2}
NB101_INVARIANT_NAMES = (
    "n_live",
    "n_edges",
    "depth",
    "skip",
    "n_into_out",
    "n_from_in",
    "n_conv3",
    "n_conv1",
    "n_pool",
)


def _check_nb201_ops(op_ids: Sequence[int]) -> Tuple[int, ...]:
    vals = tuple(int(x) for x in op_ids)
    if len(vals) != 6 or any(x < 0 or x >= len(NB201_OPS) for x in vals):
        raise ValueError("NB201 genotype must contain six operation ids in [0, 4]")
    return vals


def nb201_arch_string(op_ids: Sequence[int]) -> str:
    """Encode six operation IDs into the canonical NAS-Bench-201 cell string."""
    x = _check_nb201_ops(op_ids)
    return "|%s~0|+|%s~0|%s~1|+|%s~0|%s~1|%s~2|" % tuple(NB201_OPS[i] for i in x)


def nb201_op_ids_from_arch(arch: str) -> Tuple[int, ...]:
    """Parse a canonical NAS-Bench-201 cell string into six operation IDs."""
    if not isinstance(arch, str):
        raise TypeError("architecture must be a string")
    try:
        raw = []
        for chunk in arch.split("+"):
            raw.extend(z.strip("|") for z in chunk.split("|") if z.strip("|"))
        if len(raw) != 6:
            raise ValueError("wrong edge count")
        edge_ids = []
        for token, (expected_src, _) in zip(raw, NB201_EDGE_ORDER):
            op, src = token.rsplit("~", 1)
            if int(src) != expected_src:
                raise ValueError("edge source/order mismatch")
            if op not in NB201_OPS:
                raise ValueError("unknown operation: " + op)
            edge_ids.append(NB201_OPS.index(op))
        result = _check_nb201_ops(edge_ids)
        if nb201_arch_string(result) != arch:
            raise ValueError("architecture string is not canonical")
        return result
    except Exception as exc:
        raise ValueError("invalid NAS-Bench-201 architecture string: %s" % exc)


def nb201_raw_onehot(op_ids: Sequence[int]) -> Tuple[int, ...]:
    """Return six 5-way edge one-hot indicators (30 binary features)."""
    x = _check_nb201_ops(op_ids)
    return tuple(1 if j == op else 0 for op in x for j in range(len(NB201_OPS)))


def _nb201_reachability(x: Tuple[int, ...]):
    adjacency = [[0] * 4 for _ in range(4)]
    for op, (src, dst) in zip(x, NB201_EDGE_ORDER):
        if op != 0:
            adjacency[src][dst] = 1
    forward = [False] * 4
    forward[0] = True
    for v in range(1, 4):
        forward[v] = any(forward[u] and adjacency[u][v] for u in range(v))
    backward = [False] * 4
    backward[3] = True
    for u in range(2, -1, -1):
        backward[u] = any(adjacency[u][v] and backward[v] for v in range(u + 1, 4))
    return adjacency, forward, backward


def nb201_active_pruned_ops(op_ids: Sequence[int]) -> Tuple[int, ...]:
    """Zero out edges not lying on any directed input(0)->output(3) path."""
    x = _check_nb201_ops(op_ids)
    _, forward, backward = _nb201_reachability(x)
    return tuple(
        op if (op != 0 and forward[src] and backward[dst]) else 0
        for op, (src, dst) in zip(x, NB201_EDGE_ORDER)
    )


def nb201_structural_active_features(op_ids: Sequence[int]) -> Tuple[float, ...]:
    """Compute 19-dim active-edge structural features (`struct_active`) for NB201."""
    pruned_ops = nb201_active_pruned_ops(op_ids)
    adjacency, forward, backward = _nb201_reachability(pruned_ops)
    active_nodes = [int(forward[v] and backward[v]) for v in (1, 2, 3)]
    active_edges = [
        [int(adjacency[u][v] and forward[u] and backward[v]) for v in range(4)]
        for u in range(4)
    ]

    paths = [0] * 4
    paths[0] = 1
    longest = [-1] * 4
    longest[0] = 0
    for v in range(1, 4):
        for u in range(v):
            if adjacency[u][v]:
                paths[v] += paths[u]
                if longest[u] >= 0:
                    longest[v] = max(longest[v], longest[u] + 1)

    reverse_paths = [0] * 4
    reverse_paths[3] = 1
    for u in range(2, -1, -1):
        for v in range(u + 1, 4):
            if adjacency[u][v]:
                reverse_paths[u] += reverse_paths[v]

    op_counts = [float(pruned_ops.count(i)) for i in range(5)]
    indegree = [float(sum(active_edges[u][v] for u in range(v))) for v in (1, 2, 3)]
    outdegree = [float(sum(active_edges[u][v] for v in range(u + 1, 4))) for u in (0, 1, 2)]
    through = [float(paths[v] * reverse_paths[v]) if active_nodes[v - 1] else 0.0 for v in (1, 2, 3)]
    feats = tuple(
        op_counts
        + [float(a) for a in active_nodes]
        + [float(paths[3]), float(max(0, longest[3]))]
        + indegree
        + outdegree
        + through
    )
    if len(feats) != len(NB201_STRUCTURAL_NAMES):
        raise AssertionError("NB201 feature schema length mismatch")
    return feats


def nb201_structural_active_from_arch(arch: str) -> Tuple[float, ...]:
    """Compute 19-dim `struct_active` directly from a canonical NB201 string."""
    return nb201_structural_active_features(nb201_op_ids_from_arch(arch))


def nb101_invariant_struct_from_matrix_ops(matrix: Sequence[Sequence[int]], ops: Sequence[str]) -> np.ndarray:
    """Compute the 9-dim isomorphism-invariant structural feature vector for NB101."""
    adj = (np.asarray(matrix) != 0).astype(np.int64)
    n = adj.shape[0]
    if adj.shape != (n, n) or len(ops) != n or n < 2:
        raise ValueError("Invalid NB101 matrix/operations dimensions")

    fw = np.zeros(n, dtype=bool)
    fw[0] = True
    for j in range(1, n):
        fw[j] = bool((adj[:j, j].astype(bool) & fw[:j]).any())

    bw = np.zeros(n, dtype=bool)
    bw[n - 1] = True
    for j in range(n - 2, -1, -1):
        bw[j] = bool((adj[j, j + 1 :].astype(bool) & bw[j + 1 :]).any())

    live = fw & bw
    live_adj = adj * np.outer(live, live)
    live_inner = live[1 : n - 1]
    opi = [NB101_OP_INDEX[str(o)] for o in ops[1 : n - 1]]

    depth = np.zeros(n, dtype=np.int64)
    for j in range(1, n):
        preds = [depth[i] + 1 for i in range(j) if live_adj[i, j]]
        depth[j] = max(preds) if preds else 0

    def count_live_op(op_idx: int) -> int:
        return sum(1 for j in range(n - 2) if live_inner[j] and opi[j] == op_idx)

    return np.array(
        [
            int(live_inner.sum()),
            int(live_adj.sum()),
            int(depth[n - 1]),
            int(live_adj[0, n - 1]),
            int(live_adj[:, n - 1].sum()),
            int(live_adj[0, :].sum()),
            count_live_op(1),
            count_live_op(0),
            count_live_op(2),
        ],
        dtype=np.float32,
    )


def nb101_invariant_struct_features(space, genome) -> np.ndarray:
    """Compute the 9-dim isomorphism-invariant structural vector for an NB101 genome."""
    decoded = space.decode(genome)
    return nb101_invariant_struct_from_matrix_ops(decoded["matrix"], decoded["operations"])


def nb101_slice_invariant(struct_19d: np.ndarray) -> np.ndarray:
    """Extract the 9-dim invariant subset (`n_live..n_pool`) from 19-dim NB101 struct."""
    arr = np.asarray(struct_19d, dtype=np.float32)
    if arr.shape[-1] == len(NB101_INVARIANT_NAMES):
        return arr
    if arr.shape[-1] != 19:
        raise ValueError("Expected 19-dim or 9-dim NB101 structural array, got shape %s" % (arr.shape,))
    return np.ascontiguousarray(arr[..., 10:], dtype=np.float32)
