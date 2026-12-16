"""Deterministic NAS-Bench-201 encoding and structural features for Gate01.

The fixed NB201 cell has six directed edges in order:
0->1, 0->2, 1->2, 0->3, 1->3, 2->3.
"""
from __future__ import print_function

OPS = ("none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3")
EDGE_ORDER = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
STRUCTURAL_NAMES = (
    "op_none_count", "op_skip_count", "op_conv1_count", "op_conv3_count", "op_pool_count",
    "active_node_1", "active_node_2", "active_node_3", "input_output_path_count", "longest_path_edges",
    "active_indegree_1", "active_indegree_2", "active_indegree_3",
    "active_outdegree_0", "active_outdegree_1", "active_outdegree_2",
    "paths_through_node_1", "paths_through_node_2", "paths_through_node_3",
)

def _check_ops(op_ids):
    vals=tuple(int(x) for x in op_ids)
    if len(vals)!=6 or any(x<0 or x>=len(OPS) for x in vals):
        raise ValueError("NB201 genotype must contain six operation ids in [0,4]")
    return vals

def arch_string(op_ids):
    """Encode six operation IDs in the official NAS-Bench-201 edge order."""
    x=_check_ops(op_ids)
    return "|%s~0|+|%s~0|%s~1|+|%s~0|%s~1|%s~2|" % tuple(OPS[i] for i in x)

def op_ids_from_arch(arch):
    """Parse the canonical cell string emitted by NAS-Bench-201."""
    if not isinstance(arch,str): raise TypeError("architecture must be a string")
    try:
        # Official strings enumerate incoming edges in destination order.
        raw=[]
        for chunk in arch.split("+"):
            raw.extend(z.strip("|") for z in chunk.split("|") if z.strip("|"))
        if len(raw)!=6: raise ValueError("wrong edge count")
        edge_ids=[]
        for token,(expected_src,_) in zip(raw,EDGE_ORDER):
            op,src=token.rsplit("~",1)
            if int(src)!=expected_src: raise ValueError("edge source/order mismatch")
            if op not in OPS: raise ValueError("unknown operation: "+op)
            edge_ids.append(OPS.index(op))
        result=_check_ops(edge_ids)
        if arch_string(result)!=arch: raise ValueError("architecture string is not canonical")
        return result
    except Exception as exc:
        raise ValueError("invalid NAS-Bench-201 architecture string: %s"%exc)

def raw_onehot(op_ids):
    """Return six 5-way edge indicators (30 binary features)."""
    x=_check_ops(op_ids)
    return tuple(1 if j==op else 0 for op in x for j in range(len(OPS)))

def structural_features(op_ids):
    """Return 19 fixed, deterministic graph/operation-count features."""
    x=_check_ops(op_ids)
    adjacency=[[0]*4 for _ in range(4)]
    for op,(src,dst) in zip(x,EDGE_ORDER):
        if op!=0: adjacency[src][dst]=1
    forward=[False]*4;forward[0]=True
    for v in range(1,4): forward[v]=any(forward[u] and adjacency[u][v] for u in range(v))
    backward=[False]*4;backward[3]=True
    for u in range(2,-1,-1): backward[u]=any(adjacency[u][v] and backward[v] for v in range(u+1,4))
    active_nodes=[int(forward[v] and backward[v]) for v in (1,2,3)]
    active_edges=[[int(adjacency[u][v] and forward[u] and backward[v]) for v in range(4)] for u in range(4)]
    paths=[0]*4;paths[0]=1
    longest=[-1]*4;longest[0]=0
    for v in range(1,4):
        for u in range(v):
            if adjacency[u][v]:
                paths[v]+=paths[u]
                if longest[u]>=0: longest[v]=max(longest[v],longest[u]+1)
    reverse_paths=[0]*4;reverse_paths[3]=1
    for u in range(2,-1,-1):
        for v in range(u+1,4):
            if adjacency[u][v]: reverse_paths[u]+=reverse_paths[v]
    op_counts=[x.count(i) for i in range(5)]
    indegree=[sum(active_edges[u][v] for u in range(v)) for v in (1,2,3)]
    outdegree=[sum(active_edges[u][v] for v in range(u+1,4)) for u in (0,1,2)]
    through=[paths[v]*reverse_paths[v] if active_nodes[v-1] else 0 for v in (1,2,3)]
    feats=tuple(op_counts+active_nodes+[paths[3],max(0,longest[3])]+indegree+outdegree+through)
    if len(feats)!=len(STRUCTURAL_NAMES): raise AssertionError("feature schema length mismatch")
    return feats
