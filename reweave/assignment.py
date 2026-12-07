"""Sparse optional bipartite path assignment, preserving every observation.

Each short segment can have at most one predecessor and one successor. Temporal
edges forbid cycles. Mature SciPy matching is a solver, not a claimed innovation.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def native_edges(parent,start,end):
    """Consecutive original links, including gaps beyond the new search window."""
    result=[]
    for identity in np.unique(parent):
        ids=np.flatnonzero(parent==identity)
        ids=ids[np.argsort(start[ids])]
        for a,b in zip(ids[:-1],ids[1:]):
            assert end[a]<start[b]
            result.append((int(a),int(b)))
    return np.asarray(result,dtype=np.int64).reshape(-1,2)


def solve(n,pairs,benefit):
    if not n:return np.empty(0,np.int64),[]
    pairs=np.asarray(pairs,dtype=np.int64).reshape(-1,2);benefit=np.asarray(benefit,float)
    valid=np.isfinite(benefit)&(benefit>0);edges=pairs[valid];values=benefit[valid]
    scale=max(float(np.max(values)) if len(values) else 0.,1)+1
    row=np.r_[edges[:,0],np.arange(n)];col=np.r_[edges[:,1],np.arange(n)+n]
    costs=np.r_[scale-values,np.full(n,scale)]
    matrix=coo_matrix((costs,(row,col)),shape=(n,2*n)).tocsr()
    ri,ci=min_weight_full_bipartite_matching(matrix)
    parent={int(c):int(r) for r,c in zip(ri,ci) if c<n};labels=np.arange(n,dtype=np.int64)
    for i in range(n):
        k=i;seen=set()
        while k in parent:
            if k in seen:raise ValueError('Temporal path has a cycle')
            seen.add(k);k=parent[k]
        labels[i]=k+1
    return labels,[(a,b) for b,a in parent.items()]
