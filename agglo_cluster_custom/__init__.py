"""Fast connectivity-constrained Ward clustering, a drop-in for sklearn's structured Ward.

    from agglo_cluster_custom import ward_tree, cut_tree, ward_labels

    children = ward_tree(X, connectivity)        # == AgglomerativeClustering(connectivity=...,
                                                 #      n_clusters=1, linkage="ward").fit(X).children_
    labels   = cut_tree(children, k)             # flat labels at k clusters
    labels   = hc_cut(k, children, len(X))       # == sklearn _hc_cut / labels_, same ids too
    by_k     = ward_labels(X, connectivity, [4, 8, 12])

`children` is identical to sklearn's (same merges, same order, same tie-breaking -- see ward.cpp),
so `sklearn.cluster._agglomerative._hc_cut(k, children, n)` on it gives sklearn's partition too.
Works on any graph: mesh vertices, voxels, faces (face adjacency), ...

The C++ core is compiled on first import with the system g++ (no torch / pybind needed) and
cached next to this file, keyed by a hash of ward.cpp.
"""
import ctypes
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import scipy.sparse as sp

__all__ = ["ward_tree", "cut_tree", "hc_cut", "ward_labels", "symmetrize_and_bridge"]

_SRC = Path(__file__).with_name("ward.cpp")
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    tag = hashlib.sha1(_SRC.read_bytes()).hexdigest()[:10]
    so = _SRC.with_name(f"_ward_{tag}.so")
    if not so.is_file():
        with open(_SRC.with_name(".build.lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)              # concurrent importers build once
            if not so.is_file():
                tmp = so.with_suffix(f".{os.getpid()}.tmp")
                cmd = ["g++", "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off",
                       "-shared", "-fPIC", str(_SRC), "-o", str(tmp)]
                subprocess.run(cmd, check=True)
                os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    i64, p = ctypes.c_int64, ctypes.c_void_p
    for fn in (lib.ward_tree_f32_c, lib.ward_tree_f64_c):
        fn.restype = i64
        fn.argtypes = [i64, i64, p, p, p, p, p, ctypes.c_int]
    lib.cut_roots_c.restype = None
    lib.cut_roots_c.argtypes = [i64, p, i64, p]
    lib.ward_last_stats_c.restype = None
    lib.ward_last_stats_c.argtypes = [p]
    _lib = lib
    return lib


def last_stats():
    """Work counters of the most recent ward_tree call in this process (diagnostics)."""
    out = np.zeros(5, dtype=np.int64)
    _load().ward_last_stats_c(_ptr(out))
    return dict(zip(["initial_edges", "merge_cost_evals", "heap_pops", "adjacency_scanned",
                     "peak_heap"], out.tolist()))


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def symmetrize_and_bridge(X, connectivity):
    """Exactly sklearn's `_fix_connectivity`: C + C.T, then -- only if the graph has several
    components -- sklearn's own `_fix_connected_components` (one nearest-pair edge per component
    pair). Returns (csr, n_components). The bridging step is sklearn's code verbatim, so it keeps
    sklearn's cost (a dense distance block per component pair); a connected graph never pays it.
    """
    from scipy.sparse.csgraph import connected_components
    C = connectivity if sp.issparse(connectivity) else sp.csr_matrix(np.asarray(connectivity))
    S = (C + C.T).tocsr()
    S.sort_indices()
    n_comp, labels = connected_components(S)
    if n_comp > 1:
        from sklearn.utils.graph import _fix_connected_components
        S = _fix_connected_components(X=X, graph=S.tolil(), n_connected_components=n_comp,
                                      component_labels=labels, metric="euclidean",
                                      mode="connectivity").tocsr()
        S.sort_indices()
    return S, n_comp


def ward_tree(X, connectivity, return_distance=False, n_threads=1):
    """Full Ward dendrogram under `connectivity` ([n, n] sparse, only its structure is used).

    Returns `children` [n-1, 2] (intp), plus `distances` [n-1] if `return_distance` -- both equal
    to sklearn's `children_` / `distances_`. `n_threads > 1` parallelises cost evaluation inside a
    merge (useful for high-dimensional features, e.g. 448-d PartField); results do not change.
    """
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, d = X.shape
    if n >= 2 ** 30:
        raise ValueError(f"too many samples ({n})")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN/inf")
    if connectivity.shape != (n, n):
        raise ValueError(f"connectivity shape {connectivity.shape} != ({n}, {n})")
    S, _ = symmetrize_and_bridge(X, connectivity)
    indptr = np.ascontiguousarray(S.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(S.indices, dtype=np.int64)
    # float32 is read in place (leaves ARE the input rows); anything else is upcast to float64,
    # which is exactly what sklearn's float64 moment arrays do.
    if X.dtype == np.float32:
        Xc, fn = np.ascontiguousarray(X), _load().ward_tree_f32_c
    else:
        Xc, fn = np.ascontiguousarray(X, dtype=np.float64), _load().ward_tree_f64_c
    children = np.empty((max(n - 1, 0), 2), dtype=np.int64)
    dist = np.empty(max(n - 1, 0), dtype=np.float64) if return_distance else None
    done = fn(n, d, _ptr(Xc), _ptr(indptr), _ptr(indices), _ptr(children),
                               _ptr(dist) if dist is not None else None, int(n_threads))
    if done != n - 1:
        raise RuntimeError(f"Ward stopped after {done}/{n - 1} merges (graph not connected?)")
    children = children.astype(np.intp, copy=False)
    return (children, dist) if return_distance else children


def cut_tree(children, k, n=None):
    """Flat labels (0..k-1, ordered by cluster node id) from replaying the first n-k merges.

    Same partition as `shape_vae_part._cut_tree` and sklearn's `_hc_cut`; label ids may differ
    from `_hc_cut`'s (ids are arbitrary).
    """
    children = np.ascontiguousarray(children, dtype=np.int64)
    n = len(children) + 1 if n is None else int(n)
    k = int(max(1, min(k, n)))
    roots = np.empty(n, dtype=np.int64)
    _load().cut_roots_c(n, _ptr(children), n - k, _ptr(roots))
    return np.unique(roots, return_inverse=True)[1].astype(np.int64)


def hc_cut(n_clusters, children, n_leaves):
    """sklearn's `_hc_cut(n_clusters, children, n_leaves)` with the SAME label ids, not just the
    same partition (`AgglomerativeClustering.labels_` is exactly this on its `children_`).

    sklearn numbers clusters by their position in its max-node heap; that order is replayed here
    in O(k log k), and the O(n) descent is done by `cut_roots_c` instead of Python.
    """
    import heapq
    children = np.ascontiguousarray(children, dtype=np.int64)
    n_leaves = int(n_leaves)
    n_clusters = int(n_clusters)
    if n_clusters > n_leaves:
        raise ValueError(f"Cannot extract more clusters than samples: {n_clusters} clusters were "
                         f"given for a tree with {n_leaves} leaves.")
    nodes = [-(int(children[-1].max()) + 1)]
    for _ in range(n_clusters - 1):
        these = children[-nodes[0] - n_leaves]
        heapq.heappush(nodes, -int(these[0]))
        heapq.heappushpop(nodes, -int(these[1]))
    roots = np.empty(n_leaves, dtype=np.int64)
    _load().cut_roots_c(n_leaves, _ptr(children), n_leaves - n_clusters, _ptr(roots))
    uniq, inverse = np.unique(roots, return_inverse=True)
    position = {-node: i for i, node in enumerate(nodes)}
    lut = np.fromiter((position[int(u)] for u in uniq), dtype=np.intp, count=len(uniq))
    return lut[inverse.ravel()]


def ward_labels(X, connectivity, ks, n_threads=1):
    """{k: labels} for every k in `ks` from ONE dendrogram."""
    children = ward_tree(X, connectivity, n_threads=n_threads)
    n = len(children) + 1
    return {int(k): cut_tree(children, k, n) for k in ks}
