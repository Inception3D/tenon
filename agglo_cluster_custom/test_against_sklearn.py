"""Exactness check: agglo_cluster_custom.ward_tree vs sklearn, children_ must be IDENTICAL.

    python -m agglo_cluster_custom.test_against_sklearn                 # synthetic adversarial cases
    python -m agglo_cluster_custom.test_against_sklearn --faces DIR     # + real face-feature dumps
        DIR holds face_features/UID.npy (F x D) and faces/UID.npy (F x 3)

Synthetic cases target the places a re-implementation can silently diverge: exact cost TIES
(integer / duplicated features -> tie-breaking order), disconnected graphs (sklearn's bridging),
self loops, asymmetric input, 1-d features.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agglo_cluster_custom import cut_tree, ward_tree  # noqa: E402


def sk_tree(X, C):
    from sklearn.cluster import AgglomerativeClustering
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cl = AgglomerativeClustering(connectivity=C, n_clusters=1, linkage="ward",
                                     compute_distances=True).fit(X)
    return cl.children_, cl.distances_


def grid_graph(h, w):
    idx = np.arange(h * w).reshape(h, w)
    e = np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
                        np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1)])
    return sp.coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(h * w,) * 2)


def check(name, X, C, n_threads=1):
    t = time.time()
    a, da = sk_tree(X, C)
    t_sk = time.time() - t
    t = time.time()
    b, db = ward_tree(X, C, return_distance=True, n_threads=n_threads)
    t_us = time.time() - t
    same = a.shape == b.shape and np.array_equal(a, b)
    dist_same = np.array_equal(da, db)
    n = len(X)
    cuts = all(_same_partition(cut_tree(b, k), _sk_cut(k, a, n)) for k in {1, 2, 3, 7, min(20, n)})
    ok = same and dist_same and cuts
    print(f"{'OK  ' if ok else 'FAIL'} {name:<44} n={n:>7} d={X.shape[1]:>3}  "
          f"sklearn {t_sk:8.2f}s  ours {t_us:7.3f}s  x{t_sk / max(t_us, 1e-9):6.1f}"
          + ("" if ok else f"  children={same} dist={dist_same} cuts={cuts}"))
    return ok


def _sk_cut(k, children, n):
    from sklearn.cluster._agglomerative import _hc_cut
    return _hc_cut(k, children, n)


def _same_partition(a, b):
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    return len(pairs) == len(np.unique(a)) == len(np.unique(b))


def synthetic():
    rng = np.random.default_rng(0)
    ok = True
    G = grid_graph(30, 40)
    n = G.shape[0]
    ok &= check("grid, gaussian float32", rng.normal(size=(n, 8)).astype(np.float32), G)
    ok &= check("grid, gaussian float64", rng.normal(size=(n, 8)), G)
    ok &= check("grid, integer features (massive ties)", rng.integers(0, 3, (n, 2)).astype(float), G)
    ok &= check("grid, ALL features equal (every cost 0)", np.ones((n, 4)), G)
    ok &= check("grid, int64 features", rng.integers(-2, 3, (n, 3)), G)
    ok &= check("grid, 1-d features", rng.normal(size=(n, 1)), G)
    ok &= check("grid, 2 piecewise-constant regions", np.repeat([[0.], [1.]], n // 2, 0), G)
    # asymmetric input (only upper triangle given) + self loops
    U = sp.triu(G.tocsr() + G.T.tocsr() + sp.eye(n, dtype=np.int8)).tocoo()
    ok &= check("grid, upper-tri only + self loops", rng.normal(size=(n, 3)), U)
    # disconnected: two grids side by side -> sklearn bridging
    D = sp.block_diag([grid_graph(10, 10), grid_graph(7, 9), grid_graph(1, 1)]).tocoo()
    ok &= check("3 components (bridged)", rng.normal(size=(D.shape[0], 5)).astype(np.float32), D)
    # random sparse graph, high dim, multithreaded
    m = 3000
    R = sp.random(m, m, density=4 / m, random_state=1, format="coo")
    R = (R + grid_graph(1, m)).tocoo()                       # chain keeps it connected
    Xr = rng.normal(size=(m, 448)).astype(np.float32)
    ok &= check("random graph, 448-d, 1 thread", Xr, R)
    ok &= check("random graph, 448-d, 8 threads", Xr, R, n_threads=8)
    big = grid_graph(150, 200)
    ok &= check("grid 30k, smooth+noise 32-d", (np.sin(np.arange(big.shape[0])[:, None] / 500.0
                                                       * np.arange(1, 33)) +
                                                0.05 * rng.normal(size=(big.shape[0], 32))
                                                ).astype(np.float32), big)
    return ok


def faces_dir(root, max_assets, max_faces):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from reprod.baseline_inference_vae.eval_parts import _face_adjacency_naive
    root = Path(root)
    uids = sorted(p.stem for p in (root / "faces").glob("*.npy"))
    sizes = sorted((np.load(root / "faces" / f"{u}.npy", mmap_mode="r").shape[0], u) for u in uids)
    sizes = [s for s in sizes if s[0] <= max_faces]
    pick = [sizes[int(i)] for i in np.linspace(0, len(sizes) - 1, min(max_assets, len(sizes)))]
    ok = True
    for nf, uid in pick:
        faces = np.load(root / "faces" / f"{uid}.npy")
        X = np.load(root / "face_features" / f"{uid}.npy").astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        ok &= check(f"faces {uid[:12]}", X, _face_adjacency_naive(faces), n_threads=8)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", default=None)
    ap.add_argument("--max_assets", type=int, default=8)
    ap.add_argument("--max_faces", type=int, default=200_000)
    ap.add_argument("--skip_synthetic", action="store_true")
    a = ap.parse_args()
    ok = True
    if not a.skip_synthetic:
        ok &= synthetic()
    if a.faces:
        ok &= faces_dir(a.faces, a.max_assets, a.max_faces)
    print("ALL IDENTICAL" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)
