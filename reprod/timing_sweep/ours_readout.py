"""In-memory replica of the paper's `ward_vox26_clean` part readout, split into the K-independent
tree build and the per-K cut.

Paper readout chain (stages decode -> readout -> clean):
  reprod/readout_voxel.py::run_one   (variants=("ward_vox26",), projection_k=3)
      centres = exported_y_up_to_internal_z_up(V_remesh)[F].mean(1)
      nn      = cKDTree(raw_vertices).query(centres, k=3)
      vox     = unit_rows(embedding).astype(float32)
      graph   = lattice_adjacency(raw_vertices, 26)
      labels  = vote_to_faces(hc_cut(K, ward_tree(vox, graph), n_vox), nn)
      saved as np.unique(labels, return_inverse=True)[1].astype(int32)
  reprod/clean_face_labels.py::one
      a, b    = vertex_face_pairs(faces);  cleaned = clean(unique-inverse(labels), a, b)

The functions below call exactly those helpers.  Differences, none of which change labels:
  * the Ward tree is built once and cut at every requested K (run_one rebuilds it per call; the
    tree is deterministic and K-independent, and hc_cut is what run_one applies to it);
  * run_one's `_project_to_faces(...)` face-feature projection is skipped: with
    variants=("ward_vox26",) its result is deleted unused;
  * the fragmentation statistics clean_face_labels.one computes before/after cleaning are
    diagnostics and are skipped;
  * unit_rows is computed in place (unit_rows_inplace), bit-identical to unit_rows(x).astype(float32).
test_ours_readout.py checks these against run_one + clean_face_labels.one on a cached dump.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "reprod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PROJECTION_K = 3
NEIGHBOURHOOD = 26


@dataclass
class ReadoutTree:
    children: np.ndarray        # Ward dendrogram over voxels (sklearn children_ layout)
    n_voxels: int
    nn: np.ndarray              # [F, 3] nearest voxels of each remesh face centre
    pair_a: np.ndarray          # vertex-sharing face pairs for the cleanup
    pair_b: np.ndarray
    n_cells: int
    graph_components: int


def unit_rows_inplace(x: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """reprod.readout_variants.unit_rows(x).astype(float32), bit for bit, overwriting x.

    unit_rows makes three full-size temporaries (x*x, the quotient, the float32 copy), ~7.5 GB for
    1.2M x 512.  numpy madvises arrays >= 4 MiB as hugepages, and on a host whose memory is full of
    page cache each first touch then waits on kernel compaction: 30-114 s instead of ~1 s.
    Row norms are per row, so row chunks give the same values;
    1024 x 512 float32 chunk temporaries (2 MiB) stay under numpy's hugepage threshold.
    """
    if x.dtype != np.float32 or not (x.flags.c_contiguous and x.flags.writeable):
        from reprod.readout_variants import unit_rows
        return unit_rows(x).astype(np.float32)
    norm = np.empty((len(x), 1), np.float32)
    for start in range(0, len(x), chunk):
        norm[start:start + chunk] = np.linalg.norm(x[start:start + chunk], axis=1, keepdims=True)
    np.maximum(norm, 1e-12, out=norm)
    return np.divide(x, norm, out=x)


def build_tree(remesh_vertices_y_up: np.ndarray, remesh_faces: np.ndarray,
               raw_vertices: np.ndarray, embedding: np.ndarray, ward_threads: int = 1) -> ReadoutTree:
    """K-independent part of the readout (everything run_one/one does before the cut)."""
    from scipy.spatial import cKDTree
    from agglo_cluster_custom import ward_tree
    from reprod.clean_face_labels import vertex_face_pairs
    from reprod.readout_voxel import lattice_adjacency
    from reprod.remesh_geometry_like_example import exported_y_up_to_internal_z_up

    faces = np.asarray(remesh_faces, dtype=np.int64)
    centres = exported_y_up_to_internal_z_up(remesh_vertices_y_up)[faces].mean(1)
    _, nn = cKDTree(raw_vertices).query(centres, k=PROJECTION_K)
    vox = unit_rows_inplace(embedding)  # overwrites embedding; callers drop it after this
    graph, n_cells, components = lattice_adjacency(raw_vertices, NEIGHBOURHOOD)
    children = ward_tree(vox, graph, n_threads=ward_threads)
    del graph, vox
    pair_a, pair_b = vertex_face_pairs(faces)
    return ReadoutTree(children=children, n_voxels=len(raw_vertices), nn=nn, pair_a=pair_a,
                       pair_b=pair_b, n_cells=int(n_cells), graph_components=int(components))


def cut(tree: ReadoutTree, k: int) -> np.ndarray:
    """Per-K part: Ward cut -> k=3 vote to faces -> contiguous ids -> fragment cleanup."""
    from agglo_cluster_custom import hc_cut
    from reprod.clean_face_labels import clean
    from reprod.readout_voxel import vote_to_faces

    if k == 1:  # run_one's K == 1 branch
        labels = np.zeros(len(tree.nn), np.int64)
    else:
        voxel_labels = hc_cut(k, tree.children, tree.n_voxels).astype(np.int64)
        labels = vote_to_faces(voxel_labels, tree.nn)
    # run_one saves unique-inverse as int32; one() reloads it and unique-inverses again (-> intp),
    # which is what clean() receives.  Same values here, same dtype as the paper's clean() input.
    labels = np.unique(labels, return_inverse=True)[1].astype(np.int32)
    labels = np.unique(labels, return_inverse=True)[1]
    return clean(labels, tree.pair_a, tree.pair_b)
