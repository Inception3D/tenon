"""Self-contained part readout and VAE feature extraction utilities for TENON inference.

Provides:
  * Voxel-lattice Ward readout (``build_tree`` / ``cut``): 26-neighbor lattice adjacency
    -> connectivity-constrained Ward hierarchy built once -> per-K cut -> k=3 nearest-voxel
    majority vote onto remeshed faces -> iterative fragment removal.
  * Mesh-segmentation VAE helpers (``build_vae_models``, ``read_dual_grid``,
    ``infer_voxel_embeddings``, ``project_to_faces``, ``spatial_adjacency``, ``part_id_to_rgba``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECTION_K = 3
NEIGHBOURHOOD = 26
RESOLUTION = 512


@dataclass
class ReadoutTree:
    children: np.ndarray        # Ward dendrogram over voxels (sklearn children_ layout)
    n_voxels: int
    nn: np.ndarray              # [F, 3] nearest voxels of each remesh face centroid
    pair_a: np.ndarray          # vertex-sharing face pairs for fragment cleanup
    pair_b: np.ndarray
    n_cells: int
    graph_components: int
    merge_costs: np.ndarray | None = None  # Last <=64 Ward merge distances for auto-K selection


def unit_rows_inplace(x: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """L2-normalize rows of float32 array in place in small chunks (bit-identical to full-array norm)."""
    if x.dtype != np.float32 or not (x.flags.c_contiguous and x.flags.writeable):
        x = np.asarray(x, dtype=np.float32).copy()
    norm = np.empty((len(x), 1), np.float32)
    for start in range(0, len(x), chunk):
        norm[start : start + chunk] = np.linalg.norm(
            x[start : start + chunk], axis=1, keepdims=True
        )
    np.maximum(norm, 1e-12, out=norm)
    return np.divide(x, norm, out=x)


def lattice_adjacency(raw_vertices: np.ndarray, neighbourhood: int = NEIGHBOURHOOD):
    """Symmetric [N, N] adjacency between dual vertices whose 512^3 voxel cells touch."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.floor((raw_vertices.astype(np.float64) + 0.5) * RESOLUTION).astype(np.int64) + 1
    side = int(cells.max()) + 2
    keys = (cells[:, 0] * side + cells[:, 1]) * side + cells[:, 2]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    if neighbourhood == 6:
        offsets = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    else:
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) > (0, 0, 0)
        ]
    rows, cols = [], []
    for dx, dy, dz in offsets:
        target = keys + (dx * side + dy) * side + dz
        pos = np.searchsorted(sorted_keys, target)
        pos = np.minimum(pos, len(sorted_keys) - 1)
        hit = sorted_keys[pos] == target
        src = np.flatnonzero(hit)
        dst = order[pos[hit]]
        keep = src != dst
        rows.append(src[keep])
        cols.append(dst[keep])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    n = len(raw_vertices)
    graph = coo_matrix(
        (np.ones(2 * len(r), np.int8), (np.r_[r, c], np.r_[c, r])), shape=(n, n)
    )
    count, comp = connected_components(graph.tocsr(), directed=False)
    if count > 1:
        rep = np.unique(comp, return_index=True)[1]
        a, b = rep[:-1], rep[1:]
        graph = coo_matrix(
            (
                np.r_[graph.data, np.ones(2 * len(a), np.int8)],
                (np.r_[graph.row, a, b], np.r_[graph.col, b, a]),
            ),
            shape=(n, n),
        )
    return graph.tocsr(), int(len(np.unique(keys))), int(count)


def vote_to_faces(voxel_labels: np.ndarray, nn: np.ndarray) -> np.ndarray:
    """Transfer voxel cluster labels to faces via k=3 majority vote (nearest breaks 3-way ties)."""
    v = voxel_labels[nn]
    out = v[:, 0].copy()
    pair12 = (v[:, 1] == v[:, 2]) & (v[:, 0] != v[:, 1])
    out[pair12] = v[pair12, 1]
    return out


def vertex_face_pairs(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Face pairs sharing a vertex."""
    nf = len(faces)
    fi = np.repeat(np.arange(nf), 3)
    vi = faces.reshape(-1)
    order = np.argsort(vi, kind="stable")
    vs, fs = vi[order], fi[order]
    first = np.r_[True, vs[1:] != vs[:-1]]
    rep = np.maximum.accumulate(np.where(first, np.arange(len(vs)), 0))
    a, b = fs, fs[rep]
    keep = a != b
    return a[keep], b[keep]


def clean_face_labels(
    labels: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    max_rounds: int = 20,
    min_keep: int | None = None,
) -> np.ndarray:
    """Iterative fragment removal over vertex-sharing face components.

    When ``min_keep`` is ``None`` (default), only each part's largest connected
    component is kept and all secondary fragments are absorbed into neighboring
    parts. When ``min_keep`` is a positive integer, secondary components with
    at least ``min_keep`` faces are also preserved (sliver-only cleanup).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    labels = labels.copy()
    nf = len(labels)
    ea, eb = np.r_[a, b], np.r_[b, a]
    for _ in range(max_rounds):
        same = labels[a] == labels[b]
        g = coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(nf, nf))
        cc = connected_components(g, directed=False)[1]
        size = np.bincount(cc)
        piece_label = np.zeros(len(size), np.int64)
        piece_label[cc] = labels
        best: dict[int, int] = {}
        for c in np.argsort(-size, kind="stable"):
            best.setdefault(int(piece_label[c]), int(c))
        n_cc = len(size)
        if min_keep is None:
            orphan = np.ones(n_cc, bool)
        else:
            orphan = size < int(min_keep)
        orphan[list(best.values())] = False
        if not orphan.any():
            break
        m = orphan[cc[ea]] & (labels[ea] != labels[eb])
        if not m.any():
            break
        n_lab = int(labels.max()) + 1
        votes = coo_matrix((np.ones(m.sum()), (cc[ea[m]], labels[eb[m]])), shape=(n_cc, n_lab)).tocsr()
        touched = np.flatnonzero(np.asarray(votes.sum(1)).ravel() > 0)
        touched = touched[orphan[touched]]
        if len(touched) == 0:
            break
        new = np.asarray(votes[touched].argmax(1)).ravel()
        remap = piece_label.copy()
        remap[touched] = new
        if np.array_equal(remap, piece_label):
            break
        labels = remap[cc]
    return np.unique(labels, return_inverse=True)[1].astype(np.int32)


def build_tree(
    remesh_vertices_y_up: np.ndarray,
    remesh_faces: np.ndarray,
    raw_vertices: np.ndarray,
    embedding: np.ndarray,
    ward_threads: int = 1,
) -> ReadoutTree:
    """Build the K-independent 26-neighbor voxel Ward hierarchy once."""
    from scipy.spatial import cKDTree
    from agglo_cluster_custom import ward_tree
    from inference.remesh import exported_y_up_to_internal_z_up

    faces = np.asarray(remesh_faces, dtype=np.int64)
    centres = exported_y_up_to_internal_z_up(remesh_vertices_y_up)[faces].mean(1)
    _, nn = cKDTree(raw_vertices).query(centres, k=PROJECTION_K)
    vox = unit_rows_inplace(embedding)
    graph, n_cells, components = lattice_adjacency(raw_vertices, NEIGHBOURHOOD)
    children, distances = ward_tree(vox, graph, return_distance=True, n_threads=ward_threads)
    merge_costs = np.asarray(distances[-64:], dtype=np.float64).copy()
    del graph, vox, distances
    pair_a, pair_b = vertex_face_pairs(faces)
    return ReadoutTree(
        children=children,
        n_voxels=len(raw_vertices),
        nn=nn,
        pair_a=pair_a,
        pair_b=pair_b,
        n_cells=int(n_cells),
        graph_components=int(components),
        merge_costs=merge_costs,
    )


def cut(
    tree: ReadoutTree,
    k: int,
    *,
    clean: bool = True,
    min_fragment_faces: int | None = None,
) -> np.ndarray:
    """Cut the cached Ward tree at K parts -> k=3 face vote -> optional fragment cleanup.

    Args:
        tree: Precomputed ``ReadoutTree`` from :func:`build_tree`.
        k: Requested part count.
        clean: If ``False``, return the raw 3-NN voxel-voted face labels without
            fragment removal (useful when thin shells have paired inner/outer skins).
        min_fragment_faces: When ``clean=True`` and set to a positive integer, only
            disconnected fragments smaller than this face count are absorbed
            (sliver-only cleanup, preserving small multi-piece parts such as keycaps).
    """
    from agglo_cluster_custom import hc_cut

    if k == 1:
        labels = np.zeros(len(tree.nn), np.int64)
    else:
        voxel_labels = hc_cut(k, tree.children, tree.n_voxels).astype(np.int64)
        labels = vote_to_faces(voxel_labels, tree.nn)
    labels = np.unique(labels, return_inverse=True)[1].astype(np.int32)
    if not clean:
        return labels
    return clean_face_labels(labels, tree.pair_a, tree.pair_b, min_keep=min_fragment_faces)


# ---------------------------------------------------------------------------
# Direct mesh-segmentation VAE helpers (used by inference/segment_mesh.py)
# ---------------------------------------------------------------------------

def build_vae_models(run_dir: Path, step: int, weights: str = "ema"):
    """Load co-latent Shape VAE encoder and decoder from a checkpoint directory."""
    import torch
    from easydict import EasyDict as edict
    from trellis2 import models

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run the TENON VAE.")
    run_dir = Path(run_dir).expanduser().resolve()
    cfg = edict(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    suffix = f"_ema0.9999_step{step:07d}.pt" if weights == "ema" else f"_step{step:07d}.pt"
    paths = {name: run_dir / "ckpts" / f"{name}{suffix}" for name in ("encoder", "decoder")}
    built = {}
    for name in ("encoder", "decoder"):
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError(f"Missing VAE {name} checkpoint: {path}")
        model_cfg = cfg.models[name]
        model = getattr(models, model_cfg.name)(**model_cfg.args)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        built[name] = model.cuda()
    built["encoder"].eval()
    built["decoder"].train()  # preserves encoder subdivision cache for exact voxel alignment
    return built, cfg, paths


def read_dual_grid(path: Path):
    """Read an O-Voxel ``.vxz`` flexible dual grid into CUDA SparseTensors + numpy coordinates."""
    import torch
    import o_voxel
    from trellis2.modules import sparse as sp

    coords, attr = o_voxel.io.read_vxz(str(path), num_threads=4)
    offsets = (attr["vertices"].float() / 255.0).contiguous()
    coords4 = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1)
    vertices = sp.SparseTensor(offsets, coords4).cuda()
    bits = attr["intersected"]
    inter = torch.cat([bits % 2, bits // 2 % 2, bits // 4 % 2], dim=1).bool()
    intersected = vertices.replace(inter.cuda())
    return vertices, intersected, coords.numpy().astype(np.float32), offsets.numpy().astype(np.float32)


def _apply_part_head_chunk(decoder, feats, coords):
    import torch
    import torch.nn.functional as F

    if not decoder.part_use_mlp:
        return F.linear(feats, decoder.part_head.weight, decoder.part_head.bias)

    if decoder.part_pos_encoding:
        p = coords[:, 1:].float() / decoder.resolution - 0.5
        freqs = (
            2.0 ** torch.arange(decoder.part_pos_bands, device=p.device, dtype=torch.float32)
        ) * torch.pi
        ang = p[:, :, None] * freqs[None, None, :]
        pos = torch.cat([ang.sin(), ang.cos()], dim=-1).reshape(p.shape[0], -1)
        feats = torch.cat([feats, pos.to(feats.dtype)], dim=-1)

    h = F.linear(feats, decoder.part_head_in.weight, decoder.part_head_in.bias)
    h = F.gelu(h)
    for layer in decoder.part_head_mid:
        h = F.linear(h, layer.weight, layer.bias)
        h = F.gelu(h)
    return F.linear(h, decoder.part_head_out.weight, decoder.part_head_out.bias)


def infer_voxel_embeddings(models, vertices, intersected, head_chunk_size: int = 262_144) -> np.ndarray:
    """Encode dual grid and decode L2-normalized per-voxel part embeddings."""
    import torch
    import torch.nn.functional as F
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder

    with torch.inference_mode():
        z = models["encoder"](vertices, intersected)
        decoded = SparseUnetVaeDecoder.forward(models["decoder"], z, return_penultimate=True)
        penultimate = decoded[-1]
        if not torch.equal(penultimate.coords, vertices.coords):
            raise AssertionError("Decoder part rows are not aligned to input dual-grid voxels")
        decoder = models["decoder"]
        embedding = np.empty((len(penultimate.feats), decoder.part_channels), dtype=np.float32)
        for start in range(0, len(penultimate.feats), head_chunk_size):
            stop = min(start + head_chunk_size, len(penultimate.feats))
            pred_feats = _apply_part_head_chunk(
                decoder, penultimate.feats[start:stop], penultimate.coords[start:stop]
            )
            embedding[start:stop] = F.normalize(pred_feats.float(), dim=1).cpu().numpy()
            del pred_feats
    del z, decoded, penultimate
    return embedding


def project_to_faces(
    source_xyz: np.ndarray,
    source_embedding: np.ndarray,
    face_xyz: np.ndarray,
    k: int = 3,
) -> tuple[np.ndarray, dict[str, float]]:
    """Inverse-distance k-NN projection of L2-normalized voxel embeddings onto mesh face centroids."""
    from scipy.spatial import cKDTree

    if k < 1:
        raise ValueError("projection k must be >= 1")
    k = min(k, len(source_xyz))
    distance, index = cKDTree(source_xyz).query(
        face_xyz, k=k, workers=min(16, os.cpu_count() or 1)
    )
    if k == 1:
        feature = source_embedding[index]
        distance_for_stats = distance
    else:
        weight = 1.0 / np.maximum(distance, 1e-8)
        weight /= weight.sum(1, keepdims=True)
        feature = np.einsum("fk,fkd->fd", weight, source_embedding[index], optimize=True)
        distance_for_stats = distance[:, 0]
    norm = np.linalg.norm(feature, axis=1, keepdims=True)
    feature = feature / np.maximum(norm, 1e-12)
    stats = {
        "nearest_mean": float(distance_for_stats.mean()),
        "nearest_p95": float(np.percentile(distance_for_stats, 95)),
        "nearest_max": float(distance_for_stats.max()),
    }
    return feature.astype(np.float32, copy=False), stats


def spatial_adjacency(faces: np.ndarray, centroids: np.ndarray, k: int = 32, per_piece: int = 5000, seed: int = 0):
    """Shared-edge face adjacency with detached components linked by a Euclidean MST."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    from scipy.spatial import cKDTree

    n = len(faces)
    if n <= 1:
        return coo_matrix((n, n), dtype=np.int8).tocsr(), n
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    own = np.tile(np.arange(n), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, own = e[o], own[o]
    same = np.all(e[1:] == e[:-1], 1)
    a, b = own[:-1][same], own[1:][same]
    graph = coo_matrix(
        (np.ones(2 * len(a), np.int8), (np.r_[a, b], np.r_[b, a])), shape=(n, n)
    ).tocsr()
    n_pieces, piece = connected_components(graph, directed=False)
    if n_pieces == 1:
        return graph, 1
    rng = np.random.default_rng(seed)
    tree = cKDTree(centroids)
    k_eff = min(max(int(k), 1), n)
    rows = []
    for p in range(n_pieces):
        idx = np.flatnonzero(piece == p)
        q = idx if len(idx) <= per_piece else rng.choice(idx, per_piece, replace=False)
        d, j = tree.query(centroids[q], k=k_eff, workers=min(8, os.cpu_count() or 1))
        d = np.asarray(d).reshape(len(q), k_eff)
        j = np.asarray(j).reshape(len(q), k_eff)
        other = piece[j] != p
        if np.any(other):
            rows.append(
                np.c_[
                    np.minimum(p, piece[j][other]),
                    np.maximum(p, piece[j][other]),
                    d[other],
                    np.repeat(q, k_eff).reshape(d.shape)[other],
                    j[other],
                ]
            )
    if rows:
        R = np.concatenate(rows)
        R = R[np.lexsort((R[:, 2], R[:, 1], R[:, 0]))]
        R = R[np.r_[True, np.any(R[1:, :2] != R[:-1, :2], 1)]]
        closest = {(int(r[0]), int(r[1])): (int(r[3]), int(r[4])) for r in R}
        mst = minimum_spanning_tree(
            coo_matrix(
                (R[:, 2] + 1e-9, (R[:, 0].astype(int), R[:, 1].astype(int))),
                shape=(n_pieces, n_pieces),
            )
        ).tocoo()
        pairs = [closest[(min(i, j), max(i, j))] for i, j in zip(mst.row, mst.col)]
        union = coo_matrix((np.ones(len(mst.row)), (mst.row, mst.col)), shape=(n_pieces, n_pieces))
        n_groups, group = connected_components(union, directed=False)
    else:
        pairs = []
        n_groups = n_pieces
        group = np.arange(n_pieces)
    face_group = group[piece]
    while n_groups > 1:
        inside = np.flatnonzero(face_group == face_group[0])
        outside = np.flatnonzero(face_group != face_group[0])
        d, j = cKDTree(centroids[outside]).query(centroids[inside], workers=min(8, os.cpu_count() or 1))
        i = int(np.argmin(d))
        pairs.append((int(inside[i]), int(outside[j[i]])))
        face_group[face_group == face_group[outside[j[i]]]] = face_group[0]
        n_groups -= 1
    pa, pb = np.array(pairs).T
    graph = graph + coo_matrix(
        (np.ones(2 * len(pa), np.int8), (np.r_[pa, pb], np.r_[pb, pa])), shape=(n, n)
    ).tocsr()
    return graph, n_pieces


def part_id_to_rgba(labels: np.ndarray) -> np.ndarray:
    """Deterministic golden-ratio HSV palette -> uint8 RGBA."""
    pid = np.asarray(labels).reshape(-1).astype(np.int64, copy=False)
    hue = np.remainder(pid.astype(np.float32) * np.float32(0.6180339887498949), np.float32(1.0))
    sat = np.full_like(hue, np.float32(0.65))
    val = np.full_like(hue, np.float32(0.95))
    h6 = hue * np.float32(6.0)
    sector_floor = np.floor(h6)
    sector = sector_floor.astype(np.int64) % 6
    fraction = h6 - sector_floor
    pale = val * (np.float32(1.0) - sat)
    falling = val * (np.float32(1.0) - fraction * sat)
    rising = val * (np.float32(1.0) - (np.float32(1.0) - fraction) * sat)
    cases = np.stack([
        np.stack([val, rising, pale], axis=-1),
        np.stack([falling, val, pale], axis=-1),
        np.stack([pale, val, rising], axis=-1),
        np.stack([pale, falling, val], axis=-1),
        np.stack([rising, pale, val], axis=-1),
        np.stack([val, pale, falling], axis=-1),
    ], axis=0)
    rgb = cases[sector, np.arange(len(pid))]
    rgb[pid < 0] = np.float32(0.5)
    rgb8 = np.clip(rgb * np.float32(255.0), 0, 255).astype(np.uint8)
    return np.concatenate([rgb8, np.full((len(rgb8), 1), 255, dtype=np.uint8)], axis=1)
