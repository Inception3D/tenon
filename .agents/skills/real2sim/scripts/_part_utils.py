"""Self-contained part cleanup, seam fairing, nvdiffrast preview rendering, and textured-GLB slicing
utilities for the TENON real2sim skill (zero private `eval.*` dependencies).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_NV_CTX = None


# ---------------------------------------------------------------------------
# 1. Skin-preserving fragment cleanup (extends inference.readout.clean_face_labels)
# ---------------------------------------------------------------------------

def _pieces(labels: np.ndarray, a: np.ndarray, b: np.ndarray, nf: int) -> np.ndarray:
    same = labels[a] == labels[b]
    g = coo_matrix((np.ones(int(same.sum()), dtype=np.float32), (a[same], b[same])), shape=(nf, nf))
    return connected_components(g, directed=False)[1]


def _piece_table(labels: np.ndarray, a: np.ndarray, b: np.ndarray, nf: int):
    cc = _pieces(labels, a, b, nf)
    size = np.bincount(cc)
    piece_label = np.zeros(len(size), np.int64)
    piece_label[cc] = labels
    best: dict[int, int] = {}
    for c in np.argsort(-size, kind="stable"):
        best.setdefault(int(piece_label[c]), int(c))
    return cc, size, piece_label, best


def _sample_points(centroids: np.ndarray, idx: np.ndarray, max_n: int = 2000) -> np.ndarray:
    if len(idx) <= max_n:
        return centroids[idx]
    step = max(1, len(idx) // max_n)
    return centroids[idx[::step][:max_n]]


def _skin_pieces(cc, size, piece_label, best, centroids, skin_vox: float, sheet, min_share: float) -> list[int]:
    """Identify inner/outer thin-wall skin pairs that belong to the same part (within skin_vox at 512^3)."""
    thresh = skin_vox / 512.0
    rng = np.random.default_rng(0)
    sheet_size = np.bincount(sheet)
    piece_sheet = np.zeros(len(size), np.int64)
    piece_sheet[cc] = sheet
    main = set(best.values())
    label_size = np.bincount(piece_label, weights=size)
    big = (size >= min_share * sheet_size[piece_sheet]) | (size >= 0.1 * label_size[piece_label])
    cand = [c for c in np.flatnonzero(big) if c not in main]
    keep: list[int] = []
    for c in cand:
        rest = np.flatnonzero((piece_label[cc] == piece_label[c]) & (cc != c))
        if len(rest) == 0:
            continue
        if len(rest) > 200_000:
            rest = rng.choice(rest, 200_000, replace=False)
        d = cKDTree(centroids[rest]).query(
            _sample_points(centroids, np.flatnonzero(cc == c)),
            distance_upper_bound=thresh,
        )[0]
        if float(np.median(d)) < thresh:
            keep.append(int(c))
    return keep


def clean_face_labels_keep_skins(
    labels: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    max_rounds: int = 20,
    centroids: np.ndarray | None = None,
    skin_vox: float = 0.0,
    min_share: float = 0.01,
) -> np.ndarray:
    """Remove stray label fragments while optionally locking paired thin-wall skins (`skin_vox > 0`)."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    nf = len(labels)
    ea, eb = np.r_[a, b], np.r_[b, a]
    locked = None
    if skin_vox > 0.0 and centroids is not None:
        sheet = connected_components(
            coo_matrix((np.ones(len(a), dtype=np.float32), (a, b)), shape=(nf, nf)),
            directed=False,
        )[1]
        cc, size, piece_label, best = _piece_table(labels, a, b, nf)
        locked = np.isin(
            cc,
            list(best.values()) + _skin_pieces(cc, size, piece_label, best, centroids, skin_vox, sheet, min_share),
        )

    for _ in range(max_rounds):
        cc, size, piece_label, best = _piece_table(labels, a, b, nf)
        n_cc = len(size)
        orphan = np.ones(n_cc, bool)
        orphan[list(best.values())] = False
        if locked is not None:
            orphan[np.unique(cc[locked])] = False
        if not orphan.any():
            break
        m = orphan[cc[ea]] & (labels[ea] != labels[eb])
        if not m.any():
            break
        if locked is None:
            n_lab = int(labels.max()) + 1
            votes = coo_matrix((np.ones(int(m.sum()), dtype=np.float32), (cc[ea[m]], labels[eb[m]])), shape=(n_cc, n_lab)).tocsr()
            touched = np.flatnonzero(np.asarray(votes.sum(1)).ravel() > 0)
            touched = touched[orphan[touched]]
            if len(touched) == 0:
                break
            new = np.asarray(votes[touched].argmax(1)).ravel()
        else:
            votes = coo_matrix((np.ones(int(m.sum()), dtype=np.float32), (cc[ea[m]], cc[eb[m]])), shape=(n_cc, n_cc)).tocsr()
            touched = np.flatnonzero(np.asarray(votes.sum(1)).ravel() > 0)
            touched = touched[orphan[touched]]
            nbr = np.asarray(votes[touched].argmax(1)).ravel()
            grow = size[nbr] > size[touched]
            touched, new = touched[grow], piece_label[nbr[grow]]
            if len(touched) == 0:
                break
        remap = piece_label.copy()
        remap[touched] = new
        if np.array_equal(remap, piece_label):
            break
        labels = remap[cc]
    return np.unique(labels, return_inverse=True)[1].astype(np.int32)


# ---------------------------------------------------------------------------
# 2. Crease-aware dihedral Potts boundary smoothing & 1D tangential fairing
# ---------------------------------------------------------------------------

def smooth_labels_crease_aware(
    V: np.ndarray,
    F: np.ndarray,
    labels: np.ndarray,
    iters: int = 16,
    crease_deg: float = 25.0,
    self_weight: float = 1.0,
) -> np.ndarray:
    """Smooth sawtooth boundaries across flat coplanar faces while respecting sharp geometric creases."""
    if iters <= 0:
        return labels.astype(np.int32)
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    es = e[order]
    fi = (np.arange(len(e)) // 3)[order]
    same = np.all(es[1:] == es[:-1], axis=1)
    idx = np.where(same)[0]
    if len(idx) == 0:
        return labels.astype(np.int32)
    fa, fb = fi[idx], fi[idx + 1]
    ev = es[idx]

    tri = V[F].astype(np.float64)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    cos_a = np.clip((fn[fa] * fn[fb]).sum(1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_a))
    elen = np.linalg.norm(V[ev[:, 1]] - V[ev[:, 0]], axis=1)
    elen /= max(float(np.median(elen)), 1e-9)

    w = elen * np.exp(-((ang / max(crease_deg, 1.0)) ** 2))
    a = np.concatenate([fa, fb])
    b = np.concatenate([fb, fa])
    ww = np.concatenate([w, w]).astype(np.float32)

    lab = np.unique(labels, return_inverse=True)[1].astype(np.int64)
    K = int(lab.max()) + 1
    nf = len(F)
    rows_self = np.arange(nf)
    for _ in range(iters):
        votes = np.zeros((nf, K), dtype=np.float32)
        np.add.at(votes, (a, lab[b]), ww)
        votes[rows_self, lab] += self_weight
        nxt = votes.argmax(1)
        if len(np.unique(nxt)) < K or np.array_equal(nxt, lab):
            break
        lab = nxt
    return lab.astype(np.int32)


def fair_boundary_seams(
    V: np.ndarray,
    F: np.ndarray,
    lab: np.ndarray,
    iters: int = 14,
    lam: float = 0.45,
) -> np.ndarray:
    """1D tangential Laplacian fairing on degree-2 seam vertices (keeps parts 100% flush with zero gap)."""
    if iters <= 0:
        return np.asarray(V, dtype=np.float32)
    V_out = np.asarray(V, dtype=np.float64).copy()
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    es = e[order]
    fi = (np.arange(len(e)) // 3)[order]
    same = np.all(es[1:] == es[:-1], axis=1)
    idx = np.where(same)[0]
    if len(idx) == 0:
        return V_out.astype(np.float32)
    fa, fb = fi[idx], fi[idx + 1]
    be = es[idx[lab[fa] != lab[fb]]]
    if len(be) == 0:
        return V_out.astype(np.float32)

    be = np.unique(be, axis=0)
    nbrs: dict[int, list[int]] = {}
    for u, w in be:
        ui, wi = int(u), int(w)
        nbrs.setdefault(ui, []).append(wi)
        nbrs.setdefault(wi, []).append(ui)
    chain_verts = [v for v, ns in nbrs.items() if len(ns) == 2]
    if not chain_verts:
        return V_out.astype(np.float32)

    chain_set = set(chain_verts)
    v2f: dict[int, list[int]] = {v: [] for v in chain_verts}
    for fi_i, tri in enumerate(F):
        for vi in tri:
            vii = int(vi)
            if vii in chain_set:
                v2f[vii].append(fi_i)

    tri0 = V_out[F]
    fn0 = np.cross(tri0[:, 1] - tri0[:, 0], tri0[:, 2] - tri0[:, 0])
    area0 = np.linalg.norm(fn0, axis=1)
    fn0 /= np.maximum(area0[:, None], 1e-12)

    movable = []
    for v in chain_verts:
        u1, u2 = nbrs[v]
        if np.linalg.norm(V_out[u1] - V_out[v]) < 1e-9 or np.linalg.norm(V_out[u2] - V_out[v]) < 1e-9:
            continue
        f_inc = v2f[v]
        vn = fn0[f_inc].mean(0)
        vn_norm = np.linalg.norm(vn)
        if vn_norm < 0.5:
            continue
        vn /= vn_norm
        if float(np.min(fn0[f_inc] @ vn)) < 0.65:
            continue
        movable.append((v, u1, u2, vn, np.asarray(f_inc, dtype=np.int64)))

    for _ in range(iters):
        updates = []
        for v, u1, u2, vn, f_inc in movable:
            mid = 0.5 * (V_out[u1] + V_out[u2])
            delta = lam * (mid - V_out[v])
            delta = delta - np.dot(delta, vn) * vn
            cand = V_out[v] + delta
            old_p = V_out[v].copy()
            V_out[v] = cand
            t_new = V_out[F[f_inc]]
            c_new = np.cross(t_new[:, 1] - t_new[:, 0], t_new[:, 2] - t_new[:, 0])
            a_new = np.linalg.norm(c_new, axis=1)
            ok = bool(np.all(a_new > 0.15 * area0[f_inc]) and np.all((c_new * fn0[f_inc]).sum(1) > 0.25 * a_new))
            V_out[v] = old_p
            if ok:
                updates.append((v, cand))
        for v, cand in updates:
            V_out[v] = cand

    return V_out.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Lightweight nvdiffrast mesh preview renderer (used for k_candidates.jpg)
# ---------------------------------------------------------------------------

def _look_at(eye: np.ndarray, target: np.ndarray, up=(0, 1, 0)) -> np.ndarray:
    f = target - eye
    f /= np.linalg.norm(f) + 1e-12
    r = np.cross(f, up)
    r /= np.linalg.norm(r) + 1e-12
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def render_mesh_nvdiffrast(
    V: np.ndarray,
    F: np.ndarray,
    yaw: float,
    pitch: float = 22.0,
    size: int = 380,
    fov: float = 30.0,
    face_rgb: np.ndarray | None = None,
    dist_scale: float = 2.4,
) -> Image.Image:
    """Render an exported Y-up mesh with per-face RGB using CUDA nvdiffrast (Lambert shaded)."""
    import nvdiffrast.torch as dr
    import torch

    global _NV_CTX
    _NV_CTX = _NV_CTX or dr.RasterizeCudaContext()
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    c = 0.5 * (V.min(0) + V.max(0))
    y, p = np.radians(yaw), np.radians(pitch)
    eye = c + dist_scale * max(float(np.ptp(V, 0).max()), 1e-4) * np.array(
        [np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)]
    )
    view = _look_at(eye, c)
    t = 1.0 / np.tan(np.radians(fov) / 2.0)
    proj = np.array([[t, 0, 0, 0], [0, t, 0, 0], [0, 0, -1.002, -0.02], [0, 0, -1, 0]])
    pos = torch.tensor(V, dtype=torch.float32, device="cuda")
    pos = torch.cat([pos, torch.ones_like(pos[:, :1])], 1) @ torch.tensor(proj @ view, dtype=torch.float32, device="cuda").T
    tri_t = torch.tensor(F, dtype=torch.int32, device="cuda")
    rast, _ = dr.rasterize(_NV_CTX, pos[None].contiguous(), tri_t, (size, size))
    fid = rast[0, ..., 3].long() - 1
    hit = fid >= 0
    light = view[:3, :3].T @ np.array([0.4, 0.6, 0.7])
    light /= np.linalg.norm(light)
    vd = eye - tri.mean(1)
    vd /= np.linalg.norm(vd, axis=1, keepdims=True) + 1e-12
    n = fn * np.sign((fn * vd).sum(1, keepdims=True))
    shade = 0.3 + 0.7 * np.clip(n @ light, 0.0, 1.0)
    if face_rgb is None:
        face_rgb = np.full((len(F), 3), 0.75, dtype=np.float32)
    pix = torch.tensor(face_rgb * shade[:, None], dtype=torch.float32, device="cuda")[fid[hit]]
    img = torch.ones(size, size, 3, device="cuda")
    img[hit] = pix
    return Image.fromarray((img.flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# 4. Textured GLB face-label transfer & per-part GLB slicing
# ---------------------------------------------------------------------------

def load_single_mesh(path: Path):
    import trimesh

    loaded = trimesh.load(path, force="scene", process=False)
    if not isinstance(loaded, trimesh.Scene) or len(loaded.geometry) != 1:
        raise ValueError(f"Expected one mesh geometry in {path}")
    mesh = loaded.to_geometry()
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"Invalid triangular mesh: {path}")
    return mesh


def normalize_like_texture_pipeline(vertices: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    extent = float((maximum - minimum).max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Source mesh has a degenerate bounding box")
    return (vertices - (minimum + maximum) / 2.0) * (0.99999 / extent)


def map_textured_face_labels(
    source,
    textured,
    source_labels: np.ndarray,
    tolerance: float = 1e-6,
    workers: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    source_faces = np.asarray(source.faces, dtype=np.int64)
    textured_faces = np.asarray(textured.faces, dtype=np.int64)
    source_labels = np.asarray(source_labels, dtype=np.int32).reshape(-1)
    if len(source_labels) != len(source_faces):
        raise ValueError(f"{len(source_labels)} source labels for {len(source_faces)} source faces")

    normalized_source = normalize_like_texture_pipeline(source.vertices)
    source_centroids = normalized_source[source_faces].mean(axis=1)
    textured_centroids = np.asarray(textured.vertices)[textured_faces].mean(axis=1)
    distances, neighbors = cKDTree(source_centroids).query(textured_centroids, k=2, workers=workers)
    nearest_distance = distances[:, 0]
    nearest_face = neighbors[:, 0]
    bad = np.flatnonzero(nearest_distance > tolerance)
    if len(bad):
        idx = int(bad[0])
        raise ValueError(
            f"{len(bad)} textured faces exceed match tolerance {tolerance}; "
            f"first face {idx} has distance {nearest_distance[idx]:.3e}"
        )
    ambiguous = (distances[:, 1] <= tolerance) & (
        source_labels[neighbors[:, 0]] != source_labels[neighbors[:, 1]]
    )
    if np.any(ambiguous):
        raise ValueError(f"{int(ambiguous.sum())} textured faces have ambiguous source part labels")
    return source_labels[nearest_face], {
        "source_faces": int(len(source_faces)),
        "textured_faces": int(len(textured_faces)),
        "maximum_centroid_match_distance": float(nearest_distance.max(initial=0)),
    }


def make_textured_part(whole, face_labels: np.ndarray, part_id: int):
    import trimesh

    selected_faces = np.asarray(whole.faces)[face_labels == part_id]
    if not len(selected_faces):
        raise ValueError(f"Part {part_id} has no textured faces")
    used, inverse = np.unique(selected_faces.reshape(-1), return_inverse=True)
    uv = getattr(whole.visual, "uv", None)
    material = getattr(whole.visual, "material", None)
    if uv is None or material is None:
        raise ValueError("Textured source mesh has no UVs or material")
    return trimesh.Trimesh(
        vertices=np.asarray(whole.vertices)[used],
        faces=inverse.reshape(-1, 3),
        vertex_normals=np.asarray(whole.vertex_normals)[used],
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=np.asarray(uv)[used], material=material),
    )


def atomic_export_glb(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.partial-{os.getpid()}.glb")
    try:
        value.export(temporary, file_type="glb")
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"Empty GLB export: {temporary}")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
