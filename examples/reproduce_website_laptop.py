#!/usr/bin/env python3
"""Reproduce the website's multi-granularity Slimline Laptop (K=2, 3, 8 + individual keys).

Runs the full end-to-end single-image generation pipeline on
``examples/image/slimline_laptop.png`` using the released TENON checkpoints, then applies
the laptop-specific post-processing chain used for the Assembly Book demo:
  1. Single-image SS flow (50k EMA) + co-latent shape flow (250k EMA) + VAE decode + 512^3 remesh
  2. 26-neighbor voxel Ward hierarchy -> global cuts (K=2, 3, 8) + mixed-depth fine keys cut (K=150
     filtered to key-sized clusters in the base half, sliver-only cleanup min_keep=300)
  3. Floating-speck removal (components strictly outside the main mesh bounding box)
  4. Spatial keycap regrouping (overlapping skin merge + narrow-ribbon trim + micropart attach)
  5. Bounded per-key surface/boundary fairing (max displacement 0.002; lid & base untouched)
  6. Exports ``k02/``, ``k03/``, ``k08/``, and ``k<N>/`` (assembled.glb, exploded.glb, per-part PLYs)
     and optionally PBR textures the mesh with ``--texture``.

Usage:
    python examples/reproduce_website_laptop.py --out outputs/slimline_laptop_website
    python examples/reproduce_website_laptop.py --out outputs/slimline_laptop_website --texture
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _canonical(labels):
    import numpy as np

    return np.unique(labels, return_inverse=True)[1].astype(np.int32)


def _pieces(labels, a, b, n_faces: int):
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    same = labels[a] == labels[b]
    g = coo_matrix((np.ones(int(same.sum()), np.int8), (a[same], b[same])), shape=(n_faces, n_faces))
    return connected_components(g, directed=False)[1]


def _extract_mixed_depth_keys(tree, raw_vertices, *, fine_k: int = 150, min_voxels: int = 300, min_keep: int = 300):
    """Mixed-depth Ward cut: lid & base from K=2, key-sized clusters from fine_k."""
    import numpy as np
    from agglo_cluster_custom import hc_cut
    from inference.readout import clean_face_labels, vote_to_faces

    c2 = hc_cut(2, tree.children, tree.n_voxels).astype(np.int64)
    base = int(np.argmin([raw_vertices[c2 == c, 2].mean() for c in range(2)]))
    cf = hc_cut(fine_k, tree.children, tree.n_voxels).astype(np.int64)

    xe, ye, ze = 0.25, 0.14, 0.08
    keys = []
    for i in range(fine_k):
        m = cf == i
        if m.sum() < min_voxels or np.bincount(c2[m], minlength=2).argmax() != base:
            continue
        ext = np.ptp(raw_vertices[m], axis=0)
        if ext[0] <= xe and ext[1] <= ye and ext[2] <= ze:
            keys.append((i, raw_vertices[m].mean(axis=0)))
    keys.sort(key=lambda t: (-round(float(t[1][1]) / 0.035), float(t[1][0])))

    vox_labels = np.where(c2 == base, 1, 0).astype(np.int64)
    for j, (i, _) in enumerate(keys):
        vox_labels[cf == i] = 2 + j
    face_labels = vote_to_faces(vox_labels, tree.nn)
    return clean_face_labels(face_labels, tree.pair_a, tree.pair_b, min_keep=min_keep)


def _remove_floating_specks(v_zup, faces, label_dict: dict[str, "np.ndarray"], margin: float = 0.0):
    """Drop tiny disconnected mesh components strictly outside the main component's bbox."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = coo_matrix(
        (np.ones(faces.size, np.int8), (faces.ravel(), np.repeat(np.arange(len(faces)), 3))),
        shape=(len(v_zup), len(faces)),
    ).tocsr()
    _, cc = connected_components(a @ a.T, directed=False)
    fc = cc[faces[:, 0]]
    sz = np.bincount(fc)
    big = int(sz.argmax())
    lo = v_zup[faces[fc == big].ravel()].min(axis=0)
    hi = v_zup[faces[fc == big].ravel()].max(axis=0)

    drop = np.zeros(len(faces), dtype=bool)
    for c in range(len(sz)):
        if not sz[c]:
            continue
        vv = v_zup[faces[fc == c].ravel()]
        if (vv.max(axis=0) < lo - margin).any() or (vv.min(axis=0) > hi + margin).any():
            drop |= fc == c
            print(f"  [speck] dropped detached component {c} ({int(sz[c])} faces)", flush=True)

    keep = ~drop
    used = np.unique(faces[keep])
    remap = -np.ones(len(v_zup), dtype=np.int64)
    remap[used] = np.arange(len(used))
    v_clean = v_zup[used]
    f_clean = remap[faces[keep]]
    cleaned_labels = {k: _canonical(lab[keep]) for k, lab in label_dict.items()}
    return v_clean, f_clean, cleaned_labels, int(drop.sum())


def _spatial_refine_keys(v, f, labels):
    """Merge overlapping top/underside keycap skins, trim narrow ribbons, attach microparts."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from inference.readout import vertex_face_pairs

    tri = v[f]
    centers = tri.mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    a, b = vertex_face_pairs(f)

    # 1. Merge overlapping keycap skins + repair slender ribbons + resolve residuals
    cc = _pieces(labels, a, b, len(labels))
    n = int(cc.max()) + 1
    comp_area = np.bincount(cc, weights=area, minlength=n)
    original = np.zeros(n, dtype=np.int32)
    original[cc] = labels
    lo = np.full((n, 3), np.inf)
    hi = -lo.copy()
    for j in range(3):
        np.minimum.at(lo[:, j], cc, tri[:, :, j].min(axis=1))
        np.maximum.at(hi[:, j], cc, tri[:, :, j].max(axis=1))
    ext = hi - lo
    center = 0.5 * (hi + lo)

    big = np.argsort(-np.bincount(labels, weights=area))[:2]
    locked = np.zeros(n, dtype=bool)
    for lab in big:
        ids = np.flatnonzero(original == lab)
        locked[ids[int(np.argmax(comp_area[ids]))]] = True

    comp_faces = np.bincount(cc, minlength=n)
    min_seed_area, min_seed_faces, overlap = 1e-4, 64, 0.65
    good = (
        (~locked)
        & (comp_area > min_seed_area)
        & (comp_faces >= min_seed_faces)
        & (ext[:, 0] < 0.26)
        & (ext[:, 1] < 0.15)
        & (ext[:, 2] < 0.08)
    )
    slender = np.maximum(ext[:, 0], ext[:, 1]) / np.maximum(np.minimum(ext[:, 0], ext[:, 1]), 1e-8) > 8.0
    good &= ~slender

    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    eligible = np.flatnonzero(good)
    for ii, ca in enumerate(eligible):
        for cb in eligible[ii + 1 :]:
            inter = np.maximum(0.0, np.minimum(hi[ca, :2], hi[cb, :2]) - np.maximum(lo[ca, :2], lo[cb, :2]))
            min_box = min(float(np.prod(ext[ca, :2])), float(np.prod(ext[cb, :2])))
            ratio = float(np.prod(inter)) / max(min_box, 1e-12)
            disp = np.abs(center[ca, :2] - center[cb, :2]) / np.maximum(
                np.maximum(ext[ca, :2], ext[cb, :2]), 1e-8
            )
            zdist = max(0.0, float(max(lo[ca, 2], lo[cb, 2]) - min(hi[ca, 2], hi[cb, 2])))
            if ratio >= overlap and disp.max() < 0.32 and zdist < 0.012:
                ra, rb = find(int(ca)), find(int(cb))
                if ra != rb:
                    parent[rb] = ra

    roots = np.array([find(c) for c in range(n)])
    root_to_label: dict[int, int] = {}
    next_label = int(labels.max()) + 1
    remap = original.copy()
    for c in eligible:
        r = int(roots[c])
        if r not in root_to_label:
            root_to_label[r] = next_label
            next_label += 1
        remap[c] = root_to_label[r]
    out = remap[cc]

    # Attach residual triangles of old labels that received new IDs
    for lab in np.unique(original[good]):
        stable = np.flatnonzero((labels == lab) & good[cc])
        mask = (labels == lab) & (~good[cc]) & (~locked[cc])
        if mask.any():
            _, near = cKDTree(centers[stable]).query(centers[mask], workers=2)
            out[mask] = out[stable[near]]

    # Reassign unstable strips/ribbons by 3-NN vote
    unstable_comp = (~locked) & ((comp_area < min_seed_area) | (comp_faces < min_seed_faces) | slender)
    mask = unstable_comp[cc]
    if mask.any():
        stable = np.flatnonzero(~mask)
        _, near = cKDTree(centers[stable]).query(centers[mask], k=3, workers=4)
        vals = out[stable[near]]
        assign = vals[:, 0].copy()
        tie = vals[:, 1] == vals[:, 2]
        assign[tie] = vals[tie, 1]
        out[mask] = assign
    out = _canonical(out)

    # 2. Trim narrow footprint extensions via 2D morphological opening
    unstable = np.zeros(len(out), dtype=bool)
    big2 = np.argsort(-np.bincount(out, weights=area))[:2]
    for p in np.unique(out):
        if p in big2:
            continue
        pfaces = np.flatnonzero(out == p)
        xy = np.floor(v[np.unique(f[pfaces]), :2] * 512.0).astype(np.int32)
        lower = xy.min(axis=0) - 4
        xy = xy - lower
        grid = np.zeros(tuple(xy.max(axis=0) + 5), dtype=bool)
        grid[xy[:, 0], xy[:, 1]] = True
        grid = ndimage.binary_fill_holes(grid)
        core = ndimage.binary_opening(grid, iterations=2)
        if not core.any():
            continue
        dist_edt = ndimage.distance_transform_edt(~core)
        fxy = np.floor(centers[pfaces, :2] * 512.0).astype(np.int32) - lower
        unstable[pfaces] = dist_edt[fxy[:, 0], fxy[:, 1]] > 2.0

    if unstable.any():
        stable = np.flatnonzero(~unstable)
        _, near = cKDTree(centers[stable]).query(centers[unstable], k=3, workers=4)
        nl = out[stable[near]]
        assign = nl[:, 0].copy()
        tie = nl[:, 1] == nl[:, 2]
        assign[tie] = nl[tie, 1]
        out = out.copy()
        out[unstable] = assign
    out = _canonical(out)

    # 3. Attach microparts (< 1% of median key area) to nearest neighbor
    p_area = np.bincount(out, weights=area)
    detail = np.argsort(-p_area)[2:]
    if len(detail):
        thresh = 0.01 * float(np.median(p_area[detail]))
        tiny = detail[p_area[detail] < thresh]
        if len(tiny):
            mask = np.isin(out, tiny)
            stable = np.flatnonzero(~mask)
            _, near = cKDTree(centers[stable]).query(centers[mask], workers=4)
            out = out.copy()
            out[mask] = out[stable[near]]
    return _canonical(out)


def _split_group_x(v, f, labels, group_id: int, x_thresh: float):
    """Optional plane split of a single merged keycap group along internal X."""
    import numpy as np

    labels = labels.copy()
    centers = v[f].mean(axis=1)
    mask = labels == group_id
    if mask.any() and (centers[mask, 0] > x_thresh).any() and (centers[mask, 0] <= x_thresh).any():
        labels[mask & (centers[:, 0] > x_thresh)] = int(labels.max()) + 1
    return _canonical(labels)


def _split_merged_key_pair(v, f, labels, x_thresh: float = 0.205):
    """Split the inspected merged outer keycap pair along x_thresh by spatial footprint."""
    import numpy as np

    labels = labels.copy()
    counts = np.bincount(labels)
    housing = set(np.argsort(-counts)[:2].tolist())
    centers = v[f].mean(axis=1)
    for pid in range(len(counts)):
        if pid in housing or counts[pid] == 0:
            continue
        mask = labels == pid
        c = centers[mask]
        x0, x1 = float(c[:, 0].min()), float(c[:, 0].max())
        y_med = float(np.median(c[:, 1]))
        if x0 <= 0.165 and x1 >= 0.245 and -0.30 <= y_med <= -0.19:
            labels[mask & (centers[:, 0] > x_thresh)] = int(labels.max()) + 1
            print(f"  [split] split merged keycap pair pid={pid} at x={x_thresh}", flush=True)
            break
    return _canonical(labels)


def _fair_part(vertices, faces):
    """Bounded per-key boundary + Taubin smoothing with anti-flip/area-collapse backoff."""
    import numpy as np
    from scipy.sparse import coo_matrix, diags

    vertices = vertices.astype(np.float64, copy=True)
    original = vertices.copy()
    unique_faces = np.unique(np.sort(faces, axis=1), axis=0)
    edges, counts = np.unique(
        np.sort(
            np.concatenate([unique_faces[:, :2], unique_faces[:, 1:], unique_faces[:, [2, 0]]], axis=0),
            axis=1,
        ),
        axis=0,
        return_counts=True,
    )

    def avg_matrix(e_arr):
        ea, eb = e_arr.T
        mat = coo_matrix(
            (np.ones(2 * len(ea)), (np.r_[ea, eb], np.r_[eb, ea])),
            shape=(len(vertices), len(vertices)),
        ).tocsr()
        deg = np.asarray(mat.sum(axis=1)).ravel()
        return diags(1.0 / np.maximum(deg, 1.0)) @ mat + diags((deg == 0).astype(float))

    adjacent = avg_matrix(edges)
    boundary_edges = edges[counts == 1]
    boundary = np.unique(boundary_edges)
    if len(boundary):
        along_boundary = avg_matrix(boundary_edges)
        for _ in range(12):
            vertices[boundary] += 0.4 * (along_boundary @ vertices - vertices)[boundary]

    for _ in range(8):
        vertices += 0.45 * (adjacent @ vertices - vertices)
        vertices -= 0.46 * (adjacent @ vertices - vertices)

    delta = vertices - original
    dist = np.linalg.norm(delta, axis=1)
    vertices = original + delta * np.minimum(1.0, 0.002 / np.maximum(dist, 1e-15))[:, None]

    tri = original[faces]
    orig_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    orig_area = np.linalg.norm(orig_normal, axis=1)
    for _ in range(32):
        tri_now = vertices[faces]
        new_normal = np.cross(tri_now[:, 1] - tri_now[:, 0], tri_now[:, 2] - tri_now[:, 0])
        bad = ((orig_normal * new_normal).sum(axis=1) <= 0.0) | (
            np.linalg.norm(new_normal, axis=1) < 0.1 * orig_area
        )
        bad &= orig_area > 1e-15
        if not bad.any():
            break
        affected = np.unique(faces[bad])
        vertices[affected] = 0.5 * (vertices[affected] + original[affected])
    return vertices.astype(np.float32)


def _export_curated_81(v_zup, faces, labels, out_dir: Path, explosion: float = 0.25, apply_fairing: bool = True):
    """Export assembled.glb, exploded.glb, and per-part PLYs with bounded per-key fairing."""
    import numpy as np
    import torch
    import trimesh
    from trellis2.trainers.vae.shape_vae_part import _part_id_to_rgb

    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    uniq = np.unique(labels)
    k = len(uniq)
    counts = {int(p): int((labels == p).sum()) for p in uniq}
    housing = set(sorted(counts, key=lambda p: -counts[p])[:2])
    palette = (_part_id_to_rgb(torch.arange(max(int(uniq.max()) + 1, k) if k else 1)).detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)

    v_yup_all = v_zup[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0], dtype=np.float32)
    center = 0.5 * (v_yup_all.min(axis=0) + v_yup_all.max(axis=0))
    extent = float(np.ptp(v_yup_all, axis=0).max()) or 1.0
    assembled = trimesh.Scene()
    exploded = trimesh.Scene()

    for p in uniq:
        pid = int(p)
        sel_faces = faces[labels == pid]
        used, f_inv = np.unique(sel_faces.reshape(-1), return_inverse=True)
        local_f = f_inv.reshape(-1, 3)
        local_v = v_zup[used].copy()
        if apply_fairing and pid not in housing:
            local_v = _fair_part(local_v, local_f)
        v_yup = local_v[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0], dtype=np.float32)
        part_mesh = trimesh.Trimesh(vertices=v_yup, faces=local_f, process=False)
        color = palette[pid].tolist() + [255]
        part_mesh.visual.material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=color, doubleSided=True, metallicFactor=0.0, roughnessFactor=0.55
        )
        part_mesh.export(parts_dir / f"part_{pid:03d}.ply")
        name = f"part_{pid:03d}"
        assembled.add_geometry(part_mesh, node_name=name, geom_name=name)
        direction = v_yup.mean(axis=0) - center
        norm = float(np.linalg.norm(direction))
        shift = (direction / norm if norm > 1e-8 * extent else np.array([0.0, 1.0, 0.0])) * explosion * extent
        tf = np.eye(4)
        tf[:3, 3] = shift
        exploded.add_geometry(part_mesh, node_name=name, geom_name=name, transform=tf)

    assembled.export(out_dir / "assembled.glb", file_type="glb")
    exploded.export(out_dir / "exploded.glb", file_type="glb")


def _export_textured_parts(
    whole_yup,
    textured_whole,
    tex_to_whole_face,
    labels,
    out_dir: Path,
    plain_parts_dir: Path | None = None,
    explosion: float = 0.25,
    retouch_screen: bool = True,
) -> None:
    """Export per-part textured GLBs with welded-surface normals and optional blue-glass screen retouch."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree

    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = np.unique(labels)
    tex_labels = labels[tex_to_whole_face]
    tex_v = np.asarray(textured_whole.vertices, dtype=np.float64)
    tex_f = np.asarray(textured_whole.faces, dtype=np.int64)
    tex_uv = np.asarray(textured_whole.visual.uv) if getattr(textured_whole.visual, "uv", None) is not None else None
    tex_mat = getattr(textured_whole.visual, "material", None)

    v_yup_all = np.asarray(whole_yup.vertices, dtype=np.float64)
    center = 0.5 * (v_yup_all.min(axis=0) + v_yup_all.max(axis=0))
    extent = float(np.ptp(v_yup_all, axis=0).max()) or 1.0

    # Identify lid among top-2 largest parts by mean Y (in Y-up)
    counts = {int(p): int((labels == p).sum()) for p in uniq}
    top2 = sorted(counts, key=lambda p: -counts[p])[:2]
    if len(top2) == 2:
        y0 = float(v_yup_all[np.asarray(whole_yup.faces)[labels == top2[0]].ravel(), 1].mean())
        y1 = float(v_yup_all[np.asarray(whole_yup.faces)[labels == top2[1]].ravel(), 1].mean())
        lid_pid = top2[0] if y0 > y1 else top2[1]
    else:
        lid_pid = top2[0] if top2 else -1

    assembled = trimesh.Scene()
    exploded = trimesh.Scene()
    screen_normal = np.array([0.0, 0.4833608354, 0.8754212145], dtype=np.float64)

    for p in uniq:
        pid = int(p)
        sel = np.flatnonzero(tex_labels == pid)
        if not len(sel):
            continue
        sub_f = tex_f[sel]
        used, inv = np.unique(sub_f.reshape(-1), return_inverse=True)
        local_v = tex_v[used].copy()
        local_f = inv.reshape(-1, 3)
        local_uv = tex_uv[used] if tex_uv is not None else None

        # Transfer bounded fairing displacements & welded-surface normals from the plain part mesh
        local_normals = None
        if plain_parts_dir is not None and (plain_parts_dir / f"part_{pid:03d}.ply").is_file():
            plain_part = trimesh.load(plain_parts_dir / f"part_{pid:03d}.ply", force="mesh", process=False)
            orig_sel = np.flatnonzero(labels == pid)
            orig_used = np.unique(np.asarray(whole_yup.faces)[orig_sel].reshape(-1))
            orig_v = v_yup_all[orig_used]
            if len(orig_v) == len(plain_part.vertices):
                _, near = cKDTree(orig_v).query(local_v, workers=4)
                local_v = np.asarray(plain_part.vertices, dtype=np.float64)[near]
                local_normals = np.asarray(plain_part.vertex_normals, dtype=np.float64)[near]
            else:
                _, near = cKDTree(np.asarray(plain_part.vertices, dtype=np.float64)).query(local_v, workers=4)
                local_normals = np.asarray(plain_part.vertex_normals, dtype=np.float64)[near]

        visual = trimesh.visual.TextureVisuals(uv=local_uv, material=tex_mat) if tex_mat is not None else None
        part_mesh = trimesh.Trimesh(
            vertices=local_v,
            faces=local_f,
            vertex_normals=local_normals,
            visual=visual,
            process=False,
        )

        meshes_for_part = [part_mesh]
        if retouch_screen and pid == lid_pid:
            c = part_mesh.triangles_center
            glass = (
                (np.abs(c @ screen_normal + 0.2854) < 0.0015)
                & (c[:, 0] > -0.452)
                & (c[:, 0] < 0.470)
                & (c[:, 1] > -0.183)
                & (c[:, 1] < 0.2605)
            )
            if 20_000 < int(glass.sum()) < len(part_mesh.faces):
                frame = part_mesh.submesh([np.flatnonzero(~glass)], append=True, repair=False)
                screen = part_mesh.submesh([np.flatnonzero(glass)], append=True, repair=False)
                if tex_mat is not None:
                    frame.visual.material = tex_mat
                screen.visual = trimesh.visual.TextureVisuals(
                    material=trimesh.visual.material.PBRMaterial(
                        name="Curated blue screen",
                        baseColorFactor=[3, 7, 14, 255],
                        metallicFactor=0.0,
                        roughnessFactor=0.48,
                        doubleSided=True,
                    )
                )
                screen.vertex_normals = np.tile(screen_normal, (len(screen.vertices), 1))
                meshes_for_part = [frame, screen]

        node = f"part_{pid:03d}"
        assembled.graph.update(frame_to=node, frame_from="world")
        direction = local_v.mean(axis=0) - center
        norm = float(np.linalg.norm(direction))
        shift = (direction / norm if norm > 1e-8 * extent else np.array([0.0, 1.0, 0.0])) * explosion * extent
        tf = np.eye(4)
        tf[:3, 3] = shift
        exploded.graph.update(frame_to=node, frame_from="world", matrix=tf)
        for j, m in enumerate(meshes_for_part):
            gname = f"{node}_mesh_{j}"
            assembled.add_geometry(m, node_name=gname, geom_name=gname, parent_node_name=node)
            exploded.add_geometry(m, node_name=gname, geom_name=gname, parent_node_name=node)

    assembled.export(out_dir / "assembled_textured.glb", file_type="glb", include_normals=True)
    exploded.export(out_dir / "exploded_textured.glb", file_type="glb", include_normals=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--image",
        type=Path,
        default=REPO_ROOT / "examples/image/slimline_laptop.png",
        help="Slimline Laptop input image (default: examples/image/slimline_laptop.png)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--ss-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt",
    )
    parser.add_argument("--partflow-run", type=Path, default=REPO_ROOT / "checkpoints/shape_flow_image")
    parser.add_argument("--partflow-step", type=int, default=250000)
    parser.add_argument("--vae-run", type=Path, default=REPO_ROOT / "checkpoints/vae_512")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--cfg", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ward-threads", type=int, default=4)
    parser.add_argument("--explosion", type=float, default=0.25)
    parser.add_argument("--no-fairing", action="store_true", help="Skip per-key bounded mesh fairing on fine keys")
    parser.add_argument(
        "--no-split-merged",
        action="store_true",
        help="Skip the default spatial-footprint split of the merged outer key pair at x=0.205",
    )
    parser.add_argument(
        "--split-group",
        default="",
        help="Optional explicit 'group_id:x_thresh' plane split override (e.g. '53:0.205')",
    )
    parser.add_argument(
        "--coords-cache",
        type=Path,
        default=None,
        help="Optional pre-saved 32^3 sparse coords .npz (key 'coords') for cross-GPU bit-exact reproduction",
    )
    parser.add_argument(
        "--texture",
        action="store_true",
        help="Also run stock TRELLIS.2 PBR texturing (1024 / 4K atlas) and export per-part textured GLBs",
    )
    parser.add_argument(
        "--no-screen-retouch",
        action="store_true",
        help="With --texture, keep raw baked display pixels instead of the website's clean blue-glass screen plane",
    )
    args = parser.parse_args()

    os.environ["TENON_VAE_RUN"] = str(args.vae_run.expanduser().resolve())

    import numpy as np
    import torch
    import torch.nn.functional as F
    import trimesh
    from PIL import Image
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, samplers
    from inference import example_parts, infer_partflow, readout
    from inference.generate_from_image import export_part_meshes, rank_labels_by_count
    from inference.remesh import (
        export_obj_atomic,
        exported_y_up_to_internal_z_up,
        prepare_decoded_mesh_like_example,
        remesh_like_example,
    )

    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sparse structure (image -> 32^3 coords, or reuse --coords-cache)
    with Image.open(args.image) as src_img:
        src_img = src_img.copy()
    if args.coords_cache is not None:
        print(f"[1/6] Loading cached 32^3 sparse structure from {args.coords_cache}...", flush=True)
        coords_np = np.load(args.coords_cache.expanduser().resolve())["coords"].astype(np.int32)
        coords_cpu = torch.from_numpy(coords_np)
        # Preprocess image cleanly without running SS flow
        pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        pipe.cuda()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            processed = pipe.preprocess_image(src_img)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[1/6] Generating sparse structure...", flush=True)
        pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        ss_ckpt = example_parts._resolve_ss_ckpt(str(args.ss_checkpoint.expanduser().resolve()))
        example_parts._load_ss_ckpt(pipe, ss_ckpt)
        pipe.cuda()
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                processed = pipe.preprocess_image(src_img)
            torch.manual_seed(args.seed)
            cond_ss = pipe.get_cond([processed], 512)
            coords = pipe.sample_sparse_structure(cond_ss, 32, 1, {})
        coords_cpu = coords.detach().to("cpu", torch.int32)
        del pipe, cond_ss, coords
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(out_dir / "coords_32.npz", coords=coords_cpu.numpy())
    processed.save(out_dir / "input_preprocessed.png")

    # 2. Co-latent shape flow + VAE decode
    print(f"[2/6] Generating co-latent ({len(coords_cpu):,} voxels) & decoding...", flush=True)
    trainer, cfg, dataset = infer_partflow.build(
        str(args.partflow_run.expanduser().resolve()),
        args.partflow_step,
        weights="ema",
        vae_decoder_weights="ema",
        vae_run=str(args.vae_run.expanduser().resolve()),
    )
    denoiser = trainer.models["denoiser"]
    sampler = samplers.FlowEulerGuidanceIntervalSampler(trainer.sigma_min)
    autocast = (
        torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
        if trainer.mix_precision_mode == "amp"
        else torch.autocast("cuda", enabled=False)
    )
    with torch.inference_mode():
        with autocast:
            cond = trainer.get_inference_cond(
                cond=example_parts.cond_from_image(processed.convert("RGB"), cfg.dataset.args.image_size)
            )
            torch.manual_seed(args.seed)
            coords_gpu = coords_cpu.int().cuda()
            noise = SparseTensor(
                feats=torch.randn(coords_gpu.shape[0], denoiser.in_channels, device="cuda"),
                coords=coords_gpu,
            )
            latent = sampler.sample(
                denoiser,
                noise=noise,
                **cond,
                steps=args.steps,
                guidance_strength=args.cfg,
                guidance_rescale=0.5,
                guidance_interval=(0.6, 1.0),
                rescale_t=3.0,
                verbose=True,
            ).samples
        meshes, part_embedding = infer_partflow.decode_keep_coords(dataset, latent)
        mesh = meshes[0]
        selected = part_embedding.coords[:, 0] == 0
        selected_rows = torch.nonzero(selected, as_tuple=True)[0]
        embedding = np.empty((len(selected_rows), part_embedding.feats.shape[1]), dtype=np.float32)
        for start in range(0, len(selected_rows), 262144):
            stop = min(start + 262144, len(selected_rows))
            chunk = part_embedding.feats[selected_rows[start:stop]].float()
            embedding[start:stop] = F.normalize(chunk, dim=-1).cpu().numpy()
            del chunk
        raw_vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32)
        raw_faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
    del trainer, dataset, denoiser, cond, noise, latent, meshes, part_embedding
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Remesh at 512^3
    print("[3/6] Remeshing geometry...", flush=True)
    v_prep, f_prep = prepare_decoded_mesh_like_example(raw_vertices, raw_faces)
    remesh_v, remesh_f = remesh_like_example(
        v_prep, f_prep, resolution=512, band=1.0, project=0.0, decimation_target=1_000_000
    )
    torch.cuda.empty_cache()

    # 4. Build Ward tree -> global K=2,3,8 + paper mixed-depth keys (K=150)
    print("[4/6] Building voxel Ward hierarchy & cutting K=2, 3, 8 + mixed-depth keys...", flush=True)
    tree = readout.build_tree(remesh_v, remesh_f, raw_vertices, embedding, ward_threads=args.ward_threads)
    del embedding
    raw_labels = {
        "k02": readout.cut(tree, 2, min_fragment_faces=300),
        "k03": readout.cut(tree, 3, min_fragment_faces=300),
        "k08": readout.cut(tree, 8, min_fragment_faces=300),
        "paper_keys": _extract_mixed_depth_keys(tree, raw_vertices, fine_k=150, min_voxels=300, min_keep=300),
    }

    # 5. Speck removal + website spatial keycap regrouping + inspected outer key split
    print("[5/6] Removing detached speck & applying website keycap regrouping...", flush=True)
    v_zup = exported_y_up_to_internal_z_up(remesh_v)
    v_zup, f_clean, clean_labels, dropped_faces = _remove_floating_specks(v_zup, remesh_f, raw_labels)
    v_yup = v_zup[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0], dtype=np.float32)
    export_obj_atomic(out_dir / "mesh.obj", v_yup, f_clean)

    spatial_keys = _spatial_refine_keys(v_zup, f_clean, clean_labels["paper_keys"])
    if args.split_group.strip():
        gid_str, x_str = args.split_group.split(":", 1)
        curated_keys = _split_group_x(v_zup, f_clean, spatial_keys, int(gid_str), float(x_str))
    elif not args.no_split_merged:
        curated_keys = _split_merged_key_pair(v_zup, f_clean, spatial_keys)
    else:
        curated_keys = spatial_keys
    n_paper = int(clean_labels["paper_keys"].max()) + 1
    n_spatial = int(spatial_keys.max()) + 1
    n_curated = int(curated_keys.max()) + 1
    print(f"  [keys] mixed_depth={n_paper} -> spatial_regrouped={n_spatial} -> final={n_curated}", flush=True)

    # 6. Export K=2, 3, 8 (unedited global cuts) and website curated fine cut
    print("[6/6] Exporting assembled/exploded GLBs and per-part PLYs...", flush=True)
    produced = {}
    for name, k_num in (("k02", 2), ("k03", 3), ("k08", 8)):
        lab = rank_labels_by_count(clean_labels[name])
        np.save(out_dir / f"face_labels_{name}.npy", lab)
        export_part_meshes(v_yup, f_clean, lab, out_dir / name, explosion=args.explosion)
        produced[str(k_num)] = int(len(np.unique(lab)))
        print(f"  {name}: exported {produced[str(k_num)]} parts -> {out_dir / name}", flush=True)

    curated_keys = rank_labels_by_count(curated_keys)
    np.save(out_dir / f"face_labels_paper_k{n_paper:03d}.npy", rank_labels_by_count(clean_labels["paper_keys"]))
    np.save(out_dir / f"face_labels_k{n_curated:02d}.npy", curated_keys)
    curated_dir = out_dir / f"k{n_curated:02d}"
    _export_curated_81(
        v_zup,
        f_clean,
        curated_keys,
        curated_dir,
        explosion=args.explosion,
        apply_fairing=not args.no_fairing,
    )
    produced[f"website_fine_{n_curated}"] = n_curated
    print(f"  k{n_curated:02d}: exported {n_curated} curated parts -> {curated_dir}", flush=True)

    if args.texture:
        print("[texture] Running stock TRELLIS.2 PBR texturing (1024 / 4K atlas)...", flush=True)
        from scipy.spatial import cKDTree
        from trellis2.pipelines import Trellis2TexturingPipeline

        tex_pipe = Trellis2TexturingPipeline.from_pretrained(
            "microsoft/TRELLIS.2-4B", config_file="texturing_pipeline.json"
        )
        tex_pipe.cuda()
        with Image.open(args.image) as opened:
            tex_img = opened.convert("RGBA")
        src_mesh = trimesh.Trimesh(vertices=v_yup, faces=f_clean, process=False)
        with torch.inference_mode():
            textured = tex_pipe.run(
                src_mesh,
                tex_img,
                seed=42,
                preprocess_image=True,
                resolution=1024,
                texture_size=4096,
                tex_slat_sampler_params={"steps": 12, "guidance_strength": 1.0},
            )
        textured.export(out_dir / "textured.glb")
        print(f"  [texture] saved {out_dir / 'textured.glb'}", flush=True)

        # Map textured faces back onto mesh.obj coordinates and export curated per-part textured GLBs
        v_d = v_yup.astype(np.float64)
        c_n = 0.5 * (v_d.min(axis=0) + v_d.max(axis=0))
        s_n = 0.99999 / float(np.ptp(v_d, axis=0).max())
        src_norm_centers = (src_mesh.triangles_center - c_n) * s_n
        tex_mesh = textured if isinstance(textured, trimesh.Trimesh) else textured.to_geometry()
        dists, tex_to_whole_face = cKDTree(src_norm_centers).query(tex_mesh.triangles_center, workers=4)
        tex_mesh.vertices = np.asarray(tex_mesh.vertices, dtype=np.float64) / s_n + c_n
        print(f"  [texture] mapped {len(tex_mesh.faces):,} faces (max_dist={dists.max():.2e})", flush=True)

        retouch = not args.no_screen_retouch
        for name in ("k02", "k03", "k08"):
            lab = np.load(out_dir / f"face_labels_{name}.npy")
            _export_textured_parts(
                src_mesh,
                tex_mesh,
                tex_to_whole_face,
                lab,
                out_dir / name,
                plain_parts_dir=out_dir / name / "parts",
                explosion=args.explosion,
                retouch_screen=retouch,
            )
        _export_textured_parts(
            src_mesh,
            tex_mesh,
            tex_to_whole_face,
            curated_keys,
            curated_dir,
            plain_parts_dir=curated_dir / "parts",
            explosion=args.explosion,
            retouch_screen=retouch,
        )
        print(f"  [texture] exported per-part textured GLBs for k02, k03, k08, k{n_curated:02d}", flush=True)

    info = {
        "image": str(args.image),
        "n_sparse_voxels": int(len(coords_cpu)),
        "n_raw_vertices": int(len(raw_vertices)),
        "n_remesh_faces_before_speck_drop": int(len(remesh_f)),
        "n_speck_faces_dropped": dropped_faces,
        "n_faces": int(len(f_clean)),
        "paper_mixed_depth_parts": n_paper,
        "spatial_regrouped_parts": n_spatial,
        "website_curated_parts": n_curated,
        "fairing": not args.no_fairing,
        "produced_parts": produced,
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Website laptop outputs saved in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
