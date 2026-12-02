#!/usr/bin/env python3
"""Segment any input 3D mesh (.glb / .obj / .ply) into parts using the TENON part-aware VAE.

Converts the input mesh to a flexible dual grid at one or more resolutions (default 512),
encodes and decodes per-voxel part embeddings, projects them onto the original mesh faces (k=3),
and runs connectivity-constrained Ward clustering with spatially repaired face adjacency.
Original materials and UVs are preserved when exporting textured parts via ``--export-ks``.

Example:
    python inference/segment_mesh.py \
        --mesh input.glb \
        --out outputs/segmented_asset \
        --run checkpoints/vae_512 \
        --step 100000 \
        --resolutions 512 \
        --ks 2,4,6,8 \
        --export-ks 512:8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch
import trimesh

from inference import readout
from inference.remesh import export_obj_atomic

DEFAULT_RUN = REPO / "checkpoints/vae_512"


def load_scene(path: Path):
    """Load world-space geometries and normalize to [-0.5, 0.5] (bbox center, longest side 0.99999)."""
    scene = trimesh.load(path, force="scene", process=False)
    geoms = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not geoms:
        raise ValueError(f"No triangle geometry found in {path}")
    starts = np.cumsum([0] + [len(g.vertices) for g in geoms])
    V = np.concatenate([g.vertices for g in geoms]).astype(np.float64)
    F = np.concatenate([np.asarray(g.faces) + s for g, s in zip(geoms, starts)])
    lo, hi = V.min(0), V.max(0)
    center, scale = (lo + hi) / 2.0, 0.99999 / float((hi - lo).max())
    return geoms, ((V - center) * scale).astype(np.float32), F.astype(np.int64), center, scale


def dual_grid(V: np.ndarray, F: np.ndarray, res: int, path: Path) -> int:
    """Convert normalized mesh (V, F) to a flexible dual grid (.vxz)."""
    import o_voxel

    idx, dual, inter = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=torch.from_numpy(V).float(),
        faces=torch.from_numpy(F).long(),
        grid_size=res,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )
    off = (dual * res - idx).clamp(0, 1)
    o_voxel.io.write_vxz(
        str(path),
        idx,
        {
            "vertices": (off * 255).to(torch.uint8),
            "intersected": (inter[:, 0:1] + 2 * inter[:, 1:2] + 4 * inter[:, 2:3]).to(torch.uint8),
        },
    )
    return len(idx)


def welded_faces(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    _, inv = np.unique(np.round(V.astype(np.float64) * 2**21).astype(np.int64), axis=0, return_inverse=True)
    return inv.reshape(-1)[F]


def export_textured(geoms, F_counts, labels: np.ndarray, out_dir: Path, explosion: float = 0.25) -> None:
    """Export assembled.glb and exploded.glb preserving original materials (parts ranked by surface area)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    area = np.concatenate([g.area_faces for g in geoms])
    order = np.argsort(-np.bincount(labels, weights=area))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    labels = rank[labels]
    allV = np.concatenate([g.vertices for g in geoms])
    center = 0.5 * (allV.min(0) + allV.max(0))
    extent = float(np.ptp(allV, 0).max())
    bounds = np.cumsum([0] + F_counts)
    assembled, exploded = trimesh.Scene(), trimesh.Scene()
    for p in range(labels.max() + 1):
        pieces = []
        for gi, g in enumerate(geoms):
            sel = np.flatnonzero(labels[bounds[gi] : bounds[gi + 1]] == p)
            if len(sel):
                pieces.append(g.submesh([sel], append=True))
        if not pieces:
            continue
        cen = np.concatenate([m.vertices for m in pieces]).mean(0)
        d = cen - center
        n = np.linalg.norm(d)
        T = np.eye(4)
        T[:3, 3] = (d / n if n > 1e-8 * extent else np.array([0, 1, 0])) * explosion * extent
        for j, m in enumerate(pieces):
            name = f"part_{p:03d}_{j:02d}"
            assembled.add_geometry(m, node_name=name, geom_name=name)
            exploded.add_geometry(m, node_name=name, geom_name=name, transform=T)
    for scene, name in ((assembled, "assembled.glb"), (exploded, "exploded.glb")):
        tmp = out_dir / f".{name}"
        scene.export(tmp, file_type="glb")
        tmp.replace(out_dir / name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", required=True, type=Path, help="Input mesh (.glb, .obj, or .ply)")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--resolutions", default="512", help="Comma-separated dual-grid resolutions (e.g. 512 or 512,1024)")
    parser.add_argument("--ks", default=",".join(map(str, range(2, 17))), help="Comma-separated part counts K to cut")
    parser.add_argument("--export-ks", default="", help="res:K list for textured GLB export, e.g. 512:8")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="TENON VAE checkpoint directory")
    parser.add_argument("--step", type=int, default=100000, help="VAE checkpoint step")
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    args = parser.parse_args()

    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    geoms, V, F, center, scale = load_scene(args.mesh)
    centroids = V[F].mean(1)
    print(f"[mesh] {args.mesh.name}: {len(geoms)} geometries, {len(F):,} faces", flush=True)

    models = None
    for res in [int(r) for r in args.resolutions.split(",") if r.strip()]:
        out = args.out / f"res{res}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "info.json").is_file():
            print(f"[res{res}] done already", flush=True)
            continue
        t = time.time()
        n_vox = dual_grid(V, F, res, out / "grid.vxz")
        if models is None:
            models, _, _ = readout.build_vae_models(args.run, args.step, args.weights)
        models["decoder"].set_resolution(res)
        torch.cuda.reset_peak_memory_stats()
        vertices, intersected, coords, offsets = readout.read_dual_grid(out / "grid.vxz")
        emb = readout.infer_voxel_embeddings(models, vertices, intersected)
        peak = torch.cuda.max_memory_allocated() / 2**30
        del vertices, intersected
        torch.cuda.empty_cache()
        feature, stats = readout.project_to_faces((coords + offsets) / res - 0.5, emb, centroids, 3)
        del emb
        t_ward = time.time()
        from agglo_cluster_custom import hc_cut, ward_tree

        graph, pieces = readout.spatial_adjacency(welded_faces(V, F), centroids)
        children, distances = ward_tree(feature, graph, return_distance=True)
        cuts = {k: hc_cut(k, children, len(F)).astype(np.int32) for k in ks}
        export_obj_atomic(out / "mesh.obj", V, F)
        for k, lab in cuts.items():
            np.save(out / f"face_labels_k{k:02d}.npy", lab)
        np.save(out / "ward_merge_costs.npy", distances[-64:])
        (out / "grid.vxz").unlink()
        info = {
            "mesh": str(args.mesh),
            "resolution": res,
            "faces": int(len(F)),
            "voxels": n_vox,
            "pieces_after_weld": int(pieces),
            "peak_gpu_gb": round(peak, 2),
            "projection_distance_vox": {k: v * res for k, v in stats.items()},
            "seconds": round(time.time() - t, 1),
            "ward_seconds": round(time.time() - t_ward, 1),
            "normalize": {"center": center.tolist(), "scale": scale},
            "run": str(args.run),
            "step": args.step,
            "weights": args.weights,
            "geometry_face_counts": [int(len(g.faces)) for g in geoms],
        }
        (out / "info.json").write_text(json.dumps(info, indent=1) + "\n")
        print(
            f"[res{res}] {n_vox:,} voxels, peak {peak:.1f} GB, {pieces} pieces, "
            f"{info['seconds']}s (Ward {info['ward_seconds']}s)",
            flush=True,
        )

    for item in [x for x in args.export_ks.split(",") if x.strip()]:
        res, k = (int(x) for x in item.split(":"))
        lab = np.load(args.out / f"res{res}" / f"face_labels_k{k:02d}.npy")
        export_textured(
            geoms,
            [len(g.faces) for g in geoms],
            lab,
            args.out / f"res{res}" / f"textured_parts_k{k:02d}",
        )
        print(f"[export] res{res} K={k}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
