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
import hashlib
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


def _rank_labels_by_area(labels: np.ndarray, face_areas: np.ndarray) -> np.ndarray:
    """Relabel parts contiguously 0..K-1 in descending surface-area order (idempotent)."""
    _, inv = np.unique(labels, return_inverse=True)
    k = int(inv.max()) + 1 if len(inv) else 0
    order = np.argsort(-np.bincount(inv, weights=face_areas, minlength=k), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(k)
    return rank[inv].astype(np.int32)


def export_textured(geoms, F_counts, labels: np.ndarray, out_dir: Path, explosion: float = 0.25) -> None:
    """Export assembled.glb and exploded.glb preserving original materials and label IDs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    allV = np.concatenate([g.vertices for g in geoms])
    center = 0.5 * (allV.min(0) + allV.max(0))
    extent = float(np.ptp(allV, 0).max())
    bounds = np.cumsum([0] + F_counts)
    assembled, exploded = trimesh.Scene(), trimesh.Scene()
    for p in np.unique(labels):
        pid = int(p)
        pieces = []
        for gi, g in enumerate(geoms):
            sel = np.flatnonzero(labels[bounds[gi] : bounds[gi + 1]] == pid)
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
            name = f"part_{pid:03d}_{j:02d}"
            assembled.add_geometry(m, node_name=name, geom_name=name)
            exploded.add_geometry(m, node_name=name, geom_name=name, transform=T)
    for scene, name in ((assembled, "assembled.glb"), (exploded, "exploded.glb")):
        tmp = out_dir / f".{name}"
        scene.export(tmp, file_type="glb")
        tmp.replace(out_dir / name)


def to_vae_frame(V: np.ndarray, input_frame: str) -> np.ndarray:
    """Rotate normalized mesh vertices into the VAE's canonical Z-up inference frame."""
    if input_frame == "canonical_zup":
        vin = V[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0], dtype=np.float32)
    elif input_frame == "canonical_zup_from_zdown":
        vin = V * np.array([1.0, -1.0, -1.0], dtype=np.float32)
    elif input_frame == "source":
        vin = V
    else:
        raise ValueError(f"Unsupported input_frame: {input_frame!r}")
    return np.ascontiguousarray(vin, dtype=np.float32)


def _mesh_fingerprint(
    mesh_path: Path,
    V: np.ndarray,
    F: np.ndarray,
    center: np.ndarray,
    scale: float,
    face_counts: list[int],
) -> str:
    """Compute a content SHA-256 fingerprint of the input mesh file and loaded geometry."""
    h = hashlib.sha256()
    with mesh_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    v_arr = np.ascontiguousarray(V, dtype=np.float32)
    f_arr = np.ascontiguousarray(F, dtype=np.int64)
    c_arr = np.ascontiguousarray(center, dtype=np.float64)
    h.update(
        json.dumps(
            {
                "v_shape": list(v_arr.shape),
                "f_shape": list(f_arr.shape),
                "scale": float(scale),
                "geometry_face_counts": [int(x) for x in face_counts],
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    h.update(c_arr.tobytes())
    h.update(v_arr.tobytes())
    h.update(f_arr.tobytes())
    return h.hexdigest()


def _cache_matches(
    info_path: Path,
    mesh: Path,
    mesh_fingerprint: str,
    n_faces: int,
    res: int,
    run: Path,
    step: int,
    weights: str,
    input_frame: str,
) -> bool:
    """Return True if an existing res*/info.json matches the current mesh content, frame, and checkpoint."""
    if not info_path.is_file():
        return False
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if (
        info.get("mesh_fingerprint") != mesh_fingerprint
        or info.get("resolution") != res
        or info.get("faces") != int(n_faces)
        or info.get("step") != step
        or info.get("weights") != weights
        or info.get("input_frame", "source") != input_frame
    ):
        return False
    try:
        same_mesh = Path(info["mesh"]).expanduser().resolve() == mesh.expanduser().resolve()
        same_run = Path(info["run"]).expanduser().resolve() == run.expanduser().resolve()
    except (KeyError, TypeError, OSError):
        return False
    return same_mesh and same_run


def _cut_from_cached_tree(out: Path, n_faces: int, missing_ks: list[int], face_areas: np.ndarray) -> bool:
    """Cut missing K values from cached ward_children.npy if present and valid."""
    tree_path = out / "ward_children.npy"
    if not tree_path.is_file():
        return False
    children = np.load(tree_path)
    if children.shape != (max(n_faces - 1, 0), 2):
        return False
    from agglo_cluster_custom import hc_cut

    for k in missing_ks:
        lab = _rank_labels_by_area(hc_cut(k, children, n_faces), face_areas)
        np.save(out / f"face_labels_k{k:02d}.npy", lab)
    return True


def _parse_export_ks(raw: str, resolutions: list[int]) -> list[tuple[int, int]]:
    items: list[tuple[int, int]] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            r_str, k_str = token.split(":", 1)
            items.append((int(r_str), int(k_str)))
        else:
            k_val = int(token)
            for res in resolutions:
                items.append((res, k_val))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", required=True, type=Path, help="Input mesh (.glb, .obj, or .ply)")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--resolutions", default="512", help="Comma-separated dual-grid resolutions (e.g. 512 or 512,1024)")
    parser.add_argument("--ks", default=",".join(map(str, range(2, 17))), help="Comma-separated part counts K to cut")
    parser.add_argument(
        "--export-ks",
        default="",
        help="Comma-separated res:K (e.g. 512:8) or bare K (e.g. 8) list for textured GLB export",
    )
    parser.add_argument(
        "--auto-k",
        action="store_true",
        help="Automatically select best K via Ward merge-cost gap + nested-shell rejection (saves best_k.json and exports best_k)",
    )
    parser.add_argument("--auto-k-min", type=int, default=3, help="Minimum candidate K for --auto-k (default: 3)")
    parser.add_argument("--auto-k-max", type=int, default=16, help="Maximum candidate K for --auto-k (default: 16)")
    parser.add_argument("--auto-k-top", type=int, default=3, help="Number of top candidate K values recorded in best_k.json (default: 3)")
    parser.add_argument("--auto-shell-vox", type=float, default=6.0, help="Nested-shell rejection threshold in 512-voxel units (default: 6.0)")
    parser.add_argument(
        "--input-frame",
        choices=("canonical_zup", "canonical_zup_from_zdown", "source"),
        default="canonical_zup",
        help=(
            "Coordinate transform applied for VAE inference (exported meshes/labels stay in the source frame): "
            "'canonical_zup' rotates standard Y-up GLBs to Z-up (default); "
            "'canonical_zup_from_zdown' flips -Z-up meshes to Z-up; "
            "'source' leaves coordinates unchanged."
        ),
    )
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="TENON VAE checkpoint directory")
    parser.add_argument("--step", type=int, default=100000, help="VAE checkpoint step")
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    parser.add_argument("--overwrite", action="store_true", help="Recompute even if cached outputs already exist")
    args = parser.parse_args()

    resolutions = [int(r) for r in args.resolutions.split(",") if r.strip()]
    ks = sorted({int(k) for k in args.ks.split(",") if k.strip()})
    if args.auto_k:
        if args.auto_k_min < 2 or args.auto_k_min > args.auto_k_max:
            raise ValueError("--auto-k-min must be >= 2 and <= --auto-k-max")
        ks = sorted(set(ks) | set(range(args.auto_k_min, args.auto_k_max + 1)))
    export_items = _parse_export_ks(args.export_ks, resolutions)
    if any(k < 1 for k in ks) or any(k < 1 for _, k in export_items):
        raise ValueError("All requested K values must be >= 1")

    geoms, V, F, center, scale = load_scene(args.mesh)
    face_counts = [int(len(g.faces)) for g in geoms]
    face_areas = np.concatenate([g.area_faces for g in geoms])
    mesh_fingerprint = _mesh_fingerprint(args.mesh, V, F, center, scale, face_counts)
    V_vae = to_vae_frame(V, args.input_frame)
    F = np.ascontiguousarray(F, dtype=np.int64)
    centroids_vae = V_vae[F].mean(1)
    print(
        f"[mesh] {args.mesh.name}: {len(geoms)} geometries, {len(F):,} faces "
        f"(input_frame={args.input_frame})",
        flush=True,
    )

    models = None
    for res in resolutions:
        out = args.out / f"res{res}"
        out.mkdir(parents=True, exist_ok=True)
        needed_ks = sorted(set(ks) | {k for r, k in export_items if r == res})
        info_path = out / "info.json"
        if not args.overwrite and _cache_matches(
            info_path, args.mesh, mesh_fingerprint, len(F), res, args.run, args.step, args.weights, args.input_frame
        ):
            missing_ks = [k for k in needed_ks if not (out / f"face_labels_k{k:02d}.npy").is_file()]
            if not missing_ks:
                print(f"[res{res}] done already (all requested K present)", flush=True)
                continue
            if _cut_from_cached_tree(out, len(F), missing_ks, face_areas):
                print(f"[res{res}] cut missing K from cached Ward tree: {missing_ks}", flush=True)
                continue
            print(f"[res{res}] missing K {missing_ks} (no cached ward_children.npy); recomputing...", flush=True)
        elif info_path.is_file():
            for stale in list(out.glob("face_labels_k*.npy")) + [out / "ward_children.npy"]:
                if stale.is_file():
                    stale.unlink()

        t = time.time()
        n_vox = dual_grid(V_vae, F, res, out / "grid.vxz")
        if models is None:
            models, _, _ = readout.build_vae_models(args.run, args.step, args.weights)
        models["decoder"].set_resolution(res)
        torch.cuda.reset_peak_memory_stats()
        vertices, intersected, coords, offsets = readout.read_dual_grid(out / "grid.vxz")
        emb = readout.infer_voxel_embeddings(models, vertices, intersected)
        peak = torch.cuda.max_memory_allocated() / 2**30
        del vertices, intersected
        torch.cuda.empty_cache()
        feature, stats = readout.project_to_faces((coords + offsets) / res - 0.5, emb, centroids_vae, 3)
        del emb
        t_ward = time.time()
        from agglo_cluster_custom import hc_cut, ward_tree

        graph, pieces = readout.spatial_adjacency(welded_faces(V_vae, F), centroids_vae)
        children, distances = ward_tree(feature, graph, return_distance=True)
        cuts = {k: _rank_labels_by_area(hc_cut(k, children, len(F)), face_areas) for k in needed_ks}
        export_obj_atomic(out / "mesh.obj", V, F)
        tree_dtype = np.int32 if 2 * len(F) < 2**31 else np.int64
        np.save(out / "ward_children.npy", children.astype(tree_dtype))
        for k, lab in cuts.items():
            np.save(out / f"face_labels_k{k:02d}.npy", lab)
        np.save(out / "ward_merge_costs.npy", distances[-64:])
        (out / "grid.vxz").unlink()
        info = {
            "mesh": str(args.mesh.expanduser().resolve()),
            "mesh_fingerprint": mesh_fingerprint,
            "resolution": res,
            "input_frame": args.input_frame,
            "faces": int(len(F)),
            "voxels": n_vox,
            "pieces_after_weld": int(pieces),
            "peak_gpu_gb": round(peak, 2),
            "projection_distance_vox": {k: v * res for k, v in stats.items()},
            "seconds": round(time.time() - t, 1),
            "ward_seconds": round(time.time() - t_ward, 1),
            "normalize": {"center": center.tolist(), "scale": scale},
            "run": str(args.run.expanduser().resolve()),
            "step": args.step,
            "weights": args.weights,
            "geometry_face_counts": face_counts,
        }
        info_path.write_text(json.dumps(info, indent=1) + "\n")
        print(
            f"[res{res}] {n_vox:,} voxels, peak {peak:.1f} GB, {pieces} pieces, "
            f"{info['seconds']}s (Ward {info['ward_seconds']}s)",
            flush=True,
        )

    if args.auto_k:
        from inference import select_parts_k

        for res in resolutions:
            out = args.out / f"res{res}"
            print(f"[auto-k] res{res}: selecting best K in [{args.auto_k_min}, {args.auto_k_max}]...", flush=True)
            auto_result = select_parts_k.select(
                out,
                k_min=args.auto_k_min,
                k_max=args.auto_k_max,
                shell_vox=args.auto_shell_vox,
                top=args.auto_k_top,
            )
            select_parts_k.print_summary(auto_result)
            pair = (res, auto_result["best_k"])
            if pair not in export_items:
                export_items.append(pair)

    for res, k in export_items:
        out = args.out / f"res{res}"
        if not _cache_matches(
            out / "info.json",
            args.mesh,
            mesh_fingerprint,
            len(F),
            res,
            args.run,
            args.step,
            args.weights,
            args.input_frame,
        ):
            raise ValueError(
                f"Cached labels under {out} do not match the current mesh, input frame, or checkpoint. "
                f"Include {res} in --resolutions to compute labels for res{res}."
            )
        label_path = out / f"face_labels_k{k:02d}.npy"
        if not label_path.is_file():
            _cut_from_cached_tree(out, len(F), [k], face_areas)
        if not label_path.is_file():
            raise FileNotFoundError(
                f"Missing {label_path}. Include {res} in --resolutions to compute labels for res{res}."
            )
        lab = np.load(label_path)
        if len(lab) != len(F):
            raise ValueError(f"Label count ({len(lab)}) in {label_path} does not match mesh faces ({len(F)})")
        export_textured(
            geoms,
            face_counts,
            lab,
            out / f"textured_parts_k{k:02d}",
        )
        print(f"[export] res{res} K={k}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
