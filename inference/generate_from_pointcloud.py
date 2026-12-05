#!/usr/bin/env python3
"""Generate a compositional 3D asset (separate parts) from a partial point cloud.

Runs TENON's point-cloud pipeline (Sec. 4.4 / Fig. 6):
  partial point cloud (.npz, .ply, or .npy in canonical object frame [-0.5, 0.5])
    -> Utonia point-cloud encoder + point-cloud SS flow (32^3 coords)
    -> Utonia point-cloud encoder + point-cloud co-latent shape flow (12 steps, cfg 7.5)
    -> co-latent VAE decoder (mesh + per-voxel part embeddings)
    -> narrow-band dual contouring remesh (512^3)
    -> 26-neighbor voxel Ward hierarchy (built ONCE)
    -> per-K cut + k=3 face vote + fragment removal
    -> exports assembled.glb, exploded.glb, and per-part PLYs for each requested K.

Supported point-cloud inputs:
  * .npz: training format (``points_xyz`` + optional ``points_rgb``), or ``points`` / ``xyz``
  * .ply: point cloud or mesh vertices (optional vertex colors)
  * .npy: float array of shape [N, 3] (xyz) or [N, 6] (xyz + rgb)

Example:
  python inference/generate_from_pointcloud.py \
      --point-cloud path/to/partial_scan.ply \
      --out outputs/demo_pointcloud \
      --ks 2,4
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


def load_any_point_cloud(
    path: Path,
    *,
    grid_size: float,
    random_sample: bool,
    use_rgb: bool,
    seed: int,
):
    """Load a partial point cloud (.npz, .ply, or .npy) into Utonia's exact voxel-sampled dict."""
    import numpy as np
    import torch
    from inference.infer_pc_parts import _voxel_sample, load_point_cloud

    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path) as data:
            if "points_xyz" in data:
                return load_point_cloud(
                    path,
                    grid_size=grid_size,
                    random_sample=random_sample,
                    use_rgb=use_rgb,
                    seed=seed,
                )
            xyz_key = next((k for k in ("points", "xyz", "coords") if k in data), None)
            if xyz_key is None:
                raise KeyError(
                    f"{path} must contain 'points_xyz' (or 'points'/'xyz'); found {list(data.keys())}"
                )
            xyz = np.asarray(data[xyz_key], dtype=np.float32).copy()
            rgb_key = next((k for k in ("points_rgb", "rgb", "colors") if k in data), None)
            rgb = np.asarray(data[rgb_key], dtype=np.float32).copy() if rgb_key is not None else None
    elif suffix == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] not in (3, 6):
            raise ValueError(f"{path}: expected shape [N, 3] or [N, 6], got {arr.shape}")
        xyz = arr[:, :3].copy()
        rgb = arr[:, 3:6].copy() if arr.shape[1] == 6 else None
    elif suffix == ".ply":
        import trimesh

        loaded = trimesh.load(path, process=False)
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.dump(concatenate=False) if hasattr(g, "vertices") and len(g.vertices)]
            if not geoms:
                raise ValueError(f"No points or vertices found in {path}")
            xyz = np.concatenate([np.asarray(g.vertices, dtype=np.float32) for g in geoms], axis=0)
            rgb = None
        else:
            xyz = np.asarray(loaded.vertices, dtype=np.float32).copy()
            colors = getattr(loaded, "colors", None)
            if colors is None and hasattr(loaded, "visual"):
                colors = getattr(loaded.visual, "vertex_colors", None)
            if colors is not None and len(colors) == len(xyz):
                rgb = np.asarray(colors, dtype=np.float32)[:, :3].copy()
            else:
                rgb = None
    else:
        raise ValueError(f"Unsupported point cloud format '{suffix}': use .npz, .ply, or .npy")

    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError(f"Invalid point coordinates shape in {path}: {xyz.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite coordinates in {path}")
    if rgb is not None:
        if rgb.shape != xyz.shape or not np.isfinite(rgb).all():
            raise ValueError(f"Invalid RGB shape/values in {path}: {rgb.shape}")
        if rgb.size and rgb.max() > 1.0:
            rgb /= 255.0
        rgb = np.clip(rgb, 0.0, 1.0)
    if use_rgb and rgb is None:
        raise ValueError(f"{path} has no RGB colors, but RGB conditioning is enabled in config")

    raw_count = len(xyz)
    xyz, grid_coord, selected = _voxel_sample(xyz, grid_size, random_sample, seed)
    sampled_rgb = rgb[selected] if rgb is not None else np.zeros_like(xyz)
    model_rgb = sampled_rgb if use_rgb else np.zeros_like(xyz)
    normal = np.zeros_like(xyz)
    cloud = {
        "coord": torch.from_numpy(np.ascontiguousarray(xyz)).float(),
        "grid_coord": torch.from_numpy(np.ascontiguousarray(grid_coord)).long(),
        "feat": torch.from_numpy(
            np.ascontiguousarray(np.concatenate([xyz, model_rgb, normal], axis=1))
        ).float(),
    }
    return cloud, sampled_rgb, raw_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--point-cloud", type=Path, required=True,
                        help="Partial point cloud (.npz, .ply, or .npy in canonical [-0.5, 0.5] frame)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--ks",
        default=None,
        help="Comma-separated part counts to extract (default: 3,4; optional with --auto-k)",
    )
    parser.add_argument(
        "--auto-k",
        action="store_true",
        help="Automatically select natural part count(s) via Ward merge-cost gap + nested-shell rejection (saves best_k.json)",
    )
    parser.add_argument("--auto-k-min", type=int, default=3, help="Minimum candidate K for --auto-k (default: 3)")
    parser.add_argument("--auto-k-max", type=int, default=16, help="Maximum candidate K for --auto-k (default: 16)")
    parser.add_argument("--auto-k-top", type=int, default=3, help="Number of top auto-selected K cuts to export (default: 3)")
    parser.add_argument("--auto-shell-vox", type=float, default=6.0, help="Nested-shell rejection threshold in 512-voxel units (default: 6.0)")
    parser.add_argument("--ss-run", type=Path, default=REPO_ROOT / "checkpoints/ss_flow_pointcloud")
    parser.add_argument("--ss-step", type=int, default=40000)
    parser.add_argument("--part-run", type=Path, default=REPO_ROOT / "checkpoints/shape_flow_pointcloud")
    parser.add_argument("--part-step", type=int, default=40000)
    parser.add_argument("--vae-run", type=Path, default=REPO_ROOT / "checkpoints/vae_512")
    parser.add_argument("--ema", default="0.9999", help="EMA suffix (default: 0.9999; pass '' for raw)")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--cfg", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ward-threads", type=int, default=4)
    parser.add_argument("--explosion", type=float, default=0.25)
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Skip fragment cleanup (raw 3-NN voxel-Ward vote; useful for thin paired shell skins)",
    )
    parser.add_argument(
        "--min-fragment-faces",
        type=int,
        default=None,
        help="Sliver-only cleanup threshold: keep disconnected components with >= N faces",
    )
    args = parser.parse_args()

    explicit_ks = (
        sorted({int(x) for x in args.ks.split(",") if x.strip()})
        if args.ks is not None
        else ([] if args.auto_k else [3, 4])
    )
    if args.auto_k:
        if args.auto_k_min < 2 or args.auto_k_min > args.auto_k_max:
            raise SystemExit("--auto-k-min must be >= 2 and <= --auto-k-max")
        cut_ks = sorted(set(explicit_ks) | set(range(args.auto_k_min, args.auto_k_max + 1)))
    else:
        cut_ks = explicit_ks
    if not cut_ks or min(cut_ks) < 1:
        raise SystemExit("--ks must contain positive integers")
    os.environ["TENON_VAE_RUN"] = str(args.vae_run.expanduser().resolve())
    ema = args.ema or None

    import numpy as np
    import torch
    import torch.nn.functional as F
    from inference import readout
    from inference.example_pc_parts import (
        _make_dataset,
        _read_config,
        predict_active_voxels,
        predict_part_latent,
    )
    from inference.generate_from_image import export_part_meshes, rank_labels_by_count
    from inference.infer_partflow import decode_keep_coords
    from inference.remesh import (
        export_obj_atomic,
        prepare_decoded_mesh_like_example,
        remesh_like_example,
    )

    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ss_run = args.ss_run.expanduser().resolve()
    part_run = args.part_run.expanduser().resolve()
    ss_cfg = _read_config(ss_run)
    part_cfg = _read_config(part_run)

    # Verify SS and shape-flow configs agree on point-cloud preprocessing
    ss_ds_args = ss_cfg.get("dataset", {}).get("args", {})
    part_ds_args = part_cfg.get("dataset", {}).get("args", {})
    for key in ("partial_pcd_grid_size", "partial_pcd_random_grid_sample", "partial_pcd_use_rgb"):
        if ss_ds_args.get(key) != part_ds_args.get(key):
            raise ValueError(
                f"SS and part-flow configs disagree on {key}: "
                f"{ss_ds_args.get(key)!r} vs {part_ds_args.get(key)!r}"
            )

    grid_size = float(part_ds_args.get("partial_pcd_grid_size", 0.01))
    random_sample = bool(part_ds_args.get("partial_pcd_random_grid_sample", True))
    use_rgb = bool(part_ds_args.get("partial_pcd_use_rgb", False))
    cloud, _sampled_rgb, raw_count = load_any_point_cloud(
        args.point_cloud.expanduser().resolve(),
        grid_size=grid_size,
        random_sample=random_sample,
        use_rgb=use_rgb,
        seed=args.seed,
    )
    target_resolution = int(part_cfg["models"]["denoiser"]["args"]["resolution"])
    print(
        f"[1/4] Loaded partial point cloud ({raw_count:,} raw -> {len(cloud['coord']):,} voxel-sampled points); "
        "generating sparse structure...",
        flush=True,
    )
    coords_np, _, _ = predict_active_voxels(
        cloud, ss_run, ss_cfg, args.ss_step, ema,
        steps=args.steps, cfg=args.cfg, seed=args.seed, target_resolution=target_resolution,
    )

    print(f"[2/4] Generating co-latent ({len(coords_np):,} voxels) & decoding...", flush=True)
    latent, _ = predict_part_latent(
        cloud, coords_np, part_run, part_cfg, args.part_step, ema,
        steps=args.steps, cfg=args.cfg, seed=args.seed,
    )
    decoder_holder = _make_dataset(part_cfg)
    decoder_holder._inference_vae_decoder_weights = "ema" if ema else "raw"
    with torch.inference_mode():
        meshes, part_embedding = decode_keep_coords(decoder_holder, latent)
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
    del decoder_holder, latent, meshes, part_embedding
    gc.collect()
    torch.cuda.empty_cache()

    print("[3/4] Remeshing geometry...", flush=True)
    v_prep, f_prep = prepare_decoded_mesh_like_example(raw_vertices, raw_faces)
    remesh_v, remesh_f = remesh_like_example(
        v_prep, f_prep, resolution=512, band=1.0, project=0.0, decimation_target=1_000_000
    )
    export_obj_atomic(out_dir / "mesh.obj", remesh_v, remesh_f)
    torch.cuda.empty_cache()

    print(f"[4/4] Building voxel Ward hierarchy & extracting K={cut_ks}...", flush=True)
    tree = readout.build_tree(remesh_v, remesh_f, raw_vertices, embedding, ward_threads=args.ward_threads)
    del embedding
    if tree.merge_costs is not None:
        np.save(out_dir / "ward_merge_costs.npy", tree.merge_costs)

    cut_labels: dict[int, np.ndarray] = {}
    for k in cut_ks:
        labels = rank_labels_by_count(
            readout.cut(
                tree,
                k,
                clean=not args.no_clean,
                min_fragment_faces=args.min_fragment_faces,
            )
        )
        np.save(out_dir / f"face_labels_k{k:02d}.npy", labels)
        cut_labels[k] = labels

    auto_result = None
    if args.auto_k:
        from inference import select_parts_k

        tri = remesh_v[remesh_f]
        centroids = tri.mean(axis=1)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        auto_result = select_parts_k.select_from_labels(
            centroids,
            area,
            tree.merge_costs,
            cut_labels,
            k_min=args.auto_k_min,
            k_max=args.auto_k_max,
            shell_vox=args.auto_shell_vox,
            top=args.auto_k_top,
            out_json=out_dir / "best_k.json",
        )
        select_parts_k.print_summary(auto_result)
        export_ks = sorted(set(explicit_ks) | set(auto_result["candidates"]))
    else:
        export_ks = explicit_ks

    produced = {}
    for k in export_ks:
        labels = cut_labels[k]
        export_part_meshes(remesh_v, remesh_f, labels, out_dir / f"k{k:02d}", explosion=args.explosion)
        produced[str(k)] = int(len(np.unique(labels)))
        print(f"  K={k}: exported {produced[str(k)]} parts -> {out_dir / f'k{k:02d}'}", flush=True)

    info = {
        "point_cloud": str(args.point_cloud),
        "n_input_points": int(raw_count),
        "n_voxel_sampled_points": int(len(cloud["coord"])),
        "n_sparse_voxels": int(len(coords_np)),
        "n_raw_vertices": int(len(raw_vertices)),
        "n_remesh_faces": int(len(remesh_f)),
        "clean": not args.no_clean,
        "min_fragment_faces": args.min_fragment_faces,
        "produced_parts": produced,
    }
    if auto_result is not None:
        info["auto_k"] = {
            "best_k": auto_result["best_k"],
            "candidates": auto_result["candidates"],
            "all_rejected": auto_result["all_rejected"],
        }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Outputs saved in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
