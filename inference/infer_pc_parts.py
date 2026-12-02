#!/usr/bin/env python3
"""Run one partial-point-cloud-conditioned part-flow example.

This is the point-cloud counterpart to ``example_parts.py`` for runs trained with
``PointCloudConditionedSLatShapePart`` and
``PointCloudConditionedSparseFlowMatchingCFGTrainer``.  It loads one partial point cloud,
applies exactly the dataset's Utonia preprocessing, samples the finetuned SLat flow, and decodes
the result with the run's part-aware VAE.

Important limitation: this run predicts 32-D SLat FEATURES; it does not generate the sparse
coordinate set.  Therefore the point cloud is the CONDITION only, while a saved full-shape
latent supplies the coordinate lattice on which noise is initialized.  For a dataset point cloud
at ``.../<sha>/<view>.npz``, the matching latent and GT part count are found automatically from
the run config.  For a copied/custom point cloud, pass ``--latent`` and ``--k`` explicitly.

The saved latent's FEATURES are never given to the denoiser.  They are used only to calculate
latent MSE and, unless ``--no_oracle`` is set, to render the decoder's oracle ceiling.

Examples (run from the repository root):

  python inference/example_pc_parts.py \
    --point_cloud datasets/partversexl/partial_pcd_cond/\
0204cf01cdda5110759a43e2dcbb6d6de15e86a9cd11c803b6c0380152b04881/000.npz

  python inference/example_pc_parts.py \
    --point_cloud /path/to/partial.npz \
    --latent /path/to/full_shape_latent.npz --k 6 --cluster tree

Outputs one directory containing the processed condition (NPZ, PLY, and projection PNG),
generated/oracle part-coloured OBJ files, a self-contained comparison GLB, and ``info.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Match training/inference environment setup before importing torch or Utonia.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import numpy as np
import torch
from PIL import Image


DEFAULT_RUN = REPO_ROOT / "checkpoints/shape_flow_pointcloud"
_HEX = frozenset("0123456789abcdef")


def _is_sha(value: str | None) -> bool:
    return bool(value and len(value) == 64 and set(value.lower()) <= _HEX)


def _load_run_spec(run_dir: Path):
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run has no config.json: {run_dir}")
    with config_path.open() as handle:
        config = json.load(handle)

    dataset = config.get("dataset", {})
    trainer = config.get("trainer", {})
    dataset_name = dataset.get("name", "")
    trainer_name = trainer.get("name", "")
    if "PointCloudConditioned" not in dataset_name or "PointCloudConditioned" not in trainer_name:
        raise ValueError(
            f"{run_dir} is not a partial-PCD run: dataset={dataset_name!r}, "
            f"trainer={trainer_name!r}"
        )
    if "condition_encoder" not in config.get("models", {}):
        raise ValueError(f"{run_dir} has no condition_encoder model")

    roots = config.get("data_dir", {})
    roots = json.loads(roots) if isinstance(roots, str) else roots
    if not isinstance(roots, dict) or not roots:
        raise ValueError(f"Invalid data_dir in {config_path}")
    return config, roots, dataset.get("args", {})


def _infer_sha(point_path: Path, latent_path: Path | None, explicit: str | None) -> str | None:
    if explicit is not None:
        explicit = explicit.lower()
        if not _is_sha(explicit):
            raise ValueError("--sha must be a complete 64-character lowercase hex SHA")
        return explicit
    candidates = [point_path.parent.name, point_path.stem]
    if latent_path is not None:
        candidates.append(latent_path.stem)
    return next((value.lower() for value in candidates if _is_sha(value)), None)


def _resolve_reference(
    point_path: Path,
    explicit_latent: Path | None,
    explicit_sha: str | None,
    roots: dict,
    part_labels: str,
):
    """Resolve the full-shape coordinate lattice and optional GT part count."""
    sha = _infer_sha(point_path, explicit_latent, explicit_sha)
    latent_path = explicit_latent
    root_name = None
    part_path = None

    if latent_path is None and sha is not None:
        for name, root in roots.items():
            candidate = Path(root.get("shape_latent", "")) / f"{sha}.npz"
            if candidate.is_file():
                latent_path = candidate
                root_name = name
                label_candidate = Path(root.get("base", "")) / part_labels / f"{sha}.npz"
                part_path = label_candidate if label_candidate.is_file() else None
                break
    elif latent_path is not None and sha is not None:
        for name, root in roots.items():
            label_candidate = Path(root.get("base", "")) / part_labels / f"{sha}.npz"
            if label_candidate.is_file():
                root_name = name
                part_path = label_candidate
                break

    if latent_path is None:
        raise ValueError(
            "Could not find the matching full-shape latent from the point-cloud path. "
            "Keep the dataset layout .../<sha>/<view>.npz, or pass --latent explicitly."
        )
    latent_path = latent_path.expanduser().resolve()
    if not latent_path.is_file():
        raise FileNotFoundError(f"Shape latent does not exist: {latent_path}")

    k = None
    if part_path is not None:
        with np.load(part_path) as data:
            if "part_id" not in data:
                raise KeyError(f"{part_path} has no part_id array")
            k = int(np.unique(data["part_id"]).size)
    return sha, root_name, latent_path, part_path, k


def _voxel_sample(
    coord: np.ndarray,
    grid_size: float,
    random_sample: bool,
    seed: int,
):
    """Match PointCloudConditionedMixin._voxel_sample with a reproducible RNG."""
    grid_coord = np.floor(coord / grid_size).astype(np.int64)
    grid_coord -= grid_coord.min(axis=0, keepdims=True)
    _, inverse, counts = np.unique(
        grid_coord, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.insert(counts, 0, 0)[:-1])
    if random_sample:
        rng = np.random.RandomState(seed)
        offsets = rng.randint(0, counts.max(), counts.size) % counts
    else:
        offsets = np.zeros_like(counts)
    selected = order[starts + offsets]
    return coord[selected], grid_coord[selected], selected


def load_point_cloud(
    path: Path,
    *,
    grid_size: float,
    random_sample: bool,
    use_rgb: bool,
    seed: int,
):
    """Load and preprocess the same NPZ representation used during training."""
    if path.suffix.lower() != ".npz":
        raise ValueError("--point_cloud must be a training-format .npz containing points_xyz")
    with np.load(path) as data:
        if "points_xyz" not in data:
            raise KeyError(f"{path} has no points_xyz array")
        xyz = np.asarray(data["points_xyz"], dtype=np.float32).copy()
        rgb = (
            np.asarray(data["points_rgb"], dtype=np.float32).copy()
            if "points_rgb" in data
            else None
        )

    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError(f"Invalid points_xyz shape in {path}: {xyz.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite points_xyz in {path}")
    if rgb is not None:
        if rgb.shape != xyz.shape or not np.isfinite(rgb).all():
            raise ValueError(f"Invalid points_rgb shape/values in {path}: {rgb.shape}")
        if rgb.size and rgb.max() > 1.0:
            rgb /= 255.0
        if rgb.size and (rgb.min() < 0.0 or rgb.max() > 1.0):
            raise ValueError(f"points_rgb outside [0, 1] in {path}")
    if use_rgb and rgb is None:
        raise KeyError(f"{path} has no points_rgb array but RGB conditioning is enabled")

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


def project_point_cloud(xyz: np.ndarray, tile_size: int = 512) -> Image.Image:
    """Create the same front/side/top condition montage used in trainer snapshots."""
    canvas = np.zeros((tile_size * 2, tile_size * 2, 3), dtype=np.uint8)
    projections = (
        ((0, 2), (0, 0), (64, 217, 255)),
        ((1, 2), (tile_size, 0), (255, 115, 191)),
        ((0, 1), (0, tile_size), (255, 217, 64)),
    )
    for axes, (x0, y0), color in projections:
        xy = np.clip(xyz[:, axes] + 0.5, 0.0, 1.0)
        u = (xy[:, 0] * (tile_size - 1)).astype(np.int64) + x0
        v = ((1.0 - xy[:, 1]) * (tile_size - 1)).astype(np.int64) + y0
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu = np.clip(u + du, 0, tile_size * 2 - 1)
            vv = np.clip(v + dv, 0, tile_size * 2 - 1)
            canvas[vv, uu] = color
    return Image.fromarray(canvas)


def save_point_cloud(path: Path, xyz: np.ndarray, rgb: np.ndarray, use_rgb: bool):
    """Write the actual voxel-sampled model condition as a viewable PLY."""
    import trimesh

    if use_rgb:
        colors = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    else:
        colors = np.tile(np.array([[64, 217, 255]], dtype=np.uint8), (len(xyz), 1))
    alpha = np.full((len(colors), 1), 255, dtype=np.uint8)
    trimesh.points.PointCloud(xyz, colors=np.concatenate([colors, alpha], axis=1)).export(path)


def decode_parts(dataset, latent, k: int, args, palette, label: str):
    from inference import infer_partflow as ipf

    print(f"[decode:{label}] clustering with {args.cluster} k={k} ...", flush=True)
    mesh, n_verts, mismatch, labels = ipf.decode_and_colour(dataset, latent, k, args, palette)
    if mesh is None:
        if mismatch == -1:
            raise RuntimeError(
                f"{label}: {n_verts:,} vertices exceeds --max_verts {args.max_verts:,}"
            )
        raise RuntimeError(f"{label}: {n_verts:,} embeddings vs {mismatch:,} vertices")
    order = np.argsort(-np.bincount(labels, minlength=labels.max() + 1))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return mesh, labels, rank


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--point_cloud", type=Path, required=True,
                        help="partial-PCD .npz containing points_xyz and optionally points_rgb")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN,
                        help=f"point-cloud flow run (default: {DEFAULT_RUN})")
    parser.add_argument("--step", type=int, default=None,
                        help="checkpoint step (default: latest complete checkpoint)")
    parser.add_argument("--latent", type=Path, default=None,
                        help="full-shape latent .npz supplying the sparse coordinate lattice; "
                             "inferred for dataset point clouds")
    parser.add_argument("--sha", default=None,
                        help="full asset SHA; normally inferred from .../<sha>/<view>.npz")
    parser.add_argument("--k", type=int, default=None,
                        help="number of output parts; defaults to the asset's GT part count")
    parser.add_argument("--part_labels", default="part_labels_new_512",
                        help="part-label directory under each configured dataset root, used only for k")
    parser.add_argument("--steps", type=int, default=50,
                        help="Euler steps for the SLat flow (default: 50)")
    parser.add_argument("--cfg", type=float, default=1.0,
                        help="classifier-free guidance strength (default: 1.0 = no guidance)")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for point sampling and SLat noise")
    parser.add_argument("--cluster", choices=("tree", "kmeans"), default="tree",
                        help="kmeans is fast; connectivity-constrained tree is the quality readout")
    parser.add_argument("--max_verts", type=int, default=800000, metavar="N",
                        help="abort before clustering above N decoded vertices; 0 disables the cap")
    parser.add_argument("--grid_size", type=float, default=None,
                        help="PCD voxel-sampling size; default: the run config value")
    rgb = parser.add_mutually_exclusive_group()
    rgb.add_argument("--use_rgb", dest="use_rgb", action="store_true",
                     help="include RGB in Utonia features")
    rgb.add_argument("--no_rgb", dest="use_rgb", action="store_false",
                     help="zero the RGB feature channels")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--random_grid_sample", dest="random_grid_sample", action="store_true",
                          help="randomly choose one point per occupied voxel")
    sampling.add_argument("--no_random_grid_sample", dest="random_grid_sample", action="store_false",
                          help="choose the first point in each occupied voxel")
    parser.set_defaults(use_rgb=None, random_grid_sample=None)
    parser.add_argument("--no_oracle", action="store_true",
                        help="skip decoding the true latent (latent MSE is still reported)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/pc_generalization",
                        help="parent output directory")
    parser.add_argument("--name", default=None,
                        help="output subdirectory name; default: <sha>_v<view>")
    return parser.parse_args()


def main():
    args = parse_args()
    args.run = args.run.expanduser().resolve()
    args.point_cloud = args.point_cloud.expanduser().resolve()
    if not args.point_cloud.is_file():
        raise FileNotFoundError(f"Point cloud does not exist: {args.point_cloud}")
    if args.latent is not None:
        args.latent = args.latent.expanduser().resolve()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.cfg < 0:
        raise ValueError("--cfg must be non-negative")
    if args.k is not None and args.k <= 0:
        raise ValueError("--k must be positive")
    if args.max_verts < 0:
        raise ValueError("--max_verts must be non-negative")

    run_config, roots, dataset_args = _load_run_spec(args.run)
    grid_size = float(
        args.grid_size
        if args.grid_size is not None
        else dataset_args.get("partial_pcd_grid_size", 0.01)
    )
    if grid_size <= 0:
        raise ValueError("--grid_size must be positive")
    use_rgb = (
        bool(args.use_rgb)
        if args.use_rgb is not None
        else bool(dataset_args.get("partial_pcd_use_rgb", False))
    )
    random_grid_sample = (
        bool(args.random_grid_sample)
        if args.random_grid_sample is not None
        else bool(dataset_args.get("partial_pcd_random_grid_sample", True))
    )

    sha, root_name, latent_path, part_path, gt_k = _resolve_reference(
        args.point_cloud, args.latent, args.sha, roots, args.part_labels
    )
    k = args.k if args.k is not None else gt_k
    if k is None:
        raise ValueError(
            "Could not infer the number of parts. Pass --k for a custom point cloud/latent pair."
        )

    cloud, source_rgb, raw_count = load_point_cloud(
        args.point_cloud,
        grid_size=grid_size,
        random_sample=random_grid_sample,
        use_rgb=use_rgb,
        seed=args.seed,
    )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "example_pc_parts.py requires a CUDA-visible GPU for Utonia, SLat sampling, "
            "and part-aware decoding"
        )
    sampled_count = len(cloud["coord"])
    tag = args.name or (
        f"{sha}_v{args.point_cloud.stem}" if sha is not None else args.point_cloud.stem
    )
    out_dir = args.out.expanduser().resolve() / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    cond_xyz = cloud["coord"].numpy()
    cond_rgb = cloud["feat"][:, 3:6].numpy()
    np.savez(
        out_dir / "partial_pcd_processed.npz",
        points_xyz=cond_xyz,
        points_rgb=cond_rgb,
        grid_coord=cloud["grid_coord"].numpy(),
    )
    save_point_cloud(out_dir / "partial_pcd.ply", cond_xyz, source_rgb, use_rgb)
    cond_image = project_point_cloud(cond_xyz)
    cond_image.save(out_dir / "partial_pcd.png")

    print(f"[input] {args.point_cloud}")
    print(
        f"[pcd] {raw_count:,} raw -> {sampled_count:,} voxel-sampled points "
        f"(grid={grid_size:g}, random={random_grid_sample}, rgb={use_rgb})"
    )
    print(f"[coords] {latent_path} (features withheld from denoiser)")

    # Delay TRELLIS imports until after argument parsing and cheap input validation. Several
    # custom kernels initialize a CUDA driver during import, which should not make --help or a
    # malformed input path require a visible GPU.
    from inference import infer_partflow as ipf
    from inference.example_parts import oracle_latent, write_obj
    from trellis2.trainers.vae.shape_vae_part import _part_id_to_rgb

    trainer, cfg, dataset = ipf.build(str(args.run), args.step)
    trainer.models["denoiser"].eval()
    trainer.models["condition_encoder"].eval()
    sampler = trainer.get_sampler()
    x0 = oracle_latent(str(latent_path), dataset)
    cloud_cuda = [{key: value.cuda() for key, value in cloud.items()}]

    amp = (
        torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
        if trainer.mix_precision_mode == "amp"
        else torch.autocast("cuda", enabled=False)
    )
    torch.manual_seed(args.seed)
    noise = x0.replace(torch.randn_like(x0.feats))
    with amp:
        condition = trainer.get_inference_cond(cond=cloud_cuda)
        generated = sampler.sample(
            trainer.models["denoiser"],
            noise=noise,
            **condition,
            steps=args.steps,
            guidance_strength=args.cfg,
            verbose=False,
        ).samples

    latent_mse = (generated.feats.float() - x0.feats.float()).pow(2).mean().item()
    print(
        f"[sample] checkpoint={trainer.step} cfg={args.cfg:g} steps={args.steps} "
        f"latent_mse={latent_mse:.6f} over {len(x0.feats):,} shared coordinates"
    )

    palette = _part_id_to_rgb(torch.arange(k))
    gen_mesh, gen_labels, gen_rank = decode_parts(
        dataset, generated, k, args, palette, "generated"
    )
    oracle_mesh = oracle_labels = oracle_rank = None
    if not args.no_oracle:
        oracle_mesh, oracle_labels, oracle_rank = decode_parts(
            dataset, x0, k, args, palette, "oracle"
        )

    write_obj(
        str(out_dir / "mesh_generated.obj"),
        gen_mesh.vertices.detach().cpu().numpy(),
        gen_mesh.faces.detach().cpu().numpy().astype(np.int64),
        gen_labels,
        gen_rank,
        palette,
    )
    if oracle_mesh is not None:
        write_obj(
            str(out_dir / "mesh_oracle.obj"),
            oracle_mesh.vertices.detach().cpu().numpy(),
            oracle_mesh.faces.detach().cpu().numpy().astype(np.int64),
            oracle_labels,
            oracle_rank,
            palette,
        )

    comparison = ([('oracle', oracle_mesh)] if oracle_mesh is not None else []) + [
        ("generated", gen_mesh)
    ]
    ipf.write_pair_glb(
        str(out_dir), 0, sha or tag, latent_mse, None, None, cond_image,
        stem="pair", meshes=comparison,
    )

    info = {
        "run": str(args.run),
        "checkpoint_step": int(trainer.step),
        "point_cloud": str(args.point_cloud),
        "shape_latent": str(latent_path),
        "sha": sha,
        "root": root_name,
        "part_labels": str(part_path) if part_path is not None else None,
        "k": int(k),
        "k_from_gt": args.k is None,
        "grid_size": grid_size,
        "random_grid_sample": random_grid_sample,
        "use_rgb": use_rgb,
        "raw_points": int(raw_count),
        "condition_points": int(sampled_count),
        "latent_coordinates": int(len(x0.feats)),
        "latent_mse": latent_mse,
        "cfg": args.cfg,
        "steps": args.steps,
        "seed": args.seed,
        "cluster": args.cluster,
        "generated_vertices": int(len(gen_mesh.vertices)),
        "oracle_vertices": int(len(oracle_mesh.vertices)) if oracle_mesh is not None else None,
        "coordinate_source": "saved full-shape latent; its features were withheld from denoiser",
        "run_dataset": run_config["dataset"]["name"],
        "run_trainer": run_config["trainer"]["name"],
    }
    with (out_dir / "info.json").open("w") as handle:
        json.dump(info, handle, indent=2)

    print(f"\n-> {out_dir}")
    print(f"   partial_pcd.ply / partial_pcd.png  {sampled_count:,} condition points")
    print(f"   mesh_generated.obj                 {len(gen_mesh.vertices):,} vertices")
    if oracle_mesh is not None:
        print(f"   mesh_oracle.obj                    {len(oracle_mesh.vertices):,} vertices")
    print("   pair.glb / info.json")


if __name__ == "__main__":
    main()
