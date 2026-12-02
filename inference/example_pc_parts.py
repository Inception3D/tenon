#!/usr/bin/env python3
"""End-to-end partial-PCD -> active voxels -> mesh parts inference.

This is the generated-coordinate counterpart to ``infer_pc_parts.py``:

    infer_pc_parts.py      partial PCD + saved GT coordinates -> part SLat -> mesh
    example_pc_parts.py    partial PCD -> SSFlow coordinates -> part SLat -> mesh

The sparse-structure run has two learned modules.  The condition encoder turns the
partial point cloud into context tokens; the denoiser uses those tokens to generate
the dense sparse-structure latent.  Therefore active-voxel inference requires the
matching EMA checkpoint for *both* modules, not the condition encoder by itself.

The generated SS latent is decoded to a 64^3 occupancy grid and max-pooled to the
32^3 coordinate lattice expected by the part SLat flow.  No saved shape latent or GT
active-voxel set is read anywhere on the generation path.  When ``--k`` is omitted,
the GT part-label file is read only to obtain the number of output clusters, matching
``infer_pc_parts.py``.  Pass ``--no_parts`` to skip clustering and export only a
flat-grey decoded mesh; that mode does not read GT part labels or require ``--k``.

Example (run from the repository root):

  CUDA_VISIBLE_DEVICES=0 python inference/example_pc_parts.py \
    --point_cloud datasets/partversexl/partial_pcd_cond/\
0204cf01cdda5110759a43e2dcbb6d6de15e86a9cd11c803b6c0380152b04881/000.npz

For a custom point cloud with no dataset GT, either pass ``--k`` explicitly or use
``--no_parts`` for geometry-only inference.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Match the training/inference environment before importing torch or Utonia.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import numpy as np
import torch


DEFAULT_PART_RUN = REPO_ROOT / "checkpoints/shape_flow_pointcloud"
DEFAULT_SS_RUN = REPO_ROOT / "checkpoints/ss_flow_pointcloud"


def _read_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run has no config.json: {run_dir}")
    with path.open() as handle:
        config = json.load(handle)
    roots = config.get("data_dir", {})
    roots = json.loads(roots) if isinstance(roots, str) else roots
    config["data_dir"] = _absolute_roots(roots) if isinstance(roots, dict) else {}
    return config


def _repo_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _absolute_roots(roots: dict[str, Any]) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for name, root in roots.items():
        if not isinstance(root, dict):
            resolved[name] = root
            continue
        resolved[name] = {
            key: str(_repo_path(value)) if isinstance(value, str) else value
            for key, value in root.items()
        }
    return resolved


def _absolute_model_args(args: dict[str, Any]) -> dict[str, Any]:
    args = dict(args)
    if "checkpoint_path" in args:
        args["checkpoint_path"] = str(_repo_path(args["checkpoint_path"]))
    return args


def _absolute_dataset_args(args: dict[str, Any]) -> dict[str, Any]:
    args = dict(args)
    for key in ("only_instances", "ss_dec_path", "slat_dec_path"):
        if key in args and isinstance(args[key], str):
            args[key] = str(_repo_path(args[key]))
    return args


def _checkpoint_path(
    run_dir: Path,
    model_name: str,
    step: int | None,
    ema: str | None,
) -> tuple[Path, int]:
    ckpt_dir = run_dir / "ckpts"
    middle = f"_ema{ema}" if ema is not None else ""
    if step is not None:
        path = ckpt_dir / f"{model_name}{middle}_step{step:07d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
        return path, step

    pattern = re.compile(
        rf"^{re.escape(model_name + middle)}_step(?P<step>[0-9]{{7}})\.pt$"
    )
    candidates = []
    if ckpt_dir.is_dir():
        for path in ckpt_dir.iterdir():
            match = pattern.match(path.name)
            if match:
                candidates.append((int(match.group("step")), path))
    if not candidates:
        kind = f"EMA {ema}" if ema is not None else "raw"
        raise FileNotFoundError(f"No {kind} {model_name} checkpoints under {ckpt_dir}")
    resolved_step, path = max(candidates, key=lambda item: item[0])
    return path, resolved_step


def _resolve_common_step(run_dir: Path, step: int | None, ema: str | None) -> int:
    _, denoiser_step = _checkpoint_path(run_dir, "denoiser", step, ema)
    _, encoder_step = _checkpoint_path(run_dir, "condition_encoder", step, ema)
    if denoiser_step != encoder_step:
        raise RuntimeError(
            f"Denoiser step {denoiser_step} != condition-encoder step {encoder_step}"
        )
    return denoiser_step


def _load_models(
    run_dir: Path,
    config: dict[str, Any],
    step: int,
    ema: str | None,
) -> dict[str, torch.nn.Module]:
    from trellis2 import models

    loaded: dict[str, torch.nn.Module] = {}
    for name in ("denoiser", "condition_encoder"):
        spec = config.get("models", {}).get(name)
        if spec is None:
            raise ValueError(f"{run_dir} config has no {name!r} model")
        print(f"[load] constructing {name}: {spec['name']}", flush=True)
        model = getattr(models, spec["name"])(**_absolute_model_args(spec.get("args", {})))
        path, _ = _checkpoint_path(run_dir, name, step, ema)
        print(f"[load] {path}", flush=True)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        loaded[name] = model.cuda().eval()
    return loaded


class _LightweightSSDecoder:
    """Decode sparse-structure latents without instantiating the training dataset."""

    def __init__(self, args: dict[str, Any]):
        self.normalization = args.get("normalization")
        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization["mean"]).reshape(1, -1, 1, 1, 1)
            self.std = torch.tensor(self.normalization["std"]).reshape(1, -1, 1, 1, 1)
        else:
            self.mean = None
            self.std = None
        self.pretrained_ss_dec = args.get(
            "pretrained_ss_dec",
            "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16",
        )
        if self.pretrained_ss_dec == "microsoft/TRELLIS.2-4B/ckpts/ss_dec_conv3d_16l8_fp16":
            self.pretrained_ss_dec = "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
        self.ss_dec_path = args.get("ss_dec_path")
        self.ss_dec_ckpt = args.get("ss_dec_ckpt")
        self.ss_dec = None

    def _loading_ss_dec(self):
        if self.ss_dec is not None:
            return
        from trellis2 import models
        if self.ss_dec_path is not None:
            cfg = json.loads((Path(self.ss_dec_path) / "config.json").read_text())
            decoder = getattr(models, cfg["models"]["decoder"]["name"])(**cfg["models"]["decoder"]["args"])
            ckpt = Path(self.ss_dec_path) / "ckpts" / f"decoder_{self.ss_dec_ckpt}.pt"
            decoder.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_ss_dec)
        self.ss_dec = decoder.cuda().eval()

    @torch.no_grad()
    def decode_latent(self, z, batch_size=4):
        self._loading_ss_dec()
        if self.normalization is not None:
            z = z * self.std.to(z.device) + self.mean.to(z.device)
        ss = [self.ss_dec(z[i:i + batch_size]) for i in range(0, z.shape[0], batch_size)]
        out = torch.cat(ss, dim=0)
        del self.ss_dec
        self.ss_dec = None
        return out


class _LightweightPartDecoder:
    """Decode part-aware shape co-latents without instantiating the training dataset."""

    def __init__(self, args: dict[str, Any]):
        self.normalization = args.get("normalization")
        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization["mean"]).reshape(1, -1)
            self.std = torch.tensor(self.normalization["std"]).reshape(1, -1)
        else:
            self.mean = None
            self.std = None
        self.slat_dec = None
        self.pretrained_slat_dec = args.get(
            "pretrained_slat_dec",
            "microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16",
        )
        self.slat_dec_path = os.environ.get("TENON_VAE_RUN") or args.get("slat_dec_path")
        self.slat_dec_ckpt = args.get("slat_dec_ckpt")
        self._inference_vae_decoder_weights = "ema"

    def _loading_slat_dec(self):
        if self.slat_dec is not None:
            return
        from trellis2 import models
        if self.slat_dec_path is not None:
            cfg = json.loads((Path(self.slat_dec_path) / "config.json").read_text())
            decoder = getattr(models, cfg["models"]["decoder"]["name"])(**cfg["models"]["decoder"]["args"])
            ckpt = Path(self.slat_dec_path) / "ckpts" / f"decoder_{self.slat_dec_ckpt}.pt"
            decoder.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_slat_dec)
        self.slat_dec = decoder.cuda().eval()


def _make_dataset(config: dict[str, Any]):
    spec = config["dataset"]
    name = str(spec.get("name", ""))
    args = _absolute_dataset_args(spec.get("args", {}))
    if "SparseStructureLatent" in name:
        return _LightweightSSDecoder(args)
    if "SLatShape" in name:
        return _LightweightPartDecoder(args)
    from trellis2 import datasets
    return getattr(datasets, name)(json.dumps(config["data_dir"]), **args)


def _amp_context(config: dict[str, Any]):
    args = config.get("trainer", {}).get("args", {})
    if args.get("mix_precision_mode") != "amp":
        return nullcontext()
    dtype_name = str(args.get("mix_precision_dtype", "float16"))
    dtype = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }.get(dtype_name)
    if dtype is None:
        raise ValueError(f"Unsupported AMP dtype in run config: {dtype_name}")
    return torch.autocast(device_type="cuda", dtype=dtype)


def _cloud_to_cuda(cloud: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.cuda(non_blocking=True) for key, value in cloud.items()}


@torch.no_grad()
def predict_active_voxels(
    cloud: dict[str, torch.Tensor],
    run_dir: Path,
    config: dict[str, Any],
    step: int,
    ema: str | None,
    *,
    steps: int,
    cfg: float,
    seed: int,
    target_resolution: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Sample and decode SSFlow, returning batchless 32^3 coordinates and its latent."""
    from trellis2.pipelines.samplers import FlowEulerGuidanceIntervalSampler

    model_dict = _load_models(run_dir, config, step, ema)
    denoiser = model_dict["denoiser"]
    encoder = model_dict["condition_encoder"]
    if "SparseStructureFlowModel" not in denoiser.__class__.__name__:
        raise ValueError(
            f"SS run denoiser must be SparseStructureFlowModel, got {type(denoiser).__name__}"
        )

    cloud_cuda = _cloud_to_cuda(cloud)
    torch.manual_seed(seed)
    noise = torch.randn(
        1,
        int(denoiser.in_channels),
        int(denoiser.resolution),
        int(denoiser.resolution),
        int(denoiser.resolution),
        device="cuda",
    )
    sampler = FlowEulerGuidanceIntervalSampler(
        float(config.get("trainer", {}).get("args", {}).get("sigma_min", 1e-5))
    )
    with _amp_context(config):
        context = encoder([cloud_cuda])[0].unsqueeze(0)
        generated = sampler.sample(
            denoiser,
            noise=noise,
            cond=context,
            neg_cond=context * 0.0,
            steps=steps,
            guidance_strength=cfg,
            guidance_rescale=0.7,
            guidance_interval=(0.6, 1.0),
            rescale_t=5.0,
            verbose=True,
            tqdm_desc="Sampling PCD-conditioned sparse structure",
        ).samples

    # Keep the compact 16^3 latent on CPU before loading the occupancy decoder.
    latent_cpu = generated.detach().float().cpu().numpy()[0]
    del noise, context, cloud_cuda, encoder, denoiser, model_dict
    gc.collect()
    torch.cuda.empty_cache()

    dataset = _make_dataset(config)
    with _amp_context(config):
        decoded = dataset.decode_latent(generated).gt(0)
    decoded_resolution = int(decoded.shape[-1])
    if decoded.shape[-3:] != (decoded_resolution,) * 3:
        raise RuntimeError(f"SS decoder returned non-cubic occupancy: {tuple(decoded.shape)}")
    if decoded_resolution != target_resolution:
        if decoded_resolution < target_resolution or decoded_resolution % target_resolution:
            raise ValueError(
                f"Cannot map decoded resolution {decoded_resolution} to part-flow resolution "
                f"{target_resolution}"
            )
        ratio = decoded_resolution // target_resolution
        decoded = torch.nn.functional.max_pool3d(
            decoded.float(), kernel_size=ratio, stride=ratio
        ).gt(0.5)
    coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()
    if coords.shape[0] == 0:
        raise RuntimeError("SSFlow predicted an empty active-voxel set")
    if coords[:, 0].unique().tolist() != [0]:
        raise RuntimeError("Expected exactly one generated sparse-structure sample")
    coords_np = coords[:, 1:].cpu().numpy().astype(np.int32, copy=False)

    paths = {
        name: str(_checkpoint_path(run_dir, name, step, ema)[0])
        for name in ("condition_encoder", "denoiser")
    }
    del dataset, generated, decoded, coords
    gc.collect()
    torch.cuda.empty_cache()
    return coords_np, latent_cpu, paths


@torch.no_grad()
def predict_part_latent(
    cloud: dict[str, torch.Tensor],
    coords_np: np.ndarray,
    run_dir: Path,
    config: dict[str, Any],
    step: int,
    ema: str | None,
    *,
    steps: int,
    cfg: float,
    seed: int,
):
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines.samplers import FlowEulerGuidanceIntervalSampler

    model_dict = _load_models(run_dir, config, step, ema)
    denoiser = model_dict["denoiser"]
    encoder = model_dict["condition_encoder"]
    if not any(cls.__name__ == "SLatFlowModel" for cls in type(denoiser).__mro__):
        raise ValueError(f"Invalid part-flow denoiser: {type(denoiser).__name__}")

    batch = np.zeros((len(coords_np), 1), dtype=np.int32)
    coords = torch.from_numpy(np.concatenate([batch, coords_np], axis=1)).cuda()
    cloud_cuda = _cloud_to_cuda(cloud)
    torch.manual_seed(seed)
    noise = SparseTensor(
        feats=torch.randn(len(coords_np), int(denoiser.in_channels), device="cuda"),
        coords=coords,
    )
    sampler = FlowEulerGuidanceIntervalSampler(
        float(config.get("trainer", {}).get("args", {}).get("sigma_min", 1e-5))
    )
    with _amp_context(config):
        context = encoder([cloud_cuda])
        generated = sampler.sample(
            denoiser,
            noise=noise,
            cond=context,
            neg_cond=[tokens[:1] * 0.0 for tokens in context],
            steps=steps,
            guidance_strength=cfg,
            guidance_rescale=0.5,
            guidance_interval=(0.6, 1.0),
            rescale_t=3.0,
            verbose=True,
            tqdm_desc="Sampling part SLat on predicted coordinates",
        ).samples
    paths = {
        name: str(_checkpoint_path(run_dir, name, step, ema)[0])
        for name in ("condition_encoder", "denoiser")
    }
    del cloud_cuda, context, noise, coords, encoder, denoiser, model_dict
    gc.collect()
    torch.cuda.empty_cache()
    return generated, paths


def _resolve_asset_metadata(
    point_path: Path,
    explicit_sha: str | None,
    roots: dict[str, Any],
    part_labels: str,
    read_part_count: bool = True,
) -> tuple[str | None, str | None, Path | None, int | None]:
    from inference.infer_pc_parts import _infer_sha

    sha = _infer_sha(point_path, None, explicit_sha)
    if sha is None:
        return None, None, None, None
    if not read_part_count:
        return sha, None, None, None
    for root_name, root in roots.items():
        label_path = Path(root.get("base", "")) / part_labels / f"{sha}.npz"
        if label_path.is_file():
            with np.load(label_path) as data:
                if "part_id" not in data:
                    raise KeyError(f"{label_path} has no part_id array")
                k = int(np.unique(data["part_id"]).size)
            return sha, root_name, label_path, k
    return sha, None, None, None


def _save_active_voxels(
    out_dir: Path,
    coords: np.ndarray,
    latent: np.ndarray,
    resolution: int,
) -> None:
    from inference.infer_pc_parts import project_point_cloud, save_point_cloud

    np.savez_compressed(
        out_dir / "active_voxels_predicted.npz",
        coords=coords,
        resolution=np.int32(resolution),
    )
    np.savez_compressed(out_dir / "ss_latent_predicted.npz", z=latent.astype(np.float16))
    centers = (coords.astype(np.float32) + 0.5) / resolution - 0.5
    rgb = coords.astype(np.float32) / max(resolution - 1, 1)
    save_point_cloud(out_dir / "active_voxels_predicted.ply", centers, rgb, True)
    project_point_cloud(centers).save(out_dir / "active_voxels_predicted.png")


def write_pcd_mesh_overlay(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: np.ndarray,
    points: np.ndarray,
    point_radius: float,
) -> None:
    """Export mesh and visible PCD as two coincident, selectable GLB nodes.

    glTF point primitives have viewer-dependent point sizes and are often nearly
    invisible in Blender.  Represent every observed point by a tiny octahedron
    instead: 8,192 points add only 49,152 vertices and remain easy to see while
    preserving their exact centers.  No transform is applied to either node.
    """
    import trimesh

    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    colors = np.asarray(vertex_colors, dtype=np.float32)
    points = np.asarray(points, dtype=np.float32)
    if colors.shape != vertices.shape:
        raise ValueError(
            f"Overlay vertex colors {colors.shape} do not match vertices {vertices.shape}"
        )
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"Invalid overlay point cloud: {points.shape}")
    if point_radius <= 0:
        raise ValueError("Overlay point radius must be positive")

    mesh_rgba = np.concatenate(
        [np.clip(colors, 0, 1) * 255, np.full((len(vertices), 1), 255)], axis=1
    ).astype(np.uint8)
    mesh_geometry = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=mesh_rgba,
        process=False,
    )
    # An explicit white material makes Blender bind COLOR_0; doubleSided avoids
    # duplicating millions of faces merely to handle inconsistent decoder winding.
    mesh_geometry.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[255, 255, 255, 255],
        doubleSided=True,
        metallicFactor=0.0,
        roughnessFactor=0.8,
    )

    directions = point_radius * np.asarray(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float32,
    )
    point_vertices = (points[:, None, :] + directions[None, :, :]).reshape(-1, 3)
    base_faces = np.asarray(
        [
            [4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0],
            [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3],
        ],
        dtype=np.int64,
    )
    offsets = (np.arange(len(points), dtype=np.int64) * len(directions))[:, None, None]
    point_faces = (base_faces[None, :, :] + offsets).reshape(-1, 3)
    point_rgba = np.tile(np.asarray([[255, 45, 45, 255]], dtype=np.uint8), (len(point_vertices), 1))
    point_geometry = trimesh.Trimesh(
        vertices=point_vertices,
        faces=point_faces,
        vertex_colors=point_rgba,
        process=False,
    )
    point_geometry.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[255, 255, 255, 255],
        doubleSided=True,
        metallicFactor=0.0,
        roughnessFactor=0.6,
    )

    scene = trimesh.Scene()
    scene.add_geometry(mesh_geometry, node_name="generated_mesh")
    scene.add_geometry(point_geometry, node_name="partial_point_cloud_red")
    payload = scene.export(file_type="glb")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", suffix=".glb", prefix=f".{path.stem}.", dir=path.parent, delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--point_cloud",
        type=Path,
        required=True,
        help="training-format partial-PCD .npz containing points_xyz and optionally points_rgb",
    )
    parser.add_argument(
        "--run", "--part_run", dest="part_run", type=Path, default=DEFAULT_PART_RUN,
        help=f"PCD-conditioned part SLat flow run (default: {DEFAULT_PART_RUN})",
    )
    parser.add_argument(
        "--step", "--part_step", dest="part_step", type=int, default=None,
        help="part-flow step (default: latest checkpoint shared by both models)",
    )
    parser.add_argument(
        "--part_ema", default=None,
        help="part-flow EMA rate, e.g. 0.9999 (default: raw weights, like infer_pc_parts.py)",
    )
    parser.add_argument(
        "--ss_run", type=Path, default=DEFAULT_SS_RUN,
        help=f"PCD-conditioned sparse-structure flow run (default: {DEFAULT_SS_RUN})",
    )
    parser.add_argument(
        "--ss_step", type=int, default=2000,
        help="sparse-structure checkpoint step (default: 2000)",
    )
    parser.add_argument(
        "--ss_ema", default="0.9999",
        help="sparse-structure EMA rate (default: 0.9999)",
    )
    parser.add_argument(
        "--ss_raw", action="store_true",
        help="use raw sparse-structure weights instead of --ss_ema",
    )
    parser.add_argument("--sha", default=None, help="asset SHA; normally inferred from the path")
    parser.add_argument(
        "--k", type=int, default=None,
        help="output part count; defaults to GT count for a recognized dataset asset",
    )
    parser.add_argument(
        "--part_labels", default="part_labels_new_512",
        help="GT part-label directory used only to infer k",
    )
    parser.add_argument(
        "--no_parts", action="store_true",
        help="geometry only: decode a flat-grey mesh without clustering or reading GT "
        "part labels; --k and --max_verts are unused",
    )
    parser.add_argument(
        "--ss_steps", type=int, default=12,
        help="SSFlow Euler steps (default: shipped example_parts.py value, 12)",
    )
    parser.add_argument(
        "--ss_cfg", type=float, default=7.5,
        help="SSFlow CFG strength (default: shipped example_parts.py value, 7.5)",
    )
    parser.add_argument(
        "--steps", type=int, default=12,
        help="part-flow Euler steps (default: shipped example_parts.py value, 12)",
    )
    parser.add_argument(
        "--cfg", type=float, default=7.5,
        help="part-flow CFG strength (default: shipped example_parts.py value, 7.5)",
    )
    parser.add_argument("--seed", type=int, default=0, help="sampling and PCD voxelization seed")
    parser.add_argument(
        "--max_verts", type=int, default=0, metavar="N",
        help="abort tree clustering above N decoded vertices (default: 0, no cap)",
    )
    parser.add_argument(
        "--grid_size", type=float, default=None,
        help="PCD voxel-sampling size; default: part-flow run config value",
    )
    rgb = parser.add_mutually_exclusive_group()
    rgb.add_argument("--use_rgb", dest="use_rgb", action="store_true")
    rgb.add_argument("--no_rgb", dest="use_rgb", action="store_false")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--random_grid_sample", dest="random_grid_sample", action="store_true"
    )
    sampling.add_argument(
        "--no_random_grid_sample", dest="random_grid_sample", action="store_false"
    )
    parser.set_defaults(use_rgb=None, random_grid_sample=None, cluster="tree")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results/pc_generalization_e2e",
        help="parent output directory",
    )
    parser.add_argument("--name", default=None, help="output subdirectory name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.point_cloud = args.point_cloud.expanduser().resolve()
    args.part_run = args.part_run.expanduser().resolve()
    args.ss_run = args.ss_run.expanduser().resolve()
    if not args.point_cloud.is_file():
        raise FileNotFoundError(f"Point cloud does not exist: {args.point_cloud}")
    if not torch.cuda.is_available():
        raise RuntimeError("example_pc_parts.py requires a CUDA-visible GPU")
    for name, value in (("--ss_steps", args.ss_steps), ("--steps", args.steps)):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    for name, value in (("--ss_cfg", args.ss_cfg), ("--cfg", args.cfg)):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if not args.no_parts and args.k is not None and args.k <= 0:
        raise ValueError("--k must be positive")
    if not args.no_parts and args.max_verts < 0:
        raise ValueError("--max_verts must be non-negative")

    ss_config = _read_config(args.ss_run)
    part_config = _read_config(args.part_run)
    if ss_config["dataset"]["name"] != "PointCloudConditionedSparseStructureLatent":
        raise ValueError(f"Not a PCD sparse-structure run: {args.ss_run}")
    if part_config["dataset"]["name"] != "PointCloudConditionedSLatShapePart":
        raise ValueError(f"Not a PCD part-SLat run: {args.part_run}")

    ss_ema = None if args.ss_raw else args.ss_ema
    ss_step = _resolve_common_step(args.ss_run, args.ss_step, ss_ema)
    part_step = _resolve_common_step(args.part_run, args.part_step, args.part_ema)
    part_dataset_args = part_config["dataset"].get("args", {})
    ss_dataset_args = ss_config["dataset"].get("args", {})

    # Both stages must consume the exact same PCD representation.  Refuse silently
    # incompatible run configs rather than conditioning each stage on different points.
    keys = (
        "partial_pcd_grid_size",
        "partial_pcd_random_grid_sample",
        "partial_pcd_use_rgb",
    )
    for key in keys:
        if ss_dataset_args.get(key) != part_dataset_args.get(key):
            raise ValueError(
                f"SS and part-flow configs disagree on {key}: "
                f"{ss_dataset_args.get(key)!r} vs {part_dataset_args.get(key)!r}"
            )

    from inference import infer_partflow as ipf
    from inference.example_parts import decode_flat, write_obj
    from inference.infer_pc_parts import (
        decode_parts,
        load_point_cloud,
        project_point_cloud,
        save_point_cloud,
    )
    from trellis2.trainers.vae.shape_vae_part import _part_id_to_rgb

    grid_size = float(
        args.grid_size
        if args.grid_size is not None
        else part_dataset_args.get("partial_pcd_grid_size", 0.01)
    )
    use_rgb = (
        bool(args.use_rgb)
        if args.use_rgb is not None
        else bool(part_dataset_args.get("partial_pcd_use_rgb", False))
    )
    random_grid_sample = (
        bool(args.random_grid_sample)
        if args.random_grid_sample is not None
        else bool(part_dataset_args.get("partial_pcd_random_grid_sample", True))
    )
    cloud, source_rgb, raw_count = load_point_cloud(
        args.point_cloud,
        grid_size=grid_size,
        random_sample=random_grid_sample,
        use_rgb=use_rgb,
        seed=args.seed,
    )
    sha, root_name, part_path, gt_k = _resolve_asset_metadata(
        args.point_cloud,
        args.sha,
        part_config["data_dir"],
        args.part_labels,
        read_part_count=not args.no_parts,
    )
    if args.no_parts:
        k = None
    else:
        k = args.k if args.k is not None else gt_k
    if not args.no_parts and k is None:
        raise ValueError("Could not infer the part count; pass --k for this point cloud")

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
        f"[pcd] {raw_count:,} raw -> {len(cond_xyz):,} voxel-sampled points "
        f"(grid={grid_size:g}, random={random_grid_sample}, rgb={use_rgb})"
    )
    print(
        f"[ss] step={ss_step} ema={ss_ema} steps={args.ss_steps} cfg={args.ss_cfg:g} "
        "sampler=FlowEulerGuidanceIntervalSampler "
        "rescale=0.7 interval=[0.6,1.0] rescale_t=5.0"
    )

    target_resolution = int(part_config["models"]["denoiser"]["args"]["resolution"])
    coords_np, ss_latent, ss_paths = predict_active_voxels(
        cloud,
        args.ss_run,
        ss_config,
        ss_step,
        ss_ema,
        steps=args.ss_steps,
        cfg=args.ss_cfg,
        seed=args.seed,
        target_resolution=target_resolution,
    )
    _save_active_voxels(out_dir, coords_np, ss_latent, target_resolution)
    print(f"[coords] predicted {len(coords_np):,} active voxels @ {target_resolution}^3")

    print(
        f"[part] step={part_step} ema={args.part_ema} steps={args.steps} cfg={args.cfg:g} "
        "sampler=FlowEulerGuidanceIntervalSampler "
        "rescale=0.5 interval=[0.6,1.0] rescale_t=3.0"
    )
    generated, part_paths = predict_part_latent(
        cloud,
        coords_np,
        args.part_run,
        part_config,
        part_step,
        args.part_ema,
        steps=args.steps,
        cfg=args.cfg,
        seed=args.seed,
    )
    part_dataset = _make_dataset(part_config)
    if args.no_parts:
        print("[decode:generated-e2e] decoding geometry (clustering SKIPPED, --no_parts) ...")
        gen_mesh, gen_labels, gen_rank = decode_flat(part_dataset, generated)
        palette = torch.full((1, 3), 0.72)
    else:
        palette = _part_id_to_rgb(torch.arange(k))
        gen_mesh, gen_labels, gen_rank = decode_parts(
            part_dataset, generated, k, args, palette, "generated-e2e"
        )
    gen_vertices_np = gen_mesh.vertices.detach().cpu().numpy()
    gen_faces_np = gen_mesh.faces.detach().cpu().numpy().astype(np.int64)
    gen_colors = getattr(gen_mesh, "vertex_attrs", None)
    gen_colors_np = (
        gen_colors.detach().cpu().numpy()
        if gen_colors is not None
        else np.full_like(gen_vertices_np, 0.72)
    )
    write_obj(
        str(out_dir / "mesh_generated.obj"),
        gen_vertices_np,
        gen_faces_np,
        gen_labels,
        gen_rank,
        palette,
    )
    ipf.write_pair_glb(
        str(out_dir),
        0,
        sha or tag,
        float("nan"),
        None,
        None,
        cond_image,
        stem="pair",
        meshes=[("generated_e2e", gen_mesh)],
    )
    overlay_point_radius = max(0.0025, grid_size * 0.35)
    write_pcd_mesh_overlay(
        out_dir / "mesh_with_partial_pcd.glb",
        gen_vertices_np,
        gen_faces_np,
        gen_colors_np,
        cond_xyz,
        overlay_point_radius,
    )

    info = {
        "point_cloud": str(args.point_cloud),
        "sha": sha,
        "root": root_name,
        "part_labels": str(part_path) if part_path is not None else None,
        "k": int(k) if k is not None else None,
        "k_from_gt": not args.no_parts and args.k is None,
        "grid_size": grid_size,
        "random_grid_sample": random_grid_sample,
        "use_rgb": use_rgb,
        "raw_points": int(raw_count),
        "condition_points": int(len(cond_xyz)),
        "coordinate_source": "PCD-conditioned SSFlow prediction; no saved GT coordinates loaded",
        "active_voxel_resolution": target_resolution,
        "predicted_active_voxels": int(len(coords_np)),
        "ss_run": str(args.ss_run),
        "ss_step": ss_step,
        "ss_ema": ss_ema,
        "ss_steps": args.ss_steps,
        "ss_cfg": args.ss_cfg,
        "ss_sampler": "FlowEulerGuidanceIntervalSampler",
        "ss_sampler_extra": {
            "guidance_rescale": 0.7,
            "guidance_interval": [0.6, 1.0],
            "rescale_t": 5.0,
        },
        "ss_checkpoints": ss_paths,
        "part_run": str(args.part_run),
        "part_step": part_step,
        "part_ema": args.part_ema,
        "part_steps": args.steps,
        "part_cfg": args.cfg,
        "part_sampler": "FlowEulerGuidanceIntervalSampler",
        "part_sampler_extra": {
            "guidance_rescale": 0.5,
            "guidance_interval": [0.6, 1.0],
            "rescale_t": 3.0,
        },
        "part_checkpoints": part_paths,
        "seed": args.seed,
        "parts_enabled": not args.no_parts,
        "cluster": None if args.no_parts else args.cluster,
        "spatial_overlay": "mesh_with_partial_pcd.glb",
        "overlay_point_radius": overlay_point_radius,
        "generated_vertices": int(len(gen_mesh.vertices)),
    }
    with (out_dir / "info.json").open("w") as handle:
        json.dump(info, handle, indent=2)

    print(f"\n-> {out_dir}")
    print(f"   active_voxels_predicted.npz/.ply/.png  {len(coords_np):,} voxels")
    mode = "flat-grey geometry; no clustering" if args.no_parts else "clustered parts"
    print(
        f"   mesh_generated.obj/.mtl               {len(gen_mesh.vertices):,} vertices "
        f"({mode})"
    )
    print("   mesh_with_partial_pcd.glb              coincident 3D overlay (PCD red)")
    print("   pair.glb / ss_latent_predicted.npz / info.json")


if __name__ == "__main__":
    main()
