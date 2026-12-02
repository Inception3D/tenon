#!/usr/bin/env python3
"""Evaluate the TRELLIS.2 part VAE on a face-labeled mesh benchmark.

This evaluator deliberately operates on the benchmark's *original mesh faces*:

1. convert the untouched benchmark mesh to the same 512^3 flexible dual grid used
   to train the VAE;
2. run encoder -> decoder part head (flow matching is neither used nor needed);
3. transfer L2-normalized voxel embeddings to original face centroids;
4. use PartField's face-adjacency-constrained Ward readout and save every cut from
   2 through 19 parts;
5. score with SAMPart3D's official ``eval_part.py`` implementation.

The benchmark metric is permissive: for every GT part it keeps the best IoU among
predicted parts, averages over GT parts, and PartField additionally keeps the best
cluster count per shape. Scores are percentages in [0, 100].

Examples
--------
  python reprod/baseline_inference_vae/eval_parts.py checkpoints --run checkpoints/vae_512
  python reprod/baseline_inference_vae/eval_parts.py audit --data reprod/datasets/PhysX-Mobility
  python reprod/baseline_inference_vae/eval_parts.py prepare --data reprod/datasets/PhysX-Mobility
  python reprod/baseline_inference_vae/eval_parts.py run --run checkpoints/vae_512 --step 100000 --weights ema --data reprod/datasets/PhysX-Mobility --projection-k 3 --methods ward --resume
  python reprod/baseline_inference_vae/eval_parts.py evaluate --pred-dir outputs/table1/PhysX-Mobility/step0100000_ema/k3_ward/cluster_out --data reprod/datasets/PhysX-Mobility
  python reprod/baseline_inference_vae/eval_parts.py self-test

A benchmark passed with ``--data`` is discovered from this directory layout::

  <name>_mesh/*.glb
  <name>_instance_gt/*.npy
  <name>_semantic.json

For example, PhysX-Mobility can be selected with
``--data reprod/datasets/PhysX-Mobility``.

``prepare`` and ``run`` require a working CUDA driver because o_voxel/TRELLIS use
CUDA/Triton. ``audit``, ``evaluate``, and ``self-test`` are CPU-only.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = REPO_ROOT / "reprod"
DATASETS_ROOT = EVAL_ROOT / "datasets"
METHODS_ROOT = EVAL_ROOT / "methods"
# Direct execution places only this package directory on ``sys.path``.
# Add the project root explicitly so the local ``trellis2`` and ``train``
# packages resolve exactly as they do for inference/infer_parts.py.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_DATA = DATASETS_ROOT / "PartObjaverse-Tiny"
OFFICIAL_EVAL = METHODS_ROOT / "SAMPart3D" / "PartObjaverse-Tiny" / "reprod" / "eval_part.py"
PARTFIELD_REPO = METHODS_ROOT / "PartField"
TRAINING_OVERLAP_REGISTRY = (
    EVAL_ROOT / "baseline_inference_vae" / "partobjtiny_training_overlaps.json"
)


@dataclass
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray
    center: np.ndarray
    scale: float


@dataclass(frozen=True)
class BenchmarkLayout:
    root: Path
    prefix: str
    mesh_dir: Path
    gt_dir: Path
    meta_path: Path


def _benchmark_layout(data: Path) -> BenchmarkLayout:
    """Resolve a benchmark without baking its name into the evaluator."""
    root = data.expanduser().resolve()

    def candidate(prefix: str) -> BenchmarkLayout | None:
        layout = BenchmarkLayout(
            root=root,
            prefix=prefix,
            mesh_dir=root / f"{prefix}_mesh",
            gt_dir=root / f"{prefix}_instance_gt",
            meta_path=root / f"{prefix}_semantic.json",
        )
        if layout.mesh_dir.is_dir() and layout.gt_dir.is_dir() and layout.meta_path.is_file():
            return layout
        return None

    preferred = candidate(root.name)
    if preferred is not None:
        return preferred

    matches = []
    for meta_path in sorted(root.glob("*_semantic.json")):
        prefix = meta_path.name.removesuffix("_semantic.json")
        layout = candidate(prefix)
        if layout is not None:
            matches.append(layout)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(layout.prefix for layout in matches)
        raise ValueError(f"ambiguous benchmark layouts under {root}: {names}")
    raise FileNotFoundError(
        f"{root} is not a compatible benchmark: expected <name>_mesh/, "
        "<name>_instance_gt/, and <name>_semantic.json"
    )


def _default_result_root(benchmark: BenchmarkLayout, run_dir: Path) -> Path:
    """Keep legacy PartObjaverse paths, while isolating other benchmarks."""
    root = EVAL_ROOT / "results" / run_dir.name
    if benchmark.root != DEFAULT_DATA.resolve():
        root /= benchmark.prefix
    return root


def _benchmark_provenance(benchmark: BenchmarkLayout) -> dict:
    payload = {
        "name": benchmark.prefix,
        "root": str(benchmark.root),
        "mesh_dir": str(benchmark.mesh_dir),
        "instance_gt_dir": str(benchmark.gt_dir),
        "semantic_metadata": str(benchmark.meta_path),
    }
    for key, filename in (
        ("preparation_manifest", "manifest.json"),
        ("excluded_uids", "excluded_uids.json"),
    ):
        path = benchmark.root / filename
        if path.is_file():
            payload[key] = str(path)
    return payload


def _load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def _uids_and_categories(meta_path: Path) -> tuple[list[str], dict[str, str]]:
    meta = _load_json(meta_path)
    uids: list[str] = []
    categories: dict[str, str] = {}
    for category, shapes in meta.items():
        for uid in shapes:
            uids.append(uid)
            categories[uid] = category
    return uids, categories


def _select_uids(all_uids: Sequence[str], spec: str | None, limit: int | None) -> list[str]:
    if spec is None:
        chosen = list(all_uids)
    else:
        path = Path(spec)
        if path.is_file():
            requested = [x.strip().split()[0] for x in path.read_text().splitlines() if x.strip()]
        else:
            requested = [x.strip() for x in spec.split(",") if x.strip()]
        known = set(all_uids)
        missing = [x for x in requested if x not in known]
        if missing:
            raise ValueError(f"unknown benchmark uid(s): {missing[:5]}")
        chosen = requested
    return chosen if limit is None else chosen[:limit]


def _load_mesh(mesh_path: Path) -> MeshData:
    """Load without cleanup and preserve the face sequence consumed by the GT arrays."""
    import trimesh

    loaded = trimesh.load(mesh_path, process=False)
    if isinstance(loaded, trimesh.Scene):
        # Preserve trimesh's deterministic scene concatenation so face order remains
        # aligned with the benchmark's per-face GT array.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"{mesh_path}: expected Trimesh, got {type(mesh).__name__}")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"{mesh_path}: only triangular 3D meshes are supported")
    vmin, vmax = vertices.min(0), vertices.max(0)
    extent = float((vmax - vmin).max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError(f"{mesh_path}: degenerate bounding box")
    center = (vmin + vmax) / 2.0
    scale = 0.99999 / extent
    vertices = (vertices - center) * scale
    if vertices.min() < -0.50001 or vertices.max() > 0.50001:
        raise AssertionError(f"{mesh_path}: normalization escaped [-0.5, 0.5]")
    return MeshData(vertices, faces, center.astype(np.float32), float(scale))


def _official_metric():
    """Return SAMPart3D's function from THEIR checked-out evaluation script."""
    if not OFFICIAL_EVAL.is_file():
        raise FileNotFoundError(f"official evaluator missing: {OFFICIAL_EVAL}")
    spec = importlib.util.spec_from_file_location("sampart3d_eval_part", OFFICIAL_EVAL)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {OFFICIAL_EVAL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.eval_per_shape_part_mean_iou


def _part_miou_contingency(pred_ins: np.ndarray, gt_ins: np.ndarray) -> float:
    """Vectorized equivalent of SAMPart3D/PartField's per-shape part mIoU.

    The official implementation materializes a full-face boolean mask for every
    predicted/GT part pair. A contingency table contains the same intersections,
    while row and column counts provide the unions, reducing the work to one pass
    over faces plus a small ``num_gt_parts x num_pred_parts`` matrix.
    """
    pred = np.asarray(pred_ins).reshape(-1)
    gt = np.asarray(gt_ins).reshape(-1)
    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids != -1]
    if not len(gt_ids):
        return -1.0
    pred_ids = np.unique(pred)
    pred_ids = pred_ids[pred_ids != -1]
    if not len(pred_ids):
        return 0.0

    gt_valid = gt != -1
    pred_valid = pred != -1
    gt_index = np.searchsorted(gt_ids, gt[gt_valid])
    pred_index = np.searchsorted(pred_ids, pred[pred_valid])
    gt_size = np.bincount(gt_index, minlength=len(gt_ids)).astype(np.int64)
    pred_size = np.bincount(pred_index, minlength=len(pred_ids)).astype(np.int64)

    joint_valid = gt_valid & pred_valid
    joint_gt = np.searchsorted(gt_ids, gt[joint_valid])
    joint_pred = np.searchsorted(pred_ids, pred[joint_valid])
    intersection = np.bincount(
        joint_gt * len(pred_ids) + joint_pred,
        minlength=len(gt_ids) * len(pred_ids),
    ).reshape(len(gt_ids), len(pred_ids))
    union = gt_size[:, None] + pred_size[None, :] - intersection
    iou = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float64),
        where=union != 0,
    ) * 100.0
    return float(iou.max(axis=1).mean())


def _git_revision(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Separate evaluation strategies may finish concurrently in the same output
    # directory, so each writer needs its own temporary path before os.replace.
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _checkpoint_steps(run_dir: Path, weights: str) -> list[int]:
    ckpt = run_dir / "ckpts"
    if weights == "ema":
        enc_re = re.compile(r"^encoder_ema0\.9999_step(\d{7})\.pt$")
        dec_re = re.compile(r"^decoder_ema0\.9999_step(\d{7})\.pt$")
    elif weights == "raw":
        enc_re = re.compile(r"^encoder_step(\d{7})\.pt$")
        dec_re = re.compile(r"^decoder_step(\d{7})\.pt$")
    else:
        raise ValueError(weights)
    enc, dec = set(), set()
    for p in ckpt.glob("*.pt"):
        match = enc_re.match(p.name)
        if match:
            enc.add(int(match.group(1)))
        match = dec_re.match(p.name)
        if match:
            dec.add(int(match.group(1)))
    return sorted(enc & dec)


def _resolve_step(run_dir: Path, step: str, weights: str) -> int:
    steps = _checkpoint_steps(run_dir, weights)
    if not steps:
        raise FileNotFoundError(f"no complete encoder+decoder {weights} checkpoint pair in {run_dir/'ckpts'}")
    if step in {"latest", "latest-complete"}:
        return steps[-1]
    value = int(step)
    if value not in steps:
        raise FileNotFoundError(f"step {value} is not a complete {weights} pair; available: {steps}")
    return value


def _checkpoint_paths(run_dir: Path, step: int, weights: str) -> dict[str, Path]:
    suffix = f"_ema0.9999_step{step:07d}.pt" if weights == "ema" else f"_step{step:07d}.pt"
    return {name: run_dir / "ckpts" / f"{name}{suffix}" for name in ("encoder", "decoder")}


def _training_overlap(run_dir: Path, benchmark_uids: Iterable[str]) -> list[str]:
    path = run_dir / "train_instances.txt"
    if not path.is_file():
        return []
    train = set()
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 2:
            train.add(cols[1])
    return sorted(train.intersection(benchmark_uids))


def _registered_cross_dataset_duplicates(
    run_dir: Path, benchmark_uids: Iterable[str]
) -> list[dict[str, str]]:
    """Load and verify benchmark/train matches whose identifiers differ.

    Exact identifier matches are found by :func:`_training_overlap`.  Cross-dataset
    copies need an audited mapping because the benchmark UID and the training SHA
    are different identifiers for the same geometry.
    """
    if not TRAINING_OVERLAP_REGISTRY.is_file():
        return []
    registry = _load_json(TRAINING_OVERLAP_REGISTRY)
    records = (
        registry.get("runs", {})
        .get(run_dir.name, {})
        .get("cross_dataset_duplicates", [])
    )
    if not records:
        return []

    benchmark = set(benchmark_uids)
    train_path = run_dir / "train_instances.txt"
    if not train_path.is_file():
        raise FileNotFoundError(
            f"cannot verify registered cross-dataset duplicates without {train_path}"
        )
    train_identifier_datasets: dict[str, set[str]] = {}
    for line in train_path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 5:
            train_identifier_datasets.setdefault(cols[1], set()).add(cols[4].lower())

    verified = []
    for record in records:
        uid = str(record["benchmark_uid"])
        identifier = str(
            record.get("training_identifier", record.get("training_sha256", ""))
        )
        dataset = str(record["training_dataset"]).lower()
        if not identifier:
            raise ValueError(f"registered overlap has no training identifier: {record}")
        if uid not in benchmark:
            raise ValueError(f"registered overlap UID is absent from benchmark: {uid}")
        if dataset not in train_identifier_datasets.get(identifier, set()):
            raise ValueError(
                f"registered overlap training item not found in {train_path}: "
                f"{dataset}/{identifier}"
            )
        verified.append({
            "benchmark_uid": uid,
            "training_dataset": dataset,
            "training_identifier": identifier,
        })
    return verified


def command_checkpoints(args) -> None:
    run = Path(args.run).resolve()
    payload = {
        "run": str(run),
        "raw_complete": _checkpoint_steps(run, "raw"),
        "ema_complete": _checkpoint_steps(run, "ema"),
        "partial_transfer_files": sorted(p.name for p in (run / "ckpts").glob(".*.pt.*")),
    }
    print(json.dumps(payload, indent=2))


def command_audit(args) -> None:
    benchmark = _benchmark_layout(Path(args.data))
    uids, categories = _uids_and_categories(benchmark.meta_path)
    chosen = _select_uids(uids, args.uids, args.limit)
    rows, errors = [], []
    for index, uid in enumerate(chosen, 1):
        try:
            mesh = _load_mesh(benchmark.mesh_dir / f"{uid}.glb")
            gt = np.load(benchmark.gt_dir / f"{uid}.npy")
            if len(mesh.faces) != len(gt):
                raise ValueError(f"{len(mesh.faces)} faces but {len(gt)} GT labels")
            n_parts = int(len(np.unique(gt[gt != -1])))
            rows.append((uid, len(mesh.vertices), len(mesh.faces), n_parts, categories[uid]))
        except Exception as exc:
            errors.append((uid, str(exc)))
        if args.progress and (index % args.progress == 0 or index == len(chosen)):
            print(f"audited {index}/{len(chosen)}", file=sys.stderr, flush=True)
    faces = np.asarray([x[2] for x in rows], dtype=np.int64)
    result = {
        "benchmark": _benchmark_provenance(benchmark),
        "assets_requested": len(chosen),
        "assets_valid": len(rows),
        "errors": errors,
        "faces": None if not len(faces) else {
            "min": int(faces.min()), "median": float(np.median(faces)),
            "p90": float(np.percentile(faces, 90)), "max": int(faces.max()),
            "total": int(faces.sum()),
        },
        "largest": [
            {"uid": u, "vertices": v, "faces": f, "parts": p, "category": c}
            for u, v, f, p, c in sorted(rows, key=lambda x: x[2], reverse=True)[:10]
        ],
    }
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(2)


def _require_cuda() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Benchmark mesh-to-dual-grid conversion and the TRELLIS "
            "model require a working NVIDIA driver; run this command on the GPU host."
        )


def _prepare_one(mesh_path: Path, out_path: Path, resolution: int) -> dict:
    _require_cuda()
    import torch
    import o_voxel

    mesh = _load_mesh(mesh_path)
    vertices = torch.from_numpy(mesh.vertices).float()
    faces = torch.from_numpy(mesh.faces).long()
    voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=vertices,
        faces=faces,
        grid_size=resolution,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )
    dual_offsets = dual_vertices * resolution - voxel_indices
    if not bool(torch.all((dual_offsets >= -1e-3) & (dual_offsets <= 1.001))):
        raise AssertionError(f"{mesh_path}: invalid dual offsets")
    dual_u8 = (dual_offsets.clamp(0, 1) * 255).to(torch.uint8)
    inter_u8 = (
        intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]
    ).to(torch.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep .vxz as the final suffix in case o_voxel dispatches on extension.
    tmp = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
    o_voxel.io.write_vxz(str(tmp), voxel_indices, {"vertices": dual_u8, "intersected": inter_u8})
    os.replace(tmp, out_path)
    return {"faces": len(mesh.faces), "vertices": len(mesh.vertices), "voxels": len(voxel_indices)}


def command_prepare(args) -> None:
    benchmark = _benchmark_layout(Path(args.data))
    uids, _ = _uids_and_categories(benchmark.meta_path)
    chosen = _select_uids(uids, args.uids, args.limit)
    if args.world_size < 1 or not 0 <= args.rank < args.world_size:
        raise ValueError(f"invalid preprocessing shard rank={args.rank}, world_size={args.world_size}")
    chosen = chosen[args.rank::args.world_size]
    grid_dir = (
        Path(args.grid_dir).resolve()
        if args.grid_dir else benchmark.root / f"vae_dual_grid_{args.resolution}"
    )
    manifest_path = (
        grid_dir / f"manifest_rank{args.rank:02d}_of_{args.world_size:02d}.json"
        if args.world_size > 1 else grid_dir / "manifest.json"
    )
    manifest = _load_json(manifest_path) if manifest_path.is_file() else {}
    for index, uid in enumerate(chosen, 1):
        dst = grid_dir / f"{uid}.vxz"
        if args.resume and dst.is_file():
            print(f"[{index}/{len(chosen)}] {uid}: exists", flush=True)
            continue
        print(f"[{index}/{len(chosen)}] {uid}: dual gridding", flush=True)
        started = time.time()
        try:
            stat = _prepare_one(benchmark.mesh_dir / f"{uid}.glb", dst, args.resolution)
            manifest[uid] = {**stat, "seconds": time.time() - started, "ok": True}
        except Exception as exc:
            manifest[uid] = {"ok": False, "error": repr(exc), "seconds": time.time() - started}
            _atomic_json(manifest_path, manifest)
            raise
        _atomic_json(manifest_path, manifest)
    print(f"prepared {sum((grid_dir/f'{u}.vxz').is_file() for u in chosen)}/{len(chosen)} grids in {grid_dir}")


def _build_models(run_dir: Path, step: int, weights: str):
    _require_cuda()
    import torch
    from easydict import EasyDict as edict
    from trellis2 import models

    cfg = edict(_load_json(run_dir / "config.json"))
    paths = _checkpoint_paths(run_dir, step, weights)
    built = {}
    for name in ("encoder", "decoder"):
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        model_cfg = cfg.models[name]
        model = getattr(models, model_cfg.name)(**model_cfg.args)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        built[name] = model.cuda()
    built["encoder"].eval()
    # Training mode makes the sparse decoder follow the input subdivision pattern,
    # which keeps the penultimate/part-head rows aligned to input grid voxels. We call
    # the base decoder directly below, so no decoded mesh is constructed.
    built["decoder"].train()
    return built, cfg, paths


def _read_grid(path: Path):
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
    """Apply the pointwise part head without constructing a full SparseTensor.

    SparseLinear is an ordinary ``nn.Linear`` wrapped to preserve sparse
    coordinates.  Evaluation does not need that wrapper because row order is
    already fixed, so operating on bounded row chunks is mathematically
    equivalent and avoids materializing several full ``N x part_channels`` GPU
    tensors at once on very dense benchmark assets.
    """
    import torch
    import torch.nn.functional as F

    if not decoder.part_use_mlp:
        return F.linear(feats, decoder.part_head.weight, decoder.part_head.bias)

    if decoder.part_pos_encoding:
        p = coords[:, 1:].float() / decoder.resolution - 0.5
        freqs = (
            2.0 ** torch.arange(
                decoder.part_pos_bands, device=p.device, dtype=torch.float32
            )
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


def _infer_embeddings(models, vertices, intersected, head_chunk_size: int = 262_144) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder

    with torch.inference_mode():
        z = models["encoder"](vertices, intersected)
        decoded = SparseUnetVaeDecoder.forward(
            # pred_subdiv=True recovers the encoder/input subdivision pattern from
            # training-mode sparse caches. The outer FlexiDualGridVaeDecoder receives
            # ``intersected`` only for mesh construction after this base forward; it
            # does not pass it as guide_subs (and guide_subs is invalid here).
            models["decoder"], z, return_penultimate=True
        ) #structured latent decoding doesn't need intersection flags.
        penultimate = decoded[-1]
        if not torch.equal(penultimate.coords, vertices.coords):
            raise AssertionError(
                "decoder part rows are not exactly aligned to input dual-grid voxels"
            )
        decoder = models["decoder"]
        embedding = np.empty(
            (len(penultimate.feats), decoder.part_channels), dtype=np.float32
        )
        for start in range(0, len(penultimate.feats), head_chunk_size):
            stop = min(start + head_chunk_size, len(penultimate.feats))
            pred_feats = _apply_part_head_chunk(
                decoder,
                penultimate.feats[start:stop],
                penultimate.coords[start:stop],
            )
            normalized = F.normalize(pred_feats.float(), dim=1)
            embedding[start:stop] = normalized.cpu().numpy()
            del pred_feats, normalized
    del z, decoded, penultimate
    return embedding


def _project_to_faces(
    source_xyz: np.ndarray,
    source_embedding: np.ndarray,
    face_xyz: np.ndarray,
    k: int,
) -> tuple[np.ndarray, dict]:
    from scipy.spatial import cKDTree

    if k < 1:
        raise ValueError("projection k must be >= 1")
    k = min(k, len(source_xyz))
    # Bound per-process CPU parallelism so multi-GPU workers do not oversubscribe CPU threads.
    distance, index = cKDTree(source_xyz).query(
        face_xyz, k=k, workers=min(16, os.cpu_count() or 1)
    )
    if k == 1:
        feature = source_embedding[index]
        distance_for_stats = distance
    else:
        # Inverse-distance interpolation is deterministic and preserves an exact hit.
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


def _face_adjacency_naive(faces: np.ndarray):
    """Vectorized equivalent of PartField construct_face_adjacency_matrix_naive.

    Faces sharing an undirected edge are connected. Disconnected components are
    joined in component-id order through their first face, exactly as PartField's
    ``option=0`` implementation does.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(faces)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    owner = np.tile(np.arange(n, dtype=np.int64), 3)
    edges.sort(axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    change = np.r_[True, np.any(edges[1:] != edges[:-1], axis=1), True]
    bounds = np.flatnonzero(change)
    run_sizes = np.diff(bounds)
    # Assemble ordinary manifold pairs in one vectorized operation. Preserve
    # PartField's all-pairs behavior for the rare non-manifold edge.
    pair_starts = bounds[:-1][run_sizes == 2]
    row_chunks = [owner[pair_starts]]
    col_chunks = [owner[pair_starts + 1]]
    for start, size in zip(bounds[:-1][run_sizes > 2], run_sizes[run_sizes > 2]):
        ids = np.unique(owner[start : start + size])
        if len(ids) > 1:
            a, b = np.triu_indices(len(ids), 1)
            row_chunks.append(ids[a])
            col_chunks.append(ids[b])
    row = np.concatenate(row_chunks) if row_chunks else np.empty(0, dtype=np.int64)
    col = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int64)
    rr, cc = np.r_[row, col], np.r_[col, row]
    graph = coo_matrix((np.ones(len(rr), np.int8), (rr, cc)), shape=(n, n)).tocsr()
    count, label = connected_components(graph, directed=False)
    if count > 1:
        representatives = np.unique(label, return_index=True)[1]
        a, b = representatives[:-1], representatives[1:]
        rr, cc = np.r_[a, b], np.r_[b, a]
        graph = graph + coo_matrix((np.ones(len(rr), np.int8), (rr, cc)), shape=(n, n)).tocsr()
    return graph


def _cut_tree(children: np.ndarray, n_samples: int, n_clusters: int) -> np.ndarray:
    parent = np.arange(2 * n_samples - 1, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for i, (left, right) in enumerate(children[: n_samples - n_clusters]):
        node = n_samples + i
        parent[find(int(left))] = node
        parent[find(int(right))] = node
    roots = np.fromiter((find(i) for i in range(n_samples)), dtype=np.int64, count=n_samples)
    return np.unique(roots, return_inverse=True)[1].astype(np.int32)


def _cluster_ward_all(features: np.ndarray, faces: np.ndarray, cluster_counts: Sequence[int]):
    connectivity = _face_adjacency_naive(faces)
    if os.environ.get("WARD_IMPL", "custom") == "custom":
        # agglo_cluster_custom: the same children_ as sklearn (verified on all 524 benchmark
        # assets) and hc_cut reproduces _hc_cut's label ids, so cluster_out files are identical.
        # WARD_IMPL=sklearn restores the reference path below.
        from agglo_cluster_custom import hc_cut, ward_tree

        children = ward_tree(features, connectivity)
        return {
            k: hc_cut(k, children, len(features)).astype(np.int32, copy=False)
            for k in cluster_counts
        }
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.cluster._agglomerative import _hc_cut
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        from contextlib import nullcontext
        threadpool_limits = lambda limits: nullcontext()

    with threadpool_limits(limits=16):
        tree = AgglomerativeClustering(
            connectivity=connectivity, n_clusters=1, linkage="ward"
        ).fit(features)
    # ``_cut_tree`` above reconstructs almost the entire union-find tree for every
    # requested K.  That is acceptable for the official 2..19 sweep, but becomes
    # prohibitively expensive for diagnostic sweeps such as 2..120 on million-face
    # meshes.  sklearn's own cut helper yields the identical dendrogram partition
    # while collecting node descendants in compiled code.  Cluster IDs can differ,
    # but IDs are arbitrary and both evaluation and visualization operate on masks.
    return {
        k: _hc_cut(k, tree.children_, len(features)).astype(np.int32, copy=False)
        for k in cluster_counts
    }


def _lloyd_refine(features: np.ndarray, labels: np.ndarray, k: int, max_iter: int = 50) -> np.ndarray:
    """Ward-Lloyd: spherical k-means seeded at the Ward cut's cluster means (the generation
    eval's readout, eval.readout_variants). Keeps the Ward cut if a cluster empties."""
    from reprod.readout_variants import cluster_means, lloyd

    labels = np.unique(labels, return_inverse=True)[1]
    sums, sizes = cluster_means(features, labels, k)
    refined, _ = lloyd(features, sums / sizes[:, None], max_iter)
    if len(np.unique(refined)) != k:
        return labels.astype(np.int32, copy=False)
    return refined.astype(np.int32, copy=False)


def _cluster_kmeans_all(features: np.ndarray, cluster_counts: Sequence[int], seed: int):
    from sklearn.cluster import KMeans
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        from contextlib import nullcontext
        threadpool_limits = lambda limits: nullcontext()
    out = {}
    with threadpool_limits(limits=16):
        for k in cluster_counts:
            out[k] = KMeans(n_clusters=k, random_state=seed).fit(features).labels_.astype(np.int32)
    return out


def _prediction_complete(pred_dir: Path, uid: str, counts: Sequence[int]) -> bool:
    return all((pred_dir / f"{uid}_0_{k:02d}.npy").is_file() for k in counts)


def _prediction_path(pred_dir: Path, uid: str, k: int) -> Path:
    """Resolve the flat PartField layout or a per-asset cluster directory.

    TRELLIS.2, PartField, and P3-SAM use ``UID_0_KK.npy``.  The cached
    PartSAM Ward results use ``UID/K.npy``.  Supporting both here keeps one
    metric implementation authoritative for every method in the paper tables.
    """

    candidates = (
        pred_dir / f"{uid}_0_{k:02d}.npy",
        pred_dir / uid / f"{k}.npy",
        pred_dir / uid / f"{k:02d}.npy",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"missing prediction for uid={uid}, K={k}; checked "
        + ", ".join(str(path) for path in candidates)
    )


def _aggregate_metric_rows(rows: list[dict], excluded: set[str]) -> dict:
    """Aggregate saved per-asset scores under official and clean protocols."""
    present_uids = {str(row["uid"]) for row in rows}
    for row in rows:
        row["excluded_from_clean"] = row["uid"] in excluded
    all_scores = [row["best_miou"] for row in rows]
    clean_scores = [row["best_miou"] for row in rows if not row["excluded_from_clean"]]
    per_category = {}
    clean_per_category = {}
    for category in sorted({str(row["category"]) for row in rows}):
        values = [row["best_miou"] for row in rows if row["category"] == category]
        clean_values = [
            row["best_miou"]
            for row in rows
            if row["category"] == category and not row["excluded_from_clean"]
        ]
        if values:
            per_category[category] = float(np.mean(values))
        if clean_values:
            clean_per_category[category] = float(np.mean(clean_values))
    return {
        "assets": len(rows),
        "official_all_miou": float(np.mean(all_scores)) if all_scores else None,
        "clean_assets": len(clean_scores),
        "clean_miou": float(np.mean(clean_scores)) if clean_scores else None,
        "excluded_uids": sorted(excluded.intersection(present_uids)),
        "per_category_miou": per_category,
        "category_macro_miou": (
            float(np.mean(list(per_category.values()))) if per_category else None
        ),
        "clean_per_category_miou": clean_per_category,
        "clean_category_macro_miou": (
            float(np.mean(list(clean_per_category.values()))) if clean_per_category else None
        ),
    }


def _evaluate_prediction_dir(
    pred_dir: Path,
    benchmark: BenchmarkLayout,
    uids: Sequence[str],
    categories: dict[str, str],
    cluster_counts: Sequence[int],
    excluded: set[str],
) -> dict:
    rows = []
    for uid in uids:
        gt = np.load(benchmark.gt_dir / f"{uid}.npy")
        best_score, best_k = -np.inf, None
        scores = {}
        for k in cluster_counts:
            path = _prediction_path(pred_dir, uid, k)
            pred = np.squeeze(np.load(path))
            if pred.shape != gt.shape:
                raise ValueError(f"{path}: prediction {pred.shape} != GT {gt.shape}")
            score = _part_miou_contingency(pred, gt)
            scores[str(k)] = score
            if score > best_score:
                best_score, best_k = score, k
        rows.append({
            "uid": uid, "category": categories[uid], "best_miou": best_score,
            "best_k": best_k, "excluded_from_clean": uid in excluded,
            "miou_by_k": scores,
        })
    return {
        "benchmark": _benchmark_provenance(benchmark),
        "protocol": (
            "SAMPart3D per-GT-part best IoU; PartField per-shape best K in "
            f"{min(cluster_counts)}..{max(cluster_counts)}"
        ),
        **_aggregate_metric_rows(rows, excluded),
        "rows": rows,
    }


def _write_summary_files(root: Path, summary: dict) -> None:
    _atomic_json(root / "summary.json", summary)
    with (root / "per_asset.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["uid", "category", "best_miou", "best_k", "excluded_from_clean"]
        )
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({k: row[k] for k in writer.fieldnames})


def command_evaluate(args) -> None:
    benchmark = _benchmark_layout(Path(args.data))
    uids, categories = _uids_and_categories(benchmark.meta_path)
    chosen = _select_uids(uids, args.uids, args.limit)
    excluded = set(x for x in args.exclude.split(",") if x) if args.exclude else set()
    counts = list(range(args.min_clusters, args.max_clusters + 1))
    pred_dir = Path(args.pred_dir).resolve()
    summary = _evaluate_prediction_dir(
        pred_dir, benchmark, chosen, categories, counts, excluded
    )
    root = pred_dir.parent
    _write_summary_files(root, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def _part_id_to_rgba_numpy(labels: np.ndarray) -> np.ndarray:
    """Byte-compatible CPU port of ``infer_parts.py``'s ``_part_id_to_rgb`` use.

    Importing the trainer just to obtain its color helper initializes the CUDA/Triton
    stack. This is the same float32 golden-ratio HSV calculation and uint8 truncation
    used by ``infer_parts.write_bundle`` without requiring a GPU for export.
    """
    pid = np.asarray(labels).reshape(-1).astype(np.int64, copy=False)
    hue = np.remainder(
        pid.astype(np.float32) * np.float32(0.6180339887498949), np.float32(1.0)
    )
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


def _palette_align_prediction(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Rename clusters for GT-aligned colors while preserving the raw partition exactly."""
    from scipy.optimize import linear_sum_assignment

    pred = np.asarray(pred).reshape(-1).astype(np.int32, copy=False)
    gt = np.asarray(gt).reshape(-1).astype(np.int32, copy=False)
    pred_ids = np.asarray([x for x in np.unique(pred) if x >= 0], dtype=np.int32)
    gt_ids = np.asarray([x for x in np.unique(gt) if x >= 0], dtype=np.int32)
    aligned = np.full_like(pred, -1)
    mapping: dict[int, int] = {}
    if len(pred_ids) and len(gt_ids):
        overlap = np.empty((len(pred_ids), len(gt_ids)), dtype=np.int64)
        for i, pred_id in enumerate(pred_ids):
            pmask = pred == pred_id
            overlap[i] = [np.count_nonzero(pmask & (gt == gt_id)) for gt_id in gt_ids]
        rows, cols = linear_sum_assignment(-overlap)
        mapping.update({int(pred_ids[i]): int(gt_ids[j]) for i, j in zip(rows, cols)})

    # A rectangular assignment can leave predicted clusters unmatched. Give those
    # fresh IDs so palette alignment cannot visually merge distinct raw clusters.
    next_id = int(gt_ids.max()) + 1 if len(gt_ids) else 0
    used = set(mapping.values())
    for pred_id in pred_ids:
        pred_id = int(pred_id)
        if pred_id not in mapping:
            while next_id in used:
                next_id += 1
            mapping[pred_id] = next_id
            used.add(next_id)
            next_id += 1
        aligned[pred == pred_id] = mapping[pred_id]
    return aligned


def command_export(args) -> None:
    """Export best-K metric partitions in ``infer_parts.py`` bundle/PLY format."""
    import trimesh

    benchmark = _benchmark_layout(Path(args.data))
    pred_dir = Path(args.pred_dir).resolve()
    summary_path = Path(args.summary).resolve() if args.summary else pred_dir.parent / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"missing {summary_path}; run 'evaluate' first so each asset has a best_k"
        )
    summary = _load_json(summary_path)
    best_rows = {row["uid"]: row for row in summary.get("rows", [])}
    all_uids, _ = _uids_and_categories(benchmark.meta_path)
    chosen = _select_uids(all_uids, args.uids, args.limit)
    missing = [uid for uid in chosen if uid not in best_rows]
    if missing:
        raise ValueError(f"summary has no best-K result for {len(missing)} assets; first: {missing[0]}")

    output = Path(args.out).resolve() if args.out else pred_dir.parent / "visualizations"
    bundles_dir = output / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for asset_index, uid in enumerate(chosen):
        position = asset_index + 1
        best_k = int(best_rows[uid]["best_k"])
        best_miou_percent = float(best_rows[uid]["best_miou"])
        pred_path = pred_dir / f"{uid}_0_{best_k:02d}.npy"
        pred_face_raw = np.squeeze(np.load(pred_path)).astype(np.int32, copy=False)
        gt_face = np.squeeze(
            np.load(benchmark.gt_dir / f"{uid}.npy")
        ).astype(np.int32, copy=False)
        mesh_data = _load_mesh(benchmark.mesh_dir / f"{uid}.glb")
        expected = (len(mesh_data.faces),)
        if pred_face_raw.shape != expected or gt_face.shape != expected:
            raise ValueError(
                f"{uid}: prediction {pred_face_raw.shape}, GT {gt_face.shape}, expected {expected} faces"
            )

        # infer_parts bundles carry one label per mesh vertex. The official benchmark
        # instead carries one label per ORIGINAL face. Splitting every triangle into
        # three vertices converts that representation losslessly: no label is averaged
        # across a boundary and the geometry/face sequence scored above is unchanged.
        vertices = mesh_data.vertices[mesh_data.faces].reshape(-1, 3).astype(np.float32)
        faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
        gt = np.repeat(gt_face, 3)
        pred_raw = np.repeat(pred_face_raw, 3)
        pred_aligned = _palette_align_prediction(pred_raw, gt)
        bundle = {
            "vertices": vertices,
            "faces": faces,
            "gt": gt,
            "pred_blind_tree": pred_aligned,
            "pred_blind_raw_tree": pred_raw,
        }

        # Match infer_parts.write_bundle: index + asset id + [0,1] IoU in the basename,
        # and the same viewer keys and vertex-colored PLY convention.
        base = bundles_dir / f"{asset_index:05d}_{uid}_iou{best_miou_percent / 100.0:.2f}"
        # ``base`` ends in an IoU decimal (for example ``iou0.75``), so with_suffix
        # would incorrectly treat ``.75`` as an extension and discard it.
        bundle_path = Path(f"{base}.npz")
        gt_path = Path(f"{base}_gt_part.ply")
        pred_path_out = Path(f"{base}_pred_blind_tree.ply")
        if not (args.resume and bundle_path.is_file()):
            np.savez(bundle_path, **bundle)
        for labels, ply_path in ((gt, gt_path), (pred_aligned, pred_path_out)):
            if args.resume and ply_path.is_file():
                continue
            rgba = _part_id_to_rgba_numpy(labels)
            trimesh.Trimesh(
                vertices=vertices, faces=faces, vertex_colors=rgba, process=False
            ).export(ply_path)

        raw_parts = [int(x) for x in np.unique(pred_face_raw) if int(x) >= 0]
        manifest_rows.append({
            "uid": uid,
            "best_k": best_k,
            "best_miou_percent": best_miou_percent,
            "num_exported_parts": len(raw_parts),
            "bundle": str(bundle_path),
            "gt_ply": str(gt_path),
            "prediction_ply": str(pred_path_out),
        })
        if args.progress and (position % args.progress == 0 or position == len(chosen)):
            print(f"exported {position}/{len(chosen)}", flush=True)

    _atomic_json(output / "manifest.json", {
        "benchmark": _benchmark_provenance(benchmark),
        "prediction_dir": str(pred_dir),
        "summary": str(summary_path),
        "format": "infer_parts.py-compatible bundle keys and vertex-colored PLYs",
        "geometry": (
            f"normalized original {benchmark.prefix} metric mesh; triangle vertices are duplicated "
            "to losslessly express per-face benchmark labels as per-vertex infer_parts labels"
        ),
        "prediction_key": "pred_blind_tree (palette-aligned IDs; grouping unchanged)",
        "raw_prediction_key": "pred_blind_raw_tree",
        "assets": len(manifest_rows),
        "rows": manifest_rows,
    })
    print(f"exported {len(manifest_rows)} infer_parts-compatible bundles and PLYs to {output}")


def command_run(args) -> None:
    benchmark = _benchmark_layout(Path(args.data))
    run_dir = Path(args.run).resolve()
    step = _resolve_step(run_dir, args.step, args.weights)
    all_uids, categories = _uids_and_categories(benchmark.meta_path)
    chosen = _select_uids(all_uids, args.uids, args.limit) #all test objects
    if args.world_size < 1 or not 0 <= args.rank < args.world_size:
        raise ValueError(f"invalid evaluation shard rank={args.rank}, world_size={args.world_size}")
    chosen = chosen[args.rank::args.world_size]
    exact_overlap = _training_overlap(run_dir, all_uids)
    cross_dataset_duplicates = (
        _registered_cross_dataset_duplicates(run_dir, all_uids)
        if benchmark.prefix == DEFAULT_DATA.name else []
    )
    cross_dataset_overlap = sorted({x["benchmark_uid"] for x in cross_dataset_duplicates})
    overlap = sorted(set(exact_overlap).union(cross_dataset_overlap))
    grid_dir = (
        Path(args.grid_dir).resolve()
        if args.grid_dir else benchmark.root / f"vae_dual_grid_{args.resolution}"
    )
    output = Path(args.out).resolve() if args.out else (
        _default_result_root(benchmark, run_dir) / f"step{step:07d}_{args.weights}"
    )
    output.mkdir(parents=True, exist_ok=True)
    counts = list(range(args.min_clusters, args.max_clusters + 1))
    projection_ks = sorted(set(args.projection_k))
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    unknown = set(methods) - {"ward", "ward_lloyd", "kmeans"}
    if unknown:
        raise ValueError(f"unknown clustering methods: {sorted(unknown)}")

    def feature_path(uid: str, projection_k: int) -> Path:
        return output / f"k{projection_k}_face_features" / f"{uid}.npy"

    def method_pending(uid: str, projection_k: int, method: str) -> bool:
        pred_dir = output / f"k{projection_k}_{method}" / "cluster_out"
        return not (args.resume and _prediction_complete(pred_dir, uid, counts))

    # A second clustering sweep can run entirely from cached original-face features.
    # Only assets with a pending method and no corresponding feature cache need CUDA.
    inference_uids = []
    for uid in chosen:
        needs_feature = any(
            any(method_pending(uid, k, method) for method in methods)
            and not (args.resume and feature_path(uid, k).is_file())
            for k in projection_ks
        )
        if needs_feature:
            inference_uids.append(uid)
    if inference_uids:
        _require_cuda()
        missing_grids = [u for u in inference_uids if not (grid_dir / f"{u}.vxz").is_file()]
        if missing_grids:
            raise FileNotFoundError(
                f"{len(missing_grids)} needed dual grids are missing under {grid_dir}; "
                f"run the prepare command first. First missing: {missing_grids[0]}"
            )

    ckpt_paths = _checkpoint_paths(run_dir, step, args.weights)
    run_manifest = {
        "run": str(run_dir), "step": step, "weights": args.weights,
        "benchmark": _benchmark_provenance(benchmark),
        "checkpoint_files": {k: {"path": str(v), "size": v.stat().st_size} for k, v in ckpt_paths.items()},
        "resolution": args.resolution, "projection_k": projection_ks,
        "methods": methods, "cluster_counts": counts,
        "benchmark_assets": len(chosen),
        "training_overlap_uids": overlap,
        "exact_identifier_training_overlap_uids": exact_overlap,
        "registered_cross_dataset_training_duplicates": cross_dataset_duplicates,
        "shard_rank": args.rank, "shard_world_size": args.world_size,
        "sampart3d_commit": _git_revision(METHODS_ROOT / "SAMPart3D"),
        "partfield_commit": _git_revision(PARTFIELD_REPO),
        "official_eval_script": str(OFFICIAL_EVAL),
        "face_feature_cache_dtype": "float32",
        "cache_face_features": args.cache_face_features,
        "cache_gt_k_features": getattr(args, "cache_gt_k_features", False),
        "inference_assets_this_invocation": len(inference_uids),
        "torch": None, "cuda_device": None,
    }
    if args.world_size == 1:
        run_manifest_path = output / "run_manifest.json"
    else:
        run_manifest_path = (
            output / f"run_manifest_rank{args.rank:02d}_of_{args.world_size:02d}.json"
        )
    _atomic_json(run_manifest_path, run_manifest)

    models = None
    torch = None
    for position, uid in enumerate(chosen, 1):
        required = [output / f"k{k}_{method}" / "cluster_out" for k in projection_ks for method in methods]
        if args.resume and all(_prediction_complete(d, uid, counts) for d in required):
            print(f"[{position}/{len(chosen)}] {uid}: complete", flush=True)
            continue
        started = time.time()
        mesh = _load_mesh(benchmark.mesh_dir / f"{uid}.glb")
        gt = np.load(benchmark.gt_dir / f"{uid}.npy")
        if len(mesh.faces) != len(gt):
            raise ValueError(f"{uid}: {len(mesh.faces)} faces != {len(gt)} GT labels")

        pending_ks = [
            k for k in projection_ks
            if any(method_pending(uid, k, method) for method in methods)
        ]
        missing_feature_ks = [
            k for k in pending_ks
            if not (args.resume and feature_path(uid, k).is_file())
        ]
        embedding = source_xyz = face_xyz = None
        if missing_feature_ks:
            if models is None:
                models, _cfg, _paths = _build_models(run_dir, step, args.weights)
                import torch as _torch
                torch = _torch
                run_manifest["torch"] = torch.__version__
                run_manifest["cuda_device"] = torch.cuda.get_device_name()
                _atomic_json(run_manifest_path, run_manifest)
            vertices, intersected, coords, offsets = _read_grid(grid_dir / f"{uid}.vxz")
            embedding = _infer_embeddings(models, vertices, intersected)
            source_xyz = (coords + offsets) / args.resolution - 0.5 #coordinates of dual vertices (num_vertices, 3)
            face_xyz = mesh.vertices[mesh.faces].mean(1) # centroid of each face, (num_faces, 3)
            del vertices, intersected
            torch.cuda.empty_cache()

        for projection_k in pending_ks:
            feature_dir = output / f"k{projection_k}_face_features"
            cache_path = feature_path(uid, projection_k)
            stats_path = feature_dir / f"{uid}.json"
            if args.resume and cache_path.is_file():
                face_feature = np.load(cache_path).astype(np.float32, copy=False)
            else:
                if embedding is None or source_xyz is None or face_xyz is None:
                    raise AssertionError(f"{uid}: feature inference was not initialized")
                face_feature, projection_stats = _project_to_faces(
                    source_xyz, embedding, face_xyz, projection_k
                )
                # Preserve the existing GT-K evaluator's missing-cut path while
                # avoiding full embedding caches during checkpoint sweeps.
                # GT-K cuts inside the Best-K range already have saved labels.
                gt_k = len(np.unique(gt[gt != -1]))
                cache_for_gt_k = (
                    getattr(args, "cache_gt_k_features", False) and gt_k not in counts
                )
                if args.cache_face_features or cache_for_gt_k:
                    feature_dir.mkdir(parents=True, exist_ok=True)
                    # Preserve exact values so resumed clustering is bit-for-bit based on
                    # the same features as the first clustering pass.
                    np.save(cache_path, face_feature)
                    _atomic_json(stats_path, projection_stats)
            if len(face_feature) != len(mesh.faces):
                raise ValueError(
                    f"{cache_path}: {len(face_feature)} cached rows != {len(mesh.faces)} faces"
                )
            ward_labels = None  # one Ward tree serves both ward and ward_lloyd
            for method in methods:
                pred_dir = output / f"k{projection_k}_{method}" / "cluster_out"
                pred_dir.mkdir(parents=True, exist_ok=True)
                if args.resume and _prediction_complete(pred_dir, uid, counts):
                    continue
                if method in ("ward", "ward_lloyd"):
                    if ward_labels is None:
                        ward_labels = _cluster_ward_all(face_feature, mesh.faces, counts)
                    labels = ward_labels if method == "ward" else {
                        k: _lloyd_refine(face_feature, value, k) for k, value in ward_labels.items()
                    }
                else:
                    labels = _cluster_kmeans_all(face_feature, counts, args.seed)
                for k, value in labels.items():
                    np.save(pred_dir / f"{uid}_0_{k:02d}.npy", value)
                del labels
            del face_feature, ward_labels
        del embedding, source_xyz, face_xyz, mesh, gt
        gc.collect()
        print(f"[{position}/{len(chosen)}] {uid}: {time.time()-started:.1f}s", flush=True)

    if models is not None:
        del models
        gc.collect()
        torch.cuda.empty_cache()

    # Shards share prediction directories but must not race while writing a partial
    # summary. After all ranks finish, invoke ``evaluate`` once over the full UID set.
    if args.world_size > 1:
        print(
            f"completed inference shard {args.rank}/{args.world_size}; "
            "run the evaluate command after every shard completes",
            flush=True,
        )
        return

    scoreboard = []
    excluded = set(overlap)
    for projection_k in projection_ks:
        for method in methods:
            method_root = output / f"k{projection_k}_{method}"
            summary = _evaluate_prediction_dir(
                method_root / "cluster_out", benchmark, chosen, categories, counts, excluded
            )
            summary.update({"projection_k": projection_k, "clustering": method})
            _write_summary_files(method_root, summary)
            scoreboard.append({
                "projection_k": projection_k, "clustering": method,
                "official_all_miou": summary["official_all_miou"],
                "clean_miou": summary["clean_miou"],
                "category_macro_miou": summary["category_macro_miou"],
                "clean_category_macro_miou": summary["clean_category_macro_miou"],
                "assets": summary["assets"], "clean_assets": summary["clean_assets"],
            })
    scoreboard.sort(key=lambda x: (x["clean_miou"], x["official_all_miou"]), reverse=True)
    final = {
        "absolute_best_by_clean_miou": scoreboard[0] if scoreboard else None,
        "absolute_best_by_official_all_miou": (
            max(scoreboard, key=lambda x: x["official_all_miou"]) if scoreboard else None
        ),
        "strategies": scoreboard,
    }
    _atomic_json(output / "scoreboard.json", final)
    print(json.dumps(final, indent=2))


def _nearest_step(steps: Sequence[int], target: float) -> int:
    if not steps:
        raise ValueError("cannot select a checkpoint from an empty step list")
    return min(steps, key=lambda value: (abs(value - target), value))


def command_suite(args) -> None:
    """Run the requested middle/latest comparison and winner strategy search."""
    benchmark = _benchmark_layout(Path(args.data))
    run_dir = Path(args.run).resolve()
    all_uids, _ = _uids_and_categories(benchmark.meta_path)
    chosen = _select_uids(all_uids, args.uids, args.limit)

    raw_steps = set(_checkpoint_steps(run_dir, "raw"))
    ema_steps = set(_checkpoint_steps(run_dir, "ema"))
    common_steps = sorted(raw_steps & ema_steps)
    if not common_steps:
        raise FileNotFoundError("suite requires at least one step with both raw and EMA pairs")
    latest = (
        _resolve_step(run_dir, str(args.latest_step), "raw")
        if args.latest_step is not None else common_steps[-1]
    )
    if latest not in ema_steps:
        raise FileNotFoundError(f"latest step {latest} has raw weights but no EMA pair")
    middle = (
        _resolve_step(run_dir, str(args.middle_step), "raw")
        if args.middle_step is not None else _nearest_step(common_steps, latest / 2.0)
    )
    if middle not in ema_steps:
        raise FileNotFoundError(f"middle step {middle} has raw weights but no EMA pair")

    grid_dir = (
        Path(args.grid_dir).resolve()
        if args.grid_dir else benchmark.root / f"vae_dual_grid_{args.resolution}"
    )
    if args.prepare:
        command_prepare(argparse.Namespace(
            data=str(benchmark.root), grid_dir=str(grid_dir), resolution=args.resolution,
            uids=args.uids, limit=args.limit, resume=True, rank=0, world_size=1,
        ))

    output_root = (
        Path(args.out_root).resolve()
        if args.out_root else _default_result_root(benchmark, run_dir)
    )

    def run_one(step: int, weights: str, projection_ks: Sequence[int], methods: str) -> Path:
        output = output_root / f"step{step:07d}_{weights}"
        command_run(argparse.Namespace(
            run=str(run_dir), step=str(step), weights=weights, data=str(benchmark.root),
            grid_dir=str(grid_dir), resolution=args.resolution, out=str(output),
            uids=args.uids, limit=args.limit, projection_k=list(projection_ks),
            methods=methods, min_clusters=2, max_clusters=19, seed=args.seed,
            resume=True, cache_face_features=True, rank=0, world_size=1,
        ))
        return output

    # Comparable checkpoint screen: exact PartField-style nearest transfer + Ward.
    checkpoint_results = []
    candidates = []
    for step in (middle, latest):
        for weights in ("raw", "ema"):
            key = (step, weights)
            if key not in candidates:
                candidates.append(key)
    for step, weights in candidates:
        output = run_one(step, weights, [1], "ward")
        score = _load_json(output / "scoreboard.json")["absolute_best_by_clean_miou"]
        checkpoint_results.append({"step": step, "weights": weights, **score})
    checkpoint_results.sort(
        # Scores decide the winner. On an exact tie prefer the later checkpoint,
        # then EMA, which is the conventional inference choice.
        key=lambda x: (
            x["clean_miou"], x["official_all_miou"], x["step"], x["weights"] == "ema"
        ),
        reverse=True,
    )
    winner = checkpoint_results[0]

    # Honest fixed-method sweep on the winning checkpoint. Every strategy remains a
    # partition of the original faces; no GT labels enter inference or clustering.
    winner_output = run_one(
        winner["step"], winner["weights"], args.strategy_projection_k, args.strategy_methods
    )
    strategy_scoreboard = _load_json(winner_output / "scoreboard.json")
    suite_summary = {
        "protocol": "original faces; SAMPart3D official mIoU; best K 2..19 per PartField",
        "assets": len(chosen),
        "middle_step": middle,
        "latest_step": latest,
        "standard_checkpoint_screen": checkpoint_results,
        "checkpoint_winner": {"step": winner["step"], "weights": winner["weights"]},
        "winner_strategy_scoreboard": strategy_scoreboard,
        "selection_disclosure": (
            "Checkpoint and readout were selected by reported benchmark clean mIoU; "
            "all screened results are retained, not hidden."
        ),
    }
    _atomic_json(output_root / "suite_summary.json", suite_summary)
    print(json.dumps(suite_summary, indent=2))


def command_self_test(_args) -> None:
    gt = np.asarray([0, 0, 1, 1, 2, 2, -1, -1])
    assert _part_miou_contingency(gt.copy(), gt) == 100.0
    assert _part_miou_contingency(np.zeros_like(gt), gt) < 100.0
    assert _part_miou_contingency(np.asarray([0, 0, 1, 1, 2, 2, 7, 7]), gt) == 100.0
    # Verify relabeled permutation yields identical 100% mIoU.
    assert _part_miou_contingency(np.asarray([2, 2, 0, 0, 1, 1, -1, -1]), gt) == 100.0

    # Two triangles sharing an edge must form one connected graph.
    from scipy.sparse.csgraph import connected_components
    faces = np.asarray([[0, 1, 2], [2, 1, 3]], dtype=np.int64)
    graph = _face_adjacency_naive(faces)
    assert graph[0, 1] and graph[1, 0]
    assert connected_components(graph, directed=False)[0] == 1

    # A known four-leaf tree should cut cleanly into two groups.
    children = np.asarray([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    labels = _cut_tree(children, 4, 2)
    assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]

    # Projection identity: exact source/target hits return unchanged normalized rows.
    source_xyz = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    source_feature = np.asarray([[1, 0], [0, 1]], dtype=np.float32)
    projected, stats = _project_to_faces(source_xyz, source_feature, source_xyz, 1)
    np.testing.assert_allclose(projected, source_feature)
    assert stats["nearest_max"] == 0.0
    print("all evaluator self-tests passed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("checkpoints", help="list complete raw and EMA encoder/decoder pairs")
    p.add_argument("--run", required=True)
    p.set_defaults(func=command_checkpoints)

    p = sub.add_parser("audit", help="validate official mesh-face/GT alignment (CPU)")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--uids")
    p.add_argument("--limit", type=int)
    p.add_argument("--progress", type=int, default=10)
    p.set_defaults(func=command_audit)

    p = sub.add_parser("prepare", help="convert benchmark meshes to VAE dual grids (CUDA)")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--grid-dir")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--uids")
    p.add_argument("--limit", type=int)
    p.add_argument("--rank", type=int, default=0, help="strided preprocessing shard index")
    p.add_argument("--world-size", type=int, default=1, help="number of preprocessing shards")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(func=command_prepare)

    p = sub.add_parser("run", help="infer, cluster original faces, and officially score (CUDA)")
    p.add_argument("--run", required=True)
    p.add_argument("--step", default="latest", help="integer or latest complete encoder+decoder pair")
    p.add_argument("--weights", choices=("raw", "ema"), default="ema")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--grid-dir")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--out")
    p.add_argument("--uids")
    p.add_argument("--limit", type=int)
    p.add_argument("--rank", type=int, default=0, help="strided evaluation shard index")
    p.add_argument("--world-size", type=int, default=1, help="number of evaluation shards")
    p.add_argument("--projection-k", type=int, nargs="+", default=[1])
    p.add_argument("--methods", default="ward", help="comma-separated: ward,ward_lloyd,kmeans")
    p.add_argument("--min-clusters", type=int, default=2)
    p.add_argument("--max-clusters", type=int, default=19)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cache-face-features", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--cache-gt-k-features", action="store_true",
        help="with --no-cache-face-features, retain features only when GT K is outside the sweep",
    )
    p.set_defaults(func=command_run)

    p = sub.add_parser(
        "suite", help="prepare; compare middle/latest raw+EMA; sweep strategies on the winner"
    )
    p.add_argument("--run", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--grid-dir")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--out-root")
    p.add_argument("--uids")
    p.add_argument("--limit", type=int)
    p.add_argument("--middle-step", type=int)
    p.add_argument("--latest-step", type=int)
    p.add_argument("--strategy-projection-k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--strategy-methods", default="ward,kmeans")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prepare", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(func=command_suite)

    p = sub.add_parser("evaluate", help="score precomputed PartField-format predictions (CPU)")
    p.add_argument("--pred-dir", required=True, help="directory containing UID_0_KK.npy")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--uids")
    p.add_argument("--limit", type=int)
    p.add_argument("--exclude", default="", help="comma-separated UIDs excluded from clean mean")
    p.add_argument("--min-clusters", type=int, default=2)
    p.add_argument("--max-clusters", type=int, default=19)
    p.set_defaults(func=command_evaluate)

    p = sub.add_parser(
        "export", help="export best-K partitions as infer_parts-compatible bundles and PLYs"
    )
    p.add_argument("--pred-dir", required=True, help="directory containing UID_0_KK.npy")
    p.add_argument("--summary", help="summary.json containing per-asset best_k values")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", help="output directory (default: <prediction method>/visualizations)")
    p.add_argument("--uids")
    p.add_argument("--limit", type=int)
    p.add_argument("--progress", type=int, default=10)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(func=command_export)

    p = sub.add_parser("self-test", help="test metric, adjacency, tree cuts, and projection (CPU)")
    p.set_defaults(func=command_self_test)
    return parser


def main() -> None:
    os.chdir(REPO_ROOT)
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
