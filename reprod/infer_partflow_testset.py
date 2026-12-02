#!/usr/bin/env python3
"""Generate whole-object PartFlow meshes for the rendered evaluation images.

This is the test-set, geometry-only counterpart of ``inference/example_parts.py``.
Unlike ``inference/infer_partflow.py``, it never reads a ground-truth latent or reuses
ground-truth sparse coordinates. The complete image-to-mesh path is:

    rendered PNG
      -> sparse-structure image flow (coordinates)
      -> PartFlow image-conditioned SLat flow (features)
      -> part-aware VAE decoder
      -> one whole-object OBJ (part embeddings are discarded)

The run is deliberately split into two phases. All coordinate sets are generated while
the sparse-structure pipeline is resident, that model is released, and PartFlow is then
loaded once to generate all meshes. This makes a large sweep resumable without reloading
either model for every image or requiring both stages to fit on the GPU simultaneously.

Examples, from the repository root:

    # Check discovery and output paths without loading a model.
    python reprod/infer_partflow_testset.py --dry-run

    # Smoke-test one asset, then resume the full sweep.
    CUDA_VISIBLE_DEVICES=0 python reprod/infer_partflow_testset.py --max 1
    CUDA_VISIBLE_DEVICES=0 python reprod/infer_partflow_testset.py

    # Split work across GPUs/processes. Each rank has its own progress manifest.
    CUDA_VISIBLE_DEVICES=0 python reprod/infer_partflow_testset.py --rank 0 --world-size 2
    CUDA_VISIBLE_DEVICES=1 python reprod/infer_partflow_testset.py --rank 1 --world-size 2
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS_ROOT = REPO_ROOT / "reprod" / "datasets"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "reprod" / "results_gen" / "partflow"
DEFAULT_PARTFLOW_RUN = REPO_ROOT / "checkpoints" / "shape_flow_image"
# The paper evaluation uses TRELLIS.2's shipped sparse-structure model.  A
# fine-tuned checkpoint can still be supplied explicitly for ablations.
DEFAULT_SS_CHECKPOINT = ""
DEFAULT_RENDER_DIRECTORY = "renders_cond_singleview_rgb"


# Match the established inference scripts before importing torch or model packages.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class InputItem:
    dataset: str
    uid: str
    image_path: Path
    ground_truth_mesh: Path | None


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _safe_uid(uid: str) -> str:
    if not uid or Path(uid).name != uid or uid in {".", ".."}:
        raise ValueError(f"Unsafe asset uid in render manifest: {uid!r}")
    return uid


def discover_inputs(
    datasets_root: Path,
    selected_datasets: Sequence[str] | None,
    render_directory: str = DEFAULT_RENDER_DIRECTORY,
) -> list[InputItem]:
    """Read successful records from each single-view render manifest."""

    selected = set(selected_datasets or [])
    manifests = sorted(datasets_root.glob(f"*/{render_directory}/manifest.json"))
    available = {path.parents[1].name for path in manifests}
    missing = sorted(selected - available)
    if missing:
        raise ValueError(
            f"Unknown dataset(s): {', '.join(missing)}. Available: {', '.join(sorted(available))}"
        )

    items: list[InputItem] = []
    for manifest_path in manifests:
        dataset_dir = manifest_path.parents[1]
        dataset_name = dataset_dir.name
        if selected and dataset_name not in selected:
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest.get("records")
        if not isinstance(records, list):
            raise ValueError(f"Render manifest has no records list: {manifest_path}")
        for record in records:
            if record.get("status") != "success":
                continue
            uid = _safe_uid(str(record["uid"]))
            image_path = Path(record.get("output_path", "")).expanduser()
            if not image_path.is_absolute():
                image_path = manifest_path.parent / image_path
            if not image_path.is_file():
                fallback = manifest_path.parent / "images" / f"{uid}.png"
                image_path = fallback if fallback.is_file() else image_path
            if not image_path.is_file():
                raise FileNotFoundError(f"Rendered image is missing for {dataset_name}/{uid}: {image_path}")

            # Evaluate against the dataset's canonical geometry.  Render manifests may
            # use a separate appearance-preserving copy in ``mesh_path`` solely for
            # RGB rendering, so prefer the explicit ground-truth path when available.
            ground_truth_value = record.get("ground_truth_mesh") or record.get("mesh_path", "")
            ground_truth = Path(ground_truth_value).expanduser()
            if not ground_truth.is_absolute():
                ground_truth = dataset_dir / ground_truth
            if not ground_truth.is_file():
                raise FileNotFoundError(
                    f"Ground-truth mesh listed by {dataset_name}/{uid} is missing: {ground_truth}"
                )
            items.append(
                InputItem(
                    dataset=dataset_name,
                    uid=uid,
                    image_path=image_path.resolve(),
                    ground_truth_mesh=ground_truth.resolve(),
                )
            )

    if not items:
        raise ValueError(f"No successful rendered inputs found below {datasets_root}")
    return sorted(items, key=lambda item: (item.dataset, item.uid))


def inputs_from_images(image_paths: Sequence[str], dataset_name: str) -> list[InputItem]:
    """Create inference-only records for arbitrary images without ground truth."""

    dataset_name = _safe_uid(dataset_name)
    items = []
    seen: set[str] = set()
    for value in image_paths:
        image_path = Path(value).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image does not exist: {image_path}")
        uid = _safe_uid(image_path.stem)
        if uid in seen:
            raise ValueError(f"Duplicate image stem {uid!r}; output mesh names would collide")
        seen.add(uid)
        items.append(
            InputItem(
                dataset=dataset_name,
                uid=uid,
                image_path=image_path,
                ground_truth_mesh=None,
            )
        )
    return sorted(items, key=lambda item: item.uid)


def _select_items(items: list[InputItem], args: argparse.Namespace) -> list[InputItem]:
    if args.uid:
        requested = set(args.uid)
        known = {item.uid for item in items}
        missing = sorted(requested - known)
        if missing:
            raise ValueError(f"Requested uid(s) not found: {', '.join(missing)}")
        items = [item for item in items if item.uid in requested]
    if args.max is not None:
        if args.max <= 0:
            raise ValueError("--max must be positive")
        items = items[: args.max]
    return [item for index, item in enumerate(items) if index % args.world_size == args.rank]


def _paths(item: InputItem, output_root: Path) -> dict[str, Path]:
    cache_dir = output_root / ".cache" / item.dataset
    return {
        "coords": cache_dir / "coords" / f"{item.uid}.npz",
        "image": cache_dir / "images" / f"{item.uid}.png",
        "mesh": output_root / item.dataset / f"{item.uid}.obj",
    }


def _initial_records(items: list[InputItem], output_root: Path) -> list[dict[str, Any]]:
    records = []
    for item in items:
        paths = _paths(item, output_root)
        if paths["mesh"].is_file():
            status = "success"
        elif paths["coords"].is_file() and paths["image"].is_file():
            status = "coords_ready"
        else:
            status = "pending"
        records.append(
            {
                "dataset": item.dataset,
                "uid": item.uid,
                "image_path": str(item.image_path),
                # Metadata for constructing evaluation pairs; inference never opens this file.
                "ground_truth_mesh": (
                    str(item.ground_truth_mesh) if item.ground_truth_mesh is not None else None
                ),
                "coords_cache": str(paths["coords"]),
                "preprocessed_image": str(paths["image"]),
                "output_mesh": str(paths["mesh"]),
                "status": status,
            }
        )
    return records


def _manifest_path(
    output_root: Path, rank: int, world_size: int, label: str | None = None
) -> Path:
    stem = "manifest" if label is None else f"manifest_{_safe_uid(label)}"
    if world_size == 1:
        return output_root / f"{stem}.json"
    return output_root / f"{stem}_rank{rank:03d}_of_{world_size:03d}.json"


def _status_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        status = str(record["status"])
        counts[status] = counts.get(status, 0) + 1
    return counts


def _write_progress(
    path: Path,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    ss_checkpoint: str | None,
) -> None:
    successful_pairs = [
        {
            "id": f"{record['dataset']}/{record['uid']}",
            "pred": record["output_mesh"],
            "gt": record["ground_truth_mesh"],
        }
        for record in records
        if record["status"] == "success" and record["ground_truth_mesh"] is not None
    ]
    _atomic_json(
        path,
        {
            "method": "partflow",
            "geometry_only": True,
            "ground_truth_geometry_used_for_inference": False,
            "rank": args.rank,
            "world_size": args.world_size,
            "stage": args.stage,
            "partflow_run": str(Path(args.run).expanduser().resolve()),
            "partflow_step": args.step,
            "partflow_weights": args.partflow_weights,
            "vae_decoder_weights": args.vae_decoder_weights,
            "sparse_structure_checkpoint": ss_checkpoint,
            "sampler": {
                "slat": args.slat_sampler,
                "slat_steps": args.steps,
                "slat_cfg": args.cfg,
                "sparse_structure_steps": args.ss_steps,
                "sparse_structure_cfg": args.ss_cfg,
                "seed": args.seed,
            },
            "counts": _status_counts(records),
            # Directly consumable by: evaluate_geometry.py manifest --manifest <this file>
            "pairs": successful_pairs,
            "records": records,
        },
    )


def _save_coords(path: Path, coords: Any) -> None:
    import numpy as np

    array = coords.detach().cpu().numpy().astype(np.int32, copy=False)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 4:
        raise ValueError(f"Sparse-structure stage returned invalid coordinate shape {array.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, coords=array)
    temporary.replace(path)


def _save_png(path: Path, image: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)


def _load_sparse_structure_pipeline(ss_checkpoint: str | None):
    import torch
    from inference import example_parts
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("PartFlow inference requires a CUDA GPU")
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    resolved_checkpoint = None
    if ss_checkpoint:
        resolved_checkpoint = example_parts._resolve_ss_ckpt(ss_checkpoint)
        example_parts._load_ss_ckpt(pipeline, resolved_checkpoint)
    pipeline.cuda()
    return pipeline, resolved_checkpoint


def generate_coordinate_caches(
    items: list[InputItem],
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    output_root: Path,
    manifest_path: Path,
) -> str | None:
    """Run the image-to-sparse-coordinate stage once for every missing item."""

    pending = []
    for index, item in enumerate(items):
        paths = _paths(item, output_root)
        if paths["mesh"].is_file() and not args.overwrite:
            records[index]["status"] = "success"
        elif paths["coords"].is_file() and paths["image"].is_file() and not args.overwrite:
            records[index]["status"] = "coords_ready"
        else:
            pending.append((index, item))
    if not pending:
        print("[coords] all selected coordinate caches already exist", flush=True)
        return str(Path(args.ss_checkpoint).expanduser().resolve()) if args.ss_checkpoint else None

    import torch
    from PIL import Image

    pipeline, resolved_checkpoint = _load_sparse_structure_pipeline(args.ss_checkpoint)
    sampler_params: dict[str, Any] = {}
    if args.ss_steps is not None:
        sampler_params["steps"] = args.ss_steps
    if args.ss_cfg is not None:
        sampler_params["guidance_strength"] = args.ss_cfg

    try:
        for position, (index, item) in enumerate(pending, 1):
            paths = _paths(item, output_root)
            started = time.time()
            print(
                f"[coords {position}/{len(pending)}] {item.dataset}/{item.uid}",
                flush=True,
            )
            try:
                with Image.open(item.image_path) as source:
                    source_image = source.copy()
                torch.cuda.synchronize()
                forward_started = time.perf_counter()
                with torch.inference_mode():
                    # The shipped BiRefNet checkpoint is FP16 but its wrapper constructs an
                    # FP32 image tensor. Autocast is required for RGB/JPEG inputs which need
                    # background removal; rendered RGBA inputs bypass BiRefNet entirely.
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        processed = pipeline.preprocess_image(source_image)
                    torch.manual_seed(args.seed)
                    condition = pipeline.get_cond([processed], 512)
                    coords = pipeline.sample_sparse_structure(
                        condition, 32, 1, sampler_params
                    )
                torch.cuda.synchronize()
                forward_seconds = time.perf_counter() - forward_started
                _save_coords(paths["coords"], coords)
                _save_png(paths["image"], processed)
                records[index].update(
                    status="coords_ready",
                    n_sparse_voxels=int(coords.shape[0]),
                    coords_seconds=time.time() - started,
                    sparse_structure_forward_seconds=forward_seconds,
                )
                records[index].pop("error", None)
                records[index].pop("error_stage", None)
                del coords, condition, processed, source_image
                torch.cuda.empty_cache()
            except Exception as error:
                records[index].update(
                    status="error",
                    error_stage="coords",
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(),
                )
                print(f"  [error] {records[index]['error']}", file=sys.stderr, flush=True)
                torch.cuda.empty_cache()
                if args.fail_fast:
                    _write_progress(
                        manifest_path, records, args, ss_checkpoint=resolved_checkpoint
                    )
                    raise
            _write_progress(manifest_path, records, args, ss_checkpoint=resolved_checkpoint)
    finally:
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
    return resolved_checkpoint


def _load_partflow(args: argparse.Namespace):
    import torch
    from inference import infer_partflow

    if not torch.cuda.is_available():
        raise RuntimeError("PartFlow inference requires a CUDA GPU")
    trainer, config, dataset = infer_partflow.build(
        args.run,
        args.step,
        getattr(args, "partflow_weights", "raw"),
        getattr(args, "vae_decoder_weights", "raw"),
    )
    trainer.models["denoiser"].eval()

    # ``infer_partflow.build`` reconstructs the training-time trainer, which also
    # restores Adam's two moment buffers and keeps a full EMA parameter copy on
    # the GPU.  They are never consulted by this inference path (the denoiser's
    # already-loaded weights are), but together consume roughly 15 GiB for the
    # 1.3B model.  Releasing only this training state leaves substantially more
    # room for unusually dense VAE decodes without changing sampled outputs.
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer is not None:
        optimizer.state.clear()
    if hasattr(trainer, "ema_params"):
        trainer.ema_params.clear()
    gc.collect()
    torch.cuda.empty_cache()

    if args.slat_sampler == "shipped":
        from trellis2.pipelines import samplers

        sampler = samplers.FlowEulerGuidanceIntervalSampler(trainer.sigma_min)
        sampler_extra = {
            "guidance_rescale": 0.5,
            "guidance_interval": (0.6, 1.0),
            "rescale_t": 3.0,
        }
    else:
        sampler = trainer.get_sampler()
        sampler_extra = {}
    return infer_partflow, trainer, config, dataset, sampler, sampler_extra


def _load_coords(path: Path):
    import numpy as np
    import torch

    with np.load(path) as data:
        if "coords" not in data:
            raise KeyError(f"Coordinate cache has no 'coords' array: {path}")
        array = np.asarray(data["coords"], dtype=np.int32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 4:
        raise ValueError(f"Invalid cached coordinate shape {array.shape}: {path}")
    return torch.from_numpy(array).int().cuda()


def _export_whole_mesh(path: Path, mesh: Any) -> tuple[int, int, float, float]:
    import numpy as np
    import trimesh

    materialize_started = time.perf_counter()
    vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32, copy=True)
    faces = mesh.faces.detach().cpu().numpy().astype(np.int64, copy=False)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"Decoder returned invalid vertices with shape {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"Decoder returned invalid faces with shape {faces.shape}")
    materialize_seconds = time.perf_counter() - materialize_started
    export_started = time.perf_counter()
    # The decoder uses the internal Z-up convention.  Match to_glb's exported
    # Y-up convention so raw PartFlow, remeshed PartFlow, baseline outputs, and
    # the source GLBs are evaluated in one coordinate system.
    original_y = vertices[:, 1].copy()
    original_z = vertices[:, 2].copy()
    vertices[:, 1] = original_z
    vertices[:, 2] = -original_y
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    # Byte-identical to the trimesh OBJ export (see reprod/fast_obj_io.py); falls back if declined.
    from reprod import fast_obj_io

    if not fast_obj_io.write_obj(temporary, vertices, faces):
        trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(
            temporary, file_type="obj"
        )
    temporary.replace(path)
    export_seconds = time.perf_counter() - export_started
    return len(vertices), len(faces), materialize_seconds, export_seconds


def generate_meshes(
    items: list[InputItem],
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    output_root: Path,
    manifest_path: Path,
    ss_checkpoint: str | None,
) -> None:
    """Run PartFlow and the VAE decoder for every cached coordinate set."""

    pending = []
    for index, item in enumerate(items):
        paths = _paths(item, output_root)
        if paths["mesh"].is_file() and not args.overwrite:
            records[index]["status"] = "success"
        elif paths["coords"].is_file() and paths["image"].is_file():
            pending.append((index, item))
        else:
            records[index].update(
                status="error",
                error_stage="mesh",
                error="Missing coordinate/image cache; run with --stage coords or --stage all",
            )
    if not pending:
        print("[mesh] no meshes need generation", flush=True)
        _write_progress(manifest_path, records, args, ss_checkpoint=ss_checkpoint)
        return

    import torch
    from PIL import Image
    from inference import example_parts
    from trellis2.modules.sparse import SparseTensor

    infer_partflow, trainer, config, dataset, sampler, sampler_extra = _load_partflow(args)
    def autocast_context():
        return (
            torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
            if trainer.mix_precision_mode == "amp"
            else torch.autocast("cuda", enabled=False)
        )

    try:
        for position, (index, item) in enumerate(pending, 1):
            paths = _paths(item, output_root)
            started = time.time()
            print(
                f"[mesh {position}/{len(pending)}] {item.dataset}/{item.uid}",
                flush=True,
            )
            try:
                coords = _load_coords(paths["coords"])
                with Image.open(paths["image"]) as opened:
                    processed = opened.convert("RGB")
                torch.cuda.synchronize()
                forward_started = time.perf_counter()
                with torch.inference_mode(), autocast_context():
                    condition = trainer.get_inference_cond(
                        cond=example_parts.cond_from_image(
                            processed, config.dataset.args.image_size
                        )
                    )
                    torch.manual_seed(args.seed)
                    noise = SparseTensor(
                        feats=torch.randn(
                            coords.shape[0],
                            trainer.models["denoiser"].in_channels,
                            device="cuda",
                        ),
                        coords=coords,
                    )
                    latent = sampler.sample(
                        trainer.models["denoiser"],
                        noise=noise,
                        **condition,
                        steps=args.steps,
                        guidance_strength=args.cfg,
                        **sampler_extra,
                        verbose=False,
                    ).samples
                with torch.inference_mode():
                    meshes, _part_embedding = infer_partflow.decode_keep_coords(dataset, latent)
                torch.cuda.synchronize()
                forward_seconds = time.perf_counter() - forward_started
                feature_started = time.perf_counter()
                selected = _part_embedding.coords[:, 0] == 0
                part_features = torch.nn.functional.normalize(
                    _part_embedding.feats[selected].float(), dim=-1
                ).cpu().numpy()
                torch.cuda.synchronize()
                feature_materialization_seconds = time.perf_counter() - feature_started
                (
                    n_vertices,
                    n_faces,
                    mesh_materialization_seconds,
                    mesh_export_seconds,
                ) = _export_whole_mesh(paths["mesh"], meshes[0])
                records[index].update(
                    status="success",
                    n_sparse_voxels=int(coords.shape[0]),
                    n_vertices=n_vertices,
                    n_faces=n_faces,
                    mesh_seconds=time.time() - started,
                    partflow_forward_seconds=forward_seconds,
                    part_feature_materialization_seconds=feature_materialization_seconds,
                    mesh_materialization_seconds=mesh_materialization_seconds,
                    mesh_export_seconds=mesh_export_seconds,
                )
                records[index].pop("error", None)
                records[index].pop("error_stage", None)
                records[index].pop("traceback", None)
                del coords, condition, noise, latent, meshes, _part_embedding, part_features
                torch.cuda.empty_cache()
            except Exception as error:
                records[index].update(
                    status="error",
                    error_stage="mesh",
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(),
                )
                print(f"  [error] {records[index]['error']}", file=sys.stderr, flush=True)
                torch.cuda.empty_cache()
                if args.fail_fast:
                    _write_progress(
                        manifest_path, records, args, ss_checkpoint=ss_checkpoint
                    )
                    raise
            _write_progress(manifest_path, records, args, ss_checkpoint=ss_checkpoint)
    finally:
        del trainer, dataset, sampler
        gc.collect()
        torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--datasets-root", default=str(DEFAULT_DATASETS_ROOT))
    parser.add_argument(
        "--render-directory",
        default=DEFAULT_RENDER_DIRECTORY,
        help="render subdirectory containing manifest.json",
    )
    parser.add_argument(
        "--image",
        action="append",
        help="arbitrary input image without GT; repeat as needed (bypasses render manifests)",
    )
    parser.add_argument(
        "--image-dataset",
        default="wild",
        help="output dataset directory used with --image (default: wild)",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        help="dataset directory name; repeat to select multiple (default: all rendered datasets)",
    )
    parser.add_argument("--uid", action="append", help="exact asset uid; repeat as needed")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run", default=str(DEFAULT_PARTFLOW_RUN), help="PartFlow run directory")
    parser.add_argument("--step", type=int, default=None, help="PartFlow checkpoint (default: latest)")
    parser.add_argument(
        "--partflow-weights",
        choices=("raw", "ema"),
        default="raw",
        help="SLat/PartFlow denoiser weights used for sampling",
    )
    parser.add_argument(
        "--vae-decoder-weights",
        choices=("raw", "ema"),
        default="raw",
        help="part-aware VAE decoder weights used for mesh and feature decoding",
    )
    parser.add_argument(
        "--ss-checkpoint",
        default=DEFAULT_SS_CHECKPOINT,
        help="sparse-structure checkpoint file/run; pass an empty string for stock TRELLIS.2",
    )
    parser.add_argument("--stage", choices=("all", "coords", "mesh"), default="all")
    parser.add_argument("--slat-sampler", choices=("shipped", "plain"), default="shipped")
    parser.add_argument("--steps", type=int, default=12, help="PartFlow SLat sampling steps")
    parser.add_argument("--cfg", type=float, default=7.5, help="PartFlow SLat guidance")
    parser.add_argument("--ss-steps", type=int, default=None, help="structure-flow steps")
    parser.add_argument("--ss-cfg", type=float, default=None, help="structure-flow guidance")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max", type=int, default=None, help="only process the first N selected inputs")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="discover work without loading models")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.world_size <= 0:
        raise ValueError("--world-size must be positive")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("--rank must satisfy 0 <= rank < world-size")
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.ss_steps is not None and args.ss_steps <= 0:
        raise ValueError("--ss-steps must be positive")
    if args.cfg <= 0.0:
        raise ValueError("--cfg must be positive")
    if args.ss_cfg is not None and args.ss_cfg <= 0.0:
        raise ValueError("--ss-cfg must be positive")
    args.ss_checkpoint = args.ss_checkpoint or None


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    datasets_root = Path(args.datasets_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if args.image:
        if args.dataset:
            raise ValueError("--dataset selects render manifests and cannot be combined with --image")
        items = inputs_from_images(args.image, args.image_dataset)
    else:
        items = discover_inputs(datasets_root, args.dataset, args.render_directory)
    items = _select_items(items, args)
    if not items:
        raise ValueError("This rank has no selected inputs")

    records = _initial_records(items, output_root)
    manifest_path = _manifest_path(
        output_root,
        args.rank,
        args.world_size,
        label=args.image_dataset if args.image else None,
    )
    print(
        f"Selected {len(items)} image(s) on rank {args.rank}/{args.world_size}; "
        f"outputs: {output_root}",
        flush=True,
    )
    for dataset in sorted({item.dataset for item in items}):
        count = sum(item.dataset == dataset for item in items)
        print(f"  {dataset}: {count}", flush=True)

    if args.dry_run:
        first_paths = _paths(items[0], output_root)
        print(f"First input:  {items[0].image_path}")
        print(f"First output: {first_paths['mesh']}")
        print("Dry run only; no files or models were changed.")
        return 0

    ss_checkpoint = (
        str(Path(args.ss_checkpoint).expanduser().resolve()) if args.ss_checkpoint else None
    )
    _write_progress(manifest_path, records, args, ss_checkpoint=ss_checkpoint)
    if args.stage in {"all", "coords"}:
        ss_checkpoint = generate_coordinate_caches(
            items, records, args, output_root, manifest_path
        )
    if args.stage in {"all", "mesh"}:
        generate_meshes(
            items, records, args, output_root, manifest_path, ss_checkpoint
        )

    _write_progress(manifest_path, records, args, ss_checkpoint=ss_checkpoint)
    counts = _status_counts(records)
    print(f"Done: {counts}; manifest: {manifest_path}")
    return 1 if counts.get("error", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
