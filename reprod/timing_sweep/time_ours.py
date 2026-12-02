#!/usr/bin/env python3
"""Latency of TENON's image -> mesh -> parts pipeline, in memory, at the paper's generation settings.

Settings (Figure 7 / Table 2):

  coords   TRELLIS.2-4B sparse-structure pipeline with TENON's image->coords denoiser
           (checkpoints/ss_flow_image_stage2, step 50k EMA),
           pipeline.json sampler defaults (12 steps, cfg 7.5), seed 0, resolution 32
  shape    TENON shape co-latent flow (checkpoints/shape_flow_image, step 250k EMA),
           FlowEulerGuidanceIntervalSampler, 12 steps, cfg 7.5 (rescale 0.5, interval 0.6-1.0,
           rescale_t 3), seed 0, bf16 autocast
  decode   part-aware VAE decoder EMA (checkpoints/vae_512, step 100k)
           -> mesh + per-voxel (dual-vertex) part embeddings
  remesh   fill_holes(3e-2) + simplify(2^24), narrow-band DC remesh at 512, band 1, project 0,
           simplify to 1M faces (remesh_geometry_like_example.py)
  readout  ward_vox26_clean (ours_readout.py): Ward tree on unit-normalised voxel embeddings with
           26-neighbour lattice adjacency, built ONCE; then per K: cut, k=3 nearest-voxel vote to
           remesh faces, fragment cleanup.  Generation never sees K.

Execution uses the paper's model and sampler settings, with the following timing adaptations:
  * everything stays in memory (no coords/PNG/OBJ/.npz round trips; the one decode feeds both
    the remesh and the voxel readout);
  * two phases in one process, like infer_partflow_testset.py --stage all: all coords first with
    the sparse-structure pipeline resident, which is then released before the shape flow loads (the
    two never co-reside, so each image's peak memory is the max over the two phases);
  * by default the coords models are kept resident on the GPU (pipeline.low_vram=False, unused
    TRELLIS.2 shape/texture models dropped).  --ss-low-vram restores on-demand CPU<->GPU moves.

Per image every stage is torch.cuda.synchronize()-bracketed; model loading, the warm-up image and
all file I/O are excluded (I/O is recorded separately under excluded_seconds).  Peak GPU memory is
torch.cuda.max_memory_allocated (reset per stage) plus a sampled device-wide maximum.

    CUDA_VISIBLE_DEVICES=0 python reprod/timing_sweep/time_ours.py \
        --selection reprod/splits/timing_20_ids.json \
        --output outputs/fig7_timing/rep1/units/ours.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO_ROOT), str(REPO_ROOT / "reprod")]

# Importing the paper's generation script first applies its environment defaults (HF offline,
# expandable_segments allocator, OMP threads, proxy removal) before torch is imported.
import reprod.infer_partflow_testset as paper_gen  # noqa: E402

from timing_common import (  # noqa: E402
    DEFAULT_IMAGE_TIMEOUT,
    DEFAULT_OUTPUT_ROOT,
    EXIT_RELAUNCH,
    MemoryProbe,
    StageTimer,
    UnitStore,
    arm_deadline,
    cuda_info,
    disarm_deadline,
    free_cuda,
    load_selection,
    ordered_items,
    read_json,
)

PAPER = {
    "ss_pipeline": "microsoft/TRELLIS.2-4B",
    "ss_checkpoint": "checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt",
    "ss_resolution": 32,
    "ss_cond_resolution": 512,
    "ss_sampler_params": {},  # = pipeline.json defaults (12 steps, cfg 7.5)
    "partflow_run": "checkpoints/shape_flow_image",
    "partflow_step": 250000,
    "partflow_weights": "ema",
    "vae_decoder_weights": "ema",
    "slat_sampler": "shipped",
    "slat_steps": 12,
    "slat_cfg": 7.5,
    "seed": 0,
    "remesh_resolution": 512,
    "remesh_band": 1.0,
    "remesh_project": 0.0,
    "remesh_decimation_target": 1_000_000,
    "readout": "ward_vox26_clean",
    "projection_k": 3,
}
SS_MODELS = ("sparse_structure_flow_model", "sparse_structure_decoder")
GEN_STAGES = ("coords_preprocess", "coords_cond", "coords_flow", "shape_cond", "shape_flow",
              "decode", "to_host", "remesh")


def check_images(items: list[dict]) -> bool:
    """True when every image has a non-trivial alpha (TRELLIS.2 then skips BiRefNet)."""
    import numpy as np
    from PIL import Image

    for item in items:
        with Image.open(item["image_path"]) as image:
            if image.mode != "RGBA" or np.all(np.asarray(image)[:, :, 3] == 255):
                return False
    return True


def load_ss_pipeline(ss_checkpoint_path: str, low_vram: bool, all_have_alpha: bool):
    import torch
    from inference import example_parts
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(PAPER["ss_pipeline"])
    checkpoint = example_parts._resolve_ss_ckpt(ss_checkpoint_path)
    example_parts._load_ss_ckpt(pipeline, checkpoint)
    if low_vram:
        pipeline.cuda()
        resident = "low_vram=True: models moved to the GPU inside each call"
    else:
        for name in [n for n in pipeline.models if n not in SS_MODELS]:
            del pipeline.models[name]
        gc.collect()
        device = torch.device("cuda")
        pipeline.low_vram = False
        pipeline._device = device
        for name in SS_MODELS:
            pipeline.models[name].to(device)
        pipeline.image_cond_model.to(device)
        if not all_have_alpha:
            pipeline.rembg_model.to(device)
        resident = (f"resident on GPU: {', '.join(SS_MODELS)}, image_cond_model"
                    + ("" if all_have_alpha else ", rembg_model"))
    return pipeline, checkpoint, resident


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection", type=Path, default=REPO_ROOT / "reprod/splits/timing_20_ids.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ROOT / "units" / "ours.json")
    parser.add_argument("--save-root", type=Path, default=DEFAULT_OUTPUT_ROOT / "ours",
                        help="remeshed OBJ / coords / per-K labels (written outside the timed regions)")
    parser.add_argument("--no-save-outputs", action="store_true")
    parser.add_argument("--ss-checkpoint", type=Path, default=REPO_ROOT / PAPER["ss_checkpoint"],
                        help="Fine-tuned image sparse-structure denoiser checkpoint (.pt)")
    parser.add_argument("--partflow-run", type=Path, default=REPO_ROOT / PAPER["partflow_run"],
                        help="Shape co-latent flow checkpoint directory (contains config.json and ckpts/)")
    parser.add_argument("--partflow-step", type=int, default=PAPER["partflow_step"])
    parser.add_argument("--vae-run", type=Path, default=None,
                        help="Optional override for VAE checkpoint directory (defaults to slat_dec_path in partflow config)")
    parser.add_argument("--ks", default="2,4,6,8,10,12,14,16", help="part counts to cut the single Ward tree at")
    parser.add_argument("--image-timeout", type=float, default=DEFAULT_IMAGE_TIMEOUT,
                        help="soft per-image, per-phase timeout (s)")
    parser.add_argument("--ss-low-vram", action="store_true",
                        help="keep TRELLIS.2's on-demand CPU<->GPU model moves in the coords stage")
    parser.add_argument("--readout-threads", type=int, default=1,
                        help="BLAS/OpenMP threads for the CPU readout (paper readout workers: 1)")
    parser.add_argument("--ward-threads", type=int, default=4, help="agglo_cluster_custom n_threads (paper timing: 4)")
    parser.add_argument("--mem-poll-seconds", type=float, default=0.05,
                        help="device-wide memory sampler interval; 0 disables")
    parser.add_argument("--dry-run", action="store_true", help="check settings/files/imports; no CUDA")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.chdir(REPO_ROOT)
    ks = sorted({int(k) for k in args.ks.split(",") if k.strip()})
    if not ks or min(ks) < 1:
        raise SystemExit("--ks must be positive integers")
    if args.vae_run is not None:
        os.environ["TENON_VAE_RUN"] = str(args.vae_run.expanduser().resolve())
    selection = load_selection(args.selection)
    items = ordered_items(selection)
    for item in items:
        ip = Path(item["image_path"])
        if not ip.is_absolute():
            item["image_path"] = str((REPO_ROOT / ip).resolve())
    ss_ckpt = args.ss_checkpoint.expanduser().resolve()
    pf_run = args.partflow_run.expanduser().resolve()
    pf_step = int(args.partflow_step)
    pf_ckpt = pf_run / "ckpts" / f"denoiser_ema0.9999_step{pf_step:07d}.pt"
    for path in (ss_ckpt, pf_run / "config.json", pf_ckpt):
        if not path.is_file():
            raise SystemExit(f"missing: {path}")
    decoder = json.loads((pf_run / "config.json").read_text())["dataset"]["args"]
    vae_dir = Path(os.environ.get("TENON_VAE_RUN") or decoder["slat_dec_path"])
    if not vae_dir.is_absolute():
        vae_dir = (REPO_ROOT / vae_dir).resolve()
    decoder_ckpt = vae_dir / "ckpts" / (
        "decoder_ema0.9999_" + str(decoder["slat_dec_ckpt"]).removeprefix("ema0.9999_") + ".pt")
    if not decoder_ckpt.is_file():
        raise SystemExit(f"missing VAE decoder checkpoint: {decoder_ckpt}")
    all_have_alpha = check_images(items)

    if args.dry_run:
        import importlib
        import importlib.util

        deferred = []
        for module in ("torch", "threadpoolctl", "scipy.spatial", "cumesh", "agglo_cluster_custom",
                       "trellis2.pipelines", "trellis2.modules.sparse", "inference.example_parts",
                       "inference.infer_partflow", "reprod.remesh_geometry_like_example",
                       "reprod.readout_voxel", "reprod.clean_face_labels", "ours_readout"):
            try:
                importlib.import_module(module)
            except RuntimeError as error:
                if "active drivers" not in str(error) or importlib.util.find_spec(module) is None:
                    raise
                deferred.append(module)
        if deferred:
            print(f"located but not imported (need a visible GPU to import): {', '.join(deferred)}")
        print(f"ss_checkpoint: {ss_ckpt}")
        print(f"partflow: {pf_ckpt}")
        print(f"decoder: {decoder_ckpt}")
        print(f"images: warm-up {items[0]['id']} + {len(items) - 1} measured; all RGBA with alpha: {all_have_alpha}")
        print(f"ks: {ks}; output: {args.output}")
        print("dry run: imports OK, no model loaded, no CUDA call made")
        return 0

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from PIL import Image
    from threadpoolctl import threadpool_limits
    from inference import example_parts
    from trellis2.modules.sparse import SparseTensor
    from reprod.remesh_geometry_like_example import (export_obj_atomic, prepare_decoded_mesh_like_example,
                                                   remesh_like_example)
    import ours_readout

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    probe = MemoryProbe(args.mem_poll_seconds or None)
    seed = PAPER["seed"]
    settings = {**PAPER, "ss_checkpoint": str(ss_ckpt), "partflow_run": str(pf_run),
                "partflow_step": pf_step, "vae_decoder_checkpoint": str(decoder_ckpt),
                "ss_low_vram": args.ss_low_vram, "readout_threads": args.readout_threads,
                "ward_threads": args.ward_threads, "mem_poll_seconds": args.mem_poll_seconds,
                "image_timeout_s": args.image_timeout, "generation_stages": list(GEN_STAGES)}
    store = UnitStore(args.output, "ours", selection, ks=ks,
                      settings_key=f"ss_low_vram={args.ss_low_vram};ward_threads={args.ward_threads}",
                      meta={"settings": settings, "selection": str(args.selection.resolve())})
    todo = store.todo()
    if not todo:
        print(f"nothing to do; unit status {store.finish()}")
        return 0
    store.write(load_seconds={})

    def run_guarded(item: dict, phase: str, fn, *fn_args) -> str | None:
        """Run one image's phase with heartbeat + soft deadline; -> None or the failure kind."""
        record = store.records[item["id"]]
        store.beat(item["id"], phase, args.image_timeout)
        kind = None
        try:
            arm_deadline(args.image_timeout)
            try:
                fn(*fn_args)
            finally:
                disarm_deadline()
        except Exception as error:  # noqa: BLE001 -- OOM / timeout / crash are per-image outcomes
            kind = store.fail(record, error, record.get("_stage", phase))
        finally:
            timer = record.pop("_timer", None)
            record.pop("_stage", None)
            if timer is not None:
                record["stages_seconds"].update(timer.seconds)
                record["stage_memory"].update(timer.memory)
            free_cuda()
        store.beat(None)
        store.write()
        return kind

    # ---------------- phase A: image -> coords (sparse-structure pipeline resident) --------------
    started = time.perf_counter()
    pipeline, ss_checkpoint, resident = load_ss_pipeline(str(ss_ckpt), args.ss_low_vram, all_have_alpha)
    torch.cuda.synchronize()
    settings.update(ss_checkpoint_resolved=ss_checkpoint, ss_models=resident)
    store.write(load_seconds={"ss_pipeline": time.perf_counter() - started}, cuda=cuda_info())

    def coords_one(item: dict, record: dict):
        with Image.open(item["image_path"]) as source:
            source_image = source.copy()  # disk read outside the timed region
        timer = StageTimer(probe)
        record["_timer"] = timer

        def preprocess():
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                return pipeline.preprocess_image(source_image)

        processed = timer.run("coords_preprocess", preprocess)

        def ss_condition():
            with torch.inference_mode():
                torch.manual_seed(seed)
                return pipeline.get_cond([processed], PAPER["ss_cond_resolution"])

        ss_cond = timer.run("coords_cond", ss_condition)

        def ss_flow():
            with torch.inference_mode():
                return pipeline.sample_sparse_structure(ss_cond, PAPER["ss_resolution"], 1,
                                                        dict(PAPER["ss_sampler_params"]))

        coords = timer.run("coords_flow", ss_flow)
        record["n_sparse_voxels"] = int(coords.shape[0])
        handoff[item["id"]] = (coords.detach().to("cpu", torch.int32), processed)
        record["status"] = "coords_ready"

    handoff = {}
    for item in todo:
        record = store.start_record(item["id"])
        record.update(stages_seconds={}, stage_memory={}, excluded_seconds={})
        print(f"[coords{' warm-up' if item['warmup'] else ''}] {item['id']}", flush=True)
        probe.start()
        if run_guarded(item, "coords", coords_one, item, record) == "crash":
            return EXIT_RELAUNCH
    pipeline = None
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- phase B: coords -> latent -> mesh + parts ----------------------------------
    started = time.perf_counter()
    load_args = SimpleNamespace(run=str(pf_run), step=pf_step,
                                partflow_weights=PAPER["partflow_weights"],
                                vae_decoder_weights=PAPER["vae_decoder_weights"],
                                slat_sampler=PAPER["slat_sampler"])
    infer_partflow, trainer, config, dataset, sampler, sampler_extra = paper_gen._load_partflow(load_args)
    torch.cuda.synchronize()
    store.extra["load_seconds"]["partflow"] = time.perf_counter() - started
    settings["slat_sampler_extra"] = {k: list(v) if isinstance(v, tuple) else v for k, v in sampler_extra.items()}
    store.write()
    denoiser = trainer.models["denoiser"]

    def autocast_context():
        return (torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
                if trainer.mix_precision_mode == "amp" else torch.autocast("cuda", enabled=False))

    def mesh_one(item: dict, record: dict) -> None:
        coords_cpu, processed = handoff.pop(item["id"])
        processed_rgb = processed.convert("RGB")  # = the paper's PNG reload + convert("RGB")
        timer = StageTimer(probe)
        record["_timer"] = timer

        def shape_cond():
            with torch.inference_mode(), autocast_context():
                return trainer.get_inference_cond(cond=example_parts.cond_from_image(
                    processed_rgb, config.dataset.args.image_size))

        record["_stage"] = "shape_cond"
        condition = timer.run("shape_cond", shape_cond)

        def shape_flow():
            coords = coords_cpu.int().cuda()
            with torch.inference_mode(), autocast_context():
                torch.manual_seed(seed)
                noise = SparseTensor(feats=torch.randn(coords.shape[0], denoiser.in_channels,
                                                       device="cuda"), coords=coords)
                return sampler.sample(denoiser, noise=noise, **condition, steps=PAPER["slat_steps"],
                                      guidance_strength=PAPER["slat_cfg"], **sampler_extra,
                                      verbose=False).samples

        record["_stage"] = "shape_flow"
        latent = timer.run("shape_flow", shape_flow)

        def decode():
            with torch.inference_mode():
                return infer_partflow.decode_keep_coords(dataset, latent)

        record["_stage"] = "decode"
        meshes, part_embedding = timer.run("decode", decode)

        def to_host():
            with torch.inference_mode():
                mesh = meshes[0]
                selected = part_embedding.coords[:, 0] == 0
                embedding = functional.normalize(part_embedding.feats[selected].float(), dim=-1).cpu().numpy()
                raw_vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32)
                raw_faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
            return embedding, raw_vertices, raw_faces

        record["_stage"] = "to_host"
        embedding, raw_vertices, raw_faces = timer.run("to_host", to_host)
        if len(embedding) != len(raw_vertices):
            raise ValueError(f"{len(embedding)} embeddings for {len(raw_vertices)} vertices")
        # Housekeeping (not latency): the paper remeshed in a separate process, so free the decoder
        # outputs first rather than let them inflate the remesh stage's peak.
        tick = time.perf_counter()
        condition = latent = meshes = part_embedding = None  # captured by the closures above
        gc.collect()
        torch.cuda.empty_cache()
        housekeeping = time.perf_counter() - tick

        def remesh():
            vertices, faces = prepare_decoded_mesh_like_example(raw_vertices, raw_faces)
            return remesh_like_example(vertices, faces, resolution=PAPER["remesh_resolution"],
                                       band=PAPER["remesh_band"], project=PAPER["remesh_project"],
                                       decimation_target=PAPER["remesh_decimation_target"])

        record["_stage"] = "remesh"
        remesh_vertices, remesh_faces = timer.run("remesh", remesh)
        tick = time.perf_counter()
        gc.collect()
        torch.cuda.empty_cache()
        housekeeping += time.perf_counter() - tick

        record["_stage"] = "readout"
        cut_seconds, produced, labels_by_k = {}, {}, {}
        with threadpool_limits(limits=args.readout_threads):
            tree = timer.run("readout_tree", ours_readout.build_tree, remesh_vertices, remesh_faces,
                             raw_vertices, embedding, args.ward_threads)
            del embedding
            for k in ks:
                labels = timer.run(f"cut_K{k:02d}", ours_readout.cut, tree, k)
                cut_seconds[str(k)] = timer.seconds.pop(f"cut_K{k:02d}")
                produced[str(k)] = int(len(np.unique(labels)))
                labels_by_k[k] = labels
        stages = {**record["stages_seconds"], **timer.seconds}  # coords_* come from phase A
        generation = sum(stages[name] for name in GEN_STAGES)
        memory = {**record["stage_memory"], **timer.memory}
        coords_peaks = [m["peak_alloc_gb"] for name, m in memory.items() if name.startswith("coords_")]
        mesh_peaks = [m["peak_alloc_gb"] for name, m in memory.items() if not name.startswith("coords_")]
        device_peaks = [m["peak_device_used_gb"] for m in memory.values() if "peak_device_used_gb" in m]
        record.update(
            status="success",
            cut_seconds=cut_seconds,
            produced_parts=produced,
            latency_seconds={
                "generation": generation,
                "readout_tree": stages["readout_tree"],
                "by_k": {key: generation + stages["readout_tree"] + value
                         for key, value in cut_seconds.items()},
            },
            peak_alloc_gb=max(coords_peaks + mesh_peaks),
            peak_alloc_gb_coords_phase=max(coords_peaks) if coords_peaks else None,
            peak_alloc_gb_mesh_phase=max(mesh_peaks) if mesh_peaks else None,
            peak_device_used_gb=max(device_peaks) if device_peaks else None,
            n_raw_vertices=int(len(raw_vertices)),
            n_raw_faces=int(len(raw_faces)),
            n_remesh_faces=int(len(remesh_faces)),
            n_voxel_cells=tree.n_cells,
            voxel_graph_components=tree.graph_components,
        )
        record["excluded_seconds"]["housekeeping"] = housekeeping
        if not args.no_save_outputs:
            tick = time.perf_counter()
            base = Path(item["dataset"]) / item["uid"]
            export_obj_atomic(args.save_root / "remeshed" / base.with_suffix(".obj"),
                              remesh_vertices, remesh_faces)
            coords_path = args.save_root / "coords" / base.with_suffix(".npz")
            coords_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(coords_path, coords=coords_cpu.numpy())
            for k, labels in labels_by_k.items():
                path = args.save_root / "labels" / f"K{k:02d}" / base.with_suffix(".npy")
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, labels)
            record["excluded_seconds"]["save_outputs"] = time.perf_counter() - tick
        print(f"  generation {generation:.2f}s  tree {stages['readout_tree']:.2f}s  cuts "
              + " ".join(f"K{k}={v:.2f}s" for k, v in cut_seconds.items())
              + f"  peak alloc {record['peak_alloc_gb']:.1f} GB  parts {produced}", flush=True)

    for item in todo:
        if item["id"] not in handoff:
            continue  # its coords phase failed (recorded)
        print(f"[mesh{' warm-up' if item['warmup'] else ''}] {item['id']}", flush=True)
        if run_guarded(item, "mesh", mesh_one, item, store.records[item["id"]]) == "crash":
            return EXIT_RELAUNCH
    probe.stop()
    print(f"unit status {store.finish()}: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
