#!/usr/bin/env python3
"""Generate a compositional 3D asset (separate parts) from a single input image.

Runs TENON's paper pipeline:
  image -> sparse-structure flow (32^3 coords)
        -> co-latent shape flow (12 steps, cfg 7.5)
        -> co-latent VAE decoder (mesh + per-voxel part embeddings)
        -> narrow-band dual contouring remesh (512^3)
        -> 26-neighbor voxel Ward hierarchy (built ONCE)
        -> per-K cut + k=3 face vote + fragment removal
        -> exports assembled.glb, exploded.glb, and per-part PLYs for each requested K.

Example:
  python inference/generate_from_image.py \
      --image path/to/object.png \
      --out outputs/demo_image \
      --ks 4,8,12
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


def rank_labels_by_count(labels):
    """Relabel parts contiguously 0..K-1 in descending face-count order (idempotent)."""
    import numpy as np

    _, inv = np.unique(labels, return_inverse=True)
    k = int(inv.max()) + 1 if len(inv) else 0
    order = np.argsort(-np.bincount(inv, minlength=k), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(k)
    return rank[inv].astype(np.int32)


def export_part_meshes(
    vertices,
    faces,
    labels,
    out_dir: Path,
    explosion: float = 0.25,
) -> None:
    import numpy as np
    import torch
    import trimesh
    from trellis2.trainers.vae.shape_vae_part import _part_id_to_rgb

    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = np.unique(labels)
    k = len(uniq)
    palette = (_part_id_to_rgb(torch.arange(max(int(uniq.max()) + 1, k) if k else 1)).detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)

    center = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    extent = float(np.ptp(vertices, axis=0).max()) or 1.0
    assembled = trimesh.Scene()
    exploded = trimesh.Scene()
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    for p in uniq:
        pid = int(p)
        sel_faces = faces[labels == pid]
        used, f_inv = np.unique(sel_faces.reshape(-1), return_inverse=True)
        v_sub = vertices[used]
        f_sub = f_inv.reshape(-1, 3)
        part_mesh = trimesh.Trimesh(vertices=v_sub, faces=f_sub, process=False)
        color = palette[pid].tolist() + [255]
        part_mesh.visual.material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=color, doubleSided=True, metallicFactor=0.0, roughnessFactor=0.55
        )
        part_mesh.export(parts_dir / f"part_{pid:03d}.ply")
        name = f"part_{pid:03d}"
        assembled.add_geometry(part_mesh, node_name=name, geom_name=name)
        direction = v_sub.mean(axis=0) - center
        norm = float(np.linalg.norm(direction))
        shift = (direction / norm if norm > 1e-8 * extent else np.array([0.0, 1.0, 0.0])) * explosion * extent
        tf = np.eye(4)
        tf[:3, 3] = shift
        exploded.add_geometry(part_mesh, node_name=name, geom_name=name, transform=tf)

    assembled.export(out_dir / "assembled.glb", file_type="glb")
    exploded.export(out_dir / "exploded.glb", file_type="glb")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True, help="Input RGB or RGBA image")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--ks",
        default=None,
        help="Comma-separated part counts to extract from the shared Ward tree (default: 4,8; optional with --auto-k)",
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
    parser.add_argument("--ss-checkpoint", type=Path,
                        default=REPO_ROOT / "checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt")
    parser.add_argument("--partflow-run", type=Path, default=REPO_ROOT / "checkpoints/shape_flow_image")
    parser.add_argument("--partflow-step", type=int, default=250000)
    parser.add_argument("--vae-run", type=Path, default=REPO_ROOT / "checkpoints/vae_512")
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
        help="Sliver-only cleanup threshold: keep disconnected components with >= N faces (e.g. 300 for fine keys)",
    )
    args = parser.parse_args()

    explicit_ks = (
        sorted({int(x) for x in args.ks.split(",") if x.strip()})
        if args.ks is not None
        else ([] if args.auto_k else [4, 8])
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

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, samplers
    from inference import example_parts, infer_partflow, readout
    from inference.remesh import (
        export_obj_atomic,
        prepare_decoded_mesh_like_example,
        remesh_like_example,
    )

    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sparse structure (image -> 32^3 active coords)
    print("[1/4] Generating sparse structure...", flush=True)
    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    ss_ckpt = example_parts._resolve_ss_ckpt(str(args.ss_checkpoint.expanduser().resolve()))
    example_parts._load_ss_ckpt(pipe, ss_ckpt)
    pipe.cuda()
    with Image.open(args.image) as src_img:
        src_img = src_img.copy()
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            processed = pipe.preprocess_image(src_img)
        torch.manual_seed(args.seed)
        cond_ss = pipe.get_cond([processed], 512)
        coords = pipe.sample_sparse_structure(cond_ss, 32, 1, {})
    coords_cpu = coords.detach().to("cpu", torch.int32)
    processed.save(out_dir / "input_preprocessed.png")
    del pipe, cond_ss, coords
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Co-latent shape flow + VAE decode
    print(f"[2/4] Generating co-latent ({len(coords_cpu):,} voxels) & decoding...", flush=True)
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
    print("[3/4] Remeshing geometry...", flush=True)
    v_prep, f_prep = prepare_decoded_mesh_like_example(raw_vertices, raw_faces)
    remesh_v, remesh_f = remesh_like_example(v_prep, f_prep, resolution=512, band=1.0, project=0.0, decimation_target=1_000_000)
    export_obj_atomic(out_dir / "mesh.obj", remesh_v, remesh_f)
    torch.cuda.empty_cache()

    # 4. Build voxel Ward hierarchy once, cut at every requested K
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
        "image": str(args.image),
        "n_sparse_voxels": int(len(coords_cpu)),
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
