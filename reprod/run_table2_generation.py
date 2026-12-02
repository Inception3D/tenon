#!/usr/bin/env python3
"""Reproduce TENON's single-image part generation numbers (Table 2, 406 test assets).

Runs the exact paper evaluation pipeline on the 406 decontaminated test assets
(reprod/splits/generation_406_ids.txt):
  1. Image -> sparse-structure coords -> co-latent shape flow -> raw mesh (12 steps, cfg 7.5, seed 0)
  2. Narrow-band dual contouring remesh at 512^3 (decimation target 1M faces)
  3. Decode per-voxel part embeddings (.decode_cache)
  4. Whole-object geometry evaluation (CD, F1@0.1, F1@0.05 with best 90-deg yaw)
  5. 26-neighbor voxel Ward clustering -> k=3 majority vote to remeshed faces
  6. Iterative fragment removal (clean_face_labels.py)
  7. Per-part PLY export + Hungarian part-level evaluation (Part CD, F1@0.1, F1@0.05)

Example:
  python reprod/run_table2_generation.py \
      --ss-checkpoint checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt \
      --partflow-run checkpoints/shape_flow_image \
      --partflow-step 250000 \
      --vae-run checkpoints/vae_512 \
      --gpus 0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run_cmd(cmd: list[str], env_extra: dict[str, str] | None = None) -> None:
    full = [PYTHON, *cmd]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env_extra or {})}
    print("+", " ".join(full), flush=True)
    subprocess.run(full, cwd=REPO_ROOT, env=env, check=True)


def run_sharded(
    gpus: list[str],
    base_cmd: list[str],
    log_dir: Path,
    stage: str,
    env_extra: dict[str, str] | None = None,
    tolerate_asset_errors: bool = False,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    world = len(gpus)
    procs = []
    for rank, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1", **(env_extra or {})}
        cmd = [PYTHON, *base_cmd, "--rank", str(rank), "--world-size", str(world)]
        log_f = (log_dir / f"{stage}_rank{rank}.log").open("wb")
        print(f"+ [GPU {gpu}] {stage} rank {rank}/{world}", flush=True)
        procs.append((rank, subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))
    failed = []
    for rank, proc, log_f in procs:
        code = proc.wait()
        log_f.close()
        if code == 1 and tolerate_asset_errors:
            continue
        if code != 0:
            failed.append((rank, code))
    if failed:
        raise RuntimeError(f"Stage '{stage}' failed on ranks {failed}; inspect logs in {log_dir}")


def merge_manifests(root: Path, world: int) -> Path:
    dest = root / "manifest_merged.json"
    cmd = ["reprod/merge_generation_manifests.py"]
    for rank in range(world):
        name = "manifest.json" if world == 1 else f"manifest_rank{rank:03d}_of_{world:03d}.json"
        cmd += ["--input", str(root / name)]
    cmd += ["--output", str(dest)]
    run_cmd(cmd)
    return dest


def build_parts_recon_manifest(remesh_manifest: Path, datasets_root: Path, dest: Path) -> Path:
    """Create the metadata manifest expected by readout_voxel.py and export_label_parts.py
    directly from the remesh manifest and GT instance labels (no redundant face-Ward pass)."""
    import numpy as np

    payload = json.loads(remesh_manifest.read_text(encoding="utf-8"))
    out_records = []
    for rec in payload["records"]:
        if rec.get("status") != "success":
            continue
        ds, uid = rec["dataset"], rec["uid"]
        gt_path = datasets_root / ds / f"{ds}_instance_gt" / f"{uid}.npy"
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing GT instance labels: {gt_path}")
        gt_ids = np.unique(np.load(gt_path, mmap_mode="r"))
        gt_k = int(np.count_nonzero(gt_ids >= 0))
        out_records.append({
            **rec,
            "gt_num_parts": gt_k,
            "ground_truth_part_labels": str(gt_path),
            "face_labels": "",
        })
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"records": out_records}, indent=2) + "\n", encoding="utf-8")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ss-checkpoint", type=Path,
                        default=REPO_ROOT / "checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt")
    parser.add_argument("--partflow-run", type=Path, default=REPO_ROOT / "checkpoints/shape_flow_image")
    parser.add_argument("--partflow-step", type=int, default=250000)
    parser.add_argument("--vae-run", type=Path, default=REPO_ROOT / "checkpoints/vae_512")
    parser.add_argument("--datasets-root", type=Path, default=REPO_ROOT / "reprod/datasets")
    parser.add_argument("--ids-file", type=Path, default=REPO_ROOT / "reprod/splits/generation_406_ids.txt")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/table2_generation")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs, e.g. 0 or 0,1,2,3")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4),
                        help="CPU workers for readout, fragment removal, and metric evaluation")
    args = parser.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    world = len(gpus)
    ss_ckpt = args.ss_checkpoint.expanduser().resolve()
    pf_run = args.partflow_run.expanduser().resolve()
    vae_run = args.vae_run.expanduser().resolve()
    datasets_root = args.datasets_root.expanduser().resolve()
    out = args.output_root.expanduser().resolve()
    logs = out / "logs"

    ids = [
        line.strip()
        for line in args.ids_file.expanduser().read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    uids = [i.split("/", 1)[1] for i in ids]
    uid_args = [tok for u in uids for tok in ("--uid", u)]

    env_extra = {"TENON_VAE_RUN": str(vae_run)}
    sampling = ["--slat-sampler", "shipped", "--steps", "12", "--cfg", "7.5", "--seed", "0"]
    weights = ["--partflow-weights", "ema", "--vae-decoder-weights", "ema"]

    raw_dir = out / "raw"
    remesh_dir = out / "remeshed"
    vox_dir = out / "parts_vox"
    recon_dir = out / "parts_meta"
    labels_dir = out / "voxel_labels"
    clean_labels_dir = labels_dir / "ward_vox26_clean"
    parts_clean_dir = out / "parts_gt_k_vox26_clean"
    full_metrics_dir = out / "metrics_full"
    part_metrics_path = out / "metrics_part_vox26_clean" / "ours.json"

    # 1. Image -> coords -> SLat -> raw mesh
    run_sharded(
        gpus,
        ["reprod/infer_partflow_testset.py", "--datasets-root", str(datasets_root),
         "--output-root", str(raw_dir), "--run", str(pf_run), "--step", str(args.partflow_step),
         *weights, "--ss-checkpoint", str(ss_ckpt), "--stage", "all", *sampling, *uid_args],
        logs, "generation", env_extra=env_extra, tolerate_asset_errors=True,
    )
    raw_manifest = merge_manifests(raw_dir, world)

    # 2. Narrow-band dual contouring remesh at 512^3
    run_sharded(
        gpus,
        ["reprod/remesh_partflow_testset.py", "--input-root", str(raw_dir),
         "--output-root", str(remesh_dir), "--source-manifest", str(raw_manifest),
         "--resolution", "512", "--fail-fast"],
        logs, "remesh",
    )
    remesh_manifest = merge_manifests(remesh_dir, world)

    # 3. Decode per-voxel part embeddings (.decode_cache)
    run_sharded(
        gpus,
        ["reprod/extract_partflow_parts_testset.py", "--datasets-root", str(datasets_root),
         "--source-manifest", str(raw_manifest), "--remesh-manifest", str(remesh_manifest),
         "--output-root", str(vox_dir), "--stage", "decode",
         "--run", str(pf_run), "--step", str(args.partflow_step), *weights, *sampling,
         "--cluster", "tree", "--max-gt-parts", "16", "--projection-k", "3", "--smooth-remesh", "0",
         *uid_args],
        logs, "decode", env_extra=env_extra, tolerate_asset_errors=True,
    )

    recon_manifest = build_parts_recon_manifest(remesh_manifest, datasets_root, recon_dir / "manifest_merged.json")

    # 4. Whole-object geometry metrics (CD, F1@0.1, F1@0.05) + best 90-deg yaw
    run_cmd([
        "reprod/run_geometry_benchmark.py", "--method", f"ours={recon_manifest}",
        "--output-root", str(full_metrics_dir), "--jobs", str(min(8, args.workers)), "--workers", "2",
    ])

    # 5. 26-neighbor voxel Ward clustering -> k=3 vote to remeshed faces
    run_cmd([
        "reprod/readout_voxel.py", "--recon-root", str(recon_dir),
        "--whole-metrics", str(full_metrics_dir / "ours.json"),
        "--dump-dir", str(vox_dir / ".decode_cache"),
        "--save-labels", str(labels_dir),
        "--output", str(out / "voxel_readout_vox26.json"),
        "--variants", "ward_vox26", "--projection-k", "3", "--workers", str(args.workers),
    ])

    # 6. Iterative fragment removal
    run_cmd([
        "reprod/clean_face_labels.py", "--mesh-root", str(remesh_dir),
        "--labels-root", str(labels_dir / "ward_vox26"),
        "--output-root", str(clean_labels_dir),
        "--workers", str(args.workers),
    ])

    # 7. Export per-part PLYs + score Hungarian part-level geometry
    run_cmd([
        "reprod/export_label_parts.py", "--parts-manifest", str(recon_manifest),
        "--labels-root", str(clean_labels_dir),
        "--output-root", str(parts_clean_dir),
    ])
    part_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    run_cmd([
        "reprod/evaluate_generated_parts.py",
        "--manifest", str(parts_clean_dir / "manifest_merged.json"),
        "--datasets-root", str(datasets_root),
        "--whole-metrics", str(full_metrics_dir / "ours.json"),
        "--output", str(part_metrics_path),
        "--workers", str(args.workers), "--fail-fast", "--no-resume",
    ])

    full = json.loads((full_metrics_dir / "ours.json").read_text(encoding="utf-8"))["mean"]
    part = json.loads(part_metrics_path.read_text(encoding="utf-8"))["summary"]
    summary = {
        "n_assets": part["count"],
        "full_object": {
            "CD": round(full["CD"], 4),
            "F1@0.1": round(full["F1-0.1"], 4),
            "F1@0.05": round(full["F1-0.05"], 4),
        },
        "part_level": {
            "CD": round(part["matched_cd"], 4),
            "F1@0.1": round(part["count_penalized_f1@0.1"], 4),
            "F1@0.05": round(part["count_penalized_f1@0.05"], 4),
        },
    }
    (out / "table2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== TENON Single-Image Part Generation Results (Table 2) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
