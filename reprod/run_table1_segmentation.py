#!/usr/bin/env python3
"""Reproduce TENON's class-agnostic part segmentation numbers (Table 1 & Table 3).

Runs the full evaluation pipeline on PhysX-Mobility (438 assets, K=2..19) and/or
PhysicalAI-SimReady-Warehouse-01 (86 assets, K=2..120):
  1. Prepare 512^3 O-Voxel flexible dual grids (cached under <data>/vae_dual_grid_512)
  2. Encode + decode with the co-latent Shape VAE, project k=3 nearest voxel embeddings
     to benchmark mesh faces, and run face-adjacency-constrained Ward clustering
  3. Score Best-K category-macro mIoU (eval_parts.py evaluate)
  4. Score GT-K one-to-one Hungarian category-macro mIoU (eval_parts_gt_k.py run)

Examples:
  # Table 1 (100K EMA weights):
  python reprod/run_table1_segmentation.py \
      --run checkpoints/vae_512 --step 100000 --weights ema --gpus 0

  # Table 3 ablation (10K raw weights):
  python reprod/run_table1_segmentation.py \
      --run outputs/vae_ablation_frozen --step 10000 --weights raw --gpus 0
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

BENCHMARKS = {
    "physx": ("PhysX-Mobility", 2, 19),
    "simready": ("PhysicalAI-SimReady-Warehouse-01", 2, 120),
}


def run_sharded(gpus: list[str], base_cmd: list[str], log_dir: Path, stage: str) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    world = len(gpus)
    procs = []
    for rank, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
        cmd = [PYTHON, *base_cmd, "--rank", str(rank), "--world-size", str(world)]
        log_f = (log_dir / f"{stage}_rank{rank}.log").open("wb")
        print(f"+ [GPU {gpu}] {' '.join(cmd)}", flush=True)
        procs.append((rank, subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))
    failed = []
    for rank, proc, log_f in procs:
        code = proc.wait()
        log_f.close()
        if code != 0:
            failed.append((rank, code))
    if failed:
        raise RuntimeError(f"Stage '{stage}' failed on ranks {failed}; inspect logs in {log_dir}")


def run_single(cmd: list[str]) -> None:
    full = [PYTHON, *cmd]
    print("+", " ".join(full), flush=True)
    subprocess.run(full, cwd=REPO_ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=REPO_ROOT / "checkpoints/vae_512",
                        help="VAE checkpoint directory containing config.json and ckpts/")
    parser.add_argument("--step", type=int, default=100000, help="Checkpoint step (100000 for Table 1, 10000 for Table 3)")
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema",
                        help="ema for Table 1; raw for Table 3 (10K ablations)")
    parser.add_argument("--datasets-root", type=Path, default=REPO_ROOT / "reprod/datasets")
    parser.add_argument("--datasets", nargs="+", choices=("physx", "simready"), default=["physx", "simready"])
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/table1_segmentation")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs, e.g. 0 or 0,1,2,3")
    parser.add_argument("--projection-k", type=int, default=3)
    parser.add_argument("--skip-prepare", action="store_true", help="Reuse existing vae_dual_grid_512 caches")
    args = parser.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_dir = args.run.expanduser().resolve()
    out_root = args.output_root.expanduser().resolve() / f"{run_dir.name}_step{args.step:07d}_{args.weights}"
    eval_parts = "reprod/baseline_inference_vae/eval_parts.py"
    eval_gt_k = "reprod/baseline_inference_vae/eval_parts_gt_k.py"

    summary_rows = []
    for key in args.datasets:
        ds_name, k_min, k_max = BENCHMARKS[key]
        data_dir = (args.datasets_root / ds_name).expanduser().resolve()
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Prepared benchmark directory not found: {data_dir}")
        grid_dir = data_dir / "vae_dual_grid_512"
        ds_out = out_root / ds_name
        logs = ds_out / "logs"

        if not args.skip_prepare:
            run_sharded(
                gpus,
                [eval_parts, "prepare", "--data", str(data_dir), "--grid-dir", str(grid_dir),
                 "--resolution", "512", "--resume"],
                logs,
                "prepare",
            )

        run_sharded(
            gpus,
            [eval_parts, "run", "--data", str(data_dir), "--grid-dir", str(grid_dir),
             "--run", str(run_dir), "--step", str(args.step), "--weights", args.weights,
             "--out", str(ds_out), "--projection-k", str(args.projection_k),
             "--methods", "ward", "--min-clusters", str(k_min), "--max-clusters", str(k_max),
             "--cache-face-features", "--resume"],
            logs,
            "infer_ward",
        )

        method_dir = ds_out / f"k{args.projection_k}_ward"
        pred_dir = method_dir / "cluster_out"
        feat_dir = ds_out / f"k{args.projection_k}_face_features"

        run_single([
            eval_parts, "evaluate", "--data", str(data_dir), "--pred-dir", str(pred_dir),
            "--min-clusters", str(k_min), "--max-clusters", str(k_max),
        ])

        run_single([
            eval_gt_k, "run", "--data", str(data_dir), "--pred-dir", str(pred_dir),
            "--feature-dir", str(feat_dir),
        ])

        best_k_json = json.loads((method_dir / "summary.json").read_text(encoding="utf-8"))
        gt_k_json = json.loads((method_dir / "gt_k" / "summary_one_to_one.json").read_text(encoding="utf-8"))
        summary_rows.append({
            "dataset": ds_name,
            "assets": best_k_json.get("clean_assets"),
            "best_k_miou": round(float(best_k_json["clean_category_macro_miou"]), 2),
            "gt_k_miou": round(float(gt_k_json["clean_category_macro_miou"]), 2),
        })

    print("\n=== TENON Segmentation Results (Category-Macro Face mIoU %) ===", flush=True)
    for row in summary_rows:
        print(
            f"  {row['dataset']:36s} (N={row['assets']:3d}):  "
            f"Best-K = {row['best_k_miou']:5.2f}   GT-K = {row['gt_k_miou']:5.2f}",
            flush=True,
        )
    summary_path = out_root / "table1_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
