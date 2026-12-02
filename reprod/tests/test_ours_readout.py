#!/usr/bin/env python3
"""CPU-only check: ours_readout (tree once, cut per K) == the paper's readout code, label for label.

Reference = the exact functions the paper ran: reprod/readout_voxel.py::run_one with
variants=("ward_vox26",) (saves face labels) followed by reprod/clean_face_labels.py::one on them.
Input = any cached decoder dump (embedding + raw_vertices .npz, the format of the extractor's
--stage decode cache) and the matching remeshed OBJ.

    CUDA_VISIBLE_DEVICES= python reprod/tests/test_ours_readout.py \
        --dump path/to/asset.npz --remesh path/to/asset.obj \
        --ks 2,10,20,30 --scratch /tmp/readout_check
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # as readout_voxel.py / clean_face_labels.py run

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "reprod" / "timing_sweep"), str(REPO), str(REPO / "reprod")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--remesh", type=Path, required=True)
    parser.add_argument("--dataset", default="PhysX-Mobility")
    parser.add_argument("--uid", default="10239")
    parser.add_argument("--ks", default="2,10,20,30")
    parser.add_argument("--ward-threads", type=int, default=4)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",")]

    from reprod.clean_face_labels import one as clean_one
    from reprod.readout_voxel import run_one
    from reprod.remesh_geometry_like_example import load_mesh
    import ours_readout

    datasets = REPO / "reprod/datasets"
    gt_labels = datasets / args.dataset / f"{args.dataset}_instance_gt" / f"{args.uid}.npy"

    started = time.perf_counter()
    mesh = load_mesh(args.remesh)  # the readout's own loader (OBJ -> float64 Y-up)
    with np.load(args.dump) as dump:
        embedding = np.asarray(dump["embedding"], np.float32)
        raw_vertices = np.asarray(dump["raw_vertices"], np.float32)
    print(f"loaded {len(raw_vertices)} voxels x {embedding.shape[1]}, {len(mesh.faces)} faces "
          f"in {time.perf_counter() - started:.1f}s", flush=True)
    started = time.perf_counter()
    tree = ours_readout.build_tree(np.asarray(mesh.vertices), np.asarray(mesh.faces),
                                   raw_vertices, embedding, ward_threads=args.ward_threads)
    print(f"ours: tree in {time.perf_counter() - started:.1f}s "
          f"(cells {tree.n_cells}, components {tree.graph_components})", flush=True)
    del embedding

    failures = 0
    for k in ks:
        started = time.perf_counter()
        mine = ours_readout.cut(tree, k)
        mine_seconds = time.perf_counter() - started

        save_dir = args.scratch / f"K{k:02d}"
        record = {"dataset": args.dataset, "uid": args.uid, "output_mesh": str(args.remesh),
                  "gt_num_parts": k, "face_labels": str(save_dir / "no_such_file.npy"),
                  "ground_truth_part_labels": str(gt_labels)}
        started = time.perf_counter()
        info = run_one((record, 0.0, args.dump, 3, 50, save_dir, ("ward_vox26",)))
        saved = save_dir / "ward_vox26" / args.dataset / f"{args.uid}.npy"
        cleaned = save_dir / "ward_vox26_clean" / args.dataset / f"{args.uid}.npy"
        stats = clean_one((args.remesh, saved, cleaned, 0.0))  # skin_vox 0 = --keep-skins off (paper)
        ref_seconds = time.perf_counter() - started
        reference = np.load(cleaned)
        same = mine.shape == reference.shape and np.array_equal(mine, reference)
        failures += not same
        print(f"K={k:2d}: identical={same}  dtype ours/ref {mine.dtype}/{reference.dtype}  "
              f"parts {len(np.unique(mine))}/{len(np.unique(reference))}  "
              f"cut {mine_seconds:.2f}s vs reference run_one+clean {ref_seconds:.1f}s  "
              f"(ref vox26 cells {info.get('n_cells')}, clean changed {stats['changed_faces']:.4f})",
              flush=True)
    print("PASS" if not failures else f"FAIL ({failures} K values differ)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
