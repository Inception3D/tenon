#!/usr/bin/env python3
"""Automatically select a natural part count K for an in-the-wild TENON output.

Works on any output directory produced by:
  * ``inference/generate_from_image.py``
  * ``inference/generate_from_pointcloud.py``
  * ``inference/segment_mesh.py`` (pass either ``<out>/res512`` or ``<out>``)

Heuristic rule (using ``mesh.obj``, ``ward_merge_costs.npy``, and ``face_labels_kXX.npy``):
  1. Compute the running-maximum Ward merge costs (connectivity-constrained Ward
     distances are not strictly monotone) and score each K by the merge-cost gap:
         gap(K) = cost(K -> K - 1) / cost(K + 1 -> K)
     A large ratio indicates a natural cut in the part-embedding dendrogram.
  2. Reject any K containing nested-shell parts (two parts whose face centroids
     both lie within ``--shell-vox`` voxels at 512^3 of each other's surface,
     typically inner/outer remesh skins that duplicate when exploded).
  3. Among remaining valid K in ``[--k-min, --k-max]``, pick the largest ``gap(K)``
     as ``best_k`` and keep the top ``--top`` candidates.

Writes ``best_k.json`` into the target output directory with the full per-K table
so users can inspect or override the selection by eye.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def nested_pairs(
    centroids: np.ndarray,
    area: np.ndarray,
    labels: np.ndarray,
    shell_vox: float,
    sample: int = 20000,
    seed: int = 0,
) -> list[list[float | int]]:
    """Detect pairs of parts that form nested inner/outer shells within ``shell_vox`` voxels."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(labels, return_inverse=True)
    part_areas = np.bincount(inv, weights=area)
    order = np.argsort(-part_areas)  # report in area-rank order
    pts = []
    for idx in order:
        c = centroids[inv == idx]
        pts.append(c if len(c) <= sample else c[rng.choice(len(c), sample, replace=False)])
    trees = [cKDTree(x) for x in pts]
    found: list[list[float | int]] = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            d_ij = float(np.median(trees[j].query(pts[i])[0]) * 512.0)
            if d_ij >= shell_vox:
                continue
            d_ji = float(np.median(trees[i].query(pts[j])[0]) * 512.0)
            if d_ji < shell_vox:
                found.append([i, j, round(d_ij, 2), round(d_ji, 2)])
    return found


def select_from_labels(
    centroids: np.ndarray,
    area: np.ndarray,
    ward_merge_costs: np.ndarray,
    labels_by_k: dict[int, np.ndarray],
    *,
    k_min: int = 3,
    k_max: int = 16,
    shell_vox: float = 6.0,
    top: int = 3,
    out_json: Path | None = None,
) -> dict:
    """Rank candidate K cuts in memory using Ward merge-cost gap + nested-shell rejection."""
    costs = np.maximum.accumulate(np.asarray(ward_merge_costs, dtype=np.float64).ravel())
    total_area = max(float(area.sum()), 1e-12)
    rows = []
    for k in range(k_min, k_max + 1):
        if k not in labels_by_k or k > len(costs) or k < 2:
            continue
        labels = np.asarray(labels_by_k[k])
        uniq, inv = np.unique(labels, return_inverse=True)
        frac = np.bincount(inv, weights=area) / total_area
        gap = float(costs[-(k - 1)] / max(float(costs[-k]), 1e-12))
        rows.append(
            {
                "k": int(k),
                "actual_parts": int(len(uniq)),
                "gap": round(gap, 3),
                "nested_pairs": nested_pairs(centroids, area, labels, shell_vox),
                "smallest_part_pct": round(100.0 * float(frac.min()), 2),
            }
        )
    if not rows:
        raise ValueError(
            f"No eligible K cuts found in [{k_min}, {k_max}] "
            f"(available cuts: {sorted(labels_by_k.keys())}, merge_costs len: {len(costs)})"
        )
    valid = sorted([r for r in rows if not r["nested_pairs"]], key=lambda r: -r["gap"])
    rest = sorted([r for r in rows if r["nested_pairs"]], key=lambda r: -r["gap"])
    candidates = [int(r["k"]) for r in (valid + rest)[: max(1, int(top))]]
    result = {
        "best_k": candidates[0],
        "candidates": candidates,
        "rule": "max Ward gap (running-max costs) among K without nested-shell parts",
        "all_rejected": not valid,
        "k_range": [int(k_min), int(k_max)],
        "shell_vox": float(shell_vox),
        "table": rows,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _resolve_target_dir(target_dir: Path) -> Path:
    """Allow passing either an output dir with mesh.obj or a segment_mesh.py parent dir."""
    target_dir = target_dir.expanduser().resolve()
    if (target_dir / "mesh.obj").is_file() and (target_dir / "ward_merge_costs.npy").is_file():
        return target_dir
    for sub in sorted(target_dir.glob("res*")):
        if (sub / "mesh.obj").is_file() and (sub / "ward_merge_costs.npy").is_file():
            return sub
    return target_dir


def select(
    res_dir: Path,
    k_min: int = 3,
    k_max: int = 16,
    shell_vox: float = 6.0,
    top: int = 3,
) -> dict:
    """Run auto-K selection on a saved TENON output directory and write ``best_k.json``."""
    import trimesh

    target_dir = _resolve_target_dir(res_dir)
    mesh_path = target_dir / "mesh.obj"
    costs_path = target_dir / "ward_merge_costs.npy"
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Missing mesh.obj in {target_dir}")
    if not costs_path.is_file():
        raise FileNotFoundError(f"Missing ward_merge_costs.npy in {target_dir}")

    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    centroids, area = mesh.triangles_center, mesh.area_faces
    costs = np.load(costs_path)
    labels_by_k: dict[int, np.ndarray] = {}
    for k in range(k_min, k_max + 1):
        path = target_dir / f"face_labels_k{k:02d}.npy"
        if path.is_file():
            labels_by_k[k] = np.load(path)
    return select_from_labels(
        centroids,
        area,
        costs,
        labels_by_k,
        k_min=k_min,
        k_max=k_max,
        shell_vox=shell_vox,
        top=top,
        out_json=target_dir / "best_k.json",
    )


def print_summary(result: dict) -> None:
    for r in result["table"]:
        flag = "nested" if r["nested_pairs"] else ""
        print(
            f"  K={r['k']:2d}  gap {r['gap']:6.3f}  smallest {r['smallest_part_pct']:5.2f}%  {flag}",
            flush=True,
        )
    suffix = "  (every K had nested shells)" if result["all_rejected"] else ""
    print(f"Auto-selected best K = {result['best_k']}, candidates = {result['candidates']}{suffix}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("res_dir", type=Path, help="Output directory containing mesh.obj, ward_merge_costs.npy, and face_labels_kXX.npy")
    parser.add_argument("--k-min", type=int, default=3, help="Minimum candidate K (default: 3)")
    parser.add_argument("--k-max", type=int, default=16, help="Maximum candidate K (default: 16)")
    parser.add_argument("--shell-vox", type=float, default=6.0, help="Nested-shell rejection distance in 512-voxel units (default: 6.0)")
    parser.add_argument("--top", type=int, default=3, help="Number of top candidate K values to report (default: 3)")
    args = parser.parse_args()
    result = select(args.res_dir, args.k_min, args.k_max, args.shell_vox, args.top)
    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
