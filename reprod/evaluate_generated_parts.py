#!/usr/bin/env python3
"""Evaluate generated part meshes with whole-object alignment and Hungarian matching.

Each complete prediction and GT object is independently centered/scaled once.  One
whole-object yaw is then applied to every predicted part.  Pairwise part Chamfer
distances determine a Hungarian assignment; the same fixed assignment is used for
CD and F1.  No part receives an independent rigid alignment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reprod.evaluate_geometry import (  # noqa: E402
    _rotation_matrix,
    evaluate_meshes,
    gt_to_y_up,
    load_triangle_mesh,
    rotate_mesh,
    sample_surface_points,
)


DEFAULT_THRESHOLDS = (0.1, 0.05)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_records(paths: Sequence[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    by_id: dict[tuple[str, str], dict[str, Any]] = {}
    resolved_paths = []
    for path in paths:
        path = path.expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError(f"Manifest has no records list: {path}")
        resolved_paths.append(str(path))
        for record in records:
            if record.get("status") != "success":
                continue
            key = (str(record["dataset"]), str(record["uid"]))
            if key in by_id:
                raise ValueError(f"Duplicate record across manifests: {key[0]}/{key[1]}")
            by_id[key] = record
    return [by_id[key] for key in sorted(by_id)], resolved_paths


def _whole_yaws(path: Path | None, gt_frame: str) -> dict[tuple[str, str], float]:
    if path is None:
        return {}
    payload = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    output = {}
    for record in payload.get("results", []):
        if record.get("status") != "success":
            continue
        # A yaw chosen against GT in the other frame is meaningless here.
        if record.get("gt_frame", "native") != gt_frame:
            raise ValueError(
                f"{path}: {record.get('id')} was scored with gt_frame="
                f"{record.get('gt_frame', 'native')!r}, expected {gt_frame!r}"
            )
        metrics = record.get("metrics", {})
        selected = metrics.get("selected", {})
        if "yaw_degrees" in selected:
            output[(str(record["dataset"]), str(record["uid"]))] = float(
                selected["yaw_degrees"]
            )
    return output


def _normalization(mesh: trimesh.Trimesh) -> tuple[np.ndarray, float]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("Mesh has invalid vertices")
    bounds_min, bounds_max = vertices.min(axis=0), vertices.max(axis=0)
    extent = float((bounds_max - bounds_min).max())
    if not math.isfinite(extent) or extent <= np.finfo(np.float64).eps:
        raise ValueError("Mesh has a degenerate bounding box")
    return (bounds_min + bounds_max) * 0.5, extent


def _transform_mesh(
    mesh: trimesh.Trimesh,
    center: np.ndarray,
    extent: float,
    rotation: np.ndarray | None = None,
) -> trimesh.Trimesh:
    output = mesh.copy()
    vertices = (np.asarray(output.vertices, dtype=np.float64) - center) / extent
    if rotation is not None:
        vertices = vertices @ rotation.T
    output.vertices = vertices
    if not math.isfinite(float(output.area)) or output.area <= 0:
        raise ValueError("Part mesh has no positive-area surface")
    return output


def _compact_submesh(
    vertices: np.ndarray, faces: np.ndarray, mask: np.ndarray
) -> trimesh.Trimesh:
    selected = faces[mask]
    if not len(selected):
        raise ValueError("Part label has no faces")
    used, inverse = np.unique(selected.reshape(-1), return_inverse=True)
    return trimesh.Trimesh(
        vertices=vertices[used], faces=inverse.reshape(-1, 3), process=False
    )


def _load_gt_parts(
    datasets_root: Path, dataset: str, uid: str, native_gt_frame: bool = False
) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh], Path]:
    mesh_path = datasets_root / dataset / f"{dataset}_mesh" / f"{uid}.glb"
    labels_path = datasets_root / dataset / f"{dataset}_instance_gt" / f"{uid}.npy"
    whole = load_triangle_mesh(mesh_path)
    if not native_gt_frame:
        whole = rotate_mesh(whole, gt_to_y_up(dataset))
    labels = np.asarray(np.load(labels_path), dtype=np.int64).reshape(-1)
    vertices = np.asarray(whole.vertices, dtype=np.float64)
    faces = np.asarray(whole.faces, dtype=np.int64)
    if len(labels) != len(faces):
        raise ValueError(
            f"{dataset}/{uid}: {len(labels)} GT labels for {len(faces)} faces"
        )
    part_ids = np.unique(labels)
    part_ids = part_ids[part_ids >= 0]
    parts = [_compact_submesh(vertices, faces, labels == part_id) for part_id in part_ids]
    return whole, parts, labels_path


def _load_pred_parts(record: dict[str, Any]) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh]]:
    paths = [Path(path).expanduser().resolve() for path in record.get("output_parts", []) if path]
    if not paths:
        raise ValueError("Record has no output_parts")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing predicted part files: {missing[:3]}")
    parts = [load_triangle_mesh(path) for path in paths]
    whole_path = Path(str(record["output_mesh"])).expanduser().resolve()
    whole = load_triangle_mesh(whole_path) if whole_path.is_file() else trimesh.util.concatenate(parts)
    return whole, parts


def _seed(base: int, asset_id: str, side: str, part_index: int) -> int:
    digest = hashlib.blake2b(
        f"{base}|{asset_id}|{side}|{part_index}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def _pair_metrics(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    thresholds: Sequence[float],
    workers: int,
) -> dict[str, Any]:
    pred_to_gt = cKDTree(ground_truth).query(predicted, workers=workers)[0]
    gt_to_pred = cKDTree(predicted).query(ground_truth, workers=workers)[0]
    result: dict[str, Any] = {
        "cd": float(pred_to_gt.mean() + gt_to_pred.mean()),
        "pred_to_gt": float(pred_to_gt.mean()),
        "gt_to_pred": float(gt_to_pred.mean()),
        "f1": {},
    }
    for threshold in thresholds:
        precision = float(np.mean(pred_to_gt <= threshold))
        recall = float(np.mean(gt_to_pred <= threshold))
        denominator = precision + recall
        result["f1"][f"{threshold:g}"] = {
            "precision": precision,
            "recall": recall,
            "f1": 0.0 if denominator == 0 else 2 * precision * recall / denominator,
        }
    return result


def _evaluate_asset(
    record: dict[str, Any],
    datasets_root: Path,
    samples_per_part: int,
    whole_alignment_samples: int,
    thresholds: Sequence[float],
    base_seed: int,
    workers: int,
    known_yaw: float | None,
    native_gt_frame: bool = False,
) -> dict[str, Any]:
    dataset, uid = str(record["dataset"]), str(record["uid"])
    asset_id = f"{dataset}/{uid}"
    pred_whole, pred_parts = _load_pred_parts(record)
    # gt_whole/gt_parts come back already in +Y up, so evaluate_meshes needs no gt_rotation.
    gt_whole, gt_parts, labels_path = _load_gt_parts(datasets_root, dataset, uid, native_gt_frame)
    if known_yaw is None:
        whole_metrics = evaluate_meshes(
            pred_whole,
            gt_whole,
            samples=whole_alignment_samples,
            seed=base_seed,
            thresholds=thresholds,
            workers=workers,
        )
        yaw = float(whole_metrics["selected"]["yaw_degrees"])
    else:
        whole_metrics = None
        yaw = known_yaw
    rotation = _rotation_matrix(yaw, "y")
    pred_center, pred_extent = _normalization(pred_whole)
    gt_center, gt_extent = _normalization(gt_whole)
    pred_points = [
        sample_surface_points(
            _transform_mesh(part, pred_center, pred_extent, rotation),
            samples_per_part,
            _seed(base_seed, asset_id, "pred", index),
        )
        for index, part in enumerate(pred_parts)
    ]
    gt_points = [
        sample_surface_points(
            _transform_mesh(part, gt_center, gt_extent),
            samples_per_part,
            _seed(base_seed, asset_id, "gt", index),
        )
        for index, part in enumerate(gt_parts)
    ]
    matrix = np.empty((len(pred_parts), len(gt_parts)), dtype=np.float64)
    pair_values: dict[tuple[int, int], dict[str, Any]] = {}
    for pred_index, predicted in enumerate(pred_points):
        for gt_index, ground_truth in enumerate(gt_points):
            value = _pair_metrics(predicted, ground_truth, thresholds, workers)
            matrix[pred_index, gt_index] = value["cd"]
            pair_values[(pred_index, gt_index)] = value
    pred_indices, gt_indices = linear_sum_assignment(matrix)
    matched = []
    for pred_index, gt_index in zip(pred_indices.tolist(), gt_indices.tolist()):
        matched.append(
            {
                "pred_part": pred_index,
                "gt_part": gt_index,
                **pair_values[(pred_index, gt_index)],
            }
        )
    denominator = max(len(pred_parts), len(gt_parts))
    mean_f1 = {
        f"{threshold:g}": float(
            sum(value["f1"][f"{threshold:g}"]["f1"] for value in matched) / denominator
        )
        for threshold in thresholds
    }
    return {
        "id": asset_id,
        "dataset": dataset,
        "uid": uid,
        "status": "success",
        "pred_num_parts": len(pred_parts),
        "gt_num_parts": len(gt_parts),
        "part_count_error": len(pred_parts) - len(gt_parts),
        "part_count_absolute_error": abs(len(pred_parts) - len(gt_parts)),
        "part_count_exact": len(pred_parts) == len(gt_parts),
        "matched_parts": len(matched),
        "matched_fraction_over_max_count": len(matched) / denominator,
        "yaw_degrees": yaw,
        "yaw_source": "provided whole-mesh benchmark" if known_yaw is not None else "recomputed",
        "gt_frame": "native" if native_gt_frame else "y_up",
        "matched_cd": float(np.mean([value["cd"] for value in matched])),
        # Padding unmatched predicted/GT slots with F1=0 prevents count mismatch
        # from disappearing from the headline part F1.
        "count_penalized_f1": mean_f1,
        "matched_f1": {
            f"{threshold:g}": float(
                np.mean([value["f1"][f"{threshold:g}"]["f1"] for value in matched])
            )
            for threshold in thresholds
        },
        "matches": matched,
        "ground_truth_part_labels": str(labels_path),
        "whole_alignment_metrics": whole_metrics,
    }


def _summary(results: Sequence[dict[str, Any]], thresholds: Sequence[float]) -> dict[str, Any]:
    successes = [result for result in results if result.get("status") == "success"]
    if not successes:
        return {"count": 0}
    output: dict[str, Any] = {
        "count": len(successes),
        "matched_cd": float(np.mean([result["matched_cd"] for result in successes])),
        "mean_pred_num_parts": float(np.mean([result["pred_num_parts"] for result in successes])),
        "mean_gt_num_parts": float(np.mean([result["gt_num_parts"] for result in successes])),
        "mean_absolute_part_count_error": float(
            np.mean([result["part_count_absolute_error"] for result in successes])
        ),
        "part_count_accuracy": float(np.mean([result["part_count_exact"] for result in successes])),
        "matched_fraction_over_max_count": float(
            np.mean([result["matched_fraction_over_max_count"] for result in successes])
        ),
    }
    for threshold in thresholds:
        key = f"{threshold:g}"
        output[f"matched_f1@{key}"] = float(
            np.mean([result["matched_f1"][key] for result in successes])
        )
        output[f"count_penalized_f1@{key}"] = float(
            np.mean([result["count_penalized_f1"][key] for result in successes])
        )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, default=REPO_ROOT / "reprod/datasets")
    parser.add_argument("--whole-metrics", type=Path)
    parser.add_argument("--max", type=int, default=None)
    parser.add_argument("--samples-per-part", type=int, default=10_000)
    parser.add_argument("--whole-alignment-samples", type=int, default=100_000)
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument(
        "--native-gt-frame",
        action="store_true",
        help="score GT in its stored frame (pre-2026-10-17 behaviour: SimReady GT left +Z up)",
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.samples_per_part < 1 or args.whole_alignment_samples < 1:
        raise ValueError("Sample counts must be positive")
    records, manifests = _load_records(args.manifest)
    if args.max is not None:
        if args.max < 1:
            raise ValueError("--max must be positive")
        records = records[: args.max]
    output_path = args.output.expanduser().resolve()
    gt_frame = "native" if args.native_gt_frame else "y_up"
    previous: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and output_path.is_file():
        old = json.loads(output_path.read_text(encoding="utf-8"))
        previous = {
            (str(record["dataset"]), str(record["uid"])): record
            for record in old.get("results", [])
            if record.get("status") == "success"
            and record.get("gt_frame", "native") == gt_frame
        }
    yaws = _whole_yaws(args.whole_metrics, gt_frame)
    results: list[dict[str, Any]] = []

    def write() -> None:
        payload = {
            "manifests": manifests,
            "protocol": {
                "normalization": "one independent center/scale per assembled predicted and GT object",
                "alignment": "one whole-object Y-up yaw shared by every predicted part; no per-part transforms",
                "gt_frame": (
                    "stored GT frame (no conversion)"
                    if args.native_gt_frame
                    else "GT converted to +Y up per dataset (evaluate_geometry.GT_TO_Y_UP)"
                ),
                "matching": "one-to-one Hungarian assignment minimizing pairwise unsquared symmetric CD",
                "chamfer": "mean(pred->gt) + mean(gt->pred), Euclidean and unsquared",
                "samples_per_part": args.samples_per_part,
                "thresholds": args.thresholds,
                "count_mismatch": "matched CD reported on real pairs; F1 pads unmatched predicted/GT slots with zero",
                "gt_usage": "GT instance labels define GT part surfaces; method-specific GT K usage is recorded by generation manifests",
            },
            "summary": _summary(results, args.thresholds),
            "results": results,
        }
        _atomic_json(output_path, payload)

    failures = 0
    for index, record in enumerate(records, 1):
        key = (str(record["dataset"]), str(record["uid"]))
        if key in previous:
            results.append(previous[key])
            print(f"[{index}/{len(records)}] {key[0]}/{key[1]}: resumed", flush=True)
            continue
        started = time.time()
        try:
            result = _evaluate_asset(
                record,
                args.datasets_root.expanduser().resolve(),
                args.samples_per_part,
                args.whole_alignment_samples,
                args.thresholds,
                args.seed,
                args.workers,
                yaws.get(key),
                args.native_gt_frame,
            )
            result["elapsed_seconds"] = time.time() - started
            results.append(result)
            print(
                f"[{index}/{len(records)}] {result['id']}: "
                f"K={result['pred_num_parts']}/{result['gt_num_parts']} "
                f"CD={result['matched_cd']:.6f}",
                flush=True,
            )
        except Exception as error:
            failures += 1
            results.append(
                {
                    "id": f"{key[0]}/{key[1]}",
                    "dataset": key[0],
                    "uid": key[1],
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                    "elapsed_seconds": time.time() - started,
                }
            )
            print(f"[{index}/{len(records)}] {key[0]}/{key[1]}: ERROR {error}", flush=True)
            if args.fail_fast:
                write()
                raise
        write()
    print(f"Wrote {output_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
