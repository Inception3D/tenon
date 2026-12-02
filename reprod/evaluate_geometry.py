#!/usr/bin/env python3
"""Evaluate generated meshes with normalized surface Chamfer and F1 scores.

Protocol:
  * independently center and uniformly scale each complete shape into [-0.5, 0.5]
  * sample points from triangle surfaces proportional to triangle area
  * test Y-up yaw rotations of 0, 90, 180, and 270 degrees
  * select the rotation with the lowest unsquared symmetric Chamfer distance
  * report F1 at normalized-distance thresholds 0.1 and 0.05 at that rotation

The module can be imported by other evaluation scripts or used as a command-line
tool for a single pair, a JSON/JSONL manifest, or an identity sanity check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import trimesh
from scipy.spatial import cKDTree

try:  # imported both as `eval.evaluate_geometry` and with reprod/ on sys.path
    from reprod import fast_obj_io
except ImportError:
    import fast_obj_io


DEFAULT_SAMPLES = 100_000
DEFAULT_THRESHOLDS = (0.1, 0.05)
DEFAULT_YAW_DEGREES = (0.0, 90.0, 180.0, 270.0)

# Every generator exports +Y up, and so do the PhysX-Mobility GT GLBs, but the
# SimReady GT GLBs keep the USD stage's +Z up (prepare_simready_warehouse.py
# writes world coordinates unconverted).  The yaw search only spins about Y, so
# such GT must first be brought to +Y up: (x, y, z) -> (x, z, -y), the same
# proper rotation TRELLIS/ours/OmniPart apply at export.
Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
GT_TO_Y_UP = {
    "PhysicalAI-SimReady-Warehouse-01": Z_UP_TO_Y_UP,
}


def gt_to_y_up(dataset: str | None) -> np.ndarray | None:
    """Rotation taking a benchmark dataset's stored GT frame to +Y up (None = already +Y)."""

    return None if dataset is None else GT_TO_Y_UP.get(str(dataset))


def rotate_mesh(mesh: trimesh.Trimesh, rotation: np.ndarray | None) -> trimesh.Trimesh:
    """Return ``mesh`` with ``vertices @ rotation.T`` (the same object when rotation is None)."""

    if rotation is None:
        return mesh
    rotated = mesh.copy()
    rotated.vertices = np.asarray(mesh.vertices, dtype=np.float64) @ np.asarray(rotation).T
    return rotated


def load_triangle_mesh(path: str | Path) -> trimesh.Trimesh:
    """Load a mesh file and concatenate a scene using its node transforms."""

    mesh_path = Path(path).expanduser().resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Mesh does not exist: {mesh_path}")

    # Plain triangle OBJs take the fast exact path (arrays identical to the trimesh load below,
    # see fast_obj_io.py); GLB/PLY and OBJs with groups/materials/normals fall through.
    arrays = fast_obj_io.load_obj_arrays(mesh_path)
    if arrays is not None:
        return trimesh.Trimesh(vertices=arrays[0], faces=arrays[1], process=False)

    loaded = trimesh.load(mesh_path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"Mesh scene is empty: {mesh_path}")
        mesh = loaded.to_geometry()
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Expected a triangle mesh at {mesh_path}, got {type(loaded).__name__}")

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"No triangle faces found in: {mesh_path}")
    return mesh


def normalize_to_unit_cube(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Return a copy centered and uniformly scaled into [-0.5, 0.5]."""

    normalized = mesh.copy()
    vertices = np.asarray(normalized.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[0] == 0 or vertices.shape[1] != 3:
        raise ValueError("Mesh has no valid 3D vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("Mesh vertices contain NaN or infinity")

    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    longest_extent = float((bounds_max - bounds_min).max())
    if not math.isfinite(longest_extent) or longest_extent <= np.finfo(np.float64).eps:
        raise ValueError("Mesh has a degenerate bounding box")

    center = (bounds_min + bounds_max) * 0.5
    normalized.vertices = (vertices - center) / longest_extent
    if not math.isfinite(float(normalized.area)) or normalized.area <= 0.0:
        raise ValueError("Mesh has no positive-area triangle surface")
    return normalized


def sample_surface_points(
    mesh: trimesh.Trimesh,
    count: int = DEFAULT_SAMPLES,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically sample a mesh surface proportional to face area."""

    if count <= 0:
        raise ValueError(f"Sample count must be positive, got {count}")
    points, _ = trimesh.sample.sample_surface(mesh, count=count, seed=seed)
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (count, 3) or not np.isfinite(points).all():
        raise ValueError("Surface sampling returned invalid points")
    return points


def _same_triangle_geometry(first: trimesh.Trimesh, second: trimesh.Trimesh) -> bool:
    """Check exact normalized geometry so the identity invariant can be exact."""

    return (
        first.vertices.shape == second.vertices.shape
        and first.faces.shape == second.faces.shape
        and np.array_equal(first.vertices, second.vertices)
        and np.array_equal(first.faces, second.faces)
    )


def _rotation_matrix(degrees: float, axis: str) -> np.ndarray:
    angle = math.radians(float(degrees) % 360.0)
    cosine = math.cos(angle)
    sine = math.sin(angle)

    # Avoid tiny floating-point residuals for the four right-angle rotations.
    if abs(cosine) < 1e-15:
        cosine = 0.0
    if abs(sine) < 1e-15:
        sine = 0.0

    if axis == "x":
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]],
            dtype=np.float64,
        )
    if axis == "y":
        return np.array(
            [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
            dtype=np.float64,
        )
    if axis == "z":
        return np.array(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    raise ValueError(f"Unsupported up axis: {axis}")


def _f1(precision: float, recall: float) -> float:
    denominator = precision + recall
    return 0.0 if denominator == 0.0 else 2.0 * precision * recall / denominator


def score_point_clouds(
    predicted_points: np.ndarray,
    ground_truth_points: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    workers: int = -1,
) -> dict[str, Any]:
    """Compute unsquared symmetric Chamfer and thresholded F1 scores."""

    predicted = np.asarray(predicted_points, dtype=np.float64)
    ground_truth = np.asarray(ground_truth_points, dtype=np.float64)
    for name, points in (("predicted", predicted), ("ground truth", ground_truth)):
        if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 3:
            raise ValueError(f"{name.capitalize()} points must have shape (N, 3)")
        if not np.isfinite(points).all():
            raise ValueError(f"{name.capitalize()} points contain NaN or infinity")

    pred_to_gt = cKDTree(ground_truth).query(predicted, k=1, workers=workers)[0]
    gt_to_pred = cKDTree(predicted).query(ground_truth, k=1, workers=workers)[0]

    pred_to_gt_mean = float(pred_to_gt.mean())
    gt_to_pred_mean = float(gt_to_pred.mean())
    # Match the baseline implementation in PartCrafter's metric_utils.py: the
    # unsquared symmetric Chamfer is the SUM of the two directional means.
    chamfer = pred_to_gt_mean + gt_to_pred_mean

    f1_scores: dict[str, dict[str, float]] = {}
    for threshold in thresholds:
        threshold = float(threshold)
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError(f"F1 threshold must be positive, got {threshold}")
        precision = float(np.mean(pred_to_gt <= threshold))
        recall = float(np.mean(gt_to_pred <= threshold))
        f1_scores[f"{threshold:g}"] = {
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
        }

    return {
        "chamfer_distance": chamfer,
        "pred_to_gt_mean": pred_to_gt_mean,
        "gt_to_pred_mean": gt_to_pred_mean,
        "f1": f1_scores,
    }


def evaluate_meshes(
    predicted_mesh: trimesh.Trimesh | str | Path,
    ground_truth_mesh: trimesh.Trimesh | str | Path,
    *,
    samples: int = DEFAULT_SAMPLES,
    seed: int = 0,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    yaw_degrees: Sequence[float] = DEFAULT_YAW_DEGREES,
    up_axis: str = "y",
    workers: int = -1,
    gt_rotation: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate two complete meshes and return JSON-serializable metrics.

    ``gt_rotation`` (see ``gt_to_y_up``) is applied to the GT vertices before
    normalization, bringing GT into the predictions' up axis.
    """

    pred_source = str(Path(predicted_mesh).expanduser().resolve()) if isinstance(predicted_mesh, (str, Path)) else None
    gt_source = str(Path(ground_truth_mesh).expanduser().resolve()) if isinstance(ground_truth_mesh, (str, Path)) else None
    pred_mesh = load_triangle_mesh(predicted_mesh) if pred_source is not None else predicted_mesh
    gt_mesh = load_triangle_mesh(ground_truth_mesh) if gt_source is not None else ground_truth_mesh
    if not isinstance(pred_mesh, trimesh.Trimesh) or not isinstance(gt_mesh, trimesh.Trimesh):
        raise TypeError("predicted_mesh and ground_truth_mesh must be paths or trimesh.Trimesh objects")
    gt_mesh = rotate_mesh(gt_mesh, gt_rotation)

    pred_normalized = normalize_to_unit_cube(pred_mesh)
    gt_normalized = normalize_to_unit_cube(gt_mesh)
    identical_geometry = _same_triangle_geometry(pred_normalized, gt_normalized)

    pred_points = sample_surface_points(pred_normalized, count=samples, seed=seed)
    if identical_geometry:
        gt_points = pred_points.copy()
    else:
        # Independent deterministic sample stream for genuinely different geometry.
        gt_points = sample_surface_points(gt_normalized, count=samples, seed=seed + 1)

    if not yaw_degrees:
        raise ValueError("At least one yaw candidate is required")

    per_rotation: list[dict[str, Any]] = []
    for yaw in yaw_degrees:
        yaw = float(yaw)
        rotation = _rotation_matrix(yaw, up_axis)
        rotated_pred = pred_points @ rotation.T
        metrics = score_point_clouds(rotated_pred, gt_points, thresholds=thresholds, workers=workers)
        per_rotation.append({"yaw_degrees": yaw, **metrics})

    best = min(per_rotation, key=lambda record: record["chamfer_distance"])
    selected = {
        "yaw_degrees": best["yaw_degrees"],
        "chamfer_distance": best["chamfer_distance"],
        "pred_to_gt_mean": best["pred_to_gt_mean"],
        "gt_to_pred_mean": best["gt_to_pred_mean"],
        "f1": best["f1"],
    }
    return {
        "predicted_mesh": pred_source,
        "ground_truth_mesh": gt_source,
        "samples_per_mesh": int(samples),
        "seed": int(seed),
        "identical_normalized_geometry": identical_geometry,
        "selected": selected,
        "per_rotation": per_rotation,
        "protocol": {
            "normalization": "each complete shape independently centered and uniformly scaled to [-0.5, 0.5]",
            "sampling": "triangle-area-weighted surface sampling",
            "chamfer": "mean(pred->gt) + mean(gt->pred); Euclidean and unsquared",
            "f1_thresholds": [float(value) for value in thresholds],
            "rotation_selection": "lowest whole-object Chamfer distance",
            "yaw_degrees": [float(value) for value in yaw_degrees],
            "up_axis": up_axis,
            "gt_rotation": None if gt_rotation is None else np.asarray(gt_rotation).tolist(),
        },
    }


def _write_json(data: Any, output: str | Path | None) -> None:
    serialized = json.dumps(data, indent=2, sort_keys=False) + "\n"
    if output is None:
        sys.stdout.write(serialized)
        return
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(output_path)
    print(f"Wrote {output_path}")


def _read_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path).expanduser().resolve()
    text = manifest_path.read_text(encoding="utf-8")
    if manifest_path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        value = json.loads(text)
        records = value["pairs"] if isinstance(value, dict) and "pairs" in value else value
    if not isinstance(records, list):
        raise ValueError("Manifest must be a JSON list, {'pairs': [...]}, or JSONL")
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "pred" not in record or "gt" not in record:
            raise ValueError(f"Manifest record {index} must contain 'pred' and 'gt'")
    return records


def _resolve_manifest_mesh(value: str, manifest_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (manifest_dir / path).resolve()


def _summary(results: Iterable[dict[str, Any]], thresholds: Sequence[float]) -> dict[str, float]:
    results = list(results)
    if not results:
        return {}
    summary = {
        "chamfer_distance": float(np.mean([item["selected"]["chamfer_distance"] for item in results]))
    }
    for threshold in thresholds:
        key = f"{float(threshold):g}"
        summary[f"f1@{key}"] = float(np.mean([item["selected"]["f1"][key]["f1"] for item in results]))
    return summary


def _add_protocol_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="surface samples per mesh")
    parser.add_argument("--seed", type=int, default=0, help="deterministic sampling seed")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="normalized-distance F1 thresholds (default: 0.1 0.05)",
    )
    parser.add_argument(
        "--yaw-degrees",
        type=float,
        nargs="+",
        default=list(DEFAULT_YAW_DEGREES),
        help="candidate yaw rotations (default: 0 90 180 270)",
    )
    parser.add_argument(
        "--up-axis",
        choices=("x", "y", "z"),
        default="y",
        help="yaw axis (default y for exported GLB/OBJ meshes)",
    )
    parser.add_argument("--workers", type=int, default=-1, help="cKDTree query workers; -1 uses all cores")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pair = subparsers.add_parser("pair", help="evaluate one predicted/ground-truth mesh pair")
    pair.add_argument("--pred", required=True, help="predicted mesh")
    pair.add_argument("--gt", required=True, help="ground-truth mesh")
    pair.add_argument("--output", help="optional output JSON")
    _add_protocol_arguments(pair)

    manifest = subparsers.add_parser("manifest", help="evaluate pairs from JSON or JSONL")
    manifest.add_argument("--manifest", required=True, help="records with pred, gt, and optional id")
    manifest.add_argument("--output", required=True, help="output JSON")
    _add_protocol_arguments(manifest)

    self_test = subparsers.add_parser("self-test", help="evaluate one mesh against itself")
    self_test.add_argument("--mesh", required=True, help="mesh used on both sides")
    self_test.add_argument("--output", help="optional output JSON")
    _add_protocol_arguments(self_test)
    return parser


def _evaluate_from_args(pred: str | Path, gt: str | Path, args: argparse.Namespace) -> dict[str, Any]:
    return evaluate_meshes(
        pred,
        gt,
        samples=args.samples,
        seed=args.seed,
        thresholds=args.thresholds,
        yaw_degrees=args.yaw_degrees,
        up_axis=args.up_axis,
        workers=args.workers,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "pair":
        result = _evaluate_from_args(args.pred, args.gt, args)
        _write_json(result, args.output)
        return 0

    if args.command == "self-test":
        result = _evaluate_from_args(args.mesh, args.mesh, args)
        selected = result["selected"]
        passed = selected["chamfer_distance"] == 0.0 and all(
            score["precision"] == 1.0 and score["recall"] == 1.0 and score["f1"] == 1.0
            for score in selected["f1"].values()
        )
        result["self_test_passed"] = passed
        _write_json(result, args.output)
        if not passed:
            print("Self-test failed", file=sys.stderr)
            return 1
        return 0

    manifest_path = Path(args.manifest).expanduser().resolve()
    records = _read_manifest(manifest_path)
    evaluated: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        pred = _resolve_manifest_mesh(str(record["pred"]), manifest_path.parent)
        gt = _resolve_manifest_mesh(str(record["gt"]), manifest_path.parent)
        result = _evaluate_from_args(pred, gt, args)
        evaluated.append({"id": record.get("id", str(index)), **result})
        print(f"[{index + 1}/{len(records)}] {record.get('id', index)}", file=sys.stderr)

    output = {
        "manifest": str(manifest_path),
        "count": len(evaluated),
        "mean": _summary(evaluated, args.thresholds),
        "results": evaluated,
    }
    _write_json(output, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
