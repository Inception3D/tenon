#!/usr/bin/env python3
"""Evaluate part features at exactly the reference number of parts per asset.

This is the controlled-granularity companion to ``eval_parts.py``.  For each
asset it sets

    K = number of unique GT instance IDs other than -1

and evaluates exactly that one clustering cut.  There is no K sweep and no
per-method best-K selection.  Supplying K from GT is an evaluation oracle: the
result measures part separability at a controlled granularity, not automatic
part-count discovery.

The saved SimReady results already contain almost every required K, so
``evaluate`` normally just selects and rescores one existing prediction per
asset.  ``run`` can create a missing cut from either cached face features or a
saved Ward tree, then score it.  Newly generated predictions and summaries go
under a separate ``gt_k/`` directory; canonical oracle-K results are untouched.

Examples
--------
Rescore from existing predictions::

    python reprod/baseline_inference_vae/eval_parts_gt_k.py evaluate \
      --data reprod/datasets/PhysicalAI-SimReady-Warehouse-01 \
      --pred-dir outputs/table1/PhysicalAI-SimReady-Warehouse-01/step0100000_ema/k3_ward/cluster_out

Create only missing cuts from cached VAE face features and then score::

    python reprod/baseline_inference_vae/eval_parts_gt_k.py run \
      --data reprod/datasets/PhysicalAI-SimReady-Warehouse-01 \
      --pred-dir outputs/table1/PhysicalAI-SimReady-Warehouse-01/step0100000_ema/k3_ward/cluster_out \
      --feature-dir outputs/table1/PhysicalAI-SimReady-Warehouse-01/step0100000_ema/k3_face_features
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reprod.baseline_inference_vae.compute_area_weighted_miou import (  # noqa: E402
    _area_weighted_part_miou,
    _triangle_areas,
)
from reprod.baseline_inference_vae.eval_parts import (  # noqa: E402
    DEFAULT_DATA,
    _aggregate_metric_rows,
    _atomic_json,
    _benchmark_layout,
    _benchmark_provenance,
    _cluster_ward_all,
    _lloyd_refine,
    _load_mesh,
    _part_miou_contingency,
    _select_uids,
    _uids_and_categories,
)


def _gt_part_count(gt: np.ndarray) -> int:
    labels = np.asarray(gt).reshape(-1)
    count = int(np.count_nonzero(np.unique(labels) != -1))
    if count < 1:
        raise ValueError("GT contains no valid part IDs")
    return count


def _part_iou_matrix(
    pred_ins: np.ndarray,
    gt_ins: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return GT IDs, prediction IDs, and their pairwise IoU percentages."""

    pred = np.asarray(pred_ins).reshape(-1)
    gt = np.asarray(gt_ins).reshape(-1)
    if pred.shape != gt.shape:
        raise ValueError(f"label shape mismatch: pred={pred.shape}, gt={gt.shape}")

    if weights is None:
        face_weights = np.ones(len(gt), dtype=np.float64)
    else:
        face_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if face_weights.shape != gt.shape:
            raise ValueError(
                f"label/weight shape mismatch: labels={gt.shape}, "
                f"weights={face_weights.shape}"
            )
        if not np.all(np.isfinite(face_weights)) or np.any(face_weights < 0):
            raise ValueError("weights must be finite and non-negative")

    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids != -1]
    pred_ids = np.unique(pred)
    pred_ids = pred_ids[pred_ids != -1]
    if not len(gt_ids) or not len(pred_ids):
        return gt_ids, pred_ids, np.zeros((len(gt_ids), len(pred_ids)))

    gt_valid = gt != -1
    pred_valid = pred != -1
    gt_index = np.searchsorted(gt_ids, gt[gt_valid])
    pred_index = np.searchsorted(pred_ids, pred[pred_valid])
    gt_size = np.bincount(
        gt_index, weights=face_weights[gt_valid], minlength=len(gt_ids)
    )
    pred_size = np.bincount(
        pred_index, weights=face_weights[pred_valid], minlength=len(pred_ids)
    )

    joint_valid = gt_valid & pred_valid
    joint_gt = np.searchsorted(gt_ids, gt[joint_valid])
    joint_pred = np.searchsorted(pred_ids, pred[joint_valid])
    intersection = np.bincount(
        joint_gt * len(pred_ids) + joint_pred,
        weights=face_weights[joint_valid],
        minlength=len(gt_ids) * len(pred_ids),
    ).reshape(len(gt_ids), len(pred_ids))
    union = gt_size[:, None] + pred_size[None, :] - intersection
    iou = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float64),
        where=union > 0,
    ) * 100.0
    return gt_ids, pred_ids, iou


def _one_to_one_part_miou(
    pred_ins: np.ndarray,
    gt_ins: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Mean IoU under the globally optimal one-to-one GT/prediction matching."""

    from scipy.optimize import linear_sum_assignment

    gt_ids, pred_ids, iou = _part_iou_matrix(pred_ins, gt_ins, weights)
    if not len(gt_ids):
        return -1.0
    if len(gt_ids) != len(pred_ids):
        raise ValueError(
            "one-to-one fixed-K mIoU requires equal valid part counts: "
            f"GT={len(gt_ids)}, prediction={len(pred_ids)}"
        )
    rows, columns = linear_sum_assignment(-iou)
    if len(rows) != len(gt_ids):
        raise AssertionError("Hungarian assignment did not cover every GT part")
    return float(iou[rows, columns].mean())


def _prediction_candidates(pred_dir: Path, uid: str, k: int) -> tuple[Path, ...]:
    """Support the flat TRELLIS/PartField/P3-SAM and nested PartSAM layouts."""
    return (
        pred_dir / f"{uid}_0_{k:02d}.npy",
        pred_dir / uid / f"{k}.npy",
        pred_dir / uid / f"{k:02d}.npy",
    )


def _find_prediction(
    pred_dirs: Sequence[tuple[Path, str]], uid: str, k: int
) -> tuple[Path, str] | None:
    for pred_dir, source in pred_dirs:
        for path in _prediction_candidates(pred_dir, uid, k):
            if path.is_file():
                return path, source
    return None


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + f".{os.getpid()}.tmp.npy")
    np.save(temporary, value)
    os.replace(temporary, path)


def _load_exclusions(pred_dir: Path, explicit: str) -> set[str]:
    excluded = {value.strip() for value in explicit.split(",") if value.strip()}
    summary_path = pred_dir.parent / "summary.json"
    if not summary_path.is_file():
        return excluded
    summary = json.loads(summary_path.read_text())
    excluded.update(str(uid) for uid in summary.get("excluded_uids", []))
    excluded.update(
        str(row["uid"])
        for row in summary.get("rows", [])
        if bool(row.get("excluded_from_clean", False))
    )
    return excluded


def _cut_saved_ward_tree(path: Path, n_faces: int, k: int) -> np.ndarray:
    from sklearn.cluster._agglomerative import _hc_cut

    children = np.asarray(np.load(path, allow_pickle=False), dtype=np.int64)
    expected = (n_faces - 1, 2)
    if children.shape != expected:
        raise ValueError(f"{path}: Ward children {children.shape} != {expected}")
    return _hc_cut(k, children, n_faces).astype(np.int32, copy=False)


def _cluster_cached_features(
    path: Path,
    faces: np.ndarray,
    k: int,
    normalize: bool,
    lloyd: bool = False,
) -> np.ndarray:
    features = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if features.ndim != 2 or len(features) != len(faces):
        raise ValueError(
            f"{path}: face features {features.shape} do not match {len(faces)} faces"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"{path}: face features contain non-finite values")
    if normalize:
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = np.divide(
            features,
            np.maximum(norms, np.float32(1e-12)),
            dtype=np.float32,
        )
    labels = _cluster_ward_all(features, faces, [k])[k]
    return _lloyd_refine(features, labels, k) if lloyd else labels


def _materialize_missing_prediction(
    uid: str,
    k: int,
    mesh,
    generated_pred_dir: Path,
    feature_dir: Path | None,
    ward_tree_dir: Path | None,
    normalize_features: bool,
    lloyd: bool = False,
) -> tuple[Path, str]:
    output = generated_pred_dir / f"{uid}_0_{k:02d}.npy"
    if output.is_file():
        return output, "generated_cache"

    if ward_tree_dir is not None:
        tree_path = ward_tree_dir / f"{uid}.npy"
        if not tree_path.is_file():
            raise FileNotFoundError(f"missing saved Ward tree: {tree_path}")
        labels = _cut_saved_ward_tree(tree_path, len(mesh.faces), k)
        source = "saved_ward_tree"
    elif feature_dir is not None:
        feature_path = feature_dir / f"{uid}.npy"
        if not feature_path.is_file():
            raise FileNotFoundError(f"missing cached face features: {feature_path}")
        labels = _cluster_cached_features(
            feature_path, mesh.faces, k, normalize_features, lloyd
        )
        source = "cached_face_features"
    else:
        raise FileNotFoundError(
            f"{uid}: no saved prediction at GT K={k}; provide --feature-dir or "
            "--ward-tree-dir to create the missing cut"
        )

    if labels.shape != (len(mesh.faces),):
        raise ValueError(
            f"{uid}: generated labels {labels.shape} != {(len(mesh.faces),)}"
        )
    _atomic_npy(output, labels.astype(np.int32, copy=False))
    return output, source


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = [
        "uid",
        "category",
        "gt_num_parts",
        "best_miou",
        "best_k",
        "excluded_from_clean",
        "prediction",
        "prediction_source",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


def _summary(
    benchmark,
    rows: list[dict],
    excluded: set[str],
    pred_dir: Path,
    generated_pred_dir: Path,
    missing: Sequence[dict],
    area_weighted: bool,
) -> dict:
    metric = (
        "triangle-area-weighted per-GT-part best IoU"
        if area_weighted
        else "face-count per-GT-part best IoU"
    )
    return {
        "benchmark": _benchmark_provenance(benchmark),
        "metric": metric,
        "protocol": (
            "SAMPart3D per-GT-part best IoU at exactly one cut per asset: "
            "K equals the number of unique valid GT instance IDs"
        ),
        "cluster_selection": {
            "type": "ground_truth_part_count",
            "uses_ground_truth": True,
            "per_method_k_search": False,
            "cuts_evaluated_per_asset": 1,
        },
        "source_prediction_dir": str(pred_dir),
        "generated_prediction_dir": str(generated_pred_dir),
        "missing_assets": list(missing),
        **_aggregate_metric_rows(rows, excluded),
        "rows": rows,
    }


def _one_to_one_summary(
    benchmark,
    rows: list[dict],
    excluded: set[str],
    pred_dir: Path,
    generated_pred_dir: Path,
    missing: Sequence[dict],
    area_weighted: bool,
) -> dict:
    summary = _summary(
        benchmark,
        rows,
        excluded,
        pred_dir,
        generated_pred_dir,
        missing,
        area_weighted,
    )
    weighting = "triangle-area-weighted" if area_weighted else "face-count"
    summary["metric"] = f"{weighting} one-to-one Hungarian-matched part mIoU"
    summary["protocol"] = (
        "At K equal to the number of valid GT parts, construct the K-by-K "
        "GT/predicted-part IoU matrix, choose the one-to-one assignment that "
        "maximizes the sum of IoUs, and average its K matched IoUs"
    )
    summary["matching"] = {
        "type": "one_to_one_hungarian",
        "objective": "maximize_sum_pairwise_iou",
        "rows": "ground_truth_parts",
        "columns": "predicted_parts",
        "every_row_used_once": True,
        "every_column_used_once": True,
    }
    return summary


def _run(args: argparse.Namespace, generate_missing: bool) -> None:
    benchmark = _benchmark_layout(Path(args.data))
    all_uids, categories = _uids_and_categories(benchmark.meta_path)
    chosen = _select_uids(all_uids, args.uids, args.limit)
    pred_dir = Path(args.pred_dir).expanduser().resolve()
    output = (
        Path(args.out).expanduser().resolve()
        if args.out
        else pred_dir.parent / "gt_k"
    )
    output.mkdir(parents=True, exist_ok=True)
    generated_pred_dir = output / "cluster_out"
    feature_dir = (
        Path(args.feature_dir).expanduser().resolve()
        if getattr(args, "feature_dir", None)
        else None
    )
    ward_tree_dir = (
        Path(args.ward_tree_dir).expanduser().resolve()
        if getattr(args, "ward_tree_dir", None)
        else None
    )
    if feature_dir is not None and ward_tree_dir is not None:
        raise ValueError("provide only one of --feature-dir and --ward-tree-dir")

    excluded = _load_exclusions(pred_dir, args.exclude)
    face_rows: list[dict] = []
    face_one_to_one_rows: list[dict] = []
    area_rows: list[dict] = []
    area_one_to_one_rows: list[dict] = []
    missing: list[dict] = []
    search_dirs = (
        (generated_pred_dir, "generated_cache"),
        (pred_dir, "saved_prediction"),
    )

    for position, uid in enumerate(chosen, 1):
        gt_path = benchmark.gt_dir / f"{uid}.npy"
        gt = np.asarray(np.load(gt_path, allow_pickle=False)).squeeze()
        if gt.ndim != 1:
            raise ValueError(f"{gt_path}: expected one label per face, got {gt.shape}")
        k = _gt_part_count(gt)
        found = _find_prediction(search_dirs, uid, k)
        prediction_path, source = found if found is not None else (None, None)
        mesh = None

        if prediction_path is None and generate_missing:
            mesh = _load_mesh(benchmark.mesh_dir / f"{uid}.glb")
            if gt.shape != (len(mesh.faces),):
                raise ValueError(
                    f"{uid}: GT {gt.shape} != mesh faces {(len(mesh.faces),)}"
                )
            prediction_path, source = _materialize_missing_prediction(
                uid,
                k,
                mesh,
                generated_pred_dir,
                feature_dir,
                ward_tree_dir,
                args.normalize_features,
                getattr(args, "lloyd", False),
            )

        if prediction_path is None:
            record = {"uid": uid, "gt_num_parts": k}
            missing.append(record)
            if args.skip_missing:
                print(f"[{position}/{len(chosen)}] {uid}: missing K={k}; skipped", flush=True)
                continue
            checked = [
                str(path)
                for directory, _source in search_dirs
                for path in _prediction_candidates(directory, uid, k)
            ]
            raise FileNotFoundError(
                f"{uid}: missing prediction at GT K={k}; checked " + ", ".join(checked)
            )

        pred = np.asarray(np.load(prediction_path, allow_pickle=False)).squeeze()
        if pred.shape != gt.shape:
            raise ValueError(f"{prediction_path}: prediction {pred.shape} != GT {gt.shape}")
        face_score = _part_miou_contingency(pred, gt)
        face_one_to_one_score = _one_to_one_part_miou(pred, gt)
        common = {
            "uid": uid,
            "category": categories[uid],
            "gt_num_parts": k,
            "best_k": k,
            "excluded_from_clean": uid in excluded,
            "prediction": str(prediction_path),
            "prediction_source": source,
            "miou_by_k": {str(k): face_score},
        }
        face_rows.append({**common, "best_miou": face_score})
        face_one_to_one_rows.append(
            {
                **common,
                "best_miou": face_one_to_one_score,
                "miou_by_k": {str(k): face_one_to_one_score},
            }
        )

        if args.area_weighted:
            if mesh is None:
                mesh = _load_mesh(benchmark.mesh_dir / f"{uid}.glb")
            if gt.shape != (len(mesh.faces),):
                raise ValueError(
                    f"{uid}: GT {gt.shape} != mesh faces {(len(mesh.faces),)}"
                )
            face_areas = _triangle_areas(mesh.vertices, mesh.faces)
            area_score = _area_weighted_part_miou(pred, gt, face_areas)
            area_one_to_one_score = _one_to_one_part_miou(pred, gt, face_areas)
            area_rows.append(
                {
                    **common,
                    "best_miou": area_score,
                    "miou_by_k": {str(k): area_score},
                    "num_faces": len(mesh.faces),
                }
            )
            area_one_to_one_rows.append(
                {
                    **common,
                    "best_miou": area_one_to_one_score,
                    "miou_by_k": {str(k): area_one_to_one_score},
                    "num_faces": len(mesh.faces),
                }
            )

        if args.progress and (position % args.progress == 0 or position == len(chosen)):
            print(f"scored {position}/{len(chosen)}", flush=True)

    face_summary = _summary(
        benchmark,
        face_rows,
        excluded,
        pred_dir,
        generated_pred_dir,
        missing,
        area_weighted=False,
    )
    _atomic_json(output / "summary.json", face_summary)
    _write_csv(output / "per_asset.csv", face_rows)

    face_one_to_one_summary = _one_to_one_summary(
        benchmark,
        face_one_to_one_rows,
        excluded,
        pred_dir,
        generated_pred_dir,
        missing,
        area_weighted=False,
    )
    _atomic_json(output / "summary_one_to_one.json", face_one_to_one_summary)
    _write_csv(output / "per_asset_one_to_one.csv", face_one_to_one_rows)

    if args.area_weighted:
        area_summary = _summary(
            benchmark,
            area_rows,
            excluded,
            pred_dir,
            generated_pred_dir,
            missing,
            area_weighted=True,
        )
        area_summary["weighting"] = (
            "Triangle surface area within each intersection and union; GT parts, "
            "shapes, and categories retain equal macro weight"
        )
        _atomic_json(output / "summary_area_weighted.json", area_summary)
        _write_csv(output / "per_asset_area_weighted.csv", area_rows)

        area_one_to_one_summary = _one_to_one_summary(
            benchmark,
            area_one_to_one_rows,
            excluded,
            pred_dir,
            generated_pred_dir,
            missing,
            area_weighted=True,
        )
        area_one_to_one_summary["weighting"] = (
            "Triangle surface area within each intersection and union; GT parts, "
            "shapes, and categories retain equal macro weight"
        )
        _atomic_json(
            output / "summary_one_to_one_area_weighted.json",
            area_one_to_one_summary,
        )
        _write_csv(
            output / "per_asset_one_to_one_area_weighted.csv",
            area_one_to_one_rows,
        )

    report = {
        "output": str(output),
        "assets": face_summary["assets"],
        "missing_assets": missing,
        "category_macro_miou": face_summary["category_macro_miou"],
        "shape_macro_miou": face_summary["official_all_miou"],
        "one_to_one_category_macro_miou": face_one_to_one_summary[
            "category_macro_miou"
        ],
        "one_to_one_shape_macro_miou": face_one_to_one_summary[
            "official_all_miou"
        ],
    }
    if args.area_weighted:
        report["area_category_macro_miou"] = area_summary["category_macro_miou"]
        report["area_shape_macro_miou"] = area_summary["official_all_miou"]
        report["one_to_one_area_category_macro_miou"] = (
            area_one_to_one_summary["category_macro_miou"]
        )
        report["one_to_one_area_shape_macro_miou"] = area_one_to_one_summary[
            "official_all_miou"
        ]
    print(json.dumps(report, indent=2))


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out", help="default: <pred-dir parent>/gt_k")
    parser.add_argument("--uids", help="comma-separated UIDs or a text file")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--exclude", default="", help="additional comma-separated exclusions")
    parser.add_argument(
        "--area-weighted",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also compute triangle-area-weighted mIoU",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="score the available subset and record missing GT-K predictions",
    )
    parser.add_argument("--progress", type=int, default=10)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="score one existing prediction at K=#GT parts for every asset",
    )
    _add_common_arguments(evaluate)
    evaluate.set_defaults(func=lambda args: _run(args, generate_missing=False))

    run = subparsers.add_parser(
        "run",
        help="create any missing GT-K Ward cuts from caches, then score",
    )
    _add_common_arguments(run)
    run.add_argument(
        "--feature-dir",
        help="cached UID.npy face features used to create missing Ward cuts",
    )
    run.add_argument(
        "--ward-tree-dir",
        help="cached UID.npy Ward children arrays used to create missing cuts",
    )
    run.add_argument(
        "--normalize-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="L2-normalize cached face features before Ward clustering",
    )
    run.add_argument(
        "--lloyd",
        action="store_true",
        help="refine cuts made from --feature-dir with Ward-Lloyd (pair with a ward_lloyd --pred-dir)",
    )
    run.set_defaults(func=lambda args: _run(args, generate_missing=True))
    return parser


def main() -> None:
    os.chdir(REPO_ROOT)
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
