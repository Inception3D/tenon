#!/usr/bin/env python3
"""Resumable whole-object CD/F1 benchmark over generation manifests."""

from __future__ import annotations

import argparse
import csv
import json
import math
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from evaluate_geometry import (
    DEFAULT_SAMPLES,
    DEFAULT_THRESHOLDS,
    DEFAULT_YAW_DEGREES,
    evaluate_meshes,
    gt_to_y_up,
)
from generation_common import atomic_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "reprod" / "results_gen"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "reprod" / "results_gen" / "geometry_benchmark"
DEFAULT_METHODS = (
    "partflow_stock_ss",
    "partflow_stock_ss_remeshed",
    "omnipart",
    "partcrafter",
    "part123",
)


def _parse_method(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
        if not name:
            raise argparse.ArgumentTypeError("method name before '=' cannot be empty")
        return name, Path(path).expanduser().resolve()
    path = Path(value).expanduser().resolve()
    return path.parent.name if path.name == "manifest.json" else path.name, path


def _summary(results: Sequence[dict[str, Any]], thresholds: Sequence[float]) -> dict[str, Any]:
    successful = [record for record in results if record.get("status") == "success"]
    if not successful:
        return {"count": 0}
    summary: dict[str, Any] = {
        "count": len(successful),
        "CD": float(np.mean([record["metrics"]["selected"]["chamfer_distance"] for record in successful])),
    }
    for threshold in thresholds:
        key = f"{float(threshold):g}"
        summary[f"F1-{key}"] = float(
            np.mean([record["metrics"]["selected"]["f1"][key]["f1"] for record in successful])
        )
    return summary


def _dataset_summaries(
    results: Sequence[dict[str, Any]], thresholds: Sequence[float]
) -> dict[str, dict[str, Any]]:
    datasets = sorted({str(record["dataset"]) for record in results})
    return {
        dataset: _summary(
            [record for record in results if record["dataset"] == dataset], thresholds
        )
        for dataset in datasets
    }


def _read_generation_records(manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    for record in manifest.get("records", []):
        if record.get("status") != "success":
            continue
        pred = Path(str(record["output_mesh"])).expanduser().resolve()
        gt = Path(str(record["ground_truth_mesh"])).expanduser().resolve()
        if not pred.is_file() or not gt.is_file():
            continue
        records.append(
            {
                "id": f"{record['dataset']}/{record['uid']}",
                "dataset": record["dataset"],
                "uid": record["uid"],
                "pred": str(pred),
                "gt": str(gt),
            }
        )
    records.sort(key=lambda record: (record["dataset"], record["uid"]))
    return records


def _evaluate_record(
    record: dict[str, Any],
    *,
    samples: int,
    seed: int,
    thresholds: Sequence[float],
    yaw_degrees: Sequence[float],
    up_axis: str,
    workers: int,
    native_gt_frame: bool,
) -> dict[str, Any]:
    """Evaluate one record in either the main process or a worker process."""

    try:
        metrics = evaluate_meshes(
            record["pred"],
            record["gt"],
            samples=samples,
            seed=seed,
            thresholds=thresholds,
            yaw_degrees=yaw_degrees,
            up_axis=up_axis,
            workers=workers,
            gt_rotation=None if native_gt_frame else gt_to_y_up(record["dataset"]),
        )
        return {**record, "status": "success", "metrics": metrics}
    except Exception as error:
        return {
            **record,
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }


def _evaluate_method(
    name: str,
    manifest_path: Path,
    output_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    source_records = _read_generation_records(manifest_path)
    gt_frame = "native" if args.native_gt_frame else "y_up"
    for record in source_records:
        record["gt_frame"] = gt_frame
    if args.id:
        requested_ids = set(args.id)
        source_records = [
            record for record in source_records if record["id"] in requested_ids
        ]
        found_ids = {record["id"] for record in source_records}
        missing_ids = sorted(requested_ids - found_ids)
        if missing_ids:
            raise ValueError(
                f"{name}: requested ID(s) unavailable: {', '.join(missing_ids)}"
            )
    previous_by_id: dict[str, dict[str, Any]] = {}
    if output_path.is_file() and not args.overwrite:
        try:
            previous = json.loads(output_path.read_text(encoding="utf-8"))
            previous_by_id = {
                record["id"]: record for record in previous.get("results", [])
            }
        except (OSError, json.JSONDecodeError, KeyError):
            previous_by_id = {}

    results = []
    pending = []
    for record in source_records:
        previous = previous_by_id.get(record["id"])
        if (
            previous
            and previous.get("status") == "success"
            and previous.get("pred") == record["pred"]
            and previous.get("gt") == record["gt"]
            and previous.get("gt_frame", "native") == record["gt_frame"]
        ):
            results.append(previous)
        else:
            pending.append(record)
    print(f"{name}: {len(source_records)} pairs, {len(results)} cached, {len(pending)} pending", flush=True)

    def save() -> dict[str, Any]:
        results.sort(key=lambda record: (record["dataset"], record["uid"]))
        payload = {
            "method": name,
            "generation_manifest": str(manifest_path),
            "protocol": {
                "normalization": "each shape independently centered/scaled into [-0.5, 0.5]",
                "samples_per_mesh": args.samples,
                "seed": args.seed,
                "CD": "unsquared mean(pred->gt) + mean(gt->pred)",
                "f1_thresholds": args.thresholds,
                "yaw_degrees": args.yaw_degrees,
                "up_axis": args.up_axis,
                "gt_frame": (
                    "stored GT frame (no conversion)"
                    if args.native_gt_frame
                    else "GT converted to +Y up per dataset (evaluate_geometry.GT_TO_Y_UP)"
                ),
            },
            "mean": _summary(results, args.thresholds),
            "by_dataset": _dataset_summaries(results, args.thresholds),
            "results": results,
        }
        atomic_json(output_path, payload)
        return payload

    save()
    evaluation_kwargs = {
        "samples": args.samples,
        "seed": args.seed,
        "thresholds": args.thresholds,
        "yaw_degrees": args.yaw_degrees,
        "up_axis": args.up_axis,
        "workers": args.workers,
        "native_gt_frame": args.native_gt_frame,
    }
    if args.jobs == 1:
        evaluated_records = (
            _evaluate_record(record, **evaluation_kwargs) for record in pending
        )
        iterator = zip(range(1, len(pending) + 1), evaluated_records)
        for position, evaluated in iterator:
            print(f"  [{position}/{len(pending)}] {evaluated['id']}", flush=True)
            results.append(evaluated)
            if evaluated["status"] == "error":
                print(f"    ERROR: {evaluated['error']}", flush=True)
                if args.fail_fast:
                    save()
                    raise RuntimeError(evaluated["error"])
            save()
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {
                executor.submit(_evaluate_record, record, **evaluation_kwargs): record
                for record in pending
            }
            for position, future in enumerate(as_completed(futures), 1):
                evaluated = future.result()
                print(f"  [{position}/{len(pending)}] {evaluated['id']}", flush=True)
                results.append(evaluated)
                if evaluated["status"] == "error":
                    print(f"    ERROR: {evaluated['error']}", flush=True)
                    if args.fail_fast:
                        for pending_future in futures:
                            pending_future.cancel()
                        save()
                        raise RuntimeError(evaluated["error"])
                save()
    return save()


def _write_comparison(output_root: Path, payloads: Sequence[dict[str, Any]]) -> None:
    comparison = {
        "metric_scope": "whole object (merged geometry), not part-level",
        "methods": [
            {
                "method": payload["method"],
                "mean": payload["mean"],
                "by_dataset": payload["by_dataset"],
            }
            for payload in payloads
        ],
    }
    atomic_json(output_root / "comparison.json", comparison)
    csv_path = output_root / "comparison.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    rows = []
    for payload in payloads:
        rows.append({"method": payload["method"], "dataset": "ALL", **payload["mean"]})
        for dataset, summary in payload["by_dataset"].items():
            rows.append({"method": payload["method"], "dataset": dataset, **summary})
    fields = ["method", "dataset", "count", "CD", "F1-0.1", "F1-0.05"]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)


def _write_common_comparison(
    output_root: Path, payloads: Sequence[dict[str, Any]]
) -> None:
    """Write summaries over the exact successful-ID intersection."""

    if not payloads:
        return
    successful_by_method = []
    for payload in payloads:
        successful_by_method.append(
            {
                record["id"]: record
                for record in payload["results"]
                if record.get("status") == "success"
            }
        )
    common_ids = sorted(
        set.intersection(*(set(records) for records in successful_by_method))
    )
    thresholds = payloads[0]["protocol"]["f1_thresholds"]
    methods = []
    rows = []
    for payload, records_by_id in zip(payloads, successful_by_method):
        records = [records_by_id[record_id] for record_id in common_ids]
        mean = _summary(records, thresholds)
        by_dataset = _dataset_summaries(records, thresholds)
        methods.append(
            {"method": payload["method"], "mean": mean, "by_dataset": by_dataset}
        )
        rows.append({"method": payload["method"], "dataset": "ALL", **mean})
        for dataset, summary in by_dataset.items():
            rows.append(
                {"method": payload["method"], "dataset": dataset, **summary}
            )

    atomic_json(
        output_root / "comparison_common.json",
        {
            "metric_scope": "whole object (merged geometry), not part-level",
            "subset": "exact intersection of successful asset IDs across all methods",
            "count": len(common_ids),
            "ids": common_ids,
            "methods": methods,
        },
    )
    csv_path = output_root / "comparison_common.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    fields = ["method", "dataset", "count", "CD", "F1-0.1", "F1-0.05"]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        action="append",
        help="NAME=/path/to/manifest.json; repeat (default: known result manifests)",
    )
    parser.add_argument(
        "--id",
        action="append",
        help="restrict every method to an exact DATASET/UID; repeat as needed",
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--yaw-degrees", type=float, nargs="+", default=list(DEFAULT_YAW_DEGREES))
    parser.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument(
        "--native-gt-frame",
        action="store_true",
        help="score GT in its stored frame (pre-2026-10-17 behaviour: SimReady GT left +Z up)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="number of mesh pairs to evaluate concurrently (default: 1)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.samples <= 0 or not args.thresholds or not args.yaw_degrees:
        raise ValueError("samples, thresholds, and yaw candidates must be non-empty/positive")
    if args.jobs <= 0 or args.workers == 0:
        raise ValueError("jobs must be positive and workers must be nonzero")
    output_root = args.output_root.expanduser().resolve()
    if args.method:
        methods = [_parse_method(value) for value in args.method]
        methods = [
            (name, path if path.suffix.lower() == ".json" else path / "manifest.json")
            for name, path in methods
        ]
    else:
        results_root = args.results_root.expanduser().resolve()
        methods = [
            (name, results_root / name / "manifest.json")
            for name in DEFAULT_METHODS
            if (results_root / name / "manifest.json").is_file()
        ]
    if not methods:
        raise ValueError("No generation manifests found")
    for name, path in methods:
        count = len(_read_generation_records(path))
        print(f"{name}: {count} completed generation pairs from {path}")
    if args.dry_run:
        print("Dry run only; no metrics were computed.")
        return 0

    payloads = []
    for name, manifest_path in methods:
        payloads.append(
            _evaluate_method(name, manifest_path, output_root / f"{name}.json", args)
        )
        _write_comparison(output_root, payloads)
        _write_common_comparison(output_root, payloads)
    print(f"Wrote {output_root / 'comparison.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
