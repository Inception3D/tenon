#!/usr/bin/env python3
"""Batch exact-example.py geometry remeshing for PartFlow evaluation OBJs."""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Sequence

import numpy as np

from generation_common import write_generation_manifest
from remesh_geometry_like_example import (
    export_obj_atomic,
    exported_y_up_to_internal_z_up,
    load_mesh,
    prepare_decoded_mesh_like_example,
    remesh_like_example,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = REPO_ROOT / "reprod" / "results_gen" / "partflow"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "reprod" / "results_gen" / "partflow_remeshed"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help="defaults to INPUT_ROOT/manifest_merged.json, then manifest.json",
    )
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--uid", action="append")
    parser.add_argument("--max", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--band", type=float, default=1.0)
    parser.add_argument("--project", type=float, default=0.0)
    parser.add_argument("--decimation-target", type=int, default=1_000_000)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if args.world_size <= 0:
        raise ValueError("--world-size must be positive")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("--rank must satisfy 0 <= rank < world-size")
    if args.source_manifest is not None:
        source_manifest = args.source_manifest.expanduser().resolve()
    else:
        merged_manifest = input_root / "manifest_merged.json"
        source_manifest = merged_manifest if merged_manifest.is_file() else input_root / "manifest.json"
    if not source_manifest.is_file():
        raise FileNotFoundError(f"PartFlow manifest not found: {source_manifest}")
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    selected_datasets = set(args.dataset or [])
    selected_uids = set(args.uid or [])
    source_records = [
        record
        for record in source.get("records", [])
        if record.get("status") == "success"
        and (not selected_datasets or record["dataset"] in selected_datasets)
        and (not selected_uids or record["uid"] in selected_uids)
    ]
    source_records.sort(key=lambda record: (record["dataset"], record["uid"]))
    if args.max is not None:
        if args.max <= 0:
            raise ValueError("--max must be positive")
        source_records = source_records[: args.max]
    if not source_records:
        raise ValueError("No completed PartFlow meshes matched the selection")
    total_selected = len(source_records)
    source_records = source_records[args.rank :: args.world_size]
    if not source_records:
        raise ValueError(f"Rank {args.rank} received no meshes from {total_selected} selected assets")

    records = []
    for source_record in source_records:
        output_mesh = output_root / source_record["dataset"] / f"{source_record['uid']}.obj"
        records.append(
            {
                "dataset": source_record["dataset"],
                "uid": source_record["uid"],
                "image_path": source_record["image_path"],
                "ground_truth_mesh": source_record["ground_truth_mesh"],
                "source_mesh": source_record["output_mesh"],
                "output_mesh": str(output_mesh),
                "status": "success" if output_mesh.is_file() else "pending",
            }
        )
    settings = {
        "source_manifest": str(source_manifest),
        "decode_cleanup": "fill_holes(max_hole_perimeter=3e-2), simplify(16777216)",
        "geometry_branch": "o_voxel.postprocess.to_glb remesh=True geometry operations",
        "input_coordinate_system": "exported Y-up (converted back to internal Z-up before remesh)",
        "output_coordinate_system": "exported Y-up",
        "resolution": args.resolution,
        "band": args.band,
        "project": args.project,
        "decimation_target": args.decimation_target,
        "rank": args.rank,
        "world_size": args.world_size,
    }
    manifest_path = (
        output_root / f"manifest_rank{args.rank:03d}_of_{args.world_size:03d}.json"
        if args.world_size > 1
        else output_root / "manifest.json"
    )
    pending = [
        (index, record)
        for index, record in enumerate(records)
        if args.overwrite or not Path(record["output_mesh"]).is_file()
    ]
    print(
        f"Selected {total_selected} assets; rank {args.rank}/{args.world_size} owns "
        f"{len(records)}: {len(records) - len(pending)} complete, {len(pending)} pending"
    )
    if args.dry_run:
        print(f"First input: {records[0]['source_mesh']}")
        print(f"First output: {records[0]['output_mesh']}")
        return 0

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PartFlow remeshing requires CUDA")
    method_name = "PartFlow (remeshed)"
    write_generation_manifest(manifest_path, method_name, records, settings)
    failures = 0
    for position, (index, record) in enumerate(pending, 1):
        started = time.time()
        print(f"[{position}/{len(pending)}] {record['dataset']}/{record['uid']}", flush=True)
        try:
            stage_timings = {}
            stage_started = time.perf_counter()
            source_mesh = load_mesh(Path(record["source_mesh"]))
            internal_vertices = exported_y_up_to_internal_z_up(np.asarray(source_mesh.vertices))
            stage_timings["mesh_load"] = time.perf_counter() - stage_started
            torch.cuda.synchronize()
            stage_started = time.perf_counter()
            prepared_vertices, prepared_faces = prepare_decoded_mesh_like_example(
                internal_vertices,
                np.asarray(source_mesh.faces),
            )
            vertices, faces = remesh_like_example(
                prepared_vertices,
                prepared_faces,
                resolution=args.resolution,
                band=args.band,
                project=args.project,
                decimation_target=args.decimation_target,
            )
            torch.cuda.synchronize()
            stage_timings["remesh_compute"] = time.perf_counter() - stage_started
            output_path = Path(record["output_mesh"])
            stage_started = time.perf_counter()
            export_obj_atomic(output_path, vertices, faces)
            stage_timings["mesh_export"] = time.perf_counter() - stage_started
            record.update(
                status="success",
                n_vertices=int(len(vertices)),
                n_faces=int(len(faces)),
                stage_timings_seconds=stage_timings,
                elapsed_seconds=time.time() - started,
            )
            record.pop("error", None)
            record.pop("traceback", None)
            del (
                source_mesh,
                internal_vertices,
                prepared_vertices,
                prepared_faces,
                vertices,
                faces,
            )
        except Exception as error:
            failures += 1
            record.update(
                status="error",
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(),
                elapsed_seconds=time.time() - started,
            )
            print(f"  ERROR: {record['error']}", flush=True)
            if args.fail_fast:
                write_generation_manifest(
                    manifest_path, method_name, records, settings
                )
                raise
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        write_generation_manifest(manifest_path, method_name, records, settings)

    print(f"Done: manifest {manifest_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
