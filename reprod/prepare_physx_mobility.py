#!/usr/bin/env python3
"""Materialize a contamination-filtered PhysX-Mobility evaluation dataset.

The source release stores one object as many OBJ files and records the evaluated
semantic grouping in ``finaljson/<uid>.json``.  This script concatenates those
selected OBJ files into one GLB, writes one dense part ID per GLB face, and
preserves the semantic annotation in a sidecar.  The downloaded source is never
modified.

By default the clean set is conservative: it excludes direct shared-ID assets,
additional near-exact/partial-near-exact geometry matches, and every review UID
from ``verify_physx_mobility_leakage.py``.  ``--include-review`` retains the
review-only assets while still excluding confirmed contamination.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def load_obj_geometry(path: Path) -> trimesh.Trimesh:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = trimesh.load(path, process=False, skip_materials=True)
    if isinstance(loaded, trimesh.Scene):
        geometries = [geometry for geometry in loaded.geometry.values() if len(geometry.faces)]
        if not geometries:
            raise ValueError(f"{path}: OBJ scene contains no faces")
        loaded = trimesh.util.concatenate(geometries)
    if not isinstance(loaded, trimesh.Trimesh) or not len(loaded.vertices) or not len(loaded.faces):
        raise ValueError(f"{path}: expected a non-empty mesh")
    return loaded


DEFAULT_UIDS_FILE = REPO_ROOT / "reprod/splits/physx_mobility_438_uids.txt"
DEFAULT_OUTPUT = REPO_ROOT / "reprod/datasets/PhysX-Mobility"


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        np.save(handle, array, allow_pickle=False)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def truthy(value: object) -> bool:
    return str(value).lower() == "true"


def validate_audit(audit: Path) -> tuple[dict, set[str], set[str], set[str]]:
    summary = json.loads((audit / "summary.json").read_text())
    if int(summary.get("errors", -1)) != 0:
        raise RuntimeError("leakage audit is incomplete or contains errors")
    if int(summary.get("non_id_candidates_scanned", -1)) != 454:
        raise RuntimeError("leakage audit did not scan all 454 non-ID candidates")
    recall = summary.get("control_recall", {})
    expected_controls = int(summary.get("positive_controls", -1))
    if expected_controls < 1 or any(int(value) != expected_controls for value in recall.values()):
        raise RuntimeError(f"leakage audit positive controls failed: {recall}")

    direct_rows = read_csv(audit / "direct_partnetmobility_overlaps.csv")
    direct = {row["physx_uid"] for row in direct_rows}
    if Counter(row["status"] for row in direct_rows) != {
        "all_objs_byte_identical": len(direct_rows),
    }:
        raise RuntimeError("direct-overlap byte verification is not clean")

    surfaces = read_csv(audit / "final_surface_results.csv")
    unknown = [row for row in surfaces if not truthy(row["is_control"])]
    errors = [row for row in unknown if row["classification"] == "error"]
    if errors:
        raise RuntimeError(f"final surface report contains {len(errors)} errors")
    confirmed = {
        row["eval_uid"] for row in unknown
        if row["classification"] in {"near_exact", "partial_near_exact"}
    }
    review = {
        row["eval_uid"] for row in unknown if row["classification"] == "review"
    }
    return summary, direct, confirmed, review


def stable_color(part_id: int) -> np.ndarray:
    """Return an opaque deterministic color without making part zero black."""
    value = (part_id + 1) * 0x9E3779B1
    return np.asarray([
        48 + ((value >> 0) & 0xBF),
        48 + ((value >> 8) & 0xBF),
        48 + ((value >> 16) & 0xBF),
        255,
    ], dtype=np.uint8)


def loaded_triangle_vertices(path: Path) -> tuple[np.ndarray, int, int]:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            loaded = loaded.dump(concatenate=True)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"{path}: expected a mesh after GLB reload")
    triangles = np.asarray(loaded.vertices)[np.asarray(loaded.faces)]
    return triangles, len(loaded.vertices), len(loaded.faces)


def materialize_one(job: tuple[str, str, str, bool]) -> dict:
    uid, source_string, output_string, overwrite = job
    source = Path(source_string)
    output = Path(output_string)
    mesh_path = output / "PhysX-Mobility_mesh" / f"{uid}.glb"
    gt_path = output / "PhysX-Mobility_instance_gt" / f"{uid}.npy"
    annotation_path = output / "annotations" / f"{uid}.json"
    try:
        metadata = json.loads((source / "finaljson" / f"{uid}.json").read_text())
        parts = metadata.get("parts", [])
        if len(parts) < 2:
            raise ValueError(f"expected at least two semantic parts, found {len(parts)}")

        part_meshes = []
        face_labels = []
        sidecar_parts = []
        referenced: set[str] = set()
        for dense_id, part in enumerate(parts):
            stems = [str(stem) for stem in part.get("obj", [])]
            if not stems:
                raise ValueError(f"part {dense_id} has no OBJ references")
            duplicate = referenced.intersection(stems)
            if duplicate:
                raise ValueError(f"duplicate OBJ references: {sorted(duplicate)[:3]}")
            referenced.update(stems)
            pieces = [
                load_obj_geometry(source / "partseg" / uid / "objs" / f"{stem}.obj")
                for stem in stems
            ]
            mesh = trimesh.util.concatenate(pieces)
            color = stable_color(dense_id)
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh,
                vertex_colors=np.repeat(color[None], len(mesh.vertices), axis=0),
            )
            part_meshes.append(mesh)
            face_labels.append(np.full(len(mesh.faces), dense_id, dtype=np.int32))
            sidecar_parts.append({
                "part_id": dense_id,
                "source_label": part.get("label"),
                "name": part.get("name"),
                "material": part.get("material"),
                "obj": stems,
                "num_vertices": int(len(mesh.vertices)),
                "num_faces": int(len(mesh.faces)),
            })

        combined = trimesh.util.concatenate(part_meshes)
        labels = np.concatenate(face_labels)
        if len(combined.faces) != len(labels):
            raise AssertionError("face/label length mismatch before export")
        vertices = np.asarray(combined.vertices)
        if not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError("empty or non-finite evaluated mesh")
        extent = float(np.ptp(vertices, axis=0).max())
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError("degenerate evaluated mesh bounds")

        if overwrite or not mesh_path.is_file() or not gt_path.is_file():
            mesh_path.parent.mkdir(parents=True, exist_ok=True)
            glb = combined.export(file_type="glb")
            temporary = mesh_path.with_suffix(f".{os.getpid()}.tmp.glb")
            temporary.write_bytes(glb)
            try:
                reloaded_triangles, reloaded_vertices, reloaded_faces = (
                    loaded_triangle_vertices(temporary)
                )
                original_triangles = vertices[np.asarray(combined.faces)]
                if (
                    reloaded_triangles.shape != original_triangles.shape
                    or not np.allclose(
                        reloaded_triangles, original_triangles, rtol=0.0, atol=2e-6,
                    )
                ):
                    raise AssertionError("GLB export changed triangle order or geometry")
                if reloaded_faces != len(labels):
                    raise AssertionError("GLB face count does not match labels")
                os.replace(temporary, mesh_path)
            finally:
                temporary.unlink(missing_ok=True)
            atomic_npy(gt_path, labels)
        else:
            reloaded_triangles, reloaded_vertices, reloaded_faces = (
                loaded_triangle_vertices(mesh_path)
            )
            if reloaded_faces != len(labels):
                raise ValueError(
                    f"existing GLB/GT source mismatch: {reloaded_faces} != {len(labels)}"
                )
            existing_labels = np.load(gt_path, allow_pickle=False)
            if not np.array_equal(existing_labels, labels):
                raise ValueError("existing ground-truth labels differ from source annotation")

        annotation = {
            "uid": uid,
            "object_name": metadata.get("object_name"),
            "category": metadata.get("category") or "unknown",
            "dimension": metadata.get("dimension"),
            "num_parts": len(sidecar_parts),
            "num_vertices": int(reloaded_vertices),
            "num_faces": int(reloaded_faces),
            "parts": sidecar_parts,
            "group_info": metadata.get("group_info"),
        }
        atomic_json(annotation_path, annotation)
        return {
            "uid": uid,
            "ok": True,
            "category": annotation["category"],
            "object_name": annotation["object_name"],
            "num_parts": len(sidecar_parts),
            "num_vertices": int(reloaded_vertices),
            "num_faces": int(reloaded_faces),
            "mesh": str(mesh_path),
            "mesh_sha256": sha256_file(mesh_path),
            "ground_truth": str(gt_path),
            "annotation": str(annotation_path),
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001 - per-asset errors belong in the manifest
        return {
            "uid": uid,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to raw PhysX_mobility directory (containing finaljson/ and partseg/)")
    parser.add_argument("--uids-file", type=Path, default=DEFAULT_UIDS_FILE, help="UID split file (default: 438 decontaminated benchmark assets)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    source = args.source.expanduser().resolve()
    uids_file = args.uids_file.expanduser().resolve()
    output = args.output.expanduser().resolve()
    all_uids = {path.stem for path in (source / "finaljson").glob("*.json")}
    requested = [
        line.strip()
        for line in uids_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    missing = [u for u in requested if u not in all_uids]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} requested PhysX-Mobility UIDs not found under {source / 'finaljson'} "
            f"(e.g. {missing[:5]})"
        )
    safe = sorted(set(requested), key=int)
    if not safe:
        raise RuntimeError("split file produced an empty evaluation set")

    output.mkdir(parents=True, exist_ok=True)
    print(
        f"PhysX source={len(all_uids):,}; split={uids_file.name}; materializing={len(safe):,}",
        flush=True,
    )
    jobs = [(uid, str(source), str(output), args.overwrite) for uid in safe]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(materialize_one, job): job[0] for job in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if index % 25 == 0 or index == len(jobs):
                failures = sum(not row["ok"] for row in rows)
                print(
                    f"materialized {index:,}/{len(jobs):,}; failures={failures}",
                    flush=True,
                )
    rows.sort(key=lambda row: int(row["uid"]))
    failures = [row for row in rows if not row["ok"]]

    categories: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["ok"]:
            categories[str(row["category"])].append(row["uid"])
    semantic = {
        category: sorted(uids, key=int)
        for category, uids in sorted(categories.items())
    }
    atomic_json(output / "PhysX-Mobility_semantic.json", semantic)
    atomic_json(output / "manifest.json", {
        "source": str(source),
        "uids_file": str(uids_file),
        "source_assets": len(all_uids),
        "assets_requested": len(safe),
        "assets_materialized": len(rows) - len(failures),
        "errors": failures,
        "rows": rows,
    })
    print(
        f"complete: {len(rows) - len(failures):,}/{len(safe):,} assets; "
        f"output={output}",
        flush=True,
    )
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
