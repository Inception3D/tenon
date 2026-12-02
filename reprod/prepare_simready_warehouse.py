#!/usr/bin/env python3
"""Convert NVIDIA SimReady Warehouse assemblies into a part-evaluation benchmark.

The source catalog contains ordinary props with only one object-level semantic
label and assemblies whose constituent object instances carry authored
``SemanticsLabelsAPI`` labels.  Only assemblies provide defensible multi-part
ground truth, so this converter deliberately excludes ordinary props.  Every
visible render mesh is assigned to its nearest semantic ancestor; each such
ancestor becomes one dense instance/part ID.

OpenUSD is an optional dependency of TRELLIS.2.  Install ``usd-core`` or expose
an existing ``pxr`` package on ``PYTHONPATH`` before running this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_NAME = "PhysicalAI-SimReady-Warehouse-01"
DEFAULT_OUTPUT = REPO_ROOT / "reprod" / "datasets" / DATASET_NAME
CATALOG_NAME = "physical_ai_simready_warehouse_01.csv"
WORLD_SCENE = "physical_ai_simready_warehouse_01.usd"


def _require_usd() -> None:
    try:
        import pxr  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "OpenUSD Python bindings are required; install `usd-core` or add its "
            "site-packages directory to PYTHONPATH"
        ) from exc


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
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


def stable_color(part_id: int) -> np.ndarray:
    value = (part_id + 1) * 0x9E3779B1
    return np.asarray(
        [
            48 + ((value >> 0) & 0xBF),
            48 + ((value >> 8) & 0xBF),
            48 + ((value >> 16) & 0xBF),
            255,
        ],
        dtype=np.uint8,
    )


def resolve_catalog_path(source: Path, relative_path: str) -> Path:
    path = source / relative_path
    if path.is_file():
        return path
    if not path.suffix:
        for suffix in (".usd", ".usda", ".usdc"):
            candidate = path.with_suffix(suffix)
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(path)


def semantic_attributes(prim) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for attribute in prim.GetAttributes():
        name = attribute.GetName()
        if not (
            name.startswith("semantics:labels:")
            or name.endswith(":params:semanticData")
        ):
            continue
        value = attribute.Get()
        if value is None:
            continue
        if isinstance(value, str):
            normalized = [value]
        else:
            try:
                normalized = [str(item) for item in value]
            except TypeError:
                normalized = [str(value)]
        values[name] = normalized
    return values


def has_semantic_label(prim) -> bool:
    return any(
        str(schema).startswith("SemanticsLabelsAPI:")
        for schema in prim.GetAppliedSchemas()
    )


def nearest_semantic_ancestor(prim, stop_parent, semantic_paths: set[str]):
    current = prim
    while current and current.GetPath() != stop_parent:
        if str(current.GetPath()) in semantic_paths:
            return current
        current = current.GetParent()
    return None


def triangulate(face_counts: np.ndarray, face_indices: np.ndarray) -> np.ndarray:
    """Fan-triangulate USD polygon faces while retaining their source component."""
    if face_counts.ndim != 1 or face_indices.ndim != 1:
        raise ValueError("invalid USD face arrays")
    if int(face_counts.sum()) != len(face_indices):
        raise ValueError("faceVertexCounts do not match faceVertexIndices")
    triangles = np.empty((int(np.maximum(face_counts - 2, 0).sum()), 3), dtype=np.int64)
    cursor = 0
    triangle_cursor = 0
    for count_value in face_counts:
        count = int(count_value)
        polygon = face_indices[cursor : cursor + count]
        cursor += count
        if count < 3:
            continue
        end = triangle_cursor + count - 2
        triangles[triangle_cursor:end, 0] = polygon[0]
        triangles[triangle_cursor:end, 1] = polygon[1:-1]
        triangles[triangle_cursor:end, 2] = polygon[2:]
        triangle_cursor = end
    return triangles


def safe_uid(asset_name: str) -> str:
    uid = re.sub(r"[^A-Za-z0-9._-]+", "_", asset_name).strip("._")
    if not uid:
        raise ValueError(f"cannot form a UID from {asset_name!r}")
    return uid


def inspect_or_materialize(job: tuple[dict[str, str], str, str, bool, int, int]) -> dict:
    row, source_string, output_string, overwrite, max_parts, max_triangles = job
    source = Path(source_string)
    output = Path(output_string)
    uid = safe_uid(row["asset_name"])
    result = {
        "uid": uid,
        "asset_name": row["asset_name"],
        "catalog_label": row.get("label", ""),
        "q_code": row.get("q_code", ""),
        "classification": row.get("classification", ""),
        "relative_path": row["relative_path"],
        "included": False,
        "reason": "",
    }
    try:
        from pxr import Usd, UsdGeom

        source_path = resolve_catalog_path(source, row["relative_path"])
        stage = Usd.Stage.Open(str(source_path), load=Usd.Stage.LoadAll)
        if stage is None:
            raise ValueError("Usd.Stage.Open returned None")
        default_prim = stage.GetDefaultPrim()
        if not default_prim:
            raise ValueError("stage has no default prim")

        prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
        semantic_paths = {
            str(prim.GetPath()) for prim in prims if has_semantic_label(prim)
        }
        stop_parent = default_prim.GetPath().GetParentPath()
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        mesh_records = []
        owner_by_path = {}
        unlabeled_meshes = []
        source_polygons = 0
        triangle_count = 0

        for prim in prims:
            if not prim.IsA(UsdGeom.Mesh):
                continue
            imageable = UsdGeom.Imageable(prim)
            if str(imageable.ComputeVisibility()) == "invisible":
                continue
            if str(imageable.ComputePurpose()) not in {"default", "render"}:
                continue

            usd_mesh = UsdGeom.Mesh(prim)
            points_value = usd_mesh.GetPointsAttr().Get(Usd.TimeCode.Default())
            counts_value = usd_mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.Default())
            indices_value = usd_mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.Default())
            if points_value is None or counts_value is None or indices_value is None:
                continue
            points = np.asarray(points_value, dtype=np.float64)
            counts = np.asarray(counts_value, dtype=np.int64)
            indices = np.asarray(indices_value, dtype=np.int64)
            if not len(points) or not len(counts):
                continue
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError(f"{prim.GetPath()}: invalid points")
            if indices.min(initial=0) < 0 or indices.max(initial=-1) >= len(points):
                raise ValueError(f"{prim.GetPath()}: face index out of bounds")
            if str(usd_mesh.GetSubdivisionSchemeAttr().Get()) != "none":
                raise ValueError(f"{prim.GetPath()}: unsupported subdivision surface")

            owner = nearest_semantic_ancestor(prim, stop_parent, semantic_paths)
            if owner is None:
                unlabeled_meshes.append(str(prim.GetPath()))
                continue
            owner_path = str(owner.GetPath())
            owner_by_path[owner_path] = owner
            triangles = triangulate(counts, indices)
            if str(usd_mesh.GetOrientationAttr().Get()) == "leftHanded":
                triangles[:, [1, 2]] = triangles[:, [2, 1]]

            matrix = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            points_h = np.concatenate(
                [points, np.ones((len(points), 1), dtype=np.float64)], axis=1
            )
            transformed = (points_h @ matrix)[:, :3]
            if not np.isfinite(transformed).all():
                raise ValueError(f"{prim.GetPath()}: transform produced non-finite points")
            mesh_records.append((owner_path, str(prim.GetPath()), transformed, triangles))
            source_polygons += len(counts)
            triangle_count += len(triangles)

        owner_paths = sorted(owner_by_path)
        result.update(
            {
                "visible_meshes": len(mesh_records) + len(unlabeled_meshes),
                "labeled_meshes": len(mesh_records),
                "unlabeled_meshes": unlabeled_meshes,
                "num_parts": len(owner_paths),
                "source_polygons": source_polygons,
                "triangles": triangle_count,
            }
        )
        if unlabeled_meshes:
            result["reason"] = "visible_mesh_without_semantic_ancestor"
            return result
        if len(owner_paths) < 2:
            result["reason"] = "fewer_than_two_semantic_components"
            return result
        if len(owner_paths) > max_parts:
            result["reason"] = "too_many_semantic_components"
            return result
        if triangle_count > max_triangles:
            result["reason"] = "too_many_triangles"
            return result
        if not mesh_records:
            result["reason"] = "no_visible_labeled_meshes"
            return result

        part_ids = {path: index for index, path in enumerate(owner_paths)}
        all_vertices = []
        all_faces = []
        all_colors = []
        all_labels = []
        part_meshes: dict[str, list[str]] = defaultdict(list)
        part_face_counts: Counter[str] = Counter()
        vertex_offset = 0
        for owner_path, mesh_path, vertices, faces in mesh_records:
            part_id = part_ids[owner_path]
            all_vertices.append(vertices.astype(np.float32))
            all_faces.append(faces + vertex_offset)
            all_colors.append(
                np.repeat(stable_color(part_id)[None], len(vertices), axis=0)
            )
            all_labels.append(np.full(len(faces), part_id, dtype=np.int32))
            part_meshes[owner_path].append(mesh_path)
            part_face_counts[owner_path] += len(faces)
            vertex_offset += len(vertices)

        vertices = np.concatenate(all_vertices)
        faces = np.concatenate(all_faces)
        colors = np.concatenate(all_colors)
        labels = np.concatenate(all_labels)
        extent = float(np.ptp(vertices, axis=0).max())
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError("degenerate combined bounds")

        mesh_path = output / f"{DATASET_NAME}_mesh" / f"{uid}.glb"
        gt_path = output / f"{DATASET_NAME}_instance_gt" / f"{uid}.npy"
        annotation_path = output / "annotations" / f"{uid}.json"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        combined = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            vertex_colors=colors,
            process=False,
            validate=False,
        )
        if overwrite or not mesh_path.is_file() or not gt_path.is_file():
            temporary = mesh_path.with_suffix(f".{os.getpid()}.tmp.glb")
            try:
                combined.export(str(temporary), file_type="glb")
                loaded = trimesh.load(temporary, process=False)
                if isinstance(loaded, trimesh.Scene):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        loaded = loaded.dump(concatenate=True)
                if not isinstance(loaded, trimesh.Trimesh):
                    raise TypeError("GLB did not reload as a mesh")
                if len(loaded.faces) != len(labels):
                    raise AssertionError(
                        f"GLB has {len(loaded.faces)} faces but GT has {len(labels)}"
                    )
                exported_triangles = np.asarray(loaded.vertices)[np.asarray(loaded.faces)]
                source_triangles = vertices[faces]
                if exported_triangles.shape != source_triangles.shape or not np.allclose(
                    exported_triangles, source_triangles, rtol=0.0, atol=2e-5
                ):
                    raise AssertionError("GLB export changed triangle order or geometry")
                os.replace(temporary, mesh_path)
            finally:
                temporary.unlink(missing_ok=True)
            atomic_npy(gt_path, labels)
        else:
            loaded = trimesh.load(mesh_path, process=False)
            if isinstance(loaded, trimesh.Scene):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    loaded = loaded.dump(concatenate=True)
            existing = np.load(gt_path, allow_pickle=False)
            if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) != len(existing):
                raise ValueError("existing GLB and ground truth are inconsistent")
            if not np.array_equal(existing, labels):
                raise ValueError("existing ground truth differs from current USD source")

        parts = []
        for owner_path in owner_paths:
            owner = owner_by_path[owner_path]
            parts.append(
                {
                    "part_id": part_ids[owner_path],
                    "prim_path": owner_path,
                    "prim_name": owner.GetName(),
                    "semantic_attributes": semantic_attributes(owner),
                    "mesh_prims": part_meshes[owner_path],
                    "num_faces": int(part_face_counts[owner_path]),
                }
            )
        annotation = {
            "uid": uid,
            "asset_name": row["asset_name"],
            "catalog_label": row.get("label", ""),
            "q_code": row.get("q_code", ""),
            "classification": row.get("classification", ""),
            "source_usd": str(source_path),
            "ground_truth_policy": "nearest_semantic_ancestor_instance",
            "num_parts": len(parts),
            "num_vertices": len(vertices),
            "num_faces": len(faces),
            "parts": parts,
        }
        atomic_json(annotation_path, annotation)
        result.update(
            {
                "included": True,
                "reason": "",
                "category": row.get("label", "").strip() or "Assembly",
                "num_vertices": len(vertices),
                "num_faces": len(faces),
                "mesh": str(mesh_path),
                "mesh_sha256": sha256_file(mesh_path),
                "ground_truth": str(gt_path),
                "annotation": str(annotation_path),
            }
        )
        return result
    except Exception as exc:  # noqa: BLE001 - record per-asset source failures
        result["reason"] = "conversion_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to downloaded PhysicalAI-SimReady-Warehouse-01 directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-parts", type=int, default=128)
    parser.add_argument("--max-triangles", type=int, default=4_000_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.max_parts < 2 or args.max_triangles < 1:
        parser.error("workers/max-parts/max-triangles must be positive and max-parts >= 2")
    _require_usd()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    catalog = source / CATALOG_NAME
    if not catalog.is_file():
        raise FileNotFoundError(catalog)
    with catalog.open(newline="") as handle:
        catalog_rows = list(csv.DictReader(handle))
    if len({row["asset_name"] for row in catalog_rows}) != len(catalog_rows):
        raise ValueError("catalog contains duplicate asset names")

    assembly_rows = [
        row
        for row in catalog_rows
        if row["classification"] == "Assembly" and row["relative_path"] != WORLD_SCENE
    ]
    if args.limit is not None:
        assembly_rows = assembly_rows[: args.limit]
    output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            row,
            str(source),
            str(output),
            args.overwrite,
            args.max_parts,
            args.max_triangles,
        )
        for row in assembly_rows
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(inspect_or_materialize, job): job[0] for job in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if index % 10 == 0 or index == len(jobs):
                included = sum(row["included"] for row in rows)
                errors = sum(row["reason"] == "conversion_error" for row in rows)
                print(
                    f"processed {index:,}/{len(jobs):,}; included={included:,}; "
                    f"errors={errors:,}",
                    flush=True,
                )
    rows.sort(key=lambda row: row["uid"])
    included_rows = [row for row in rows if row["included"]]
    categories: dict[str, list[str]] = defaultdict(list)
    for row in included_rows:
        categories[row["category"]].append(row["uid"])
    semantic = {
        category: sorted(uids)
        for category, uids in sorted(categories.items())
    }
    atomic_json(output / f"{DATASET_NAME}_semantic.json", semantic)
    atomic_json(
        output / "excluded_assets.json",
        {
            "policy_exclusions": [row for row in rows if not row["included"]],
            "ordinary_props_not_considered": sum(
                row["classification"] != "Assembly" for row in catalog_rows
            ),
            "world_scene_not_considered": 1,
        },
    )
    manifest = {
        "dataset": DATASET_NAME,
        "source": str(source),
        "source_catalog": str(catalog),
        "catalog_assets": len(catalog_rows),
        "catalog_classifications": dict(
            sorted(Counter(row["classification"] for row in catalog_rows).items())
        ),
        "ground_truth_policy": "nearest_semantic_ancestor_instance",
        "ordinary_props_excluded_because_no_part_ground_truth": sum(
            row["classification"] != "Assembly" for row in catalog_rows
        ),
        "world_scene_excluded": 1,
        "assembly_candidates": len(assembly_rows),
        "included_assets": len(included_rows),
        "excluded_assembly_assets": len(rows) - len(included_rows),
        "exclusion_reason_counts": dict(
            sorted(Counter(row["reason"] for row in rows if not row["included"]).items())
        ),
        "max_parts": args.max_parts,
        "max_triangles": args.max_triangles,
        "category_counts": {key: len(value) for key, value in semantic.items()},
        "part_count": {
            "min": min((row["num_parts"] for row in included_rows), default=None),
            "max": max((row["num_parts"] for row in included_rows), default=None),
        },
        "face_count": {
            "min": min((row["num_faces"] for row in included_rows), default=None),
            "max": max((row["num_faces"] for row in included_rows), default=None),
            "total": sum(row["num_faces"] for row in included_rows),
        },
        "rows": rows,
    }
    atomic_json(output / "manifest.json", manifest)
    shutil.copy2(catalog, output / CATALOG_NAME)
    print(json.dumps({key: value for key, value in manifest.items() if key != "rows"}, indent=2))
    return 0 if not manifest["exclusion_reason_counts"].get("conversion_error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
