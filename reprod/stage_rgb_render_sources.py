#!/usr/bin/env python3
"""Build appearance-preserving render meshes for geometry evaluation inputs.

The evaluation GLBs intentionally contain stable part-ID vertex colors.  Those
colors are useful for segmentation evaluation but are not valid conditioning
appearance.  This script recreates the same whole-object geometry with authored
materials and no semantic colors:

* PhysX-Mobility: exact OBJ pieces named by the source object annotation, with
  their MTL files and textures preserved.
* SimReady Warehouse: visible USD render meshes with instance transforms,
  face-varying UVs, and MDL diffuse textures/material colors converted to glTF.

Every staged GLB is rejected unless its face count and world-space bounds match
the corresponding evaluation GLB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import trimesh
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS_ROOT = REPO_ROOT / "reprod" / "datasets"
SUPPORTED_DATASETS = ("PhysX-Mobility", "PhysicalAI-SimReady-Warehouse-01")
DEFAULT_OUTPUT_DIRECTORY = "rgb_render_sources"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _scene_stats(scene: trimesh.Scene) -> tuple[np.ndarray, int, int]:
    bounds = np.asarray(scene.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError(f"invalid scene bounds: {bounds}")
    vertices = sum(len(mesh.vertices) for mesh in scene.geometry.values())
    faces = sum(len(mesh.faces) for mesh in scene.geometry.values())
    if not vertices or not faces:
        raise ValueError("scene has no triangle geometry")
    return bounds, vertices, faces


def _load_scene(path: Path) -> trimesh.Scene:
    loaded = trimesh.load(path, force="scene", process=False)
    if not isinstance(loaded, trimesh.Scene):
        raise TypeError(f"could not load {path} as a scene")
    return loaded


def _export_and_validate(
    scene: trimesh.Scene,
    output_path: Path,
    ground_truth_path: Path,
) -> dict[str, Any]:
    source_bounds, source_vertices, source_faces = _scene_stats(scene)
    ground_truth = _load_scene(ground_truth_path)
    gt_bounds, _, gt_faces = _scene_stats(ground_truth)
    extent = float(np.ptp(gt_bounds, axis=0).max())
    tolerance = max(2e-5, extent * 2e-5)
    if source_faces != gt_faces:
        raise ValueError(f"source/GT face-count mismatch: {source_faces} != {gt_faces}")
    if not np.allclose(source_bounds, gt_bounds, rtol=0.0, atol=tolerance):
        raise ValueError(
            f"source/GT bounds mismatch (atol={tolerance}): "
            f"{source_bounds.tolist()} != {gt_bounds.tolist()}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent,
        prefix=output_path.stem + ".",
        suffix=".tmp.glb",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(scene.export(file_type="glb"))
        reloaded = _load_scene(temporary)
        staged_bounds, staged_vertices, staged_faces = _scene_stats(reloaded)
        if staged_faces != gt_faces:
            raise ValueError(f"staged/GT face-count mismatch: {staged_faces} != {gt_faces}")
        if not np.allclose(staged_bounds, gt_bounds, rtol=0.0, atol=tolerance):
            raise ValueError(
                f"staged/GT bounds mismatch (atol={tolerance}): "
                f"{staged_bounds.tolist()} != {gt_bounds.tolist()}"
            )
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "source_vertices": source_vertices,
        "staged_vertices": staged_vertices,
        "num_faces": staged_faces,
        "bounds": staged_bounds.tolist(),
        "bounds_tolerance": tolerance,
    }


def _physx_scene(uid: str, source_root: Path) -> tuple[trimesh.Scene, dict[str, Any]]:
    annotation = json.loads((source_root / "finaljson" / f"{uid}.json").read_text())
    stems = [
        str(stem)
        for part in annotation.get("parts", [])
        for stem in part.get("obj", [])
    ]
    if not stems or len(stems) != len(set(stems)):
        raise ValueError(f"invalid or duplicated PhysX OBJ list for {uid}")

    scene = trimesh.Scene()
    textured = colored = 0
    source_files = []
    for index, stem in enumerate(stems):
        path = source_root / "partseg" / uid / "objs" / f"{stem}.obj"
        loaded = trimesh.load(path, force="mesh", process=False, maintain_order=True)
        if not isinstance(loaded, trimesh.Trimesh) or not len(loaded.faces):
            raise TypeError(f"could not load triangle mesh from {path}")
        material = getattr(loaded.visual, "material", None)
        if getattr(material, "image", None) is not None:
            textured += 1
        diffuse = np.asarray(getattr(material, "diffuse", [255, 255, 255, 255]))[:3]
        if len(diffuse) == 3 and int(diffuse.max()) != int(diffuse.min()):
            colored += 1
        name = f"piece_{index:04d}_{stem}"
        scene.add_geometry(loaded, geom_name=name, node_name=name)
        source_files.append(str(path))
    return scene, {
        "source_format": "PhysX OBJ/MTL",
        "source_files": source_files,
        "num_source_pieces": len(stems),
        "textured_pieces": textured,
        "non_gray_material_pieces": colored,
    }


def _triangulate_with_corners(
    face_counts: np.ndarray,
    face_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if int(face_counts.sum()) != len(face_indices):
        raise ValueError("USD faceVertexCounts do not match faceVertexIndices")
    triangles = []
    corners = []
    cursor = 0
    for count_value in face_counts:
        count = int(count_value)
        for offset in range(1, count - 1):
            corner = [cursor, cursor + offset, cursor + offset + 1]
            corners.append(corner)
            triangles.append(face_indices[corner])
        cursor += count
    return np.asarray(triangles, dtype=np.int64), np.asarray(corners, dtype=np.int64)


def _shader_inputs(material) -> dict[str, Any]:
    from pxr import Usd, UsdShade

    values: dict[str, Any] = {}
    if not material:
        return values
    for prim in Usd.PrimRange(material.GetPrim()):
        if not prim.IsA(UsdShade.Shader):
            continue
        for shader_input in UsdShade.Shader(prim).GetInputs():
            value = shader_input.Get()
            if value is not None:
                values.setdefault(str(shader_input.GetBaseName()), value)
    return values


def _rgb(value: Any, default=(0.7, 0.7, 0.7)) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float64).reshape(-1)[:3]
        if len(result) == 3 and np.isfinite(result).all():
            return np.clip(result, 0.0, 1.0)
    except (TypeError, ValueError):
        pass
    return np.asarray(default, dtype=np.float64)


def _asset_path(value: Any) -> Path | None:
    resolved = getattr(value, "resolvedPath", "")
    return Path(resolved) if resolved and Path(resolved).is_file() else None


def _display_color(prim) -> np.ndarray:
    from pxr import UsdGeom

    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
    if primvar:
        values = primvar.ComputeFlattened()
        if values:
            return _rgb(values[0])
    return np.asarray((0.7, 0.7, 0.7), dtype=np.float64)


def _material_for_prim(prim, material, inputs, cache):
    from trimesh.visual.material import PBRMaterial

    diffuse_path = _asset_path(inputs.get("diffuse_texture"))
    opacity_path = _asset_path(inputs.get("opacity_texture"))
    color = _rgb(
        inputs.get(
            "diffuse_color_constant",
            inputs.get("diffuse_reflection_color", inputs.get("diffuse_tint")),
        ),
        default=_display_color(prim),
    )
    key = (
        str(diffuse_path or ""),
        str(opacity_path or ""),
        tuple(np.round(color, 6)),
    )
    if key in cache:
        return cache[key], bool(diffuse_path)

    image = None
    alpha_mode = None
    if diffuse_path:
        image = Image.open(diffuse_path).convert("RGBA")
        if opacity_path and bool(inputs.get("enable_opacity_texture", True)):
            opacity = Image.open(opacity_path).convert("L").resize(image.size)
            image.putalpha(opacity)
            alpha_mode = "BLEND"
        factor = np.asarray([255, 255, 255, 255], dtype=np.uint8)
    else:
        factor = np.rint(np.r_[color, 1.0] * 255).astype(np.uint8)

    digest = hashlib.sha1(repr(key).encode()).hexdigest()[:12]
    result = PBRMaterial(
        name=f"authored_{digest}",
        baseColorTexture=image,
        baseColorFactor=factor,
        metallicFactor=float(inputs.get("metallic_constant", 0.0)),
        roughnessFactor=float(inputs.get("reflection_roughness_constant", 0.7)),
        doubleSided=True,
        alphaMode=alpha_mode,
    )
    cache[key] = result
    return result, bool(diffuse_path)


def _expanded_uv(prim, triangles: np.ndarray, corners: np.ndarray) -> np.ndarray | None:
    from pxr import UsdGeom

    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not primvar:
        return None
    values = np.asarray(primvar.ComputeFlattened(), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        return None
    interpolation = str(primvar.GetInterpolation())
    if interpolation == "faceVarying" and len(values) > corners.max(initial=-1):
        uv = values[corners]
    elif interpolation in {"vertex", "varying"} and len(values) > triangles.max(initial=-1):
        uv = values[triangles]
    elif interpolation == "constant" and len(values):
        uv = np.broadcast_to(values[0, :2], (*triangles.shape, 2))
    else:
        return None
    uv = np.asarray(uv[..., :2].reshape(-1, 2), dtype=np.float64)
    if not np.isfinite(uv).any():
        return None
    # A small number of SimReady meshes contain undefined UV corners.  glTF
    # forbids NaN accessor bounds, so map only those corners to a finite texel.
    return np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0)


def _warehouse_scene(
    source_path: Path,
) -> tuple[trimesh.Scene, dict[str, Any]]:
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(source_path), load=Usd.Stage.LoadAll)
    if stage is None:
        raise ValueError(f"Usd.Stage.Open failed: {source_path}")
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    scene = trimesh.Scene()
    material_cache = {}
    mesh_count = textured_count = missing_texture_refs = 0
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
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
        triangles, corners = _triangulate_with_corners(counts, indices)
        if str(usd_mesh.GetOrientationAttr().Get()) == "leftHanded":
            triangles[:, [1, 2]] = triangles[:, [2, 1]]
            corners[:, [1, 2]] = corners[:, [2, 1]]

        matrix = np.asarray(xforms.GetLocalToWorldTransform(prim), dtype=np.float64)
        points_h = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        transformed = (points_h @ matrix)[:, :3]
        expanded_vertices = transformed[triangles].reshape(-1, 3).astype(np.float32)
        expanded_faces = np.arange(len(expanded_vertices), dtype=np.int64).reshape(-1, 3)

        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        inputs = _shader_inputs(material)
        render_material, has_texture = _material_for_prim(
            prim, material, inputs, material_cache
        )
        uv = _expanded_uv(prim, triangles, corners)
        if has_texture and uv is None:
            missing_texture_refs += 1
        if uv is not None:
            scale = np.asarray(inputs.get("texture_scale", (1.0, 1.0)), dtype=float)[:2]
            uv = (uv - 0.5) * scale + 0.5
            rotation = math.radians(float(inputs.get("texture_rotate", 0.0)))
            if rotation:
                matrix_2d = np.asarray(
                    [[math.cos(rotation), -math.sin(rotation)],
                     [math.sin(rotation), math.cos(rotation)]]
                )
                uv = (uv - 0.5) @ matrix_2d.T + 0.5
            visual = trimesh.visual.TextureVisuals(uv=uv, material=render_material)
        else:
            visual = trimesh.visual.TextureVisuals(material=render_material)
        mesh = trimesh.Trimesh(
            vertices=expanded_vertices,
            faces=expanded_faces,
            visual=visual,
            process=False,
            validate=False,
        )
        name = f"usd_mesh_{mesh_count:04d}"
        scene.add_geometry(mesh, geom_name=name, node_name=name)
        mesh_count += 1
        textured_count += bool(has_texture and uv is not None)

    return scene, {
        "source_format": "OpenUSD with resolved MDL diffuse materials",
        "source_files": [str(source_path)],
        "num_source_pieces": mesh_count,
        "textured_pieces": textured_count,
        "texture_bindings_without_uv": missing_texture_refs,
        "unique_render_materials": len(material_cache),
    }


def _process(job: dict[str, Any]) -> dict[str, Any]:
    started = __import__("time").time()
    output_path = Path(job["output_path"])
    metadata_path = Path(job["metadata_path"])
    try:
        if job["dataset"] == "PhysX-Mobility":
            scene, appearance = _physx_scene(job["uid"], Path(job["source_root"]))
        else:
            source_path = Path(job["source_root"]) / job["relative_path"]
            scene, appearance = _warehouse_scene(source_path)
        geometry = _export_and_validate(scene, output_path, Path(job["ground_truth_mesh"]))
        record = dict(job)
        record.update(
            status="success",
            elapsed_seconds=__import__("time").time() - started,
            geometry_validation=geometry,
            appearance=appearance,
        )
        record.pop("source_root", None)
        _atomic_json(metadata_path, record)
        return record
    except Exception as error:
        record = dict(job)
        record.update(
            status="error",
            elapsed_seconds=__import__("time").time() - started,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        record.pop("source_root", None)
        _atomic_json(metadata_path, record)
        return record


def _jobs(
    datasets_root: Path,
    datasets: Iterable[str],
    output_directory: str,
    selected_uids: set[str],
    overwrite: bool,
    physx_source: Path | None,
    warehouse_source: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pending = []
    existing = []
    for dataset in datasets:
        dataset_root = datasets_root / dataset
        manifest = json.loads((dataset_root / "manifest.json").read_text())
        source_root = physx_source if dataset == "PhysX-Mobility" else warehouse_source
        if source_root is None:
            flag = "--physx-source" if dataset == "PhysX-Mobility" else "--warehouse-source"
            raise ValueError(f"{flag} is required when staging {dataset}")
        source_root = source_root.expanduser().resolve()
        for row in manifest["rows"]:
            included = row.get("ok") if dataset == "PhysX-Mobility" else row.get("included")
            if not included:
                continue
            uid = str(row["uid"])
            if selected_uids and uid not in selected_uids:
                continue
            output_path = dataset_root / output_directory / f"{uid}.glb"
            metadata_path = dataset_root / output_directory / "metadata" / f"{uid}.json"
            job = {
                "dataset": dataset,
                "uid": uid,
                "source_root": str(source_root),
                "relative_path": row.get("relative_path", ""),
                "ground_truth_mesh": str(Path(row["mesh"]).resolve()),
                "output_path": str(output_path.resolve()),
                "metadata_path": str(metadata_path.resolve()),
            }
            previous = None
            try:
                previous = json.loads(metadata_path.read_text())
            except (OSError, json.JSONDecodeError):
                pass
            if (
                not overwrite
                and output_path.is_file()
                and previous
                and previous.get("status") == "success"
            ):
                existing.append(previous)
            else:
                pending.append(job)
    if selected_uids:
        found = {job["uid"] for job in pending} | {row["uid"] for row in existing}
        missing = selected_uids - found
        if missing:
            raise ValueError(f"unknown UIDs: {sorted(missing)}")
    return pending, existing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--dataset", action="append", choices=SUPPORTED_DATASETS)
    parser.add_argument("--physx-source", type=Path, default=None,
                        help="Path to raw PhysX-Mobility source directory (containing finaljson/ and partseg/)")
    parser.add_argument("--warehouse-source", type=Path, default=None,
                        help="Path to raw PhysicalAI-SimReady-Warehouse-01 source directory")
    parser.add_argument("--uid", action="append")
    parser.add_argument("--output-directory", default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if Path(args.output_directory).name != args.output_directory:
        raise ValueError("--output-directory must be one directory name")
    datasets_root = args.datasets_root.expanduser().resolve()
    datasets = args.dataset or list(SUPPORTED_DATASETS)
    pending, existing = _jobs(
        datasets_root,
        datasets,
        args.output_directory,
        set(args.uid or []),
        args.overwrite,
        args.physx_source,
        args.warehouse_source,
    )
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"Selected {len(pending) + len(existing)}: {len(existing)} existing, "
          f"{len(pending)} pending", flush=True)
    records = list(existing)
    failures = 0
    if pending:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as executor:
            futures = {executor.submit(_process, job): job for job in pending}
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                records.append(record)
                failures += record["status"] != "success"
                print(
                    f"[{index}/{len(pending)}] {record['dataset']}/{record['uid']} "
                    f"{record['status']} {record['elapsed_seconds']:.1f}s"
                    + (f": {record.get('error')}" if record["status"] != "success" else ""),
                    flush=True,
                )

    for dataset in datasets:
        selected = sorted(
            (record for record in records if record["dataset"] == dataset),
            key=lambda record: record["uid"],
        )
        root = datasets_root / dataset / args.output_directory
        _atomic_json(root / "manifest.json", {
            "dataset": dataset,
            "purpose": "appearance-preserving render sources without semantic part colors",
            "records": [record for record in selected if record["status"] == "success"],
            "errors": [record for record in selected if record["status"] != "success"],
        })
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
