"""Shared manifest and OBJ helpers for image-to-mesh baseline runners."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import trimesh


@dataclass(frozen=True)
class GenerationItem:
    dataset: str
    uid: str
    image_path: Path
    ground_truth_mesh: Path


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def safe_uid(value: str) -> str:
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ValueError(f"Unsafe uid: {value!r}")
    return value


def discover_rendered_inputs(
    datasets_root: Path,
    render_directory: str,
    selected_datasets: Sequence[str] | None = None,
    selected_uids: Sequence[str] | None = None,
    maximum: int | None = None,
) -> list[GenerationItem]:
    selected = set(selected_datasets or [])
    manifests = sorted(datasets_root.glob(f"*/{render_directory}/manifest.json"))
    available = {path.parents[1].name for path in manifests}
    missing_datasets = sorted(selected - available)
    if missing_datasets:
        raise ValueError(
            f"Dataset render manifest(s) not found: {', '.join(missing_datasets)}; "
            f"available: {', '.join(sorted(available))}"
        )

    items: list[GenerationItem] = []
    for manifest_path in manifests:
        dataset_root = manifest_path.parents[1]
        dataset = dataset_root.name
        if selected and dataset not in selected:
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest.get("records")
        if not isinstance(records, list):
            raise ValueError(f"No records list in {manifest_path}")
        for record in records:
            if record.get("status") != "success":
                continue
            uid = safe_uid(str(record["uid"]))
            image_path = Path(str(record["output_path"])).expanduser()
            if not image_path.is_absolute():
                image_path = manifest_path.parent / image_path
            if not image_path.is_file():
                # Render manifests are copied between machines and may retain
                # an absolute path from the source checkout.
                local_image = manifest_path.parent / "images" / f"{uid}.png"
                if local_image.is_file():
                    image_path = local_image

            # ``mesh_path`` may be an appearance-preserving copy used only by
            # Blender.  Geometry metrics must use the explicitly recorded
            # canonical ground-truth mesh whenever it is available.
            mesh_value = record.get("ground_truth_mesh") or record.get("mesh_path", "")
            mesh_path = Path(str(mesh_value)).expanduser()
            if not mesh_path.is_absolute():
                mesh_path = dataset_root / mesh_path
            if not mesh_path.is_file():
                local_mesh = dataset_root / f"{dataset}_mesh" / f"{uid}.glb"
                if local_mesh.is_file():
                    mesh_path = local_mesh
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing rendered image: {image_path}")
            if not mesh_path.is_file():
                raise FileNotFoundError(f"Missing GT mesh: {mesh_path}")
            items.append(
                GenerationItem(
                    dataset=dataset,
                    uid=uid,
                    image_path=image_path.resolve(),
                    ground_truth_mesh=mesh_path.resolve(),
                )
            )

    items.sort(key=lambda item: (item.dataset, item.uid))
    if selected_uids:
        requested = set(selected_uids)
        found = {item.uid for item in items}
        missing_uids = sorted(requested - found)
        if missing_uids:
            raise ValueError(f"Requested uid(s) not found: {', '.join(missing_uids)}")
        items = [item for item in items if item.uid in requested]
    if maximum is not None:
        if maximum <= 0:
            raise ValueError("--max must be positive")
        items = items[:maximum]
    if not items:
        raise ValueError("No successful rendered inputs matched the selection")
    return items


def mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    vertices = mesh.vertices
    faces = mesh.faces
    if hasattr(vertices, "detach"):
        vertices = vertices.detach().cpu().numpy()
    if hasattr(faces, "detach"):
        faces = faces.detach().cpu().numpy()
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError(f"Invalid mesh vertices: {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError(f"Invalid mesh faces: {faces.shape}")
    if not np.isfinite(vertices).all():
        raise ValueError("Mesh vertices contain non-finite values")
    return vertices, faces


def concatenate_meshes(meshes: Sequence[Any]) -> trimesh.Trimesh:
    valid = []
    for mesh in meshes:
        if mesh is None:
            continue
        vertices, faces = mesh_arrays(mesh)
        valid.append(trimesh.Trimesh(vertices=vertices, faces=faces, process=False))
    if not valid:
        raise ValueError("No valid generated part meshes to merge")
    return trimesh.util.concatenate(valid)


def export_mesh_atomic(path: Path, mesh: Any) -> tuple[int, int]:
    if not isinstance(mesh, trimesh.Trimesh):
        vertices, faces = mesh_arrays(mesh)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    else:
        vertices, faces = mesh_arrays(mesh)
    file_type = path.suffix.lower().lstrip(".")
    if file_type not in {"obj", "ply"}:
        raise ValueError(f"Unsupported mesh export format: {path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + f".tmp.{file_type}")
    mesh.export(temporary, file_type=file_type)
    temporary.replace(path)
    return len(vertices), len(faces)


def export_obj_atomic(path: Path, mesh: Any) -> tuple[int, int]:
    if path.suffix.lower() != ".obj":
        raise ValueError(f"OBJ output path must end in .obj: {path}")
    return export_mesh_atomic(path, mesh)


def initial_records(items: Sequence[GenerationItem], output_root: Path) -> list[dict[str, Any]]:
    records = []
    for item in items:
        output_path = output_root / item.dataset / f"{item.uid}.obj"
        records.append(
            {
                "dataset": item.dataset,
                "uid": item.uid,
                "image_path": str(item.image_path),
                "ground_truth_mesh": str(item.ground_truth_mesh),
                "output_mesh": str(output_path),
                "status": "success" if output_path.is_file() else "pending",
            }
        )
    return records


def status_counts(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        status = str(record["status"])
        counts[status] = counts.get(status, 0) + 1
    return counts


def write_generation_manifest(
    path: Path,
    method: str,
    records: list[dict[str, Any]],
    settings: dict[str, Any],
) -> None:
    pairs = [
        {
            "id": f"{record['dataset']}/{record['uid']}",
            "pred": record["output_mesh"],
            "gt": record["ground_truth_mesh"],
        }
        for record in records
        if record["status"] == "success"
    ]
    atomic_json(
        path,
        {
            "method": method,
            "geometry_only": True,
            "ground_truth_geometry_used_for_inference": False,
            "counts": status_counts(records),
            "settings": settings,
            "pairs": pairs,
            "records": records,
        },
    )
