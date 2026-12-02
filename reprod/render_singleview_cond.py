#!/usr/bin/env python3
"""Render one deterministic ``render_cond.py`` view per evaluation asset.

The TRELLIS.2 data toolkit normally renders 16 randomly offset Hammersley views.
For evaluation we construct that same candidate distribution deterministically,
choose a different candidate index from the asset identifier, and invoke the
original Blender backend with only the selected view.  This avoids rendering 15
images per asset that would immediately be discarded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS_ROOT = REPO_ROOT / "reprod" / "datasets"
DEFAULT_BLENDER = Path(
    os.environ.get(
        "BLENDER_PATH",
        Path.home() / ".cache" / "blender-3.0.1-linux-x64" / "blender",
    )
)
DEFAULT_DATASETS = (
    "PhysX-Mobility",
    "PhysicalAI-SimReady-Warehouse-01",
)
SUPPORTED_DATASETS = (*DEFAULT_DATASETS, "PartObjaverse-Tiny")
OUTPUT_DIRECTORY = "renders_cond_singleview"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # The pid keeps concurrent shards from writing the same temporary file.
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _radical_inverse(base: int, n: int) -> float:
    value = 0.0
    inverse_base = 1.0 / base
    inverse_base_n = inverse_base
    while n > 0:
        digit = n % base
        value += digit * inverse_base_n
        n //= base
        inverse_base_n *= inverse_base
    return value


def _sphere_hammersley(index: int, count: int, offset: tuple[float, float]) -> tuple[float, float]:
    """Exact two-dimensional sequence used by data_toolkit/utils.py."""

    u = index / count + offset[0] / count
    v = _radical_inverse(2, index) + offset[1]
    u = 2.0 * u if u < 0.25 else 2.0 / 3.0 * u + 1.0 / 3.0
    pitch = float(np.arccos(1.0 - 2.0 * u) - np.pi / 2.0)
    yaw = float(v * 2.0 * np.pi)
    return yaw, pitch


def _asset_digest(dataset: str, uid: str) -> bytes:
    return hashlib.sha256(f"{dataset}/{uid}".encode("utf-8")).digest()


def _selected_view(dataset: str, uid: str, candidate_count: int) -> tuple[int, int, dict[str, float]]:
    """Reproduce render_cond camera sampling, then select one stable candidate."""

    digest = _asset_digest(dataset, uid)
    seed = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    selected_index = int.from_bytes(digest[4:8], "big") % candidate_count
    random = np.random.RandomState(seed)
    offset = (float(random.rand()), float(random.rand()))

    fov_min, fov_max = 10.0, 70.0
    radius_min = math.sqrt(3.0) / 2.0 / math.sin(fov_max / 360.0 * math.pi)
    radius_max = math.sqrt(3.0) / 2.0 / math.sin(fov_min / 360.0 * math.pi)
    k_min = 1.0 / radius_max**2
    k_max = 1.0 / radius_min**2
    radii = 1.0 / np.sqrt(random.uniform(k_min, k_max, candidate_count))

    yaw, pitch = _sphere_hammersley(selected_index, candidate_count, offset)
    radius = float(radii[selected_index])
    fov = float(2.0 * np.arcsin(math.sqrt(3.0) / 2.0 / radius))
    return selected_index, seed, {
        "yaw": yaw,
        "pitch": pitch,
        "radius": radius,
        "fov": fov,
    }


def _camera_vector_to_blender(dataset: str, vector: Sequence[float]) -> list[float]:
    """Convert a saved viewer vector to the dataset's Blender camera frame.

    SimReady's staged GLBs receive Blender's glTF import-axis conversion. The
    established PhysX camera convention already matches Blender and must stay
    unchanged.
    """
    if len(vector) != 3:
        raise ValueError(f"expected a 3-vector, found {len(vector)} values")
    x, y, z = (float(value) for value in vector)
    if dataset == "PhysicalAI-SimReady-Warehouse-01":
        return [x, -z, y]
    return [x, y, z]


def _load_camera_pose_file(path: Path, dataset: str) -> dict[str, dict[str, Any]]:
    """Load exact Viser poses and convert them into Blender scene coordinates."""
    views: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) != 14:
            raise ValueError(
                f"{path}:{line_number}: expected UID plus 13 camera values"
            )
        uid = fields[0]
        if uid in views:
            raise ValueError(f"{path}:{line_number}: duplicate UID {uid!r}")
        try:
            values = [float(value) for value in fields[1:]]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid camera value") from error
        if not np.isfinite(values).all():
            raise ValueError(f"{path}:{line_number}: non-finite camera value")
        position = np.asarray(values[0:3], dtype=np.float64)
        look_at = np.asarray(values[3:6], dtype=np.float64)
        up_direction = np.asarray(values[6:9], dtype=np.float64)
        fov_degrees, yaw_degrees, pitch_degrees, saved_radius = values[9:13]
        measured_radius = float(np.linalg.norm(position - look_at))
        if not math.isclose(measured_radius, saved_radius, abs_tol=1e-5):
            raise ValueError(f"{path}:{line_number}: stored radius does not match position")
        if measured_radius <= 0 or not 0 < fov_degrees < 180:
            raise ValueError(f"{path}:{line_number}: invalid radius or FOV")
        views[uid] = {
            "position": _camera_vector_to_blender(dataset, position),
            "look_at": _camera_vector_to_blender(dataset, look_at),
            "up_direction": _camera_vector_to_blender(dataset, up_direction),
            "radius": measured_radius,
            "fov": math.radians(fov_degrees),
            # Retain the viewer angles for readable metadata. The explicit
            # position/up vectors, not these angles, drive Blender.
            "viewer_yaw": math.radians(yaw_degrees),
            "viewer_pitch": math.radians(pitch_degrees),
        }
    if not views:
        raise ValueError(f"camera pose file contains no poses: {path}")
    return views


def _load_view_selection_file(
    path: Path,
    radius: float,
    fov_degrees: float,
) -> dict[str, dict[str, float]]:
    """Load legacy UID/yaw[/pitch] choices without changing their convention."""
    views: dict[str, dict[str, float]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) not in (2, 3):
            raise ValueError(
                f"{path}:{line_number}: expected UID, yaw, and optional pitch"
            )
        uid = fields[0]
        if uid in views:
            raise ValueError(f"{path}:{line_number}: duplicate UID {uid!r}")
        try:
            yaw_degrees = float(fields[1])
            pitch_degrees = float(fields[2]) if len(fields) == 3 else 15.0
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid yaw/pitch") from error
        if not math.isfinite(yaw_degrees) or not math.isfinite(pitch_degrees):
            raise ValueError(f"{path}:{line_number}: non-finite yaw/pitch")
        views[uid] = {
            "yaw": math.radians(yaw_degrees),
            "pitch": math.radians(pitch_degrees),
            "radius": radius,
            "fov": math.radians(fov_degrees),
        }
    if not views:
        raise ValueError(f"view selection file contains no selections: {path}")
    return views


def _record_is_complete(record: dict[str, Any] | None, image_path: Path) -> bool:
    return bool(
        record
        and record.get("status") == "success"
        and record.get("output_path") == str(image_path.resolve())
        and image_path.is_file()
        and image_path.stat().st_size > 0
    )


def _discover_jobs(
    datasets_root: Path,
    datasets: Sequence[str],
    uids: set[str],
    candidate_count: int,
    overwrite: bool,
    output_directory: str = OUTPUT_DIRECTORY,
    source_directory: str | None = None,
    fixed_view: dict[str, float] | None = None,
    camera_poses: dict[str, dict[str, Any]] | None = None,
    view_selections: dict[str, dict[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pending: list[dict[str, Any]] = []
    complete: list[dict[str, Any]] = []
    for dataset in datasets:
        dataset_root = datasets_root / dataset
        ground_truth_root = dataset_root / f"{dataset}_mesh"
        mesh_root = dataset_root / source_directory if source_directory else ground_truth_root
        render_root = dataset_root / output_directory
        if not ground_truth_root.is_dir():
            raise FileNotFoundError(f"GT mesh directory not found: {ground_truth_root}")
        if not mesh_root.is_dir():
            raise FileNotFoundError(f"Render-source directory not found: {mesh_root}")
        for ground_truth_path in sorted(ground_truth_root.glob("*.glb")):
            uid = ground_truth_path.stem
            if uids and uid not in uids:
                continue
            if camera_poses is not None and uid not in camera_poses:
                continue
            if view_selections is not None and uid not in view_selections:
                continue
            mesh_path = mesh_root / f"{uid}.glb"
            if not mesh_path.is_file():
                raise FileNotFoundError(f"Render source not found: {mesh_path}")
            image_path = render_root / "images" / f"{uid}.png"
            metadata_path = render_root / "metadata" / f"{uid}.json"
            selected_index, seed, sampled_view = _selected_view(dataset, uid, candidate_count)
            if camera_poses is not None:
                view = dict(camera_poses[uid])
                view_selection = "camera_pose_file"
            elif view_selections is not None:
                view = dict(view_selections[uid])
                view_selection = "view_selection_file"
            elif fixed_view is not None:
                view = dict(fixed_view)
                view_selection = "fixed_cli"
            else:
                view = sampled_view
                view_selection = "asset_hashed_candidate"
            job = {
                "dataset": dataset,
                "uid": uid,
                "mesh_path": str(mesh_path.resolve()),
                "ground_truth_mesh": str(ground_truth_path.resolve()),
                "appearance_source": (
                    "authored source material" if source_directory else "evaluation GLB"
                ),
                "output_path": str(image_path.resolve()),
                "metadata_path": str(metadata_path.resolve()),
                "selected_candidate_index": (
                    selected_index if view_selection == "asset_hashed_candidate" else None
                ),
                "candidate_count": candidate_count,
                "seed": seed,
                "view": view,
                "view_selection": view_selection,
            }
            previous = _read_json(metadata_path)
            if not overwrite and _record_is_complete(previous, image_path):
                complete.append(previous)
            else:
                pending.append(job)
    if uids:
        found = {job["uid"] for job in pending} | {str(record["uid"]) for record in complete}
        missing = sorted(uids - found)
        if missing:
            raise ValueError(f"Unknown asset uid(s): {', '.join(missing)}")
    return pending, complete


def _render_one(
    job: dict[str, Any],
    blender: Path,
    blender_script: Path,
    resolution: int,
    verbose: bool,
) -> dict[str, Any]:
    output_path = Path(job["output_path"])
    metadata_path = Path(job["metadata_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = metadata_path.parent.parent / "logs" / f"{job['uid']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    record = dict(job)
    record.update(
        protocol=(
            "trellis2_render_cond_singleview_fixed_view"
            if job.get("view_selection") != "asset_hashed_candidate"
            else "trellis2_render_cond_singleview_hashed_candidate"
        ),
        ground_truth_geometry_used_for_view_selection=False,
        render={
            "backend": str(blender_script),
            "engine": "CYCLES",
            "resolution": [resolution, resolution],
            "samples": 32,
            "format": "PNG",
            "color_mode": "RGBA",
            "transparent_background": True,
        },
    )

    with tempfile.TemporaryDirectory(prefix=f"render-cond-{job['uid']}-", dir="/tmp") as directory:
        temporary_root = Path(directory)
        command = [
            str(blender),
            "-b",
            "--factory-startup",
            "-P",
            str(blender_script),
            "--",
            "--object",
            job["mesh_path"],
            "--cond_views",
            json.dumps([job["view"]]),
            "--cond_resolution",
            str(resolution),
            "--cond_output_folder",
            str(temporary_root),
            "--engine",
            "CYCLES",
            "--seed",
            str(job["seed"]),
        ]
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                stdout=None if verbose else log,
                stderr=None if verbose else subprocess.STDOUT,
                check=False,
            )
        rendered = temporary_root / "000.png"
        transforms = _read_json(temporary_root / "transforms.json")
        if result.returncode == 0 and rendered.is_file() and rendered.stat().st_size > 0 and transforms:
            # /tmp and the dataset can reside on different filesystems, where
            # Path.replace would fail with EXDEV.  Copy beside the destination
            # first, then use an atomic same-filesystem rename.
            temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
            shutil.copy2(rendered, temporary_output)
            temporary_output.replace(output_path)
            record.update(
                status="success",
                elapsed_seconds=time.time() - started,
                blender_returncode=result.returncode,
                blender_transform=transforms,
            )
        else:
            record.update(
                status="error",
                elapsed_seconds=time.time() - started,
                blender_returncode=result.returncode,
                error=f"Blender failed or did not produce 000.png/transforms.json; see {log_path}",
            )
    _atomic_json(metadata_path, record)
    return record


def _write_manifests(
    datasets_root: Path,
    datasets: Sequence[str],
    output_directory: str = OUTPUT_DIRECTORY,
) -> tuple[int, int]:
    successes = errors = 0
    for dataset in datasets:
        render_root = datasets_root / dataset / output_directory
        records: list[dict[str, Any]] = []
        error_records: list[dict[str, Any]] = []
        for metadata_path in sorted((render_root / "metadata").glob("*.json")):
            record = _read_json(metadata_path)
            if not record:
                continue
            image_path = Path(str(record.get("output_path", "")))
            if _record_is_complete(record, image_path):
                records.append(record)
            elif record.get("status") == "error":
                error_records.append(record)
        view_selection_modes = {
            str(record.get("view_selection")) for record in records
        }
        if view_selection_modes == {"camera_pose_file"}:
            protocol = "trellis2_render_cond_singleview_exact_camera_pose"
            selection = "one user-confirmed exact 3D camera pose per asset"
        elif view_selection_modes == {"view_selection_file"}:
            protocol = "trellis2_render_cond_singleview_selected_discrete_view"
            selection = "one user-selected yaw/pitch camera per asset"
        elif view_selection_modes == {"fixed_cli"}:
            protocol = "trellis2_render_cond_singleview_fixed_view"
            selection = "one fixed CLI camera per asset"
        else:
            protocol = "trellis2_render_cond_singleview_hashed_candidate"
            selection = "one deterministic asset-hashed candidate from 16 render_cond views"
        manifest = {
            "dataset": dataset,
            "protocol": protocol,
            "selection": selection,
            "records": records,
            "errors": error_records,
            "success_count": len(records),
            "error_count": len(error_records),
        }
        _atomic_json(render_root / "manifest.json", manifest)
        print(f"{dataset}: {len(records)} success, {len(error_records)} errors", flush=True)
        successes += len(records)
        errors += len(error_records)
    return successes, errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--dataset", action="append", choices=SUPPORTED_DATASETS)
    parser.add_argument("--uid", action="append", help="exact mesh stem; repeat as needed")
    parser.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    parser.add_argument("--candidate-views", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument(
        "--view-yaw-degrees", type=float,
        help="fixed render_cond camera yaw in degrees; requires --view-pitch-degrees",
    )
    parser.add_argument(
        "--view-pitch-degrees", type=float,
        help="fixed render_cond camera pitch in degrees; requires --view-yaw-degrees",
    )
    parser.add_argument(
        "--view-radius", type=float, default=2.2,
        help="fixed-view camera radius (default: 2.2)",
    )
    parser.add_argument(
        "--view-fov-degrees", type=float, default=40.0,
        help="fixed-view horizontal/vertical field of view (default: 40 degrees)",
    )
    parser.add_argument(
        "--camera-pose-file",
        type=Path,
        help=(
            "exact front_view_camera_poses.txt file; renders only its UIDs and "
            "converts Viser/GLB coordinates to Blender coordinates"
        ),
    )
    parser.add_argument(
        "--view-selection-file",
        type=Path,
        help=(
            "legacy UID/yaw[/pitch] front_view_selections.txt file; renders "
            "only its UIDs using --view-radius and --view-fov-degrees"
        ),
    )
    parser.add_argument(
        "--source-directory",
        default=None,
        help="optional per-dataset directory containing appearance-preserving <uid>.glb files",
    )
    parser.add_argument("--output-directory", default=OUTPUT_DIRECTORY)
    parser.add_argument(
        "--blender-script",
        type=Path,
        default=REPO_ROOT / "data_toolkit" / "blender_script" / "render_cond.py",
        help="Blender backend (e.g. render_cond_grey.py for the untextured-grey ablation)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.candidate_views <= 0 or args.resolution <= 0:
        raise ValueError("--candidate-views and --resolution must be positive")
    fixed_requested = (
        args.view_yaw_degrees is not None or args.view_pitch_degrees is not None
    )
    if fixed_requested and (
        args.view_yaw_degrees is None or args.view_pitch_degrees is None
    ):
        raise ValueError(
            "--view-yaw-degrees and --view-pitch-degrees must be provided together"
        )
    selection_options = sum(
        (
            fixed_requested,
            args.camera_pose_file is not None,
            args.view_selection_file is not None,
        )
    )
    if selection_options > 1:
        raise ValueError(
            "fixed yaw/pitch, --camera-pose-file, and --view-selection-file "
            "are mutually exclusive"
        )
    if args.view_radius <= 0 or not 0 < args.view_fov_degrees < 180:
        raise ValueError("--view-radius must be positive and FOV must lie in (0, 180)")
    fixed_view = None
    if fixed_requested:
        fixed_view = {
            "yaw": math.radians(args.view_yaw_degrees),
            "pitch": math.radians(args.view_pitch_degrees),
            "radius": args.view_radius,
            "fov": math.radians(args.view_fov_degrees),
        }
    for value, name in (
        (args.source_directory, "--source-directory"),
        (args.output_directory, "--output-directory"),
    ):
        if value is not None and (
            not value or Path(value).name != value or value in {".", ".."}
        ):
            raise ValueError(f"{name} must be one directory name")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    datasets_root = args.datasets_root.expanduser().resolve()
    datasets = args.dataset or list(DEFAULT_DATASETS)
    camera_poses = None
    view_selections = None
    requested_uids = set(args.uid or [])
    if args.camera_pose_file is not None:
        if len(datasets) != 1:
            raise ValueError("--camera-pose-file requires exactly one --dataset")
        pose_path = args.camera_pose_file.expanduser().resolve()
        camera_poses = _load_camera_pose_file(pose_path, datasets[0])
        if requested_uids:
            missing = sorted(requested_uids - set(camera_poses))
            if missing:
                raise ValueError(
                    "requested UID(s) missing from camera pose file: " + ", ".join(missing)
                )
        else:
            requested_uids = set(camera_poses)
    if args.view_selection_file is not None:
        if len(datasets) != 1:
            raise ValueError("--view-selection-file requires exactly one --dataset")
        selection_path = args.view_selection_file.expanduser().resolve()
        view_selections = _load_view_selection_file(
            selection_path,
            args.view_radius,
            args.view_fov_degrees,
        )
        if requested_uids:
            missing = sorted(requested_uids - set(view_selections))
            if missing:
                raise ValueError(
                    "requested UID(s) missing from view selection file: "
                    + ", ".join(missing)
                )
        else:
            requested_uids = set(view_selections)
    pending, complete = _discover_jobs(
        datasets_root,
        datasets,
        requested_uids,
        args.candidate_views,
        args.overwrite,
        args.output_directory,
        args.source_directory,
        fixed_view,
        camera_poses,
        view_selections,
    )
    if args.limit is not None:
        pending = pending[: args.limit]
    print(f"Selected {len(pending) + len(complete)} assets: {len(complete)} complete, {len(pending)} pending")
    if pending:
        first = pending[0]
        if first["view_selection"] == "fixed_cli":
            view = first["view"]
            view_description = (
                f"fixed yaw={math.degrees(view['yaw']):.1f}, "
                f"pitch={math.degrees(view['pitch']):.1f} degrees"
            )
        elif first["view_selection"] == "camera_pose_file":
            view_description = "exact camera pose from file"
        elif first["view_selection"] == "view_selection_file":
            view = first["view"]
            view_description = (
                f"selected yaw={math.degrees(view['yaw']):.1f}, "
                f"pitch={math.degrees(view['pitch']):.1f} degrees"
            )
        else:
            view_description = (
                f"candidate {first['selected_candidate_index']}/"
                f"{first['candidate_count'] - 1}"
            )
        print(
            f"First: {first['dataset']}/{first['uid']} -> {view_description} "
            f"-> {first['output_path']}"
        )
    if args.dry_run:
        print("Dry run only; no files were changed.")
        return 0
    blender = args.blender.expanduser().resolve()
    if not blender.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender}")
    blender_script = args.blender_script.expanduser().resolve()

    failures = 0
    for position, job in enumerate(pending, 1):
        if job["view_selection"] == "fixed_cli":
            selection = "fixed view"
        elif job["view_selection"] == "camera_pose_file":
            selection = "exact camera pose"
        elif job["view_selection"] == "view_selection_file":
            selection = "selected discrete view"
        else:
            selection = f"candidate {job['selected_candidate_index']}"
        print(
            f"[{position}/{len(pending)}] {job['dataset']}/{job['uid']} ({selection})",
            flush=True,
        )
        record = _render_one(job, blender, blender_script, args.resolution, args.verbose)
        if record["status"] == "success":
            print(f"  rendered in {record['elapsed_seconds']:.1f}s", flush=True)
        else:
            failures += 1
            print(f"  ERROR: {record['error']}", flush=True)
            if args.fail_fast:
                break
        _write_manifests(datasets_root, datasets, args.output_directory)

    success_count, error_count = _write_manifests(
        datasets_root, datasets, args.output_directory
    )
    print(f"Finished: {success_count} successful renders, {error_count} errors")
    return 1 if failures or error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
