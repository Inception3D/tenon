#!/usr/bin/env python3
"""Build view-aligned partial point-cloud conditions from TRELLIS mesh dumps.

The point clouds are obtained by GPU rasterizing the mesh from the *same* eight
Blender cameras stored in ``renders_cond/<sha>/transforms.json``.  Therefore each
point is on the first visible surface along a camera ray; this is deliberately
not a spatial crop of a complete point cloud, which would retain occluded
back-side geometry.

Default output layout::

    <dataset>/partial_pcd_cond/
      manifest.csv
      metadata.csv
      views.csv
      <sha>/
        transforms.json
        000.npz ... 007.npz
      qa/
        montage.png
        <sha>_v000.ply ...

Each NPZ contains exactly ``--num-points`` canonical/world-space XYZ points and
the RGB value sampled from the matching conditioning render, plus the
corresponding pixels, depth, and camera matrices.  Points stay in the TRELLIS
object frame (approximately ``[-0.5, 0.5]^3``); they are never recentered or
rescaled per view.

Example (the PartVerseXL pilot used during development)::

    CUDA_VISIBLE_DEVICES=0 python data_toolkit/build_partial_pcd_cond.py \
      --root datasets/partversexl --num-assets 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm


CV_FROM_BLENDER = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
# glTF is Y-up while Blender is Z-up.  Blender's glTF importer applies this
# basis change, whereas trimesh (used to create PartVerseXL mesh dumps) keeps
# the source glTF coordinates.  This is the same conversion used by the local
# SAMPart3D utilities: row-vector [x, y, z] -> [x, -z, y].
GLTF_TO_BLENDER = np.array(
    [[1.0, 0.0, 0.0, 0.0],
     [0.0, 0.0, -1.0, 0.0],
     [0.0, 1.0, 0.0, 0.0],
     [0.0, 0.0, 0.0, 1.0]],
    dtype=np.float32,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Dataset root")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: <root>/partial_pcd_cond")
    parser.add_argument("--num-assets", type=int, default=100,
                        help="Number of assets to select; 0 selects every eligible asset")
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--resolution", type=int, default=512,
                        help="Depth-raster resolution (not the RGB resolution)")
    parser.add_argument("--max-resolution", type=int, default=2048,
                        help="Retry sparse silhouettes at this resolution")
    parser.add_argument(
        "--max-reprojection-error", type=float, default=0.1,
        help="Reject numerically unstable raster-edge samples above this pixel error",
    )
    parser.add_argument("--face-chunk-size", type=int, default=1_000_000,
                        help="Rasterize very large meshes in chunks; 0 disables")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Split the deterministic selection into this many strided shards")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="Zero-based shard handled by this process")
    parser.add_argument("--merge-shards", action="store_true",
                        help="Merge completed shard statistics without rasterizing")
    parser.add_argument(
        "--mesh-coordinates", choices=("gltf", "blender"), default="gltf",
        help=("Coordinate basis of mesh_dumps. PartVerseXL dumps retain glTF Y-up "
              "coordinates, while renders_cond was imported into Blender Z-up."),
    )
    parser.add_argument(
        "--camera-source", choices=("renders", "synthetic", "auto"), default="renders",
        help=("renders: renders_cond cameras (aligned RGB); synthetic: cameras drawn "
              "from render_cond.py's distribution, no renders needed, RGB is zero; "
              "auto: renders when available, otherwise (or when every render view "
              "fails --min-silhouette-iou) synthetic"),
    )
    parser.add_argument(
        "--asset-policy", choices=("vae", "flow"), default="vae",
        help=("vae: Shape-VAE training filters; flow: every mesh_dumped and "
              "dual_grid_converted asset (the shape-latent / flow asset set)"),
    )
    parser.add_argument(
        "--min-silhouette-iou", type=float, default=0.8,
        help=("Reject render-camera views whose raster silhouette disagrees with the "
              "render alpha (mesh_dumps/renders_cond mismatch). 0 disables"),
    )
    parser.add_argument(
        "--min-dual-grid-frac", type=float, default=0.98,
        help=("Exclude an asset when fewer than this fraction of its points fall in "
              "(a 1-voxel dilation of) the occupied dual_grid_512 voxels, i.e. when "
              "mesh_dumps no longer match the voxels its shape latent was encoded "
              "from. 0 disables"),
    )
    parser.add_argument("--min-views", type=int, default=1,
                        help="Publish an asset only if this many views were accepted")
    parser.add_argument("--min-aesthetic-score", type=float, default=4.5)
    parser.add_argument("--max-active-voxels", type=int, default=1_500_000)
    parser.add_argument("--max-num-faces", type=int, default=8_000_000)
    parser.add_argument("--min-num-parts", type=int, default=2)
    parser.add_argument("--max-num-parts", type=int, default=128)
    parser.add_argument("--qa-assets", type=int, default=4,
                        help="Number of assets represented in qa/montage.png")
    parser.add_argument("--overwrite", action="store_true",
                        help="Regenerate valid per-view NPZ files in place")
    parser.add_argument(
        "--skip-errors", action="store_true",
        help=("Continue after irrecoverable per-asset errors and publish metadata "
              "only for assets with all requested views"),
    )
    parser.add_argument(
        "--backfill-rgb", action="store_true",
        help=("Add points_rgb to an existing partial_pcd_cond tree using its "
              "saved pixel coordinates; no GPU rasterization is performed"),
    )
    return parser.parse_args()


def _read_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "sha256" not in frame:
        raise ValueError(f"{path} has no sha256 column")
    if frame["sha256"].duplicated().any():
        raise ValueError(f"{path} contains duplicate sha256 rows")
    return frame.set_index("sha256")


def eligible_assets(root: Path, args: argparse.Namespace) -> pd.DataFrame:
    """Select one root's assets and decide each one's camera source.

    ``--asset-policy vae`` reproduces the active Shape-VAE training filters;
    ``flow`` keeps every mesh_dumped + dual_grid_converted asset, i.e. every
    asset that has a shape latent.  The returned ``camera_source`` column is
    ``renders`` or ``synthetic``.
    """
    base_path = root / "metadata.csv"
    if not base_path.is_file():
        raise FileNotFoundError(f"Required metadata missing: {base_path}")
    metadata_paths = [base_path] + [
        path for path in (
            root / "mesh_dumps" / "metadata.csv",
            root / "dual_grid_512" / "metadata.csv",
            root / "part_labels_new_512" / "metadata.csv",
            root / "renders_cond" / "metadata.csv",
        ) if path.is_file()
    ]

    # Match StandardDatasetBase exactly: earlier metadata sources take priority
    # and later sources fill missing values/columns.  PartNeXt legitimately has
    # ``num_faces`` in both its base and mesh-dump metadata, so rejecting all
    # overlapping columns would make that root impossible to process.
    table = _read_metadata(metadata_paths[0])
    for path in metadata_paths[1:]:
        other = _read_metadata(path)
        table = table.combine_first(other)

    required = {"mesh_dumped", "dual_grid_converted"}
    if args.asset_policy == "vae":
        required |= {"dual_grid_size", "part_labeled", "num_parts", "num_faces",
                     "aesthetic_score"}
    if args.camera_source == "renders":
        required.add("cond_rendered")
    absent = sorted(required - set(table.columns))
    if absent:
        raise ValueError(f"Missing required metadata columns: {absent}")

    mask = table["mesh_dumped"].eq(True) & table["dual_grid_converted"].eq(True)
    if args.asset_policy == "vae":
        mask &= (
            table["part_labeled"].eq(True)
            & table["aesthetic_score"].ge(args.min_aesthetic_score)
            & table["dual_grid_size"].le(args.max_active_voxels)
            & table["num_faces"].le(args.max_num_faces)
            & table["num_parts"].ge(args.min_num_parts)
            & table["num_parts"].le(args.max_num_parts)
        )
    table = table.loc[mask].copy()

    cond_rendered = (
        table["cond_rendered"].eq(True) if "cond_rendered" in table
        else pd.Series(False, index=table.index)
    )
    artifact_ok, sources = [], []
    for sha in table.index:
        has_renders = False
        if args.camera_source != "synthetic" and cond_rendered[sha]:
            render_dir = root / "renders_cond" / sha
            has_renders = (
                (render_dir / "transforms.json").is_file()
                and all((render_dir / f"{view:03d}.png").is_file()
                        for view in range(args.num_views))
            )
        artifact_ok.append(
            (root / "mesh_dumps" / f"{sha}.pickle").is_file()
            and (has_renders or args.camera_source != "renders")
        )
        sources.append("renders" if has_renders else "synthetic")
    table["camera_source"] = sources
    table = table.loc[np.asarray(artifact_ok, dtype=bool)].copy()
    if args.num_assets == 0:
        args.num_assets = len(table)
    if len(table) < args.num_assets:
        raise ValueError(
            f"Only {len(table)} assets satisfy filters/artifact checks; "
            f"requested {args.num_assets}"
        )
    return table


def select_assets(table: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """Stable pseudo-random sample whose result does not depend on pandas/NumPy versions."""
    selected = table.copy()
    selected["selection_key"] = [
        hashlib.sha256(f"{seed}:{sha}".encode("utf-8")).hexdigest()
        for sha in selected.index
    ]
    selected = selected.sort_values(["selection_key"], kind="stable").iloc[:count].copy()
    selected.insert(0, "selection_rank", np.arange(len(selected), dtype=np.int64))
    selected.insert(1, "selection_seed", seed)
    selected.index.name = "sha256"
    return selected


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        dump = pickle.load(handle)
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for obj in dump.get("objects", []):
        verts = np.asarray(obj["vertices"], dtype=np.float32)
        tris = np.asarray(obj["faces"], dtype=np.int64)
        if not len(verts) or not len(tris):
            continue
        vertices.append(verts)
        faces.append(tris + offset)
        offset += len(verts)
    if not vertices:
        raise ValueError(f"{path}: no non-empty mesh objects")
    vertices_np = np.ascontiguousarray(np.concatenate(vertices), dtype=np.float32)
    faces_np = np.ascontiguousarray(np.concatenate(faces), dtype=np.int32)

    # Match FlexiDualGridDataset.read_mesh exactly.  PartVerseXL dumps already
    # occupy the unit cube, so in practice this only introduces its 0.99999
    # safety margin and removes tiny floating-point centering error.
    lo, hi = vertices_np.min(axis=0), vertices_np.max(axis=0)
    extent = float((hi - lo).max())
    if not np.isfinite(vertices_np).all() or not np.isfinite(extent) or extent <= 0:
        raise ValueError(f"{path}: invalid vertex bounds")
    vertices_np = (vertices_np - (lo + hi) / 2.0) * (0.99999 / extent)
    return np.ascontiguousarray(vertices_np, dtype=np.float32), faces_np


def camera_matrices(
    frame: dict[str, Any], resolution: int, mesh_coordinates: str,
) -> tuple[np.ndarray, ...]:
    c2w_blender = np.asarray(frame["transform_matrix"], dtype=np.float32)
    if c2w_blender.shape != (4, 4):
        raise ValueError(f"Bad camera transform shape: {c2w_blender.shape}")
    # Blender/OpenGL camera: +X right, +Y up, looks along -Z.
    # TRELLIS MeshRenderer: OpenCV camera (+X right, +Y down, +Z forward).
    c2w_cv = c2w_blender @ CV_FROM_BLENDER
    w2c_render_cv = np.linalg.inv(c2w_cv).astype(np.float32)
    mesh_to_render = GLTF_TO_BLENDER if mesh_coordinates == "gltf" else np.eye(4, dtype=np.float32)
    # This extrinsic consumes points in the stored mesh/TRELLIS frame.  Keeping
    # XYZ in that frame is essential: per-view clouds and full-shape targets
    # must share one canonical coordinate system.
    w2c_mesh_cv = (w2c_render_cv @ mesh_to_render).astype(np.float32)
    c2w_mesh_cv = np.linalg.inv(w2c_mesh_cv).astype(np.float32)
    fov = float(frame["camera_angle_x"])
    focal_px = 0.5 * resolution / np.tan(0.5 * fov)
    intrinsics_px = np.array(
        [[focal_px, 0.0, resolution / 2.0],
         [0.0, focal_px, resolution / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    intrinsics_norm = intrinsics_px.copy()
    intrinsics_norm[0] /= resolution
    intrinsics_norm[1] /= resolution
    return c2w_blender, c2w_mesh_cv, w2c_mesh_cv, intrinsics_px, intrinsics_norm


class ViewRejected(ValueError):
    """A render-camera view whose silhouette disagrees with its render."""


class FrameMismatch(ValueError):
    """An asset whose points do not lie in its own dual-grid voxels."""


def dual_grid_fraction(points: np.ndarray, vxz_path: Path, resolution: int = 512) -> float:
    """Fraction of points inside a 1-voxel dilation of the occupied dual-grid
    voxels (same [-0.5, 0.5]^3 normalisation as dual_grid.py)."""
    import o_voxel

    coords, _ = o_voxel.io.read_vxz(str(vxz_path), num_threads=1)
    shape = (resolution,) * 3
    occupied = np.sort(np.ravel_multi_index(coords.cpu().numpy().astype(np.int64).T, shape))
    voxels = np.clip(np.floor((points + 0.5) * resolution).astype(np.int64), 0, resolution - 1)
    offsets = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    ids = np.ravel_multi_index(
        np.clip(voxels[:, None, :] + offsets[None], 0, resolution - 1).reshape(-1, 3).T, shape
    ).reshape(len(voxels), len(offsets))
    found = occupied[np.minimum(np.searchsorted(occupied, ids), len(occupied) - 1)] == ids
    return float(found.any(axis=1).mean())


def _look_at_blender(position: np.ndarray) -> np.ndarray:
    """Camera-to-world of a Blender camera at ``position`` with render_cond.py's
    TRACK_TO constraint: -Z towards the origin, +Y towards world +Z."""
    forward = -position / np.linalg.norm(position)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, -forward, position
    return c2w


def synthetic_frames(seed: int, sha: str, num_views: int) -> list[dict[str, Any]]:
    """Blender-frame cameras drawn like ``render_cond._render_cond``: Hammersley
    yaw/pitch with a random offset, and radius/FoV that keep the unit cube's
    bounding sphere in frame.  Used for roots whose renders do not share our
    camera convention (HY3D ships the authors' own renders)."""
    from utils import sphere_hammersley_sequence

    digest = hashlib.sha256(f"{seed}:{sha}:cameras".encode("utf-8")).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], "little"))
    offset = (rng.rand(), rng.rand())
    fov_min, fov_max = 10, 70
    radius_min = np.sqrt(3) / 2 / np.sin(fov_max / 360 * np.pi)
    radius_max = np.sqrt(3) / 2 / np.sin(fov_min / 360 * np.pi)
    ks = rng.uniform(1 / radius_max**2, 1 / radius_min**2, num_views)
    frames = []
    for view, k in enumerate(ks):
        yaw, pitch = sphere_hammersley_sequence(view, num_views, offset)
        radius = 1 / np.sqrt(k)
        fov = 2 * np.arcsin(np.sqrt(3) / 2 / radius)
        position = radius * np.array([
            np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch),
        ])
        frames.append({
            "file_path": None,
            "camera_angle_x": float(fov),
            "transform_matrix": _look_at_blender(position).tolist(),
            "yaw": float(yaw), "pitch": float(pitch), "radius": float(radius),
        })
    return frames


class CoordinateRasterizer:
    """Minimal nvdiffrast world-coordinate renderer with face chunking."""

    def __init__(self, device: str, near: float = 0.01, far: float = 100.0):
        import nvdiffrast.torch as dr

        self.dr = dr
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("nvdiffrast requires a CUDA device")
        self.context = dr.RasterizeCudaContext(device=self.device)
        self.near = float(near)
        self.far = float(far)

    def _projection(self, intrinsics: torch.Tensor) -> torch.Tensor:
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        matrix = torch.zeros((4, 4), dtype=torch.float32, device=self.device)
        matrix[0, 0] = 2 * fx
        matrix[1, 1] = 2 * fy
        matrix[0, 2] = 2 * cx - 1
        matrix[1, 2] = -2 * cy + 1
        matrix[2, 2] = (self.far + self.near) / (self.far - self.near)
        matrix[2, 3] = 2 * self.near * self.far / (self.near - self.far)
        matrix[3, 2] = 1
        return matrix

    @torch.inference_mode()
    def render(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        world_to_camera: np.ndarray,
        intrinsics_norm: np.ndarray,
        resolution: int,
        face_chunk_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        extrinsics = torch.as_tensor(world_to_camera, device=self.device, dtype=torch.float32)
        intrinsics = torch.as_tensor(intrinsics_norm, device=self.device, dtype=torch.float32)
        ones = torch.ones_like(vertices[:, :1])
        vertices_h = torch.cat([vertices, ones], dim=1)
        full_projection = self._projection(intrinsics) @ extrinsics
        clip = (vertices_h @ full_projection.T).unsqueeze(0).contiguous()
        attrs = vertices.unsqueeze(0).contiguous()

        chunk = face_chunk_size if face_chunk_size > 0 else len(faces)
        best_z = torch.full(
            (1, resolution, resolution), torch.inf,
            dtype=torch.float32, device=self.device,
        )
        best_coord = torch.zeros(
            (1, resolution, resolution, 3),
            dtype=torch.float32, device=self.device,
        )
        for start in range(0, len(faces), chunk):
            tris = faces[start:start + chunk].contiguous()
            rast, _ = self.dr.rasterize(self.context, clip, tris, (resolution, resolution))
            coord, _ = self.dr.interpolate(attrs, rast, tris)
            hit = (rast[..., 3] > 0) & (rast[..., 2] < best_z)
            best_z[hit] = rast[..., 2][hit]
            best_coord[hit] = coord[hit]

        mask = torch.isfinite(best_z)[0]
        coords = best_coord[0]
        return coords.detach().cpu().numpy(), mask.detach().cpu().numpy()


def mask_scores(rendered: np.ndarray, image_path: Path) -> tuple[float, float]:
    image = Image.open(image_path).convert("RGBA")
    alpha = image.getchannel("A").resize(
        (rendered.shape[1], rendered.shape[0]), Image.Resampling.NEAREST
    )
    expected = np.asarray(alpha) > 0
    intersection = np.count_nonzero(rendered & expected)
    union = np.count_nonzero(rendered | expected)
    iou = intersection / max(union, 1)

    def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
        rows, cols = np.nonzero(mask)
        if not len(rows):
            return None
        return int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())

    left, right = bbox(rendered), bbox(expected)
    if left is None or right is None:
        return float(iou), 0.0
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    intersection_area = max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1)
    left_area = (left[2] - left[0] + 1) * (left[3] - left[1] + 1)
    right_area = (right[2] - right[0] + 1) * (right[3] - right[1] + 1)
    bbox_iou = intersection_area / max(left_area + right_area - intersection_area, 1)
    return float(iou), float(bbox_iou)


def _valid_npz(path: Path, num_points: int) -> bool:
    try:
        with np.load(path) as data:
            required = {
                "points_xyz", "points_rgb", "pixel_yx", "depth", "camera_to_world_blender",
                "camera_to_world_trellis_opencv", "world_to_camera_opencv",
                "intrinsics_px", "raster_resolution", "num_visible_pixels",
                "num_rasterized_pixels", "silhouette_iou", "bbox_iou",
            }
            if not required.issubset(data.files):
                return False
            points = data["points_xyz"]
            colors = data["points_rgb"]
            return (
                points.shape == (num_points, 3)
                and colors.shape == (num_points, 3)
                and np.isfinite(points).all()
                and np.isfinite(colors).all()
            )
    except Exception:
        return False


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", suffix=".npz", prefix=f".{path.stem}.", dir=path.parent, delete=False
    )
    tmp = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def sample_render_rgb(
    image_path: Path,
    pixels_yx: np.ndarray,
    raster_resolution: int,
) -> np.ndarray:
    """Sample black-composited render RGB at raster-pixel centers.

    ``pixel_yx`` is expressed in the potentially adaptive depth-raster
    resolution, while renders_cond is normally 1024 px.  Mapping normalized
    pixel centers avoids assuming the two resolutions are equal.  RGB is kept
    as uint8 on disk and converted to [0, 1] by the training loader.
    """
    if pixels_yx.ndim != 2 or pixels_yx.shape[1] != 2:
        raise ValueError(f"Invalid pixel_yx shape in {image_path}: {pixels_yx.shape}")
    if raster_resolution <= 0:
        raise ValueError(f"Invalid raster resolution {raster_resolution} for {image_path}")

    with Image.open(image_path) as image:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    height, width = rgba.shape[:2]
    y = np.clip(
        ((pixels_yx[:, 0].astype(np.float64) + 0.5) * height / raster_resolution).astype(np.int64),
        0,
        height - 1,
    )
    x = np.clip(
        ((pixels_yx[:, 1].astype(np.float64) + 0.5) * width / raster_resolution).astype(np.int64),
        0,
        width - 1,
    )
    sampled = rgba[y, x]
    rgb = sampled[:, :3].astype(np.float32) * (sampled[:, 3:4].astype(np.float32) / 255.0)
    return np.ascontiguousarray(np.rint(rgb).clip(0, 255), dtype=np.uint8)


def backfill_rgb(root: Path, output: Path, overwrite: bool = False) -> None:
    """Add aligned render RGB to an already-generated partial-PCD tree."""
    manifest_path = output / "manifest.csv"
    metadata_path = output / "metadata.csv"
    if not manifest_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"RGB backfill requires {manifest_path} and {metadata_path}"
        )

    manifest = pd.read_csv(manifest_path, dtype={"sha256": str})
    if "sha256" not in manifest or manifest["sha256"].duplicated().any():
        raise ValueError(f"Invalid SHA256 manifest: {manifest_path}")

    written = skipped = 0
    for sha in tqdm(manifest["sha256"], desc="RGB assets"):
        # The tree's own copy: synthetic-camera assets record file_path=None.
        transform_path = output / sha / "transforms.json"
        with transform_path.open() as handle:
            frames = json.load(handle).get("frames", [])
        paths = sorted((output / sha).glob("[0-9][0-9][0-9].npz"))
        if not paths:
            raise FileNotFoundError(f"No partial point-cloud views under {output / sha}")

        for path in paths:
            view = int(path.stem)
            if view >= len(frames):
                raise ValueError(f"{sha}: view {view} has no matching render frame")
            with np.load(path) as data:
                arrays = {key: np.asarray(data[key]) for key in data.files}
            points = arrays.get("points_xyz")
            pixels = arrays.get("pixel_yx")
            if points is None or pixels is None or pixels.shape != (len(points), 2):
                raise ValueError(f"{path}: invalid point/pixel arrays")
            existing = arrays.get("points_rgb")
            if (
                not overwrite
                and existing is not None
                and existing.shape == (len(points), 3)
                and np.isfinite(existing).all()
            ):
                skipped += 1
                continue
            if not frames[view].get("file_path"):
                skipped += 1  # synthetic camera: there is no render to sample
                continue
            image_path = root / "renders_cond" / sha / frames[view]["file_path"]
            arrays["points_rgb"] = sample_render_rgb(
                image_path, pixels, int(arrays["raster_resolution"])
            )
            _atomic_savez(path, **arrays)
            written += 1

    metadata = pd.read_csv(metadata_path, dtype={"sha256": str})
    manifest_shas = set(manifest["sha256"])
    metadata["partial_pcd_rgb"] = metadata["sha256"].isin(manifest_shas)
    metadata_tmp = metadata_path.with_suffix(".csv.tmp")
    metadata.to_csv(metadata_tmp, index=False)
    os.replace(metadata_tmp, metadata_path)

    config_path = output / "generation_config.json"
    if config_path.is_file():
        with config_path.open() as handle:
            config = json.load(handle)
        config["point_features"] = ["xyz", "rgb"]
        config["rgb_source"] = "renders_cond pixel_yx (black-composited RGBA)"
        config_tmp = config_path.with_suffix(".json.tmp")
        with config_tmp.open("w") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
        os.replace(config_tmp, config_path)

    print(
        f"RGB backfill complete: assets={len(manifest):,}, "
        f"views_written={written:,}, views_already_present={skipped:,}"
    )


def _view_rng(seed: int, sha: str, view: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{sha}:{view}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def sample_view(
    rasterizer: CoordinateRasterizer,
    vertices_gpu: torch.Tensor,
    faces_gpu: torch.Tensor,
    frame: dict[str, Any],
    image_path: Path | None,
    sha: str,
    view: int,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """``image_path=None`` marks a synthetic camera: no silhouette check and
    zero RGB."""
    resolution = args.resolution
    while True:
        c2w_blender, c2w_mesh, w2c, intrinsics_px, intrinsics_norm = camera_matrices(
            frame, resolution, args.mesh_coordinates
        )
        coord, mask = rasterizer.render(
            vertices_gpu, faces_gpu, w2c, intrinsics_norm, resolution,
            args.face_chunk_size,
        )

        # With this projection, raster row r is image row v = r: the raster is
        # already in PNG row order, so it is never flipped.  (An earlier
        # version picked whichever of direct/flipped matched the alpha better;
        # for vertically symmetric silhouettes that flipped pixel_yx by a hair
        # and sampled RGB from mirrored rows.)
        flip_vertical = False
        if image_path is None:
            silhouette_iou = bbox_iou = float("nan")
        else:
            silhouette_iou, bbox_iou = mask_scores(mask, image_path)
            # Resolution does not fix a camera/mesh mismatch; reject at once.
            if silhouette_iou < args.min_silhouette_iou:
                raise ViewRejected(
                    f"{sha} view {view}: silhouette IoU {silhouette_iou:.3f} < "
                    f"{args.min_silhouette_iou}"
                )

        pixels = np.argwhere(mask)
        points = coord[mask]
        num_visible_pixels = len(points)
        finite = np.isfinite(points).all(axis=1)
        pixels, points = pixels[finite], points[finite]

        # A very small fraction of pixels on degenerate/shared triangle edges
        # can receive unstable barycentrics from the rasterizer.  A true
        # interpolated surface point projects back to its source pixel center,
        # so reject only candidates that violate that exact geometric check.
        points_h = np.concatenate(
            [points, np.ones((len(points), 1), dtype=np.float32)], axis=1
        )
        camera_points = points_h @ w2c.T
        depth_all = camera_points[:, 2]
        projected_uv = np.column_stack([
            intrinsics_px[0, 0] * camera_points[:, 0] / depth_all + intrinsics_px[0, 2],
            intrinsics_px[1, 1] * camera_points[:, 1] / depth_all + intrinsics_px[1, 2],
        ])
        pixel_centers_uv = np.column_stack([pixels[:, 1] + 0.5, pixels[:, 0] + 0.5])
        reprojection_error = np.linalg.norm(projected_uv - pixel_centers_uv, axis=1)
        stable = (
            (depth_all > 0)
            & np.isfinite(reprojection_error)
            & (reprojection_error <= args.max_reprojection_error)
        )
        pixels, points = pixels[stable], points[stable]

        # Exact duplicates occasionally occur at shared edges.  VecSetX uses
        # farthest-point sampling internally, so unique inputs are preferable.
        _, unique_indices = np.unique(points, axis=0, return_index=True)
        unique_indices.sort()
        pixels, points = pixels[unique_indices], points[unique_indices]
        if len(points) >= args.num_points or resolution >= args.max_resolution:
            break
        resolution = min(resolution * 2, args.max_resolution)

    if len(points) < args.num_points:
        raise ValueError(
            f"{sha} view {view}: only {len(points)} visible pixels at {resolution}px, "
            f"need {args.num_points}"
        )

    chosen = _view_rng(args.seed, sha, view).choice(
        len(points), size=args.num_points, replace=False
    )
    points = np.asarray(points[chosen], dtype=np.float32)
    pixels_yx = np.asarray(pixels[chosen], dtype=np.uint16)
    points_h = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float32)], axis=1
    )
    depth = (points_h @ w2c.T)[:, 2].astype(np.float32)
    if np.any(depth <= 0):
        raise ValueError(f"{sha} view {view}: non-positive camera depth after unprojection")

    if image_path is None:
        points_rgb = np.zeros((len(points), 3), dtype=np.uint8)
    else:
        points_rgb = sample_render_rgb(image_path, pixels_yx, resolution)
    camera_source = "synthetic" if image_path is None else "renders"
    arrays = {
        "points_xyz": points,
        "points_rgb": points_rgb,
        "pixel_yx": pixels_yx,
        "depth": depth,
        "camera_to_world_blender": c2w_blender.astype(np.float32),
        "camera_to_world_trellis_opencv": c2w_mesh.astype(np.float32),
        "world_to_camera_opencv": w2c.astype(np.float32),
        "intrinsics_px": intrinsics_px.astype(np.float32),
        "camera_angle_x": np.asarray(float(frame["camera_angle_x"]), dtype=np.float32),
        "raster_resolution": np.asarray(resolution, dtype=np.int32),
        "num_visible_pixels": np.asarray(len(pixels), dtype=np.int32),
        "num_rasterized_pixels": np.asarray(num_visible_pixels, dtype=np.int32),
        "silhouette_iou": np.asarray(silhouette_iou, dtype=np.float32),
        "bbox_iou": np.asarray(bbox_iou, dtype=np.float32),
        "view_index": np.asarray(view, dtype=np.int16),
        "vertical_flip_to_png": np.asarray(flip_vertical, dtype=np.bool_),
        "camera_source": np.asarray(camera_source),
    }
    stats = {
        "sha256": sha,
        "view": view,
        "camera_source": camera_source,
        "num_points": len(points),
        "num_visible_pixels": len(pixels),
        "num_rasterized_pixels": num_visible_pixels,
        "raster_resolution": resolution,
        "silhouette_iou": silhouette_iou,
        "bbox_iou": bbox_iou,
        "vertical_flip_to_png": flip_vertical,
        "min_depth": float(depth.min()),
        "max_depth": float(depth.max()),
        "min_x": float(points[:, 0].min()),
        "max_x": float(points[:, 0].max()),
        "min_y": float(points[:, 1].min()),
        "max_y": float(points[:, 1].max()),
        "min_z": float(points[:, 2].min()),
        "max_z": float(points[:, 2].max()),
    }
    return arrays, stats


def write_ply(path: Path, points: np.ndarray) -> None:
    """Write a tiny dependency-free binary PLY for visual QA."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(np.ascontiguousarray(points, dtype="<f4").tobytes())


def depth_panel(npz_path: Path, size: int = 256) -> Image.Image:
    with np.load(npz_path) as data:
        pixels = data["pixel_yx"].astype(np.int64)
        depth = data["depth"].astype(np.float32)
        resolution = int(data["raster_resolution"])
    lo, hi = np.percentile(depth, [1, 99])
    value = np.clip((depth - lo) / max(float(hi - lo), 1e-6), 0, 1)
    # Compact blue -> cyan -> yellow depth palette (near points are warm).
    red = np.clip(1.5 - 2.0 * value, 0, 1)
    green = np.clip(1.5 - 2.0 * np.abs(value - 0.5), 0, 1)
    blue = np.clip(2.0 * value, 0, 1)
    colors = (np.stack([red, green, blue], axis=1) * 255).astype(np.uint8)
    canvas = np.full((resolution, resolution, 3), 255, dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy = np.clip(pixels[:, 0] + dy, 0, resolution - 1)
            xx = np.clip(pixels[:, 1] + dx, 0, resolution - 1)
            canvas[yy, xx] = colors
    return Image.fromarray(canvas).resize((size, size), Image.Resampling.LANCZOS)


def rgb_panel(path: Path, size: int = 256) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, image).convert("RGB").resize(
        (size, size), Image.Resampling.LANCZOS
    )


def build_qa(
    root: Path, output: Path, selected: pd.DataFrame, views: pd.DataFrame, count: int,
) -> None:
    count = min(count, len(selected))
    if count <= 0:
        return
    qa_dir = output / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    accepted = views.groupby("sha256")["view"].apply(list)
    rows: list[Image.Image] = []
    for sha in selected.index[:count]:
        panels: list[Image.Image] = []
        # The first and middle accepted views (0 and 4 when all eight exist).
        available = accepted[sha]
        for view in (available[0], available[len(available) // 2]):
            npz_path = output / sha / f"{view:03d}.npz"
            rgb_path = root / "renders_cond" / sha / f"{view:03d}.png"
            if selected.at[sha, "camera_source"] == "renders":
                panels.append(rgb_panel(rgb_path))
            else:
                panels.append(Image.new("RGB", (256, 256), "white"))
            panels.append(depth_panel(npz_path))
            with np.load(npz_path) as data:
                write_ply(qa_dir / f"{sha}_v{view:03d}.ply", data["points_xyz"])
        row = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), "white")
        x = 0
        for panel in panels:
            row.paste(panel, (x, 0))
            x += panel.width
        rows.append(row)
    montage = Image.new("RGB", (rows[0].width, sum(row.height for row in rows)), "white")
    y = 0
    for row in rows:
        montage.paste(row, (0, y))
        y += row.height
    montage.save(qa_dir / "montage.png")


REJECTED_COLUMNS = ["sha256", "view", "reason"]


def _read_shard_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a shard CSV; a shard that wrote no rows leaves a header-less file.
    A missing rejected_* file (shard written before the silhouette gate) is
    treated as empty."""
    if columns is not None and not path.is_file():
        return pd.DataFrame(columns=columns)
    try:
        return pd.read_csv(path, dtype={"sha256": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)


def write_final_metadata(
    root: Path,
    output: Path,
    selected: pd.DataFrame,
    views: pd.DataFrame,
    rejected: pd.DataFrame,
    args: argparse.Namespace,
    failures: pd.DataFrame | None = None,
) -> None:
    """Validate view coverage and publish the loader-facing metadata.

    A view is done when it was written (``views``) or rejected by the
    silhouette check (``rejected``).  Assets with every view done and at least
    ``--min-views`` written are published; the loader falls back to an
    existing view when it draws a rejected one.
    """
    required = {"sha256", "view", "num_visible_pixels", "silhouette_iou", "bbox_iou",
                "camera_source"}
    missing = sorted(required - set(views.columns))
    if missing:
        raise ValueError(f"View statistics are missing columns: {missing}")
    both = pd.concat([views[["sha256", "view"]], rejected[["sha256", "view"]]])
    if both.duplicated(["sha256", "view"]).any():
        duplicate = both.loc[both.duplicated(["sha256", "view"], keep=False)].head()
        raise ValueError(f"Duplicate shard view rows:\n{duplicate}")
    rejected.to_csv(output / "rejected_views.csv", index=False)

    counts = views.groupby("sha256").size()
    done = both.groupby("sha256").size()
    incomplete = [sha for sha in selected.index if done.get(sha, 0) != args.num_views]
    if incomplete and not args.skip_errors:
        raise RuntimeError(
            f"Expected {len(selected) * args.num_views:,} finished views; "
            f"incomplete assets={len(incomplete):,}. First: {incomplete[:10]}"
        )
    incomplete_set = set(incomplete)
    too_few = [sha for sha in selected.index
               if sha not in incomplete_set and counts.get(sha, 0) < args.min_views]
    excluded = pd.DataFrame({
        "sha256": incomplete + too_few,
        "reason": ["incomplete"] * len(incomplete) + ["too_few_accepted_views"] * len(too_few),
        "accepted_views": [int(counts.get(sha, 0)) for sha in incomplete + too_few],
        "finished_views": [int(done.get(sha, 0)) for sha in incomplete + too_few],
        "required_views": args.num_views,
    })
    errors = {} if failures is None or not len(failures) else dict(
        zip(failures["sha256"], failures["error"]))
    excluded["error"] = excluded["sha256"].map(errors)
    excluded.to_csv(output / "excluded_assets.csv", index=False)
    if len(excluded):
        selected = selected.drop(index=excluded["sha256"])
        views = views[views["sha256"].isin(selected.index)].copy()
        print(
            f"Excluded {len(incomplete):,} incomplete and {len(too_few):,} "
            f"under-{args.min_views}-view assets from loader metadata; "
            f"details: {output / 'excluded_assets.csv'}"
        )

    rank = pd.Series(np.arange(len(selected), dtype=np.int64), index=selected.index)
    views = views.copy()
    views["_selection_rank"] = views["sha256"].map(rank)
    if views["_selection_rank"].isna().any():
        extras = views.loc[views["_selection_rank"].isna(), "sha256"].unique()[:10]
        raise ValueError(f"Shard statistics contain unselected assets: {extras.tolist()}")
    views = views.sort_values(["_selection_rank", "view"], kind="stable").drop(
        columns="_selection_rank"
    )
    views.to_csv(output / "views.csv", index=False)

    grouped = views.groupby("sha256", sort=False)
    # The per-asset source after any auto fallback is what the views used.
    camera_source = grouped["camera_source"].first().reindex(selected.index)
    selected = selected.assign(camera_source=camera_source)
    metadata = pd.DataFrame({
        "sha256": selected.index,
        "partial_pcd_rendered": True,
        "partial_pcd_rgb": camera_source.eq("renders").to_numpy(),
        "partial_pcd_camera_source": camera_source.to_numpy(),
        "num_views": grouped.size().reindex(selected.index).to_numpy(),
        "num_points_per_view": args.num_points,
        "min_visible_pixels": grouped["num_visible_pixels"].min().reindex(selected.index).to_numpy(),
        "mean_silhouette_iou": grouped["silhouette_iou"].mean().reindex(selected.index).to_numpy(),
        "mean_bbox_iou": grouped["bbox_iou"].mean().reindex(selected.index).to_numpy(),
    })
    metadata.to_csv(output / "metadata.csv", index=False)
    build_qa(root, output, selected, views, args.qa_assets)

    print(
        f"Wrote {len(views):,} point clouds for {len(selected):,} assets "
        f"(camera source: {camera_source.value_counts().to_dict()}); "
        f"rejected views: {len(rejected):,}. "
        f"Silhouette IoU mean/min: {views.silhouette_iou.mean():.4f}/"
        f"{views.silhouette_iou.min():.4f}; bbox IoU mean/min: "
        f"{views.bbox_iou.mean():.4f}/{views.bbox_iou.min():.4f}"
    )
    print(f"QA montage: {output / 'qa' / 'montage.png'}")


def main() -> None:
    args = parse_args()
    args.root = args.root.resolve()
    output = (args.output or (args.root / "partial_pcd_cond")).resolve()
    if args.backfill_rgb:
        backfill_rgb(args.root, output, overwrite=args.overwrite)
        return
    if args.num_assets < 0 or args.num_views <= 0 or args.num_points <= 0:
        raise ValueError("num-views and num-points must be positive, num-assets >= 0")
    if not 1 <= args.min_views <= args.num_views:
        raise ValueError("min-views must be in [1, num-views]")
    if args.resolution <= 0 or args.max_resolution < args.resolution:
        raise ValueError("max-resolution must be >= resolution > 0")
    if args.num_shards <= 0:
        raise ValueError("num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")

    eligible = eligible_assets(args.root, args)
    selected_all = select_assets(eligible, args.num_assets, args.seed)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    if manifest_path.exists():
        old = pd.read_csv(manifest_path, dtype={"sha256": str})
        if old["sha256"].tolist() != selected_all.index.tolist() and not args.overwrite:
            raise RuntimeError(
                f"{manifest_path} describes a different selection. Use a new --output "
                "or pass --overwrite intentionally."
            )
    if args.num_shards == 1 or args.shard_index == 0:
        # Publish atomically.  In an eight-GPU launch the nonzero shards start at
        # nearly the same instant and may otherwise observe a zero-byte/partial
        # manifest while shard zero is still writing it.
        manifest_tmp = manifest_path.with_suffix(".csv.tmp")
        selected_all.reset_index().to_csv(manifest_tmp, index=False)
        os.replace(manifest_tmp, manifest_path)
    generation_config = {
        "root": str(args.root),
        "output": str(output),
        "selection": "sha256(seed:sha256) ascending",
        "num_eligible_assets": len(eligible),
        "num_assets": args.num_assets,
        "num_shards": args.num_shards,
        "num_views": args.num_views,
        "num_points": args.num_points,
        "seed": args.seed,
        "resolution": args.resolution,
        "max_resolution": args.max_resolution,
        "max_reprojection_error": args.max_reprojection_error,
        "mesh_coordinates": args.mesh_coordinates,
        "camera_source": args.camera_source,
        "camera_source_counts": eligible["camera_source"].value_counts().to_dict(),
        "asset_policy": args.asset_policy,
        "min_silhouette_iou": args.min_silhouette_iou,
        "min_views": args.min_views,
        "min_dual_grid_frac": args.min_dual_grid_frac,
        "skip_errors": args.skip_errors,
        "point_features": ["xyz", "rgb"],
        "rgb_source": ("renders_cond pixel_yx (black-composited RGBA); zeros for "
                       "synthetic-camera assets (metadata partial_pcd_rgb=False)"),
        "filters": {
            "min_aesthetic_score": args.min_aesthetic_score,
            "max_active_voxels": args.max_active_voxels,
            "max_num_faces": args.max_num_faces,
            "min_num_parts": args.min_num_parts,
            "max_num_parts": args.max_num_parts,
        },
    }
    if args.num_shards == 1 or args.shard_index == 0:
        with (output / "generation_config.json").open("w") as handle:
            json.dump(generation_config, handle, indent=2)
            handle.write("\n")

    shard_dir = output / "_shards"
    if args.merge_shards:
        if args.num_shards == 1:
            raise ValueError("--merge-shards requires --num-shards greater than 1")
        shard_paths = [
            shard_dir / f"views_{index:03d}_of_{args.num_shards:03d}.csv"
            for index in range(args.num_shards)
        ]
        missing = [str(path) for path in shard_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing shard statistics:\n  " + "\n  ".join(missing))
        views = pd.concat(
            [_read_shard_csv(path) for path in shard_paths], ignore_index=True,
        )
        rejected = pd.concat(
            [_read_shard_csv(path.with_name(path.name.replace("views_", "rejected_")),
                             REJECTED_COLUMNS)
             for path in shard_paths],
            ignore_index=True,
        )
        failures = pd.concat(
            [_read_shard_csv(path.with_name(path.name.replace("views_", "failures_")),
                             ["sha256", "error"])
             for path in shard_paths],
            ignore_index=True,
        )
        write_final_metadata(args.root, output, selected_all, views, rejected, args, failures)
        return

    selected = selected_all.iloc[args.shard_index::args.num_shards].copy()

    print(
        f"Eligible: {len(eligible):,}; selected total: {len(selected_all):,}; "
        f"shard: {args.shard_index}/{args.num_shards} ({len(selected):,} assets); "
        f"views: {args.num_views}; points/view: {args.num_points:,}"
    )
    print(f"Output: {output}")
    rasterizer = CoordinateRasterizer(args.device)
    view_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, str]] = []

    rejected_rows: list[dict[str, Any]] = []

    def reusable_stats(path: Path, sha: str, view: int, source: str) -> dict[str, Any] | None:
        """Stats of an existing NPZ that this run would produce unchanged, else None."""
        if args.overwrite or not _valid_npz(path, args.num_points):
            return None
        with np.load(path) as data:
            points = data["points_xyz"]
            depth = data["depth"]
            stats = {
                "sha256": sha,
                "view": view,
                "camera_source": str(data["camera_source"])
                if "camera_source" in data else "renders",
                "num_points": len(points),
                "num_visible_pixels": int(data["num_visible_pixels"])
                if "num_visible_pixels" in data else np.nan,
                "num_rasterized_pixels": int(data["num_rasterized_pixels"])
                if "num_rasterized_pixels" in data else np.nan,
                "raster_resolution": int(data["raster_resolution"]),
                "silhouette_iou": float(data["silhouette_iou"])
                if "silhouette_iou" in data else np.nan,
                "bbox_iou": float(data["bbox_iou"])
                if "bbox_iou" in data else np.nan,
                "vertical_flip_to_png": bool(data["vertical_flip_to_png"]),
                "min_depth": float(depth.min()),
                "max_depth": float(depth.max()),
                "min_x": float(points[:, 0].min()),
                "max_x": float(points[:, 0].max()),
                "min_y": float(points[:, 1].min()),
                "max_y": float(points[:, 1].max()),
                "min_z": float(points[:, 2].min()),
                "max_z": float(points[:, 2].max()),
            }
        if stats["camera_source"] != source or stats["vertical_flip_to_png"]:
            return None
        if source == "renders" and not stats["silhouette_iou"] >= args.min_silhouette_iou:
            return None
        return stats

    def process_asset(
        sha: str, source: str, get_mesh,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """``get_mesh()`` loads the mesh on first use, so an asset whose views
        are all reusable is resumed without reading its mesh dump."""
        render_dir = args.root / "renders_cond" / sha
        asset_dir = output / sha
        asset_dir.mkdir(parents=True, exist_ok=True)
        transforms_path = asset_dir / "transforms.json"
        transforms = None
        if not args.overwrite and transforms_path.is_file():
            with transforms_path.open() as handle:
                transforms = json.load(handle)
            if transforms.get("partial_pcd_camera_source", "renders") != source:
                transforms = None
        if transforms is None:
            if source == "renders":
                with (render_dir / "transforms.json").open() as handle:
                    transforms = json.load(handle)
            else:
                transforms = {"frames": synthetic_frames(args.seed, sha, args.num_views)}
            transforms["partial_pcd_camera_source"] = source
            transforms_tmp = asset_dir / ".transforms.json.tmp"
            with transforms_tmp.open("w") as handle:
                json.dump(transforms, handle, indent=1)
            os.replace(transforms_tmp, transforms_path)
        frames = transforms.get("frames", [])
        if len(frames) < args.num_views:
            raise ValueError(f"{sha}: only {len(frames)} render cameras")

        accepted, rejected = [], []
        for view, frame in enumerate(frames[:args.num_views]):
            output_path = asset_dir / f"{view:03d}.npz"
            stats = reusable_stats(output_path, sha, view, source)
            if stats is not None:
                accepted.append(stats)
                continue
            image_path = render_dir / frame["file_path"] if source == "renders" else None
            vertices_gpu, faces_gpu = get_mesh()
            try:
                arrays, stats = sample_view(
                    rasterizer, vertices_gpu, faces_gpu, frame, image_path, sha, view, args,
                )
            except ViewRejected as exc:
                output_path.unlink(missing_ok=True)
                rejected.append({"sha256": sha, "view": view, "reason": str(exc)})
                continue
            _atomic_savez(output_path, **arrays)
            accepted.append(stats)
        return accepted, rejected

    for sha in tqdm(selected.index, desc="Assets"):
        mesh: list[torch.Tensor] = []

        def get_mesh() -> list[torch.Tensor]:
            if not mesh:
                vertices, faces = load_mesh(args.root / "mesh_dumps" / f"{sha}.pickle")
                mesh.extend([torch.from_numpy(vertices).to(rasterizer.device),
                             torch.from_numpy(faces).to(rasterizer.device)])
            return mesh

        try:
            source = selected.at[sha, "camera_source"]
            # Resume an asset that an earlier run moved to synthetic cameras.
            transforms_path = output / sha / "transforms.json"
            if not args.overwrite and transforms_path.is_file():
                with transforms_path.open() as handle:
                    if json.load(handle).get("partial_pcd_camera_source") == "synthetic":
                        source = "synthetic"

            accepted, rejected = process_asset(sha, source, get_mesh)
            if not accepted and source == "renders" and args.camera_source == "auto":
                # Every render view disagrees with the mesh: keep the geometry
                # with synthetic cameras rather than dropping the asset.
                tqdm.write(f"FALLBACK {sha}: all render views rejected, using synthetic cameras")
                accepted, rejected = process_asset(sha, "synthetic", get_mesh)
            if accepted and args.min_dual_grid_frac > 0:
                # Mesh-level check, so one view decides for the whole asset.
                with np.load(output / sha / f"{accepted[0]['view']:03d}.npz") as data:
                    frac = dual_grid_fraction(
                        np.asarray(data["points_xyz"], dtype=np.float64),
                        args.root / "dual_grid_512" / f"{sha}.vxz",
                    )
                if frac < args.min_dual_grid_frac:
                    raise FrameMismatch(
                        f"{sha}: only {frac:.3f} of points in dual_grid_512 voxels "
                        f"(< {args.min_dual_grid_frac}); mesh_dumps differ from the "
                        "mesh the dual grid / shape latent was built from"
                    )
            view_rows.extend(accepted)
            rejected_rows.extend(rejected)
        except Exception as exc:
            if not args.skip_errors:
                raise
            failure_rows.append({
                "sha256": sha,
                "error": f"{type(exc).__name__}: {exc}",
            })
            tqdm.write(f"SKIP {sha}: {type(exc).__name__}: {exc}")
        finally:
            mesh.clear()

    views = pd.DataFrame(view_rows)
    rejected = pd.DataFrame(rejected_rows, columns=REJECTED_COLUMNS)
    if args.num_shards == 1:
        write_final_metadata(args.root, output, selected, views, rejected, args,
                             pd.DataFrame(failure_rows, columns=["sha256", "error"]))
    else:
        shard_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"{args.shard_index:03d}_of_{args.num_shards:03d}.csv"
        shard_path = shard_dir / f"views_{suffix}"
        for path, frame in ((shard_path, views), (shard_dir / f"rejected_{suffix}", rejected)):
            tmp_path = path.with_suffix(".csv.tmp")
            frame.to_csv(tmp_path, index=False)
            os.replace(tmp_path, path)
        failures_path = (
            shard_dir / f"failures_{args.shard_index:03d}_of_{args.num_shards:03d}.csv"
        )
        failures_tmp = failures_path.with_suffix(".csv.tmp")
        pd.DataFrame(failure_rows, columns=["sha256", "error"]).to_csv(
            failures_tmp, index=False
        )
        os.replace(failures_tmp, failures_path)
        print(f"Shard {args.shard_index}/{args.num_shards} complete: {shard_path}")


if __name__ == "__main__":
    main()
