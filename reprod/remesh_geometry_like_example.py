#!/usr/bin/env python3
"""Apply the geometry branch of ``example.py`` postprocessing to a mesh.

``example.py`` calls ``o_voxel.postprocess.to_glb`` with remeshing enabled. That
function also requires a voxel PBR attribute volume for UV unwrapping and texture
baking, which the geometry-only PartFlow decoder does not produce. This script
reproduces the geometry-changing operations from that function exactly:

  1. fill holes with ``max_hole_perimeter=3e-2``;
  2. build a BVH over the cleaned source mesh;
  3. narrow-band dual-contouring remesh at resolution 512, band 1, project 0;
  4. simplify to the 1,000,000 target used by ``example.py``;
  5. apply the same exported-coordinate conversion (x, y, z) -> (x, z, -y).

UV unwrapping and texture baking are intentionally omitted because they do not
change the geometric surface and require attributes unavailable in PartFlow.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import trimesh

import cumesh

try:  # imported both as `eval.remesh_geometry_like_example` and with reprod/ on sys.path
    from reprod import fast_obj_io
except ImportError:
    import fast_obj_io


def load_mesh(path: Path) -> trimesh.Trimesh:
    # Plain triangle OBJs (everything this pipeline writes) take the fast exact path; its arrays
    # equal trimesh's below bit for bit (see fast_obj_io.py). Anything else -> trimesh.
    arrays = fast_obj_io.load_obj_arrays(path)
    if arrays is not None:
        return trimesh.Trimesh(vertices=arrays[0], faces=arrays[1], process=False)
    loaded = trimesh.load(path, force="scene", process=False)
    mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"No triangle mesh found in {path}")
    return mesh


@torch.inference_mode()
def exported_y_up_to_internal_z_up(vertices: np.ndarray) -> np.ndarray:
    """Invert to_glb's (x, y, z) -> (x, z, -y) export conversion."""

    converted = np.asarray(vertices, dtype=np.float32).copy()
    exported_y = converted[:, 1].copy()
    exported_z = converted[:, 2].copy()
    converted[:, 1] = -exported_z
    converted[:, 2] = exported_y
    return converted


def prepare_decoded_mesh_like_example(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    simplify_target: int = 16_777_216,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror the mesh cleanup performed before ``to_glb`` in ``example.py``.

    ``pipeline.run`` fills small holes and the example then caps the mesh at the
    nvdiffrast face-index limit.  PartFlow's direct OBJ export bypasses those two
    operations, so offline remeshing applies them before entering ``to_glb``'s
    geometry branch.
    """

    device = torch.device("cuda")
    mesh = cumesh.CuMesh()
    mesh.init(
        torch.as_tensor(vertices, dtype=torch.float32, device=device),
        torch.as_tensor(faces, dtype=torch.int32, device=device),
    )
    mesh.fill_holes(max_hole_perimeter=3e-2)
    mesh.simplify(simplify_target)
    output_vertices, output_faces = mesh.read()
    return (
        output_vertices.detach().cpu().numpy().astype(np.float32, copy=True),
        output_faces.detach().cpu().numpy().astype(np.int64, copy=False),
    )


def remesh_like_example(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    resolution: int = 512,
    band: float = 1.0,
    project: float = 0.0,
    decimation_target: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror the remesh=True geometry branch in o_voxel.postprocess.to_glb."""

    device = torch.device("cuda")
    source_vertices = torch.as_tensor(vertices, dtype=torch.float32, device=device)
    source_faces = torch.as_tensor(faces, dtype=torch.int32, device=device)
    aabb = torch.tensor(
        [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        dtype=torch.float32,
        device=device,
    )

    mesh = cumesh.CuMesh()
    mesh.init(source_vertices, source_faces)
    print(f"Original mesh: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces", flush=True)

    # o_voxel.postprocess.to_glb lines 116-122.
    mesh.fill_holes(max_hole_perimeter=3e-2)
    vertices_clean, faces_clean = mesh.read()
    print(
        f"After filling holes: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces",
        flush=True,
    )
    bvh = cumesh.cuBVH(vertices_clean, faces_clean)

    # o_voxel.postprocess.to_glb lines 166-185, with example.py's explicit settings.
    center = aabb.mean(dim=0)
    scale = (aabb[1] - aabb[0]).max().item()
    mesh.init(
        *cumesh.remeshing.remesh_narrow_band_dc(
            vertices_clean,
            faces_clean,
            center=center,
            scale=(resolution + 3 * band) / resolution * scale,
            resolution=resolution,
            band=band,
            project_back=project,
            verbose=True,
            bvh=bvh,
        )
    )
    print(f"After remeshing: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces", flush=True)
    mesh.simplify(decimation_target, verbose=True)
    print(f"After simplifying: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces", flush=True)

    output_vertices, output_faces = mesh.read()
    vertices_np = output_vertices.detach().cpu().numpy().astype(np.float32, copy=True)
    faces_np = output_faces.detach().cpu().numpy().astype(np.int64, copy=False)

    # Same coordinate conversion performed immediately before to_glb returns its mesh.
    original_y = vertices_np[:, 1].copy()
    original_z = vertices_np[:, 2].copy()
    vertices_np[:, 1] = original_z
    vertices_np[:, 2] = -original_y
    return vertices_np, faces_np


def postprocess_without_remesh_like_example(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    decimation_target: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror ``o_voxel.postprocess.to_glb(..., remesh=False)`` geometry steps."""

    device = torch.device("cuda")
    source_vertices = torch.as_tensor(vertices, dtype=torch.float32, device=device)
    source_faces = torch.as_tensor(faces, dtype=torch.int32, device=device)
    mesh = cumesh.CuMesh()
    mesh.init(source_vertices, source_faces)
    print(f"Original mesh: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces", flush=True)

    mesh.fill_holes(max_hole_perimeter=3e-2)
    print(
        f"After filling holes: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces",
        flush=True,
    )
    mesh.simplify(decimation_target * 3, verbose=True)
    mesh.remove_duplicate_faces()
    mesh.repair_non_manifold_edges()
    mesh.remove_small_connected_components(1e-5)
    mesh.fill_holes(max_hole_perimeter=3e-2)
    print(
        f"After initial cleanup: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces",
        flush=True,
    )
    mesh.simplify(decimation_target, verbose=True)
    mesh.remove_duplicate_faces()
    mesh.repair_non_manifold_edges()
    mesh.remove_small_connected_components(1e-5)
    mesh.fill_holes(max_hole_perimeter=3e-2)
    mesh.unify_face_orientations()
    print(
        f"After final cleanup: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces",
        flush=True,
    )

    output_vertices, output_faces = mesh.read()
    vertices_np = output_vertices.detach().cpu().numpy().astype(np.float32, copy=True)
    faces_np = output_faces.detach().cpu().numpy().astype(np.int64, copy=False)
    original_y = vertices_np[:, 1].copy()
    original_z = vertices_np[:, 2].copy()
    vertices_np[:, 1] = original_z
    vertices_np[:, 2] = -original_y
    return vertices_np, faces_np


def export_obj_atomic(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.obj")
    # Byte-identical to the trimesh export below (see fast_obj_io.py); falls back if unsupported.
    if not fast_obj_io.write_obj(temporary, vertices, faces):
        trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(
            temporary, file_type="obj"
        )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--band", type=float, default=1.0)
    parser.add_argument("--project", type=float, default=0.0)
    parser.add_argument("--decimation-target", type=int, default=1_000_000)
    parser.add_argument(
        "--input-coordinate-system",
        choices=("internal-z-up", "exported-y-up"),
        default="internal-z-up",
        help="use exported-y-up for OBJ meshes already converted like to_glb",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for cumesh remeshing")
    source = load_mesh(args.input.expanduser().resolve())
    source_vertices = np.asarray(source.vertices)
    if args.input_coordinate_system == "exported-y-up":
        source_vertices = exported_y_up_to_internal_z_up(source_vertices)
    vertices, faces = remesh_like_example(
        source_vertices,
        np.asarray(source.faces),
        resolution=args.resolution,
        band=args.band,
        project=args.project,
        decimation_target=args.decimation_target,
    )
    output = args.output.expanduser().resolve()
    export_obj_atomic(output, vertices, faces)
    print(f"Wrote {output} ({len(vertices):,} vertices, {len(faces):,} faces)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
