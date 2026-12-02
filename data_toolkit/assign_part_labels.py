#!/usr/bin/env python3
"""
Assign a ground-truth part id to every dual-grid voxel, from the mesh_dumps objects.

Key fact (verified): the Blender dump (dump_mesh.py) groups the segmented GLB into
LINK-level objects -- mesh_dump object count matches the URDF <link> count (7/8 assets
exact). So `dump["objects"][i]` IS URDF-link i, i.e. the articulation part. And because
the dual grid was built FROM the mesh_dumps, they share the frame (Z-up, normalized) --
no axis flip, no source-dependent GLB node naming. Robust across all sources.

(An earlier version used the raw .segmented.glb + Rx+90; that gave the same alignment
(~0.004) but a source-fragile, over-segmented node split. mesh_dumps are cleaner.)

Output per shape:  <root>/part_labels_<res>/{sha}.npz
    coords  : (N,3) uint16   -- SAME voxels as dual_grid_<res>
    part_id : (N,)   int16    -- GT part id per voxel (mesh_dump object index ~= URDF link)

Run in the trellis2 env (o_voxel + trimesh + scipy).
Single asset for pdb:  python data_toolkit/assign_part_labels.py --root datasets/artiverse --instances <sha> --dump_ply
"""
import os
import sys
import glob
import pickle
import colorsys
import argparse

import numpy as np
import pandas as pd
import trimesh
import o_voxel
from scipy.spatial import cKDTree


def load_parts_from_dump(dump_path):
    """Merge mesh_dump objects into one (V, F) + per-face part id (object index = URDF link)."""
    with open(dump_path, "rb") as f:
        dump = pickle.load(f)
    V_list, F_list, face_part = [], [], []
    voff = 0
    pid = 0  # dense index over NON-empty objects, matching view_metadata_meshes.load_dump_meshes
    for obj in dump.get("objects", []):
        v = np.asarray(obj.get("vertices"), dtype=np.float64)
        f = np.asarray(obj.get("faces"), dtype=np.int64)
        if v.size == 0 or f.size == 0:
            continue
        V_list.append(v)
        F_list.append(f + voff)
        face_part.append(np.full(len(f), pid, dtype=np.int32))
        voff += len(v)
        pid += 1
    if not V_list:
        raise ValueError("no mesh objects in dump")
    return np.concatenate(V_list), np.concatenate(F_list), np.concatenate(face_part)

def read_dual_vertices(path, res):
    coords, attr = o_voxel.io.read_vxz(path, num_threads=4)
    coords = coords.long()
    off = attr["vertices"].float() / 255.0
    dv = ((coords.float() + off) / res - 0.5).numpy()
    return coords.numpy().astype(np.uint16), dv


def assign_parts(dump_path, dual_path, res, num_samples):
    """Return coords (N,3 uint16), part_id (N, int16), dv (N,3 float) for one asset."""
    # V is (num_verts, 3), F is (num_faces, 3) vertex indices forming the triangle
    # face_part is (num_faces, 1), where face_part[i] is which category face i belongs to.
    V, F, face_part = load_parts_from_dump(dump_path)
    # Normalize to the SAME frame as the dual vertices before sampling. dump_mesh normalizes by
    # `bound_box` (which inflates for rotated links -> mesh_dump can sit at <±0.5), but the dual grid
    # (and FlexiDualGridDataset.read_mesh) re-normalize by the TIGHT vertex bbox to [-0.5, 0.5].
    # Without this, sampling the mesh_dump frame while querying dual vertices in the normalized frame
    # mislabels assets whose scales differ (voxels snap to the outermost parts -> small parts vanish).
    center = (V.min(0) + V.max(0)) / 2
    V = (V - center) * (0.99999 / (V.max(0) - V.min(0)).max())
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)

    pts, fid = trimesh.sample.sample_surface(mesh, num_samples)   # area-weighted samples
    sample_part = face_part[fid]                                  # tag each sample with its part
    tree = cKDTree(pts)

    coords, dv = read_dual_vertices(dual_path, res)
    _, nn = tree.query(dv)                                        # nearest surface sample per voxel
    part_id = sample_part[nn].astype(np.int16) # assign each dual vertex its closest surface point's part id
    return coords, part_id, dv


def part_color(pid: int):
    h = (int(pid) * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def dump_ply(path, dv, part_id, max_points=300_000):
    idx = np.arange(len(dv))
    if len(dv) > max_points:
        idx = np.random.default_rng(0).choice(len(dv), max_points, replace=False)
    colors = np.array([part_color(p) for p in part_id[idx]], dtype=np.uint8)
    trimesh.points.PointCloud(dv[idx], colors=colors).export(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root, e.g. datasets/artiverse")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--name", default="part_labels", help="output subdir prefix")
    ap.add_argument("--num_samples", type=int, default=500_000)
    ap.add_argument("--instances", default=None, help="comma-separated sha256s (single-asset for pdb)")
    ap.add_argument("--dump_ply", action="store_true", help="also write a part-colored point cloud")
    ap.add_argument("--overwrite", action="store_true", help="regenerate labels even if the .npz already exists")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=1)
    args = ap.parse_args()

    dual_root = os.path.join(args.root, f"dual_grid_{args.resolution}")
    dump_root = os.path.join(args.root, "mesh_dumps")
    out_root = os.path.join(args.root, f"{args.name}_{args.resolution}")
    os.makedirs(os.path.join(out_root, "new_records"), exist_ok=True)

    if args.instances:
        shas = args.instances.split(",")
    else:
        shas = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(dual_root, "*.vxz")))
        shas = shas[args.rank :: args.world_size]
    print(f"Processing {len(shas)} shapes...")

    records = []
    for n, sha in enumerate(shas):
        out_path = os.path.join(out_root, f"{sha}.npz")
        if os.path.exists(out_path) and not args.instances and not args.overwrite:
            records.append({"sha256": sha, "part_labeled": True})
            continue
        try:
            coords, part_id, dv = assign_parts(
                os.path.join(dump_root, f"{sha}.pickle"),
                os.path.join(dual_root, f"{sha}.vxz"),
                args.resolution,
                args.num_samples,
            )
            np.savez_compressed(out_path, coords=coords, part_id=part_id)
            if args.dump_ply:
                dump_ply(os.path.join(out_root, f"{sha}_parts.ply"), dv, part_id)
            records.append({"sha256": sha, "part_labeled": True, "num_parts": int(part_id.max()) + 1})
            print(f"[ok {n+1}/{len(shas)}] {sha[:12]}: {len(coords)} voxels, {int(part_id.max())+1} parts")
        except Exception as e:
            print(f"[err] {sha[:12]}: {e!r}")

    pd.DataFrame.from_records(records).to_csv(
        os.path.join(out_root, "new_records", f"part_{args.rank}.csv"), index=False
    )


if __name__ == "__main__":
    main()
