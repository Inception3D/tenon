#!/usr/bin/env python3
"""
Drop-in variant of assign_part_labels.py with EXACT part assignment.
Kept as a SEPARATE file: assign_part_labels.py is unchanged and still the default.

CHANGE: one function. Instead of sampling the source surface and taking each dual vertex's nearest
SAMPLE POINT, take its nearest source TRIANGLE (GPU BVH) and use that triangle's part id.

WHY. A dual vertex lies ON the surface, so its nearest triangle is deterministic and correct. Its
nearest sample POINT is a random draw ~half a sample-spacing away in a random direction ALONG the
surface -- and within that distance of a part boundary, the direction decides the label. It is a
coin flip, and MORE SAMPLES DOES NOT FIX IT (measured below). That coin flip is the sawtooth.

Measured on the dual-grid graph (boundary edges = boundary perimeter = zigzag proxy; islands =
voxels whose every neighbour disagrees):

  laptop, 103 parts, 0.57 samples/voxel
      500k 1-NN (shipped)  63,828 edges   445 islands
      8M   1-NN            64,179          440      <- 16x the samples, no better
      8M   kNN-8 vote      63,989          497      <- no better
      EXACT nearest-tri    17,451 edges     15 islands   (-73%)   2.2% of voxels were mislabeled
  0119322c, 7 parts, 0.56 samples/voxel
      500k 1-NN            26,615           86
      EXACT                13,130            3      (-51%)
  faucet, 5 parts, 1.96 samples/voxel
      500k 1-NN             3,233            3
      EXACT                 3,094            0      (-4%, already well sampled)

The whole artiverse dataset has ALREADY been regenerated with this method into
`datasets/artiverse/part_labels_new_512/` (3544 assets, 0 errors, + metadata.csv). `coords` are
byte-identical to part_labels_512 -- only `part_id` differs (1.74% of voxels) -- so switching is one
string in the training `--data_dir` JSON and needs no re-rendering of anything else.

Requires CUDA + cumesh (cuBVH). Falls back is NOT implemented here: assets with <=8 source triangles
raise, use the original assign_part_labels.py for those.

Usage (writes to --out, never to the dataset):
  python data_toolkit/assign_part_labels_new.py --sha <sha> --out <dir> --compare_ply
  python data_toolkit/assign_part_labels_new.py --sha <s1>,<s2> --out <dir>
"""
import os
import sys
import argparse

import numpy as np
import torch
import trimesh

_HERE = os.path.dirname(os.path.abspath(__file__))            # <repo>/data_toolkit
sys.path.insert(0, os.path.dirname(_HERE))                    # <repo>  (for o_voxel/cumesh-adjacent imports)
sys.path.insert(0, _HERE)                                     # for `from assign_part_labels import ...`
import cumesh
import o_voxel
from o_voxel.convert import flexible_dual_grid_to_mesh
from assign_part_labels import load_parts_from_dump, read_dual_vertices, part_color  # unmodified

ROOT_DEFAULT = os.path.join(os.path.dirname(_HERE), "datasets", "artiverse")   # repo-relative


def assign_parts_exact(dump_path, dual_path, res):
    """Drop-in for assign_parts(): nearest SOURCE TRIANGLE per dual vertex. No sampling."""
    V, F, face_part = load_parts_from_dump(dump_path)
    # identical normalization to the original: tight-vertex bbox == the dual-grid frame
    center = (V.min(0) + V.max(0)) / 2
    V = (V - center) * (0.99999 / (V.max(0) - V.min(0)).max())
    coords, dv = read_dual_vertices(dual_path, res)

    if len(F) <= 8:                                   # cuBVH needs >8 triangles
        raise ValueError(f"only {len(F)} source faces; use the sampling path for this asset")
    bvh = cumesh.cuBVH(torch.as_tensor(V, dtype=torch.float32, device="cuda"),
                       torch.as_tensor(F, dtype=torch.int32, device="cuda"))
    q = torch.as_tensor(dv, dtype=torch.float32, device="cuda")
    out = []
    for i in range(0, len(q), 1_000_000):             # chunked: the BVH query is VRAM-hungry
        _, fid, _ = bvh.unsigned_distance(q[i:i + 1_000_000].contiguous(), return_uvw=True) #find the triangle itself
        out.append(fid.detach().cpu().numpy())
    return coords, face_part[np.concatenate(out)].astype(np.int16), dv


# ---------------------------------------------------------------- inspection helpers
def dual_mesh(vxz, res):
    """The RAW dual-grid mesh (no remeshing). CUDA required: the CPU path is broken."""
    c, a = o_voxel.io.read_vxz(vxz, num_threads=4)
    it = a["intersected"]
    inter = torch.cat([it % 2, it // 2 % 2, it // 4 % 2], dim=1).bool()
    v, f = flexible_dual_grid_to_mesh(
        c.int().cuda(), (a["vertices"].float() / 255.0).cuda(), inter.cuda(), None,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], grid_size=res)
    return v.detach().cpu().numpy().astype(np.float64), f.detach().cpu().numpy().astype(np.int64)


def stats(lab, F, n):
    E = np.unique(np.sort(np.vstack([F[:, [0,1]], F[:, [1,2]], F[:, [2,0]]]), axis=1), axis=0)
    deg = np.bincount(E.ravel(), minlength=n)
    d = lab[E[:, 0]] != lab[E[:, 1]]
    bad = np.bincount(E[d].ravel(), minlength=n)
    return int(d.sum()), int(((deg > 0) & (bad == deg)).sum())


def write_face_colored(path, V, F, vert_lab):
    """Per-FACE colour by 2-of-3 majority vote -- vertex colours would interpolate across a
    boundary face and paint a gradient between two part colours."""
    fl = vert_lab[F]
    maj = np.where(fl[:, 0] == fl[:, 1], fl[:, 0],
                   np.where(fl[:, 0] == fl[:, 2], fl[:, 0], fl[:, 1]))
    rgb = np.array([part_color(int(p)) for p in maj], np.uint8)
    m = trimesh.Trimesh(V, F, process=False)
    m.visual.face_colors = np.concatenate([rgb, np.full((len(rgb), 1), 255, np.uint8)], axis=1)
    m.export(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sha", required=True, help="comma-separated sha256(s)")
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--out", required=True, help="output dir (npz written here, NOT to the dataset)")
    ap.add_argument("--compare_ply", action="store_true",
                    help="also write the RAW dual-grid mesh face-coloured by the OLD (on-disk) and "
                         "the NEW exact labels, for a like-for-like look")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    os.makedirs(args.out, exist_ok=True)

    for sha in args.sha.split(","):
        dump = f"{args.root}/mesh_dumps/{sha}.pickle"
        vxz = f"{args.root}/dual_grid_{args.res}/{sha}.vxz"
        coords, new_lab, dv = assign_parts_exact(dump, vxz, args.res)
        np.savez_compressed(os.path.join(args.out, f"{sha}.npz"), coords=coords, part_id=new_lab)

        old_p = f"{args.root}/part_labels_{args.res}/{sha}.npz"
        old_lab = np.load(old_p)["part_id"].astype(np.int64) if os.path.exists(old_p) else None
        V, F = dual_mesh(vxz, args.res)
        bn, isn = stats(new_lab.astype(np.int64), F, len(dv))
        line = (f"{sha[:12]}  {len(dv):,} voxels  {len(np.unique(new_lab))} parts | "
                f"NEW boundary {bn:,} islands {isn}")
        if old_lab is not None:
            bo, iso = stats(old_lab, F, len(dv))
            line += (f"  <-  OLD boundary {bo:,} islands {iso}   "
                     f"({100*(1-bn/max(bo,1)):.0f}% shorter, {int((old_lab!=new_lab).sum()):,} voxels changed)")
        print(line)

        if args.compare_ply:
            write_face_colored(os.path.join(args.out, f"{sha[:8]}_EXACT.ply"), V, F, new_lab.astype(np.int64))
            print(f"   wrote {args.out}/{sha[:8]}_EXACT.ply")
            if old_lab is not None:
                write_face_colored(os.path.join(args.out, f"{sha[:8]}_OLD.ply"), V, F, old_lab)
                print(f"   wrote {args.out}/{sha[:8]}_OLD.ply")


if __name__ == "__main__":
    main()
