"""
pure_python_volumetric_attr.py
==============================

A readable, NumPy-only toy port of TRELLIS.2's **Texture -> O-Voxel material**
conversion (paper Algo. 3). It is the *appearance* half of the O-Voxel
representation, and the companion to `pure_python_flexible_dual_grid.py`
(the *geometry* half).

In the real repo this lives in C++ (`o-voxel/src/convert/volumetic_attr.cpp`,
reached via `_C.textured_mesh_to_volumetric_attr_cpu`). This port keeps the
*idea* and drops the production machinery:

    for each active voxel:
        p = voxel center (world space)
        for each triangle within a cutoff distance of p:
            q, bary = closest point on the triangle to p        (+ barycentric)
            uv      = interpolate the triangle's UVs at bary
            m       = sample the PBR textures at uv              (base color, ...)
            w       = 1 - d / cutoff                             (distance weight)
        f_mat = weighted average of the m's                     -> (rgb, metal, rough, alpha)

What we intentionally SKIP vs the C++: mipmap-level selection via the TBN
texture-space derivatives (anti-aliasing), alpha blend modes, power-of-two
handling. Those matter for quality, not for understanding what an O-Voxel's
`f_mat` is. Here we just bilinear-sample the full-res texture.

The key payoff to notice: material is sampled at the SAME voxel centers the
geometry uses, so geometry and appearance are automatically spatially aligned
under arbitrary topology -- that is the whole point of O-Voxel.

Run it:  python pure_python_volumetric_attr.py
"""

import os
import sys
import numpy as np

# reuse the geometry half (same folder)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pure_python_flexible_dual_grid import (          # noqa: E402
    mesh_to_flexible_dual_grid,
    flexible_dual_grid_to_mesh,
    make_cube,
)


# --------------------------------------------------------------------------- #
#  closest point on a triangle  (Ericson, Real-Time Collision Detection)
#  returns the closest point AND its barycentric coords (u,v,w) wrt (a,b,c)
# --------------------------------------------------------------------------- #
def closest_point_on_triangle(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab.dot(ap), ac.dot(ap)
    if d1 <= 0 and d2 <= 0:
        return a, np.array([1.0, 0.0, 0.0])                       # vertex a

    bp = p - b
    d3, d4 = ab.dot(bp), ac.dot(bp)
    if d3 >= 0 and d4 <= d3:
        return b, np.array([0.0, 1.0, 0.0])                       # vertex b

    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return a + v * ab, np.array([1 - v, v, 0.0])              # edge ab

    cp = p - c
    d5, d6 = ab.dot(cp), ac.dot(cp)
    if d6 >= 0 and d5 <= d6:
        return c, np.array([0.0, 0.0, 1.0])                       # vertex c

    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return a + w * ac, np.array([1 - w, 0.0, w])              # edge ac

    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), np.array([0.0, 1 - w, w])         # edge bc

    denom = 1.0 / (va + vb + vc)                                  # inside face
    v, w = vb * denom, vc * denom
    return a + ab * v + ac * w, np.array([1 - v - w, v, w])


# --------------------------------------------------------------------------- #
#  texture sampling (bilinear, wrap/repeat)  +  per-channel PBR sampling
# --------------------------------------------------------------------------- #
def sample_texture(tex, uv):
    """Bilinear-sample an (H,W,C) image at uv in [0,1] (v points up). Wraps."""
    H, W = tex.shape[:2]
    x = (uv[0] % 1.0) * W - 0.5
    y = ((1.0 - uv[1]) % 1.0) * H - 0.5
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0, y - y0
    def px(ix, iy):
        return tex[iy % H, ix % W]
    return (px(x0, y0)     * (1 - fx) * (1 - fy) +
            px(x0 + 1, y0) *      fx  * (1 - fy) +
            px(x0, y0 + 1) * (1 - fx) *      fy  +
            px(x0 + 1, y0 + 1) *  fx  *      fy)


def _sample_or_const(t, uv):
    if np.isscalar(t):
        return np.array([float(t)])
    return np.atleast_1d(sample_texture(t, uv))


def sample_material(textures, uv):
    """Return a 6-vector: [r, g, b, metallic, roughness, alpha]."""
    bc = _sample_or_const(textures["base_color"], uv)
    if bc.shape[0] == 1:
        bc = np.repeat(bc, 3)
    me = _sample_or_const(textures["metallic"], uv)[0]
    ro = _sample_or_const(textures["roughness"], uv)[0]
    al = _sample_or_const(textures["alpha"], uv)[0]
    return np.array([bc[0], bc[1], bc[2], me, ro, al])


# --------------------------------------------------------------------------- #
#  Texture -> O-Voxel material   (paper Algo. 3, simplified)
# --------------------------------------------------------------------------- #
def textured_mesh_to_volumetric_attr(vertices, faces, face_uvs, textures,
                                     coords, voxel_size, aabb, cutoff_scale=1.5):
    """
    For each active voxel, sample PBR attributes from the nearby surface.

    Args:
        vertices  (Nv,3)          mesh vertices (world space)
        faces     (F,3)           triangle indices
        face_uvs  (F,3,2)         UV for each triangle corner
        textures  dict            'base_color'/'metallic'/'roughness'/'alpha',
                                  each an (H,W,C) array OR a float constant
        coords    (N,3) int       active voxel coords (from the geometry pass)
        voxel_size(3,) / aabb(2,3) grid frame (from the geometry pass)
    Returns:
        f_mat (N,6) = [r, g, b, metallic, roughness, alpha]
    """
    verts = np.asarray(vertices, float)
    faces = np.asarray(faces, int)
    face_uvs = np.asarray(face_uvs, float)
    tri = verts[faces]                                            # (F,3,3)

    N = len(coords)
    cutoff = cutoff_scale * float(np.linalg.norm(voxel_size))     # world distance
    f_mat = np.zeros((N, 6))

    for vi in range(N):
        center = (coords[vi].astype(float) + 0.5) * voxel_size + aabb[0]

        acc = np.zeros(6)
        wsum = 0.0
        nearest_uv, nearest_d = None, np.inf
        for f in range(len(faces)):
            a, b, c = tri[f]
            q, bary = closest_point_on_triangle(center, a, b, c)
            d = float(np.linalg.norm(center - q))
            uv = bary @ face_uvs[f]                               # (2,)
            if d < nearest_d:
                nearest_d, nearest_uv = d, uv
            if d <= cutoff:
                w = max(1e-6, 1.0 - d / cutoff)                   # distance weight
                acc += w * sample_material(textures, uv)
                wsum += w

        f_mat[vi] = (acc / wsum) if wsum > 0 else sample_material(textures, nearest_uv)

    return f_mat


# --------------------------------------------------------------------------- #
#  procedural textures + a UV'd cube
# --------------------------------------------------------------------------- #
def make_checker(size=128, tiles=8, c0=(0.85, 0.15, 0.15), c1=(0.95, 0.95, 0.95)):
    step = max(1, size // tiles)
    ii, jj = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    mask = ((ii // step + jj // step) % 2 == 0)[..., None]
    return np.where(mask, np.array(c0), np.array(c1)).astype(float)


def make_gradient(size=128):
    """Roughness that ramps 0 -> 1 across the U axis."""
    g = np.linspace(0.0, 1.0, size)
    return np.tile(g, (size, 1))[..., None]                       # (H,W,1)


def cube_face_uvs(V, F):
    """Planar UV per triangle: drop the face's dominant axis, map [-0.5,0.5]->[0,1]."""
    uvs = np.zeros((len(F), 3, 2))
    for f in range(len(F)):
        t = V[F[f]]
        n = np.cross(t[1] - t[0], t[2] - t[0])
        k = int(np.argmax(np.abs(n)))
        i, j = (k + 1) % 3, (k + 2) % 3
        for c in range(3):
            uvs[f, c] = [t[c][i] + 0.5, t[c][j] + 0.5]
    return uvs


# --------------------------------------------------------------------------- #
#  colored-PLY writer (per-vertex RGB)
# --------------------------------------------------------------------------- #
def write_ply(path, verts, faces, colors):
    colors = (np.clip(colors, 0, 1) * 255).astype(int)
    with open(path, "w") as fp:
        fp.write("ply\nformat ascii 1.0\n")
        fp.write(f"element vertex {len(verts)}\n")
        fp.write("property float x\nproperty float y\nproperty float z\n")
        fp.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        fp.write(f"element face {len(faces)}\n")
        fp.write("property list uchar int vertex_index\n")
        fp.write("end_header\n")
        for v, c in zip(verts, colors):
            fp.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]} {c[1]} {c[2]}\n")
        for t in faces:
            fp.write(f"3 {t[0]} {t[1]} {t[2]}\n")


# --------------------------------------------------------------------------- #
#  toy driver
# --------------------------------------------------------------------------- #
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "_toy_fdg_out")
    os.makedirs(out, exist_ok=True)

    grid = 32
    V, F = make_cube(1.0)
    face_uvs = cube_face_uvs(V, F)
    textures = {
        "base_color": make_checker(128, tiles=8),   # red/white checker
        "metallic":   0.0,                           # constant
        "roughness":  make_gradient(128),            # 0 -> 1 ramp
        "alpha":      1.0,                           # opaque
    }

    print(f"=== textured cube  (grid={grid}) ===")
    # 1. geometry pass -> which voxels are active + the grid frame
    coords, dual, flags, voxel_size, aabb = mesh_to_flexible_dual_grid(V, F, grid_size=grid)
    print(f"  active voxels        : {len(coords)}")

    # 2. material pass -> sample PBR at each active voxel center
    f_mat = textured_mesh_to_volumetric_attr(V, F, face_uvs, textures,
                                             coords, voxel_size, aabb)
    print(f"  f_mat shape          : {f_mat.shape}   (r,g,b,metallic,roughness,alpha)")
    print(f"  base color mean      : {f_mat[:, :3].mean(0).round(3)}")
    print(f"  roughness range      : [{f_mat[:,4].min():.3f}, {f_mat[:,4].max():.3f}]")
    print(f"  metallic / alpha     : {f_mat[:,3].mean():.3f} / {f_mat[:,5].mean():.3f}")

    # 3. decode geometry; verts correspond 1:1 to coords, so color by base_color
    verts, faces = flexible_dual_grid_to_mesh(coords, dual, flags)
    assert len(verts) == len(coords)                 # 1 dual vertex per active voxel
    ply = os.path.join(out, "cube_textured.ply")
    write_ply(ply, verts, faces, f_mat[:, :3])
    print(f"  wrote colored mesh   -> {ply}")
    print("\nOpen cube_textured.ply in MeshLab/Blender: you should see the")
    print("red/white checker baked onto the reconstructed cube surface.")
    print("Swap `textures` / `make_cube` for your own mesh + maps to experiment.")


if __name__ == "__main__":
    main()
