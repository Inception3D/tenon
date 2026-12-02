"""
pure_python_flexible_dual_grid.py
=================================

A readable, dependency-light (NumPy-only) port of TRELLIS.2's
**mesh <-> Flexible Dual Grid** conversion.

In the real repo the *encode* direction (mesh -> O-Voxel) lives in C++:
    o-voxel/src/convert/flexible_dual_grid.cpp
and is reached from Python only as a thin wrapper that calls the compiled
`_C.mesh_to_flexible_dual_grid_cpu(...)`. This file re-implements that C++ in
plain NumPy so you can actually read and step through it. It is NOT optimized
(pure Python loops) and is meant for learning / small toy meshes.

It covers, faithfully, the three QEF passes + the constrained solve:

  1. intersect_qef  -> triangle rasterization finds surface x grid-edge crossings,
                       accumulates the plane QEF Q = plane * plane^T, the mean
                       intersection point, and the delta edge-intersection flags.
  2. face_qef       -> triangle<->voxel-box overlap (separating-axis test) adds
                       the plane QEF to every voxel the triangle passes through.
  3. boundary_qef   -> open-boundary edges (used by exactly one triangle) are
                       DDA-traversed through the grid, adding a line QEF
                       (I - d d^T) so open surfaces snap onto their boundary.
  4. solve          -> per voxel, minimize v^T Q v with v constrained to the
                       voxel box: unconstrained 3x3 solve, else enumerate the
                       box's faces / edges / corners for the min-error feasible v.

These map to Eq. (2) in the paper:  plane term + boundary term + reg term.

Run it:  python pure_python_flexible_dual_grid.py
"""

from collections import defaultdict
import numpy as np


# --------------------------------------------------------------------------- #
#  small helpers
# --------------------------------------------------------------------------- #
def lerp(a, b, t, val_a, val_b):
    """Value between val_a (at a) and val_b (at b), sampled at t. a,b,t scalar."""
    if a == b:                       # avoid divide-by-zero (matches the C++)
        return val_a
    alpha = (t - a) / (b - a)
    return (1.0 - alpha) * val_a + alpha * val_b


def plane_qef(v0, v1, v2):
    """Face normal (1 cross product) -> plane [n, -n.v0] -> QEF Q = plane (x) plane."""
    n = np.cross(v1 - v0, v2 - v1)
    ln = np.linalg.norm(n)
    if ln < 1e-20:                   # degenerate triangle -> skip
        return None, None
    n = n / ln
    plane = np.array([n[0], n[1], n[2], -n.dot(v0)])
    Q = np.outer(plane, plane)       # 4x4, encodes squared distance to the plane
    return n, Q


class VoxelAccumulator:
    """Sparse set of active voxels + the data each one accumulates."""
    def __init__(self):
        self.index = {}              # (x,y,z) -> row in the parallel lists below
        self.coords = []             # int voxel coords
        self.Q = []                  # 4x4 accumulated QEF
        self.mean = []               # SUM of intersection points (for reg term)
        self.cnt = []                # number of intersections (for reg term)
        self.flags = []              # [bool,bool,bool] = delta edge-intersect flags

    def add_crossing(self, coord, Q, point, axis, is_owner):
        """A grid-edge <-> surface crossing touched this voxel."""
        i = self.index.get(coord)
        if i is None:
            self.index[coord] = len(self.coords)
            self.coords.append(coord)
            self.Q.append(Q.copy())
            self.mean.append(point.astype(np.float64).copy())
            self.cnt.append(1.0)
            f = [False, False, False]
            if is_owner:             # only the canonical voxel owns this edge flag
                f[axis] = True
            self.flags.append(f)
        else:
            self.Q[i] = self.Q[i] + Q
            self.mean[i] += point
            self.cnt[i] += 1.0
            if is_owner:
                self.flags[i][axis] = True

    def add_Q_if_exists(self, coord, Q):
        """face_qef / boundary_qef only add QEF to voxels already made active."""
        i = self.index.get(coord)
        if i is not None:
            self.Q[i] = self.Q[i] + Q


# --------------------------------------------------------------------------- #
#  pass 1:  intersect_qef  (the scan-line / rasterization intersection)
# --------------------------------------------------------------------------- #
def intersect_triangle(v0, v1, v2, Q, voxel_size, grid_min, grid_max, acc):
    """
    Rasterize the triangle along all 3 axis directions. For axis `ax2`, every
    filled cell corresponds to a voxel edge running along ax2; `lerp` gives the
    exact ax2 coordinate where the surface crosses that edge.
    """
    for ax2 in range(3):
        ax0 = (ax2 + 1) % 3          # the two axes we rasterize in
        ax1 = (ax2 + 2) % 3          # ax2 = the "depth" / edge direction

        # reorder each vertex to (ax0coord, ax1coord, ax2coord); sort by ax1
        t = [np.array([v[ax0], v[ax1], v[ax2]], dtype=np.float64) for v in (v0, v1, v2)]
        t.sort(key=lambda p: p[1])
        t0, t1, t2 = t

        def row(val):
            return int(np.clip(int(val / voxel_size[ax1]),
                               int(grid_min[ax1]), int(grid_max[ax1]) - 1))
        start, mid, end = row(t0[1]), row(t1[1]), row(t2[1])

        def half(row_start, row_end, a, b, c):
            # fill rows between two triangle edges  a->b  and  a->c
            for y_idx in range(row_start, row_end):
                y = (y_idx + 1) * voxel_size[ax1]          # an ax1 grid PLANE
                p3 = lerp(a[1], b[1], y, np.array([a[0], a[2]]), np.array([b[0], b[2]]))
                p4 = lerp(a[1], c[1], y, np.array([a[0], a[2]]), np.array([c[0], c[2]]))
                if p3[0] > p4[0]:
                    p3, p4 = p4, p3                         # left-to-right in ax0

                def col(val):
                    return int(np.clip(int(val / voxel_size[ax0]),
                                       int(grid_min[ax0]), int(grid_max[ax0]) - 1))
                line_start, line_end = col(p3[0]), col(p4[0])

                for x_idx in range(line_start, line_end):
                    x = (x_idx + 1) * voxel_size[ax0]      # an ax0 grid PLANE
                    # (x, y) now sits on a voxel EDGE along ax2; find the crossing
                    z = lerp(p3[0], p4[0], x, p3[1], p4[1])
                    z_idx = int(z / voxel_size[ax2])
                    if not (grid_min[ax2] <= z_idx < grid_max[ax2]):
                        continue
                    # the 4 voxels sharing this ax2-edge
                    for dx in (0, 1):
                        for dy in (0, 1):
                            coord = [0, 0, 0]
                            coord[ax0] = x_idx + dx
                            coord[ax1] = y_idx + dy
                            coord[ax2] = z_idx
                            point = [0.0, 0.0, 0.0]
                            point[ax0], point[ax1], point[ax2] = x, y, z
                            acc.add_crossing(tuple(coord), Q, np.array(point),
                                             axis=ax2, is_owner=(dx == 0 and dy == 0))

        half(start, mid, t0, t1, t2)   # bottom sub-triangle (apex = lowest ax1)
        half(mid, end, t2, t1, t0)     # top sub-triangle    (apex = highest ax1)


# --------------------------------------------------------------------------- #
#  pass 2:  face_qef  (triangle <-> voxel-box overlap, Akenine-Moller SAT)
# --------------------------------------------------------------------------- #
def face_qef(triangles, voxel_size, grid_min, grid_max, acc):
    for (v0, v1, v2) in triangles:
        n, Q = plane_qef(v0, v1, v2)
        if Q is None:
            continue
        e = [v1 - v0, v2 - v1, v0 - v2]      # the 3 edges (start at v0,v1,v2)
        vs = [v0, v1, v2]

        # triangle bounding box in voxel coordinates
        vmin = np.minimum(np.minimum(v0, v1), v2) / voxel_size
        vmax = np.maximum(np.maximum(v0, v1), v2) / voxel_size
        bb_min = np.maximum(vmin.astype(int), grid_min)
        bb_max = np.minimum(vmax.astype(int) + 1, grid_max)

        # plane-through-box test setup
        c = np.where(n > 0.0, voxel_size, 0.0)
        d1 = n.dot(c - v0)
        d2 = n.dot(voxel_size - c - v0)

        # three 2D edge-projection tests: plane (i,j), third axis k flips sign
        planes = []                          # list of (i, j, [(ne, de) x3])
        for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
            mul = -1.0 if n[k] < 0.0 else 1.0
            edges = []
            for ei in range(3):
                ne = np.array([-mul * e[ei][j], mul * e[ei][i]])
                de = (-ne.dot(np.array([vs[ei][i], vs[ei][j]]))
                      + np.maximum(ne, 0.0).dot(np.array([voxel_size[i], voxel_size[j]])))
                edges.append((ne, de))
            planes.append((i, j, edges))

        for z in range(int(bb_min[2]), int(bb_max[2])):
            for y in range(int(bb_min[1]), int(bb_max[1])):
                for x in range(int(bb_min[0]), int(bb_max[0])):
                    p = voxel_size * np.array([x, y, z], dtype=np.float64)  # box min corner
                    ndp = n.dot(p)
                    if (ndp + d1) * (ndp + d2) > 0.0:       # box doesn't straddle plane
                        continue
                    ok = True
                    for (i, j, edges) in planes:
                        p2 = np.array([p[i], p[j]])
                        for (ne, de) in edges:
                            if ne.dot(p2) + de < 0.0:
                                ok = False
                                break
                        if not ok:
                            break
                    if ok:
                        acc.add_Q_if_exists((x, y, z), Q)


# --------------------------------------------------------------------------- #
#  pass 3:  boundary_qef  (open boundary edges -> line QEF via 3D DDA)
# --------------------------------------------------------------------------- #
def boundary_edges(faces):
    """Edges used by exactly one triangle = open-surface boundary."""
    count = defaultdict(int)
    for f in faces:
        for a in range(3):
            i0, i1 = int(f[a]), int(f[(a + 1) % 3])
            count[(min(i0, i1), max(i0, i1))] += 1
    return [e for e, c in count.items() if c == 1]


def boundary_qef(vertices, bedges, voxel_size, grid_min, grid_max, boundary_weight, acc):
    for (i0, i1) in bedges:
        v0, v1 = vertices[i0], vertices[i1]
        d = v1 - v0
        length = np.linalg.norm(d)
        if length < 1e-6:
            continue
        dirn = d / length
        # line QEF:  squared distance to the infinite line through v0 with dir `dirn`
        A = np.eye(3) - np.outer(dirn, dirn)     # projection orthogonal to the line
        b = -A.dot(v0)
        cc = float(v0.dot(A).dot(v0))
        Q = np.zeros((4, 4))
        Q[:3, :3] = A
        Q[:3, 3] = b
        Q[3, :3] = b
        Q[3, 3] = cc

        # amanatides-woo 3D DDA: collect every voxel the segment passes through
        v0_voxel = np.floor(v0 / voxel_size).astype(int)
        step = np.where(dirn > 0.0, 1, -1)
        tMax = np.empty(3)
        tDelta = np.empty(3)
        for ax in range(3):
            if dirn[ax] == 0.0:
                tMax[ax] = np.inf
                tDelta[ax] = np.inf
            else:
                border = voxel_size[ax] * (v0_voxel[ax] + (1 if step[ax] > 0 else 0))
                tMax[ax] = (border - v0[ax]) / dirn[ax]
                tDelta[ax] = voxel_size[ax] / abs(dirn[ax])

        current = v0_voxel.copy()
        visited = [tuple(current.tolist())]
        while True:
            ax = int(np.argmin(tMax))
            if tMax[ax] > length:
                break
            current[ax] += step[ax]
            tMax[ax] += tDelta[ax]
            visited.append(tuple(current.tolist()))

        for coord in visited:
            if any(coord[a] < grid_min[a] or coord[a] >= grid_max[a] for a in range(3)):
                continue
            acc.add_Q_if_exists(coord, boundary_weight * Q)


# --------------------------------------------------------------------------- #
#  pass 4:  solve each voxel's QEF for its dual vertex (constrained to the box)
# --------------------------------------------------------------------------- #
def _err(Q, xyz):
    p = np.array([xyz[0], xyz[1], xyz[2], 1.0])
    return float(p.dot(Q).dot(p))


def _solve_constrained(Q, lo, hi):
    """Minimize p^T Q p over the voxel box by enumerating faces/edges/corners."""
    best, best_v = np.inf, None

    # 1-constraint: fix one axis to a face of the box, solve the 2x2 for the rest
    for fixed in range(3):
        a1, a2 = (fixed + 1) % 3, (fixed + 2) % 3
        A2 = np.array([[Q[a1, a1], Q[a1, a2]],
                       [Q[a2, a1], Q[a2, a2]]])
        B2 = np.array([[Q[a1, fixed], Q[a1, 3]],
                       [Q[a2, fixed], Q[a2, 3]]])
        for bound in (lo[fixed], hi[fixed]):
            try:
                x = np.linalg.solve(A2, -B2.dot(np.array([bound, 1.0])))
            except np.linalg.LinAlgError:
                continue
            if lo[a1] <= x[0] <= hi[a1] and lo[a2] <= x[1] <= hi[a2]:
                xyz = [0.0, 0.0, 0.0]
                xyz[fixed], xyz[a1], xyz[a2] = bound, x[0], x[1]
                e = _err(Q, xyz)
                if e < best:
                    best, best_v = e, np.array(xyz)

    # 2-constraint: fix two axes to box edges, solve 1D along the free axis
    for free in range(3):
        a1, a2 = (free + 1) % 3, (free + 2) % 3
        a = Q[free, free]
        if abs(a) < 1e-20:
            continue
        bb = np.array([Q[free, a1], Q[free, a2], Q[free, 3]])
        for c1 in (lo[a1], hi[a1]):
            for c2 in (lo[a2], hi[a2]):
                x = -bb.dot(np.array([c1, c2, 1.0])) / a
                if lo[free] <= x <= hi[free]:
                    xyz = [0.0, 0.0, 0.0]
                    xyz[free], xyz[a1], xyz[a2] = x, c1, c2
                    e = _err(Q, xyz)
                    if e < best:
                        best, best_v = e, np.array(xyz)

    # 3-constraint: the 8 corners of the box
    for cx in (lo[0], hi[0]):
        for cy in (lo[1], hi[1]):
            for cz in (lo[2], hi[2]):
                e = _err(Q, [cx, cy, cz])
                if e < best:
                    best, best_v = e, np.array([cx, cy, cz])

    return best_v if best_v is not None else 0.5 * (lo + hi)


def solve_dual_vertices(acc, voxel_size, reg_weight):
    n = len(acc.coords)
    dual = np.zeros((n, 3))
    for i in range(n):
        coord = np.array(acc.coords[i], dtype=np.float64)
        Q = acc.Q[i].copy()
        lo = coord * voxel_size
        hi = (coord + 1.0) * voxel_size

        if reg_weight > 0.0:                          # reg term: pull toward mean point
            p = acc.mean[i] / acc.cnt[i]
            Qreg = np.zeros((4, 4))
            Qreg[:3, :3] = np.eye(3)
            Qreg[:3, 3] = -p
            Qreg[3, :3] = -p
            Qreg[3, 3] = p.dot(p)
            Q += reg_weight * acc.cnt[i] * Qreg

        A = Q[:3, :3]
        b = -Q[:3, 3]
        try:
            v = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            v = np.linalg.lstsq(A, b, rcond=None)[0]

        eps = 1e-9
        inside = np.all(v >= lo - eps) and np.all(v <= hi + eps)
        dual[i] = v if inside else _solve_constrained(Q, lo, hi)
    return dual


# --------------------------------------------------------------------------- #
#  top-level encode:  mesh -> Flexible Dual Grid
# --------------------------------------------------------------------------- #
def mesh_to_flexible_dual_grid(vertices, faces, grid_size=32, aabb=None,
                               face_weight=1.0, boundary_weight=1.0,
                               regularization_weight=0.1, verbose=False):
    """
    Returns:
        coords       (N,3) int   active voxel coordinates
        dual_world   (N,3) float dual vertex positions in WORLD space
        flags        (N,3) bool  delta edge-intersection flags (x,y,z edges)
        voxel_size   (3,)  float
        aabb         (2,3) float
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    grid_size = np.array([grid_size] * 3 if np.isscalar(grid_size) else grid_size, dtype=int)

    if aabb is None:                              # pad by half a voxel on each side
        mn, mx = vertices.min(0), vertices.max(0) # lower left vertex and upper right vertex
        extent = mx - mn
        scale = max(float(extent.max()), 1e-6)
        extent = np.maximum(extent, 1e-2 * scale)  # guard flat axes (zero extent)
        center = 0.5 * (mn + mx)
        pad = extent / np.maximum(grid_size - 1, 1)
        half = 0.5 * extent + 0.5 * pad
        aabb = np.stack([center - half, center + half])
    else:
        aabb = np.asarray(aabb, dtype=np.float64)

    voxel_size = (aabb[1] - aabb[0]) / grid_size
    grid_min = np.zeros(3, dtype=int)
    grid_max = grid_size.copy()

    V = vertices - aabb[0][None]                  # shift mesh to grid origin
    tri = V[faces]                                # (F,3,3)
    triangles = [(t[0], t[1], t[2]) for t in tri]

    acc = VoxelAccumulator()

    # pass 1: crossings
    for (v0, v1, v2) in triangles:
        _, Q = plane_qef(v0, v1, v2) #basically comptutes symmetric matrix that finds out the squared distance of any point to that triangle
        if Q is None:
            continue
        intersect_triangle(v0, v1, v2, Q, voxel_size, grid_min, grid_max, acc)
    if verbose:
        print(f"  [1] intersect_qef  -> {len(acc.coords)} active voxels")

    # pass 2: face overlap (note: the C++ uses face_weight only as an on/off toggle)
    if face_weight > 0.0:
        face_qef(triangles, voxel_size, grid_min, grid_max, acc)
        if verbose:
            print(f"  [2] face_qef       -> QEF added to overlapped voxels")

    # pass 3: open-boundary edges
    if boundary_weight > 0.0:
        bedges = boundary_edges(faces)
        boundary_qef(V, bedges, voxel_size, grid_min, grid_max, boundary_weight, acc)
        if verbose:
            print(f"  [3] boundary_qef   -> {len(bedges)} boundary edges")

    # pass 4: solve
    dual_shifted = solve_dual_vertices(acc, voxel_size, regularization_weight)
    if verbose:
        print(f"  [4] solve          -> {len(dual_shifted)} dual vertices")

    coords = np.array(acc.coords, dtype=int) if acc.coords else np.zeros((0, 3), int)
    flags = np.array(acc.flags, dtype=bool) if acc.flags else np.zeros((0, 3), bool)
    dual_world = dual_shifted + aabb[0][None]     # back to world space
    return coords, dual_world, flags, voxel_size, aabb


# --------------------------------------------------------------------------- #
#  decode:  Flexible Dual Grid -> mesh  (this direction IS pure Python in the
#           real repo too: o_voxel/convert/flexible_dual_grid.py)
# --------------------------------------------------------------------------- #
_EDGE_NEIGHBOR_OFFSET = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],   # x-axis edge -> 4 quad voxels
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],   # y-axis
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],   # z-axis
]


def _angle(u, w):
    nu, nw = np.linalg.norm(u), np.linalg.norm(w)
    if nu < 1e-12 or nw < 1e-12:
        return np.pi
    return np.arccos(np.clip(u.dot(w) / (nu * nw), -1.0, 1.0))


def flexible_dual_grid_to_mesh(coords, dual_world, flags):
    """Connect dual vertices across active edges into quads, split into triangles."""
    index = {tuple(c): i for i, c in enumerate(coords)}
    verts = dual_world
    tris = []
    for i, c in enumerate(coords): #looping over each voxel containing a dual vertex
        for axis in range(3): #looping over each edge
            if not flags[i][axis]:
                continue
            quad, ok = [], True
            for off in _EDGE_NEIGHBOR_OFFSET[axis]:
                key = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
                j = index.get(key)
                if j is None:
                    ok = False
                    break
                quad.append(j)
            if not ok:
                continue
            a, b, cc, d = (verts[k] for k in quad) #are the 4 dual vertices that share the edge <axis>
            # choose the diagonal that makes the two triangles most coplanar
            ac = _angle(np.cross(b - a, cc - a), np.cross(cc - a, d - a))
            bd = _angle(np.cross(b - a, d - a), np.cross(cc - b, d - b))
            if ac <= bd:
                tris.append([quad[0], quad[1], quad[2]])
                tris.append([quad[0], quad[2], quad[3]])
            else:
                tris.append([quad[0], quad[1], quad[3]])
                tris.append([quad[1], quad[2], quad[3]])
    return verts, (np.array(tris, dtype=int) if tris else np.zeros((0, 3), int))


# --------------------------------------------------------------------------- #
#  tiny I/O + toy shapes
# --------------------------------------------------------------------------- #
def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in faces:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def make_cube(size=1.0):
    s = size / 2.0
    V = np.array([[-s, -s, -s], [+s, -s, -s], [+s, +s, -s], [-s, +s, -s],
                  [-s, -s, +s], [+s, -s, +s], [+s, +s, +s], [-s, +s, +s]], float)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                  [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                  [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]], int)  # closed, watertight
    return V, F


def make_open_sheet(size=1.0):
    s = size / 2.0                                   # a single square: OPEN surface
    V = np.array([[-s, 0, -s], [+s, 0, -s], [+s, 0, +s], [-s, 0, +s]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]], int)        # all 4 outer edges are boundary
    th = 0.3                                          # tilt so it isn't perfectly flat
    R = np.array([[1, 0, 0],
                  [0, np.cos(th), -np.sin(th)],
                  [0, np.sin(th), np.cos(th)]])
    return V @ R.T, F


def make_open_tube(radius=0.5, height=1.0, n=24):
    # a cylinder side-wall with NO caps: two open boundary loops (top & bottom)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    top = np.stack([radius * np.cos(ang), np.full(n, height / 2), radius * np.sin(ang)], 1)
    bot = np.stack([radius * np.cos(ang), np.full(n, -height / 2), radius * np.sin(ang)], 1)
    V = np.concatenate([bot, top], 0)
    F = []
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, n + j])
        F.append([i, n + j, n + i])
    return V, np.array(F, int)


# --------------------------------------------------------------------------- #
#  toy driver
# --------------------------------------------------------------------------- #
def _run_one(name, V, F, grid_size, out_obj):
    print(f"\n=== {name}  (verts={len(V)}, faces={len(F)}, grid={grid_size}) ===")
    coords, dual, flags, voxel_size, aabb = mesh_to_flexible_dual_grid(
        V, F, grid_size=grid_size, verbose=True)
    n_bnd = len(boundary_edges(np.asarray(F)))
    print(f"  active voxels        : {len(coords)}")
    print(f"  edges crossed (x/y/z): {flags[:,0].sum()} / {flags[:,1].sum()} / {flags[:,2].sum()}")
    print(f"  open boundary edges  : {n_bnd}")
    if len(dual):
        print(f"  dual vertex bbox     : min={dual.min(0).round(3)}  max={dual.max(0).round(3)}")

    rv, rf = flexible_dual_grid_to_mesh(coords, dual, flags)
    print(f"  reconstructed mesh   : {len(rv)} verts, {len(rf)} faces")
    write_obj(out_obj, rv, rf)
    print(f"  wrote reconstruction -> {out_obj}")


def main():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "_toy_fdg_out")
    os.makedirs(out, exist_ok=True)

    Vc, Fc = make_cube(1.0)
    _run_one("closed cube", Vc, Fc, grid_size=16, out_obj=os.path.join(out, "cube.obj"))

    Vs, Fs = make_open_sheet(1.0)
    _run_one("open sheet (single square)", Vs, Fs, grid_size=16,
             out_obj=os.path.join(out, "sheet.obj"))

    Vt, Ft = make_open_tube(0.5, 1.0, n=24)
    _run_one("open tube (no caps)", Vt, Ft, grid_size=24,
             out_obj=os.path.join(out, "tube.obj"))

    print("\nDone. Open the .obj files in any mesh viewer (meshlab, blender, etc.).")
    print("Tip: tweak grid_size / regularization_weight / boundary_weight and re-run.")


if __name__ == "__main__":
    main()
