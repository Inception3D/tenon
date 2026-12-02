"""
viser_view_toy.py
=================

Interactive 3D viewer for the pure-Python Flexible Dual Grid toy.
Shows, for a chosen shape:

  * the ORIGINAL mesh          (grey wireframe)          -> the input
  * the ACTIVE VOXELS          (blue wireframe boxes)    -> the sparse grid cells
  * the DUAL VERTICES          (red points)              -> one solved vertex per voxel
  * the RECONSTRUCTED mesh     (cyan solid)              -> O-Voxel decoded back to a mesh

GUI: pick the shape, change grid resolution, toggle each layer.

Run:   python viser_view_toy.py
Then open the printed URL (default http://localhost:8080) in a browser.
(If you're on a remote box: ssh -L 8080:localhost:8080 user@host, then open locally.)
"""

import os
import time
import numpy as np
import viser

from pure_python_flexible_dual_grid import (
    mesh_to_flexible_dual_grid,
    flexible_dual_grid_to_mesh,
    make_cube,
    make_open_sheet,
    make_open_tube,
)

SHAPES = {
    "cube": lambda: make_cube(1.0),
    "open sheet": lambda: make_open_sheet(1.0),
    "open tube": lambda: make_open_tube(0.5, 1.0, n=24),
}


def voxel_box_segments(coords, voxel_size, aabb):
    """(N,3) voxel coords -> (N*12, 2, 3) line segments outlining each voxel box."""
    coords = np.asarray(coords, dtype=np.float64)
    if len(coords) == 0:
        return np.zeros((0, 2, 3), np.float32)
    origin = np.asarray(aabb[0], dtype=np.float64)
    corner = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                       [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    # world corners of every voxel: origin + (coord + corner) * voxel_size
    corners = origin[None, None, :] + (coords[:, None, :] + corner[None, :, :]) * voxel_size[None, None, :]
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0],
                      [4, 5], [5, 6], [6, 7], [7, 4],
                      [0, 4], [1, 5], [2, 6], [3, 7]])
    A = corners[:, edges[:, 0], :]                     # (N,12,3)
    B = corners[:, edges[:, 1], :]
    return np.stack([A, B], axis=2).reshape(-1, 2, 3).astype(np.float32)


def crossed_edge_segments(coords, flags, voxel_size, aabb):
    """The specific min-corner edges marked crossed by delta -> (M,2,3) segments."""
    coords = np.asarray(coords, dtype=np.float64)
    flags = np.asarray(flags, dtype=bool)
    if len(coords) == 0:
        return np.zeros((0, 2, 3), np.float32)
    origin = np.asarray(aabb[0], dtype=np.float64)
    mins = origin[None, :] + coords * voxel_size[None, :]      # each voxel's min corner (world)
    segs = []
    for a in range(3):                                          # x, y, z edges
        sel = flags[:, a]
        if not sel.any():
            continue
        step = np.zeros(3); step[a] = 1.0
        start = mins[sel]
        end = start + step[None, :] * voxel_size[None, :]
        segs.append(np.stack([start, end], axis=1))            # (K,2,3)
    if not segs:
        return np.zeros((0, 2, 3), np.float32)
    return np.concatenate(segs, 0).astype(np.float32)


def main():
    server = viser.ViserServer(port=int(os.environ.get("PORT", 5003)))
    server.scene.set_up_direction("+y")

    # ---- GUI controls ----
    shape_dd = server.gui.add_dropdown("shape", tuple(SHAPES.keys()), initial_value="cube")
    grid_sl = server.gui.add_slider("grid_size", min=8, max=48, step=4, initial_value=16)
    cb_mesh = server.gui.add_checkbox("original mesh (wire)", True)
    cb_vox = server.gui.add_checkbox("active voxels", True)
    cb_edges = server.gui.add_checkbox("crossed edges (δ)", True)
    cb_dual = server.gui.add_checkbox("dual vertices", True)
    cb_recon = server.gui.add_checkbox("reconstructed mesh", False)

    handles = {}

    def apply_vis():
        if not handles:
            return
        handles["original"].visible = cb_mesh.value
        handles["voxels"].visible = cb_vox.value
        handles["edges"].visible = cb_edges.value
        handles["dual"].visible = cb_dual.value
        handles["recon"].visible = cb_recon.value

    def rebuild():
        V, F = SHAPES[shape_dd.value]()
        grid = int(grid_sl.value)
        coords, dual, flags, voxel_size, aabb = mesh_to_flexible_dual_grid(V, F, grid_size=grid)
        rv, rf = flexible_dual_grid_to_mesh(coords, dual, flags)

        # original input mesh (grey wireframe)
        handles["original"] = server.scene.add_mesh_simple(
            "/original", np.asarray(V, np.float32), np.asarray(F, np.int32),
            color=(160, 160, 160), wireframe=True, opacity=1.0)

        # active voxel boxes (blue wireframe)
        handles["voxels"] = server.scene.add_line_segments(
            "/voxels", voxel_box_segments(coords, voxel_size, aabb),
            colors=(80, 120, 255), line_width=1.0)

        # crossed edges (the surface pierces these) — bright yellow, thick
        handles["edges"] = server.scene.add_line_segments(
            "/crossed_edges", crossed_edge_segments(coords, flags, voxel_size, aabb),
            colors=(255, 220, 40), line_width=4.0)

        # dual vertices (red points)
        psize = float(np.min(voxel_size)) * 0.4
        handles["dual"] = server.scene.add_point_cloud(
            "/dual", np.asarray(dual, np.float32), colors=(255, 70, 70), point_size=psize)

        # reconstructed mesh (cyan solid)
        handles["recon"] = server.scene.add_mesh_simple(
            "/recon", np.asarray(rv, np.float32), np.asarray(rf, np.int32),
            color=(90, 200, 255), opacity=1.0)

        xyz = flags.sum(0).astype(int).tolist() if len(flags) else [0, 0, 0]
        print(f"[{shape_dd.value}] grid={grid}  voxels={len(coords)}  "
              f"recon={len(rv)}v/{len(rf)}f  edge_crossings(x/y/z)={xyz}")
        apply_vis()

    shape_dd.on_update(lambda _: rebuild())
    grid_sl.on_update(lambda _: rebuild())
    for cb in (cb_mesh, cb_vox, cb_edges, cb_dual, cb_recon):
        cb.on_update(lambda _: apply_vis())

    rebuild()

    if os.environ.get("SMOKE"):
        print("SMOKE ok"); return

    print("\nViser is running. Open the URL above in a browser.")
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
