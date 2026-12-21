#!/usr/bin/env python3
"""Stage 2B (Proxy-to-PCD Track): Convert clean metric proxy meshes into exact TENON
training-distribution single-view partial point clouds via GPU nvdiffrast depth rasterization.

Why this exists:
  TENON partial-PCD checkpoints (ss_flow_pointcloud + shape_flow_pointcloud) are trained on clean
  single-view first-surface synthetic CAD partial point clouds (8,192 points in [-0.5, 0.5]^3,
  +Z up, 0 mm noise, canonical front facing -Y / glTF +Z). Raw multi-frame real scans often
  have 1-2 cm depth jitter, clutter bleed, and missing faces that degrade point-cloud flow models.
  Authoring clean metric proxy meshes and rasterizing them through
  this script bridges the sim-to-real distribution gap with ZERO retraining.

Inputs (choose one):
  1) --proxy-dir <dir>   : directory containing <name>.obj or <name>_proxy.obj in metric +Z-up room coords
  2) --blend-file <file> : Blender scene.blend (with SCENE_ROOT) + --spec proxy_spec.json describing
                           object mesh prefixes/collections to export into <work_dir>/proxy_meshes/

Optional --spec proxy_spec.json format:
  {
    "room_yaw_deg": 30.3,
    "z_floor": 0.355,
    "z_ceil": 2.870,
    "transforms_json": "/path/to/transforms.json",
    "images_dir": "/path/to/images",
    "objects": [
      {
        "name": "nightstand_west",
        "category": "nightstand",
        "articulated": true,
        "mesh_prefixes": ["Nightstand_W", "NS_West"],
        "front_dir": [0.0, 1.0, 0.0],
        "support_z": 0.355,
        "camera_az_offset_deg": 28.0,
        "camera_pitch_deg": 24.0
      }
    ]
  }
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import clean_offline_env, ensure_dir, load_runtime_config, pick_best_gpu, rot_z


def _maybe_reexec():
    if os.environ.get("REAL2SIM_REEXEC") == "1":
        return
    cfg_arg = None
    for i, a in enumerate(sys.argv):
        if a == "--config" and i + 1 < len(sys.argv):
            cfg_arg = sys.argv[i + 1]
    cfg = load_runtime_config(cfg_arg)
    target = cfg["environments"]["tenon_python"]
    if Path(sys.executable).resolve() != Path(target).resolve() and Path(target).is_file():
        env = clean_offline_env({"REAL2SIM_REEXEC": "1"})
        gpu = pick_best_gpu()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        os.execve(target, [target, *sys.argv], env)


_maybe_reexec()

import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr
from PIL import Image, ImageDraw


def export_proxies_from_blend(blend_path: Path, spec: dict, out_dir: Path, cfg: dict) -> dict[str, Path]:
    """Export per-object merged proxy OBJs in SCENE_ROOT room-aligned metric +Z-up coordinates."""
    ensure_dir(out_dir)
    bl_bin = cfg["environments"]["blender_bin"]
    payload = {
        "out_dir": str(out_dir.resolve()),
        "objects": spec.get("objects", []),
    }
    payload_p = out_dir / "_export_payload.json"
    payload_p.write_text(json.dumps(payload, indent=2))

    bl_code = r"""
import bpy, bmesh, json, os, sys
from mathutils import Matrix

payload = json.loads(open(sys.argv[-1]).read())
out_dir = payload["out_dir"]
deps = bpy.context.evaluated_depsgraph_get()

root = bpy.data.objects.get("SCENE_ROOT")
inv_root = root.matrix_world.inverted() if root is not None else Matrix.Identity(4)

results = {}
for item in payload["objects"]:
    name = item["name"]
    prefixes = tuple(item.get("mesh_prefixes", []))
    cols = set(item.get("collections", []))
    matched = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or len(obj.data.polygons) == 0:
            continue
        obj_cols = {c.name for c in obj.users_collection}
        if (prefixes and obj.name.startswith(prefixes)) or (cols and (obj_cols & cols)):
            matched.append(obj)
    if not matched:
        print(f"[export:WARN] {name}: no meshes matched prefixes={prefixes} collections={sorted(cols)}", flush=True)
        continue

    bm_all = bmesh.new()
    for obj in matched:
        eo = obj.evaluated_get(deps)
        me = eo.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.transform(inv_root @ eo.matrix_world)
        vmap = {}
        for v in bm.verts:
            vmap[v.index] = bm_all.verts.new(v.co)
        for f in bm.faces:
            try:
                bm_all.faces.new([vmap[v.index] for v in f.verts])
            except ValueError:
                pass
        bm.free()
        eo.to_mesh_clear()

    bm_all.verts.ensure_lookup_table()
    bm_all.verts.index_update()
    out_obj = os.path.join(out_dir, f"{name}_proxy.obj")
    with open(out_obj, "w") as fh:
        for v in bm_all.verts:
            fh.write(f"v {v.co.x:.6f} {v.co.y:.6f} {v.co.z:.6f}\n")
        for f in bm_all.faces:
            idx = [v.index + 1 for v in f.verts]
            fh.write(f"f {idx[0]} {idx[1]} {idx[2]}\n")
    bm_all.free()
    results[name] = out_obj
    print(f"[export] {name:20s}: {len(matched):2d} Blender meshes -> {out_obj}", flush=True)

with open(os.path.join(out_dir, "_export_results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
"""
    subprocess.run(
        [bl_bin, "-b", "--python-exit-code", "1", str(blend_path), "--python-expr", bl_code, "--", str(payload_p)],
        check=True,
    )
    res = json.loads((out_dir / "_export_results.json").read_text())
    return {k: Path(v) for k, v in res.items()}


def look_at_opengl(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """OpenGL-style world-to-camera matrix matching TENON data_toolkit/build_partial_pcd_cond.py."""
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = true_up
    view[2, :3] = -forward
    view[:3, 3] = -view[:3, :3] @ cam_pos
    return view


def perspective_opengl(fov_deg: float, aspect: float = 1.0, near: float = 0.05, far: float = 20.0) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2.0 * far * near) / (near - far)
    proj[3, 2] = -1.0
    return proj


def rasterize_single_view_partial_pcd(
    glctx,
    verts_norm: np.ndarray,
    faces: np.ndarray,
    cam_yaw_deg: float,
    cam_pitch_deg: float = 24.0,
    radius: float = 2.532,
    fov_deg: float = 40.0,
    res: int = 512,
    n_points: int = 8192,
    seed: int = 42,
) -> np.ndarray:
    """Exact single-view first-surface nvdiffrast partial PCD in [-0.5, 0.5]^3 (+Z up, 0 mm noise)."""
    az = math.radians(cam_yaw_deg)
    el = math.radians(cam_pitch_deg)
    cam_pos = np.array(
        [radius * math.cos(el) * math.cos(az), radius * math.cos(el) * math.sin(az), radius * math.sin(el)],
        dtype=np.float32,
    )
    view = look_at_opengl(cam_pos, np.zeros(3, dtype=np.float32))
    proj = perspective_opengl(fov_deg, aspect=1.0, near=0.05, far=20.0)
    mvp = proj @ view

    v_t = torch.from_numpy(verts_norm.astype(np.float32)).cuda()
    v_h = torch.cat([v_t, torch.ones((v_t.shape[0], 1), device="cuda", dtype=torch.float32)], dim=-1)
    mvp_t = torch.from_numpy(mvp).cuda()
    v_clip = (v_h @ mvp_t.T).unsqueeze(0).contiguous()
    f_t = torch.from_numpy(faces.astype(np.int32)).cuda().contiguous()

    rast, _ = dr.rasterize(glctx, v_clip, f_t, resolution=[res, res])
    xyz_img, _ = dr.interpolate(v_t.unsqueeze(0).contiguous(), rast, f_t)
    mask = rast[0, :, :, 3] > 0
    pts = xyz_img[0][mask].detach().cpu().numpy().astype(np.float32)
    if len(pts) < 64:
        raise RuntimeError(f"Rasterization returned only {len(pts)} visible points (check camera/mesh)")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), size=n_points, replace=(len(pts) < n_points))
    return pts[idx]


def extract_best_rgb_crop(
    bmin_room: np.ndarray,
    bmax_room: np.ndarray,
    transforms_json: Path,
    images_dir: Path,
    room_yaw_deg: float,
    out_png: Path,
) -> Path | None:
    """Project metric room bbox into posed real RGB frames and crop the best unclipped view."""
    if not transforms_json.is_file() or not images_dir.is_dir():
        return None
    tf = json.loads(transforms_json.read_text())
    frames = tf.get("frames", [])
    if not frames:
        return None

    R_room = rot_z(math.radians(room_yaw_deg))
    corners = np.array(
        [[x, y, z] for x in (bmin_room[0], bmax_room[0]) for y in (bmin_room[1], bmax_room[1]) for z in (bmin_room[2], bmax_room[2])],
        dtype=np.float64,
    )
    corners_w = corners @ R_room.T
    center_w = corners_w.mean(axis=0)

    best_score = -1.0
    best_crop = None
    for fr in frames:
        fp = fr.get("file_path", "")
        cand = images_dir / Path(fp).name
        if not cand.is_file():
            cand = transforms_json.parent / fp
        if not cand.is_file():
            continue
        c2w = np.asarray(fr["transform_matrix"], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        W = float(fr.get("w", tf.get("w", 1752)))
        H = float(fr.get("h", tf.get("h", 1168)))
        fl_x = float(fr.get("fl_x", tf.get("fl_x", W * 0.6)))
        fl_y = float(fr.get("fl_y", tf.get("fl_y", fl_x)))
        cx = float(fr.get("cx", tf.get("cx", W * 0.5)))
        cy = float(fr.get("cy", tf.get("cy", H * 0.5)))

        pts_cam = (corners_w @ w2c[:3, :3].T) + w2c[:3, 3]
        # OpenGL camera looks along -Z
        z_depth = -pts_cam[:, 2]
        if np.any(z_depth <= 0.25):
            continue
        u = fl_x * (pts_cam[:, 0] / z_depth) + cx
        v = H - (fl_y * (pts_cam[:, 1] / z_depth) + cy)
        u0, u1 = float(u.min()), float(u.max())
        v0, v1 = float(v.min()), float(v.max())
        bw, bh = u1 - u0, v1 - v0
        if bw < 60 or bh < 60:
            continue
        # Penalize heavily clipped boxes
        clip_w = max(0.0, min(W, u1) - max(0.0, u0))
        clip_h = max(0.0, min(H, v1) - max(0.0, v0))
        vis_frac = (clip_w * clip_h) / max(bw * bh, 1.0)
        if vis_frac < 0.72:
            continue
        dist = float(np.linalg.norm(c2w[:3, 3] - center_w))
        area_frac = (clip_w * clip_h) / (W * H)
        score = vis_frac * min(area_frac, 0.45) / max(dist, 0.5)
        if score > best_score:
            best_score = score
            pad = 0.12 * max(bw, bh)
            best_crop = (cand, max(0, int(u0 - pad)), max(0, int(v0 - pad)), min(int(W), int(u1 + pad)), min(int(H), int(v1 + pad)))

    if best_crop is None:
        return None
    img_p, x0, y0, x1, y1 = best_crop
    im = Image.open(img_p).convert("RGB").crop((x0, y0, x1, y1))
    im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    im.save(out_png)
    return out_png


def render_partial_qa_grid(items: list[tuple[str, np.ndarray]], out_jpg: Path):
    """Quick orthographic 3-view scatter preview of all rasterized partial clouds in [-0.5, 0.5]^3."""
    if not items:
        return
    cols = min(3, len(items))
    rows = math.ceil(len(items) / cols)
    tw, th = 420, 340
    canvas = Image.new("RGB", (cols * tw, rows * th), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    for idx, (name, pts) in enumerate(items):
        r, c = divmod(idx, cols)
        ox, oy = c * tw, r * th
        draw.rectangle([ox + 4, oy + 4, ox + tw - 4, oy + th - 4], fill=(32, 37, 48), outline=(65, 76, 96))
        draw.text((ox + 14, oy + 10), f"{name} ({len(pts)} pts)", fill=(240, 245, 255))
        # Isometric projection
        ang = math.radians(38.0)
        el = math.radians(24.0)
        xr = pts[:, 0] * math.cos(ang) - pts[:, 1] * math.sin(ang)
        yr = pts[:, 0] * math.sin(ang) + pts[:, 1] * math.cos(ang)
        px = xr
        py = pts[:, 2] * math.cos(el) - yr * math.sin(el)
        z_order = np.argsort(yr)
        scale = min(tw, th) * 0.62
        cx, cy = ox + tw * 0.5, oy + th * 0.55
        for pi in z_order[::2]:
            u = int(cx + px[pi] * scale)
            v = int(cy - py[pi] * scale)
            if ox + 6 <= u < ox + tw - 6 and oy + 28 <= v < oy + th - 6:
                shade = int(max(95, min(255, 175 + 110 * pts[pi, 2])))
                canvas.putpixel((u, v), (80, shade, 255))
    canvas.save(out_jpg, quality=92)


def main():
    ap = argparse.ArgumentParser(description="Stage 2B: Rasterize clean metric proxy meshes into TENON partial PCDs.")
    ap.add_argument("--work-dir", required=True, help="Output real2sim workspace directory")
    ap.add_argument("--proxy-dir", default=None, help="Directory of metric +Z-up proxy .obj files")
    ap.add_argument("--blend-file", default=None, help="Blender scene.blend to export proxy meshes from")
    ap.add_argument("--spec", default=None, help="Optional proxy_spec.json with object metadata & front_dir")
    ap.add_argument("--canonicalize-front", action="store_true",
                    help="Rotate each proxy around +Z before rasterizing so its front_dir faces TENON canonical -Y (+Z_yup), and record init_yaw_deg in transform.json for Stage 4.")
    ap.add_argument("--n-points", type=int, default=8192)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--fov-deg", type=float, default=40.0)
    ap.add_argument("--radius", type=float, default=2.532)
    ap.add_argument("--default-pitch-deg", type=float, default=24.0)
    ap.add_argument("--default-az-offset-deg", type=float, default=28.0)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    work = ensure_dir(Path(args.work_dir).resolve())
    spec = json.loads(Path(args.spec).read_text()) if args.spec else {}

    proxy_map: dict[str, Path] = {}
    if args.blend_file:
        if not spec.get("objects"):
            raise ValueError("--blend-file requires --spec proxy_spec.json listing object mesh_prefixes/collections")
        proxy_map = export_proxies_from_blend(Path(args.blend_file).resolve(), spec, work / "proxy_meshes", cfg)
    elif args.proxy_dir:
        pdir = Path(args.proxy_dir).resolve()
        for p in sorted(pdir.glob("*.obj")):
            nm = p.stem[:-6] if p.stem.endswith("_proxy") else p.stem
            proxy_map[nm] = p
    else:
        raise ValueError("Provide either --proxy-dir or --blend-file")

    spec_by_name = {o["name"]: o for o in spec.get("objects", [])}
    ordered_names = [o["name"] for o in spec.get("objects", []) if o["name"] in proxy_map]
    for nm in sorted(proxy_map):
        if nm not in ordered_names:
            ordered_names.append(nm)

    room_yaw_deg = float(spec.get("room_yaw_deg", 0.0))
    z_floor = float(spec.get("z_floor", 0.0))
    z_ceil = float(spec.get("z_ceil", z_floor + 2.5))
    tf_json = Path(spec["transforms_json"]) if spec.get("transforms_json") else None
    img_dir = Path(spec["images_dir"]) if spec.get("images_dir") else None

    scene_meta = {
        "mode": "proxy-pcd",
        "work_dir": str(work),
        "source_blend": str(Path(args.blend_file).resolve()) if args.blend_file else None,
        "source_proxy_dir": str(Path(args.proxy_dir).resolve()) if args.proxy_dir else None,
        "room_yaw_deg": room_yaw_deg,
        "z_floor": z_floor,
        "z_ceil": z_ceil,
        "input_to_zup_matrix": np.eye(3).tolist(),
        "metric_scale_calibrated": True,
        "transforms_json": str(tf_json) if tf_json else None,
        "images_dir": str(img_dir) if img_dir else None,
    }
    (work / "scene_meta.json").write_text(json.dumps(scene_meta, indent=2) + "\n")

    glctx = dr.RasterizeCudaContext()
    manifest_objs = []
    qa_items = []

    for i, name in enumerate(ordered_names):
        meta = spec_by_name.get(name, {})
        mesh = trimesh.load(proxy_map[name], force="mesh", process=False)
        verts_w = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int32)

        bmin = verts_w.min(axis=0)
        bmax = verts_w.max(axis=0)
        center = 0.5 * (bmin + bmax)
        extent = float((bmax - bmin).max())
        norm_scale = 0.999999 / max(extent, 1e-6)  # maps max dim into [-0.5, 0.5]

        # Front direction in room XY plane (defaults to canonical -Y)
        front_dir = np.asarray(meta.get("front_dir", [0.0, -1.0, 0.0]), dtype=np.float64)
        front_yaw_deg = math.degrees(math.atan2(front_dir[1], front_dir[0]))  # -90 deg for -Y, +90 deg for +Y

        # Optional canonicalization: rotate object so front_dir -> -Y (-90 deg) before TENON
        init_yaw_deg = 0.0
        verts_centered = verts_w - center
        if args.canonicalize_front and "front_dir" in meta:
            # Angle to rotate -Y -> front_dir is (front_yaw_deg - (-90)) = front_yaw_deg + 90
            init_yaw_deg = ((front_yaw_deg + 90.0 + 180.0) % 360.0) - 180.0
            R_to_canon = rot_z(math.radians(-init_yaw_deg))
            verts_canon = verts_centered @ R_to_canon.T
            cam_yaw_deg = -90.0 + float(meta.get("camera_az_offset_deg", args.default_az_offset_deg))
        else:
            verts_canon = verts_centered
            cam_yaw_deg = front_yaw_deg + float(meta.get("camera_az_offset_deg", args.default_az_offset_deg))

        verts_norm = verts_canon * norm_scale
        pts_norm = rasterize_single_view_partial_pcd(
            glctx,
            verts_norm=verts_norm,
            faces=faces,
            cam_yaw_deg=cam_yaw_deg,
            cam_pitch_deg=float(meta.get("camera_pitch_deg", args.default_pitch_deg)),
            radius=args.radius,
            fov_deg=args.fov_deg,
            res=args.res,
            n_points=args.n_points,
            seed=42 + i,
        )

        # Map exact rasterized points back into metric room Z-up coordinates
        R_to_world = rot_z(math.radians(init_yaw_deg))
        pts_world = ((pts_norm.astype(np.float64) / norm_scale) @ R_to_world.T) + center

        odir = ensure_dir(work / "objects" / name)
        p_trellis = odir / "partial_trellis_zup.npz"
        p_world = odir / "partial_world_zup.npz"
        np.savez_compressed(p_trellis, points_xyz=pts_norm.astype(np.float32))
        np.savez_compressed(p_world, points_xyz=pts_world.astype(np.float32))

        rgb_crop = None
        if tf_json and img_dir:
            rgb_crop = extract_best_rgb_crop(bmin, bmax, tf_json, img_dir, room_yaw_deg, odir / "best_rgb_crop.png")

        tr_json = odir / "transform.json"
        tr_payload = {
            "name": name,
            "source_proxy": str(proxy_map[name].resolve()),
            "amodal_center": center.tolist(),
            "norm_scale": norm_scale,
            "extent_m": extent,
            "support_z": float(meta.get("support_z", bmin[2])),
            "init_yaw_deg": float(init_yaw_deg),
            "camera_yaw_deg": float(cam_yaw_deg),
            "camera_pitch_deg": float(meta.get("camera_pitch_deg", args.default_pitch_deg)),
            "n_points": int(len(pts_norm)),
            "bbox_room_min": bmin.tolist(),
            "bbox_room_max": bmax.tolist(),
        }
        tr_json.write_text(json.dumps(tr_payload, indent=2) + "\n")

        manifest_objs.append(
            {
                "name": name,
                "category": meta.get("category", name),
                "articulated": bool(meta.get("articulated", False)),
                "dir": str(odir),
                "partial_npz": str(p_trellis),
                "partial_world_npz": str(p_world),
                "transform_json": str(tr_json),
                "rgb_crop": str(rgb_crop) if rgb_crop else None,
            }
        )
        qa_items.append((name, pts_norm))
        print(
            f"[proxy2pc] {name:20s}: extent={extent:.3f}m | init_yaw={init_yaw_deg:+6.1f}deg | "
            f"cam_az={cam_yaw_deg:+6.1f}deg | pts={len(pts_norm)} | rgb={'YES' if rgb_crop else 'NO'}",
            flush=True,
        )

    (work / "manifest.json").write_text(json.dumps({"work_dir": str(work), "objects": manifest_objs}, indent=2) + "\n")
    render_partial_qa_grid(qa_items, work / "objects_partial_qa.jpg")
    print(f"[proxy2pc] Wrote manifest ({len(manifest_objs)} objects) + objects_partial_qa.jpg -> {work}")


if __name__ == "__main__":
    main()
