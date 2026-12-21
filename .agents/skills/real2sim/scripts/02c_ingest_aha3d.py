#!/usr/bin/env python3
"""Stage 2C (AHA-3D Bridge): Ingest an AHA-3D (e.g. GPT-Astra 6.3) reconstructed Blender scene
into a real2sim workspace ready for Stage 3 TENON 3D parts generation.

What this automates:
  1. Resolves the final textured or geometry scene.blend from --aha3d-run (or explicit --blend).
  2. Extracts selected articulatable furniture roots into clean metric +Z-up proxy_meshes/<name>.obj,
     capturing their AHA-3D dominant Principled BSDF materials into aha3d_materials.json.
  3. Preserves AHA-3D's entire textured room shell, windows, fitted Cycles lighting, color management,
     and non-target static props in <work_dir>/aha3d_shell.blend (removing only the replaced roots).
  4. Extracts oriented static wall collision boxes from AHA-3D's wall_* roots into room_walls.json
     and pre-populates _compile_state.json so Stage 5 automatically uses --base-blend and walls.
  5. Writes proxy_spec.json and runs 02b_rasterize_proxy_pcds.py --canonicalize-front to generate
     exact TENON training-distribution partial clouds (8,192 pts, 0 mm noise) + manifest.json.

Usage:
  # 1) Inspect roots in an AHA-3D run:
  python3 02c_ingest_aha3d.py --aha3d-run /path/to/aha3d/runs/my_room --list-roots

  # 2) Bridge selected furniture roots into real2sim (auto-select or explicit --targets-json):
  python3 02c_ingest_aha3d.py --aha3d-run /path/to/aha3d/runs/my_room \\
      --work-dir /path/to/real2sim_runs/my_room_aha63 --auto-targets
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import clean_offline_env, ensure_dir, load_runtime_config, pick_best_gpu

SHELL_HEADS = {
    "wall", "walls", "floor", "ceiling", "room", "baseboard", "baseboards",
    "window", "windows", "door", "doors", "opening", "balcony", "exterior",
    "trim", "molding", "skirting", "pillar", "column", "beam",
}
ARTICULATED_HEADS = {
    "wardrobe", "closet", "cabinet", "nightstand", "dresser", "chest", "drawer",
    "vanity", "desk", "fridge", "refrigerator", "oven", "microwave", "dishwasher",
    "washer", "dryer", "bin", "trash", "pedestal", "filing", "cupboard", "sideboard",
    "credenza", "locker", "bookcase", "shelving", "chair", "monitor",
}
PROP_HEADS = {
    "bag", "cloth", "clothes", "tote", "box", "case", "lamp", "light", "mirror",
    "rug", "carpet", "pillow", "duvet", "blanket", "mattress", "art", "frame",
    "painting", "poster", "switch", "outlet", "plant", "vase", "bottle", "cup",
    "mug", "book", "instrument", "pet", "stand", "hanger", "curtain", "blind",
}


def resolve_aha3d_blend(aha3d_run: Path | None, blend_arg: Path | None) -> tuple[Path, Path | None]:
    if blend_arg:
        p = blend_arg.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Blend file not found: {p}")
        return p, aha3d_run.expanduser().resolve() if aha3d_run else None
    if not aha3d_run:
        raise ValueError("Provide either --aha3d-run or --blend")
    run_dir = aha3d_run.expanduser().resolve()
    # 1. Final appearance result (agent_direct or full)
    mat_res = run_dir / "appearance" / "materials_result.json"
    if mat_res.is_file():
        d = json.loads(mat_res.read_text())
        sp = Path(d.get("scene", ""))
        if sp.is_file():
            return sp, run_dir
    # 2. Direct appearance authored.blend
    auth = run_dir / "appearance" / "author" / "authored.blend"
    if auth.is_file():
        return auth, run_dir
    # 3. Geometry final published scene.blend
    finals = sorted((run_dir / "geometry" / "final").glob("*/scene.blend"), key=lambda p: p.stat().st_mtime, reverse=True)
    if finals:
        return finals[0], run_dir
    # 4. Minimum mode scene.blend (supports minimum_result.json, minimum/work/scene.blend, minimum/scene.blend)
    min_res = run_dir / "minimum" / "minimum_result.json"
    if min_res.is_file():
        d = json.loads(min_res.read_text())
        sp = Path(d.get("scene", ""))
        if sp.is_file():
            return sp, run_dir
    for min_b in (run_dir / "minimum" / "work" / "scene.blend", run_dir / "minimum" / "scene.blend"):
        if min_b.is_file():
            return min_b, run_dir
    raise FileNotFoundError(f"Could not find final scene.blend inside AHA-3D run dir: {run_dir}")


def classify_root(name: str, bbox_size: list[float]) -> str:
    lo = name.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", lo) if t]
    head = tokens[0] if tokens else lo
    # Reject location-qualified props like wardrobe_top_bag, wardrobe_top_gray, floor_stand, ceiling_light
    if len(tokens) >= 2 and (tokens[-1] in PROP_HEADS or "top" in tokens[1:]):
        return "small_prop"
    if head == "floor" and len(tokens) >= 2 and tokens[1] in ("stand", "lamp", "mat", "rug"):
        return "small_prop"
    if head in SHELL_HEADS or lo.startswith(("room_baseboard", "room_shell")):
        return "shell"
    if head in PROP_HEADS:
        return "small_prop"
    if head in ARTICULATED_HEADS:
        # Must be real furniture-scale (not tiny 15cm prop or flat rug)
        if bbox_size[2] >= 0.25:
            return "articulated_furniture"
        return "small_prop"
    if max(bbox_size) >= 0.55 and bbox_size[2] >= 0.25:
        return "static_furniture"
    return "small_prop"


def inspect_blend_roots(blend_path: Path, cfg: dict) -> dict:
    bl_bin = cfg["environments"]["blender_bin"]
    code = r"""
import bpy, json, mathutils, sys
out_p = sys.argv[-1]
def desc(o):
    res = [o]
    for c in o.children:
        res.extend(desc(c))
    return res

def dominant_mat(objs):
    best_area, best_rgba, best_rough = -1.0, [0.78, 0.78, 0.76, 1.0], 0.45
    for o in objs:
        if o.type != "MESH" or not o.data.materials:
            continue
        area = sum(p.area for p in o.data.polygons)
        for mat in o.data.materials:
            if not mat or not mat.use_nodes:
                continue
            for n in mat.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    col = list(n.inputs["Base Color"].default_value)[:4]
                    rgh = float(n.inputs["Roughness"].default_value)
                    if area > best_area:
                        best_area, best_rgba, best_rough = area, col, rgh
                    break
    return [round(float(x), 4) for x in best_rgba], round(float(best_rough), 3)

roots = [o for o in bpy.data.objects if o.parent is None]
info = []
floor_pts = []
for r in sorted(roots, key=lambda x: x.name):
    ms = [o for o in desc(r) if o.type == "MESH" and not o.hide_render and len(o.data.polygons) > 0]
    if not ms:
        continue
    pts = [o.matrix_world @ mathutils.Vector(c) for o in ms for c in o.bound_box]
    mn = [min(p[i] for p in pts) for i in range(3)]
    mx = [max(p[i] for p in pts) for i in range(3)]
    sz = [mx[i] - mn[i] for i in range(3)]
    rgba, rough = dominant_mat(ms)
    if r.name.lower() in ("floor", "room_floor", "floor_main"):
        floor_pts.append((mn, mx))
    # Compute 2D OBB short-axis (normal of long face) for accurate room-facing front_dir even in yawed rooms
    import numpy as np
    vxy = []
    for o in ms:
        mw = o.matrix_world
        for v in o.data.vertices:
            p = mw @ v.co
            vxy.append([p.x, p.y])
    front_axis = [0.0, -1.0]
    if len(vxy) >= 4:
        arr = np.asarray(vxy, dtype=np.float64)
        xc = arr - arr.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov(xc.T))
        # Short horizontal axis = normal of front/back face (for rectangular cabinets/desks/wardrobes)
        v_short = evecs[:, int(np.argmin(evals))]
        front_axis = [round(float(v_short[0]), 5), round(float(v_short[1]), 5)]
    info.append({
        "name": r.name,
        "type": r.type,
        "n_meshes": len(ms),
        "bbox_min": [round(x, 4) for x in mn],
        "bbox_max": [round(x, 4) for x in mx],
        "size": [round(x, 4) for x in sz],
        "obb_short_axis": front_axis,
        "rgba": rgba,
        "roughness": rough,
    })

room_center = [0.0, 0.0, 0.0]
z_floor, z_ceil = 0.0, 2.5
if floor_pts:
    room_center = [
        0.5 * (min(a[0][0] for a in floor_pts) + max(a[1][0] for a in floor_pts)),
        0.5 * (min(a[0][1] for a in floor_pts) + max(a[1][1] for a in floor_pts)),
        max(a[1][2] for a in floor_pts),
    ]
    z_floor = room_center[2]
for item in info:
    if item["name"].lower() in ("ceiling", "room_ceiling"):
        z_ceil = item["bbox_min"][2]

with open(out_p, "w") as f:
    json.dump({"roots": info, "room_center": room_center, "z_floor": z_floor, "z_ceil": z_ceil}, f, indent=2)
"""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="aha3d_inspect_") as td:
        sp = Path(td) / "inspect.py"
        op = Path(td) / "roots.json"
        sp.write_text(code)
        env = clean_offline_env()
        subprocess.run(
            [bl_bin, "-b", str(blend_path), "--python-exit-code", "1", "--python", str(sp), "--", str(op)],
            env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return json.loads(op.read_text())


def guess_front_dir(bbox_min: list[float], bbox_max: list[float], room_center: list[float], obb_short_axis: list[float] | None = None) -> list[float]:
    cx = 0.5 * (bbox_min[0] + bbox_max[0])
    cy = 0.5 * (bbox_min[1] + bbox_max[1])
    dx = room_center[0] - cx
    dy = room_center[1] - cy
    n = (dx * dx + dy * dy) ** 0.5
    if n < 1e-4:
        return [0.0, -1.0, 0.0]
    to_ctr = [dx / n, dy / n]
    if obb_short_axis is not None:
        ax, ay = float(obb_short_axis[0]), float(obb_short_axis[1])
        an = (ax * ax + ay * ay) ** 0.5
        if an > 1e-4:
            ax /= an; ay /= an
            # Pick sign of OBB short axis pointing into room center (if clearly non-orthogonal)
            dot = ax * to_ctr[0] + ay * to_ctr[1]
            if abs(dot) >= 0.45:
                s = 1.0 if dot >= 0.0 else -1.0
                return [round(s * ax, 4), round(s * ay, 4), 0.0]
    return [round(to_ctr[0], 4), round(to_ctr[1], 4), 0.0]


def export_bridge_assets(blend_path: Path, targets: list[dict], wall_roots: list[str], work: Path, cfg: dict) -> dict:
    """Single headless Blender pass: export proxy OBJs, extract oriented wall boxes, save aha3d_shell.blend."""
    bl_bin = cfg["environments"]["blender_bin"]
    proxy_dir = ensure_dir(work / "proxy_meshes")
    shell_blend = work / "aha3d_shell.blend"
    walls_json = work / "room_walls.json"
    mats_json = work / "aha3d_materials.json"

    payload = {
        "targets": targets,
        "wall_roots": wall_roots,
        "proxy_dir": str(proxy_dir.resolve()),
        "shell_blend": str(shell_blend.resolve()),
        "walls_json": str(walls_json.resolve()),
        "mats_json": str(mats_json.resolve()),
    }
    payload_p = work / "_aha3d_bridge_payload.json"
    payload_p.write_text(json.dumps(payload, indent=2))

    bl_code = r"""
import bpy, bmesh, json, math, os, sys
from mathutils import Matrix, Vector
import numpy as np

payload = json.loads(open(sys.argv[-1]).read())
deps = bpy.context.evaluated_depsgraph_get()

def desc(o):
    res = [o]
    for c in o.children:
        res.extend(desc(c))
    return res

def dominant_mat(objs):
    best_area, best_rgba, best_rough = -1.0, [0.78, 0.78, 0.76, 1.0], 0.45
    for o in objs:
        if o.type != "MESH" or not o.data.materials:
            continue
        area = sum(p.area for p in o.data.polygons)
        for mat in o.data.materials:
            if not mat or not mat.use_nodes:
                continue
            for n in mat.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    col = list(n.inputs["Base Color"].default_value)[:4]
                    rgh = float(n.inputs["Roughness"].default_value)
                    if area > best_area:
                        best_area, best_rgba, best_rough = area, col, rgh
                    break
    return [round(float(x), 4) for x in best_rgba], round(float(best_rough), 3)

def oriented_box_2d(pts_xyz):
    # Minimum-area 2D OBB in XY for angled/polyline AHA-3D walls, exact Z bounds
    pts = np.asarray(pts_xyz, dtype=np.float64)
    zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
    xy = pts[:, :2]
    # PCA principal direction in XY (wall long axis)
    ctr = xy.mean(axis=0)
    xc = xy - ctr
    cov = np.cov(xc.T) if len(xy) > 2 else np.eye(2)
    evals, evecs = np.linalg.eigh(cov)
    v_long = evecs[:, int(np.argmax(evals))]
    yaw = math.atan2(float(v_long[1]), float(v_long[0]))
    c, s = math.cos(-yaw), math.sin(-yaw)
    R = np.array([[c, -s], [s, c]])
    rot = xy @ R.T
    lo, hi = rot.min(axis=0), rot.max(axis=0)
    mid_rot = 0.5 * (lo + hi)
    half = np.maximum(0.5 * (hi - lo), 0.015)
    c2, s2 = math.cos(yaw), math.sin(yaw)
    mid_xy = np.array([c2 * mid_rot[0] - s2 * mid_rot[1], s2 * mid_rot[0] + c2 * mid_rot[1]])
    pos = [round(float(mid_xy[0]), 4), round(float(mid_xy[1]), 4), round(0.5 * (zmin + zmax), 4)]
    size = [round(float(half[0]), 4), round(float(half[1]), 4), round(max(0.5 * (zmax - zmin), 0.02), 4)]
    quat = [round(math.cos(0.5 * yaw), 6), 0.0, 0.0, round(math.sin(0.5 * yaw), 6)]
    return pos, size, quat

# 1. Extract per-mesh thin wall boxes for MuJoCo (handles multi-segment / L-shaped AHA-3D wall roots cleanly!)
walls = []
for wname in payload["wall_roots"]:
    robj = bpy.data.objects.get(wname)
    if robj is None:
        continue
    ms = [o for o in desc(robj) if o.type == "MESH" and not o.hide_render and len(o.data.polygons) > 0]
    if not ms:
        continue
    rgba, _ = dominant_mat(ms)
    rgba[3] = 0.42
    for mi, o in enumerate(ms):
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        mw = eo.matrix_world
        pts = [[(mw @ v.co).x, (mw @ v.co).y, (mw @ v.co).z] for v in me.vertices]
        eo.to_mesh_clear()
        if len(pts) < 4:
            continue
        pos, size, quat = oriented_box_2d(pts)
        # Skip non-planar/L-shaped merged slabs (half-thickness > 0.35 m) that would swallow interior room space
        if min(size[0], size[1]) > 0.35:
            continue
        sub_name = wname if len(ms) == 1 else f"{wname}_{mi}"
        walls.append({"name": sub_name, "pos": pos, "size": size, "quat": quat, "rgba": rgba})

with open(payload["walls_json"], "w") as f:
    json.dump({"walls": walls}, f, indent=2)

# 2. Export target proxy OBJs and record AHA-3D materials
mats_out = {}
to_delete = []
for item in payload["targets"]:
    name = item["name"]
    root_names = item["roots"]
    matched_objs = []
    for rn in root_names:
        robj = bpy.data.objects.get(rn)
        if robj is None:
            print(f"[aha3d:WARN] root '{rn}' not found for target '{name}'", flush=True)
            continue
        all_d = desc(robj)
        to_delete.extend(all_d)
        matched_objs.extend([o for o in all_d if o.type == "MESH" and not o.hide_render and len(o.data.polygons) > 0])
    if not matched_objs:
        raise RuntimeError(f"No meshes exported for target '{name}' (roots={root_names})")

    rgba, rough = dominant_mat(matched_objs)
    mats_out[name] = {"rgba": rgba, "roughness": rough, "aha3d_roots": root_names}

    bm_all = bmesh.new()
    for o in matched_objs:
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.transform(eo.matrix_world)
        me_tmp = bpy.data.meshes.new("_tmp_aha")
        bm.to_mesh(me_tmp)
        bm.free()
        bm_all.from_mesh(me_tmp)
        bpy.data.meshes.remove(me_tmp)
        eo.to_mesh_clear()

    out_obj = os.path.join(payload["proxy_dir"], f"{name}.obj")
    with open(out_obj, "w") as f:
        f.write(f"# AHA-3D exported metric proxy {name} (+Z up)\n")
        for v in bm_all.verts:
            f.write(f"v {v.co.x:.6f} {v.co.y:.6f} {v.co.z:.6f}\n")
        bm_all.verts.index_update()
        for face in bm_all.faces:
            idx = [v.index + 1 for v in face.verts]
            f.write("f " + " ".join(str(i) for i in idx) + "\n")
    print(f"[aha3d:proxy] {name:22s} <- {root_names} | {len(bm_all.verts):,} verts, {len(bm_all.faces):,} faces", flush=True)
    bm_all.free()

with open(payload["mats_json"], "w") as f:
    json.dump(mats_out, f, indent=2)

# 3. Delete replaced target roots and save packed aha3d_shell.blend
seen_ids = set()
for o in to_delete:
    if o.name in bpy.data.objects and id(o) not in seen_ids:
        seen_ids.add(id(o))
        bpy.data.objects.remove(o, do_unlink=True)

bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=payload["shell_blend"])
print(f"[aha3d:shell] Saved {payload['shell_blend']} ({len(bpy.data.objects)} remaining shell/prop objects, {len(walls)} MuJoCo wall boxes)", flush=True)
"""
    bl_script = work / "_aha3d_bridge_tmp.py"
    bl_script.write_text(bl_code)
    env = clean_offline_env()
    subprocess.run(
        [bl_bin, "-b", str(blend_path), "--python-exit-code", "1", "--python", str(bl_script), "--", str(payload_p)],
        env=env, check=True,
    )
    return {
        "proxy_dir": proxy_dir,
        "shell_blend": shell_blend,
        "walls_json": walls_json,
        "mats_json": mats_json,
    }


def render_isolated_ref_crops(blend_path: Path, targets: list[dict], work: Path, cfg: dict) -> None:
    """Render clutter-free front-3/4 AgX studio RGBA reference crops of each AHA-3D textured root
    for downstream Stage 3 image-to-parts & PBR texturing (--texture)."""
    bl_bin = cfg["environments"]["blender_bin"]
    gpu = pick_best_gpu()
    payload = {"work": str(work.resolve()), "targets": targets}
    payload_p = work / "_aha3d_refcrops_payload.json"
    payload_p.write_text(json.dumps(payload, indent=2))

    code = r"""
import bpy, json, os, sys
from mathutils import Vector

payload = json.loads(open(sys.argv[-1]).read())
work = payload["work"]
manifest_p = os.path.join(work, "manifest.json")
manifest = json.loads(open(manifest_p).read())
m_by_name = {o["name"]: o for o in manifest["objects"]}

def desc(o):
    out = [o]
    for c in o.children:
        out.extend(desc(c))
    return out

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "CUDA"
prefs.get_devices()
for d in prefs.devices:
    d.use = True
scene.cycles.samples = 24
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = -0.35
scene.view_settings.use_white_balance = False

w = bpy.data.worlds.new("StudioTexRef")
w.use_nodes = True
bg = w.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.95, 0.96, 0.98, 1.0)
    bg.inputs["Strength"].default_value = 0.42
scene.world = w

for o in bpy.data.objects:
    o.hide_render = True
    o.hide_viewport = True

cam_d = bpy.data.cameras.new("RefCam"); cam_d.lens = 50.0
cam_o = bpy.data.objects.new("RefCam", cam_d); scene.collection.objects.link(cam_o); scene.camera = cam_o
ld1 = bpy.data.lights.new("Key", type="AREA"); lo1 = bpy.data.objects.new("Key", ld1); scene.collection.objects.link(lo1)
ld2 = bpy.data.lights.new("Fill", type="AREA"); lo2 = bpy.data.objects.new("Fill", ld2); scene.collection.objects.link(lo2)

for it in payload["targets"]:
    name = it["name"]
    fdir = Vector(it["front_dir"]).normalized()
    right = Vector((-fdir.y, fdir.x, 0.0)).normalized()
    up = Vector((0.0, 0.0, 1.0))

    objs = []
    for rn in it["roots"]:
        r = bpy.data.objects.get(rn)
        if r:
            objs.extend(desc(r))
    meshes = [o for o in objs if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        continue
    for o in meshes:
        o.hide_render = False
        o.hide_viewport = False

    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    ctr = 0.5 * (bmin + bmax)
    rad = max((bmax - bmin).length * 0.5, 0.1)

    vdir = (fdir * 0.84 + right * 0.44 + up * 0.30).normalized()
    cam_pos = ctr + vdir * (rad * 3.15)
    cam_o.location = cam_pos
    cam_o.rotation_euler = (ctr - cam_pos).to_track_quat("-Z", "Y").to_euler()

    ld1.energy = 120.0 * (rad ** 2); ld1.size = 1.6 * rad
    ld2.energy = 45.0 * (rad ** 2);  ld2.size = 2.0 * rad
    lo1.location = ctr + (fdir * 0.55 + right * 0.65 + up * 0.85).normalized() * (rad * 3.8)
    lo1.rotation_euler = (ctr - lo1.location).to_track_quat("-Z", "Y").to_euler()
    lo2.location = ctr + (fdir * 0.45 - right * 0.75 + up * 0.35).normalized() * (rad * 3.8)
    lo2.rotation_euler = (ctr - lo2.location).to_track_quat("-Z", "Y").to_euler()
    lo1.hide_render = False
    lo2.hide_render = False

    out_png = os.path.join(work, "objects", name, "best_rgb_crop.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
    if name in m_by_name:
        m_by_name[name]["rgb_crop"] = out_png
        m_by_name[name]["best_rgb_crop"] = out_png
    print(f"[aha3d:refcrop] {name} -> {out_png}", flush=True)

    for o in meshes:
        o.hide_render = True
        o.hide_viewport = True

with open(manifest_p, "w") as f:
    json.dump(manifest, f, indent=2)
"""
    sp = work / "_aha3d_refcrops_tmp.py"
    sp.write_text(code)
    env = clean_offline_env({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu} if gpu else None)
    subprocess.run(
        [bl_bin, "-b", str(blend_path), "--python-exit-code", "1", "--python", str(sp), "--", str(payload_p)],
        env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"[aha3d] Rendered {len(targets)} studio RGBA reference crops -> best_rgb_crop.png (ready for --texture)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aha3d-run", type=Path, default=None, help="AHA-3D run directory (auto-resolves final scene.blend)")
    ap.add_argument("--blend", type=Path, default=None, help="Explicit AHA-3D scene.blend path")
    ap.add_argument("--list-roots", action="store_true", help="List top-level roots in AHA-3D blend and exit")
    ap.add_argument("--work-dir", type=Path, default=None, help="Output real2sim workspace directory")
    ap.add_argument("--targets-json", type=Path, default=None, help="JSON listing target furniture objects & AHA-3D roots")
    ap.add_argument("--auto-targets", action="store_true", help="Automatically select all roots classified as articulated_furniture")
    ap.add_argument("--skip-rasterize", action="store_true", help="Only export proxies + shell; do not run 02b_rasterize_proxy_pcds.py")
    ap.add_argument("--skip-ref-crops", action="store_true", help="Skip rendering isolated studio best_rgb_crop.png for Stage 3 / --texture")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    blend_path, run_dir = resolve_aha3d_blend(args.aha3d_run, args.blend)
    print(f"[aha3d] Resolved blend: {blend_path}")
    inspected = inspect_blend_roots(blend_path, cfg)
    roots = inspected["roots"]
    room_center = inspected["room_center"]
    z_floor = float(inspected["z_floor"])
    z_ceil = float(inspected["z_ceil"])

    for r in roots:
        r["kind"] = classify_root(r["name"], r["size"])

    if args.list_roots:
        print(f"Room center={room_center}, z_floor={z_floor:.4f}, z_ceil={z_ceil:.4f} ({len(roots)} mesh roots):")
        for r in roots:
            mn, mx, sz = r["bbox_min"], r["bbox_max"], r["size"]
            fdir = guess_front_dir(mn, mx, room_center, r.get("obb_short_axis"))
            print(
                f"  [{r['kind']:21s}] {r['name']:26s} | meshes={r['n_meshes']:2d} | "
                f"size=({sz[0]:.2f},{sz[1]:.2f},{sz[2]:.2f}) | z=[{mn[2]:+.2f},{mx[2]:+.2f}] | front~{fdir}"
            )
        return

    if not args.work_dir:
        raise ValueError("--work-dir is required unless --list-roots is set")
    work = ensure_dir(args.work_dir.expanduser().resolve())
    root_map = {r["name"]: r for r in roots}

    if args.targets_json:
        tcfg = json.loads(args.targets_json.read_text())
        targets = tcfg["objects"]
    elif args.auto_targets:
        targets = []
        for r in roots:
            if r["kind"] == "articulated_furniture":
                targets.append({
                    "name": r["name"],
                    "roots": [r["name"]],
                    "category": r["name"],
                    "articulated": True,
                })
    else:
        raise ValueError("Provide either --targets-json or --auto-targets")

    # Fill missing front_dir & support_z from AHA-3D root geometry
    for item in targets:
        rnames = item.get("roots") or [item["name"]]
        item["roots"] = rnames
        mns = [root_map[rn]["bbox_min"] for rn in rnames if rn in root_map]
        mxs = [root_map[rn]["bbox_max"] for rn in rnames if rn in root_map]
        if mns and mxs:
            bmin = [min(p[i] for p in mns) for i in range(3)]
            bmax = [max(p[i] for p in mxs) for i in range(3)]
            if "front_dir" not in item:
                ax = root_map[rnames[0]].get("obb_short_axis") if (len(rnames) == 1 and rnames[0] in root_map) else None
                item["front_dir"] = guess_front_dir(bmin, bmax, room_center, ax)
            if "support_z" not in item:
                item["support_z"] = round(bmin[2], 4)

    wall_roots = [r["name"] for r in roots if r["name"].lower().startswith("wall")]
    out = export_bridge_assets(blend_path, targets, wall_roots, work, cfg)

    # Locate optional AHA-3D source frames & cameras for downstream walkthrough / texturing
    aha_cameras = None
    aha_frames = None
    if run_dir:
        for cand in [run_dir / "source_frames"]:
            if cand.is_dir():
                aha_frames = str(cand)
        run_json = run_dir / "run.json"
        if run_json.is_file():
            rj = json.loads(run_json.read_text())
            cam_rel = (rj.get("input") or {}).get("cameras")
            if cam_rel:
                cp = Path(cam_rel)
                if not cp.is_absolute():
                    cp = (run_dir.parent.parent / cp).resolve()
                if cp.is_file():
                    aha_cameras = str(cp)

    # Build proxy_spec.json for 02b_rasterize_proxy_pcds.py
    proxy_spec = {
        "source_aha3d_blend": str(blend_path),
        "source_aha3d_run": str(run_dir) if run_dir else None,
        "aha3d_cameras_json": aha_cameras,
        "aha3d_source_frames": aha_frames,
        "room_yaw_deg": 0.0,
        "z_floor": round(z_floor, 4),
        "z_ceil": round(z_ceil, 4),
        "objects": [
            {
                "name": it["name"],
                "category": it.get("category", it["name"]),
                "articulated": bool(it.get("articulated", True)),
                "front_dir": it["front_dir"],
                "support_z": float(it.get("support_z", z_floor)),
                "camera_az_offset_deg": float(it.get("camera_az_offset_deg", 28.0)),
                "camera_pitch_deg": float(it.get("camera_pitch_deg", 24.0)),
            }
            for it in targets
        ],
    }
    spec_p = work / "proxy_spec.json"
    spec_p.write_text(json.dumps(proxy_spec, indent=2))

    # Pre-populate _compile_state.json so Stage 5 automatically preserves AHA-3D shell + walls!
    (work / "_compile_state.json").write_text(json.dumps({
        "room_shell_json": str(out["walls_json"].resolve()),
        "room_shell_py": None,
        "base_blend": str(out["shell_blend"].resolve()),
    }, indent=2))

    if not args.skip_rasterize:
        script_2b = Path(__file__).resolve().parent / "02b_rasterize_proxy_pcds.py"
        cmd = [
            sys.executable, str(script_2b),
            "--proxy-dir", str(out["proxy_dir"]),
            "--spec", str(spec_p),
            "--canonicalize-front",
            "--work-dir", str(work),
        ]
        if args.config is not None:
            cmd.extend(["--config", str(args.config)])
        print(f"[aha3d] Launching Stage 2B proxy-to-PCD rasterization -> {work}", flush=True)
        subprocess.run(cmd, check=True)
        # Preserve AHA-3D source metadata in scene_meta.json
        meta_p = work / "scene_meta.json"
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            meta["source_aha3d_blend"] = str(blend_path)
            meta["source_aha3d_run"] = str(run_dir) if run_dir else None
            meta["aha3d_cameras_json"] = aha_cameras
            meta["aha3d_source_frames"] = aha_frames
            meta["aha3d_shell_blend"] = str(out["shell_blend"].resolve())
            meta_p.write_text(json.dumps(meta, indent=2))
        if not args.skip_ref_crops:
            render_isolated_ref_crops(blend_path, targets, work, cfg)

    print(f"[aha3d] Bridge complete -> {work} (ready for Stage 3: 03b_tenon_img2parts.py or 03_tenon_pc2parts.py)")


if __name__ == "__main__":
    main()
