#!/usr/bin/env python3
"""Stage 1B (Image-Only AHA-3D Scene Bridge): Ingest a completed AHA-3D scene (.blend + calibrated frames)
into a real2sim workspace ready directly for Stage 2 TENON Image-to-3D-Parts (`02_tenon_img2parts.py`).

What this automates (100% image-only — zero point-cloud generation models):
  1. Resolves the final `scene.blend` from `--aha3d-run` (or explicit `--blend`) and locates `observations.json`
     + `source_frames/` when available.
  2. Preserves AHA-3D's textured room shell, floor, ceiling, fitted Cycles lighting, calibrated camera trajectory,
     and non-target static props in `<work_dir>/aha3d_shell.blend` (removing only the replaced target roots).
  3. Extracts oriented static wall collision boxes from AHA-3D's `wall*` roots into `<work_dir>/room_walls.json`
     and pre-populates `_compile_state.json` so Stage 4 (`04_compile_sim.py`) automatically compiles full-room
     MuJoCo `scene_room.xml` and textured `scene_real2sim.blend`.
  4. Extracts a clean `best_rgb_crop.png` per selected object for Stage 2 (`--crop-source studio|photo|auto`):
       - `studio` (default): renders a clean isolated transparent-RGBA 3/4 studio view of the AHA-3D object in
         Blender (zero background clutter or cabinet/island occlusion).
       - `photo`: projects target vertices through AHA-3D's exact calibrated Blender Camera across all
         `observations.json` frames with BVH ray-occlusion checks, picking the clearest unoccluded real photo crop.
       - `auto`: uses real photo crop when cleanly visible (`vis >= 0.55`, bbox >= 80 px), falling back
         automatically to studio RGBA render for occluded/clipped objects.
  5. Exports each target's metric `+Z`-up proxy mesh (`proxy_meshes/<name>.obj`) and uniform surface samples
     (`objects/<name>/proxy_surface.npz`, 8,192 pts) strictly as the metric pose/scale/yaw target for Stage 3
     alignment and Stage 5 registration QA.

Usage:
  # 1) Inspect object roots inside an AHA-3D run:
  python3 01b_ingest_aha3d.py --aha3d-run ./aha-3d/runs/my_room --list-roots

  # 2) Bridge selected roots into real2sim (auto furniture, all foreground, or explicit --targets-json):
  python3 01b_ingest_aha3d.py --aha3d-run ./aha-3d/runs/my_room \
      --work-dir outputs/real2sim_my_room --auto-targets
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from _common import clean_runtime_env, ensure_dir, load_runtime_config, maybe_reexec_python, parse_config_arg, pick_best_gpu, validate_safe_name


def _maybe_reexec():
    cfg = load_runtime_config(parse_config_arg())
    maybe_reexec_python(cfg["environments"]["sim_python"], "_REAL2SIM_IN_SIM_ENV")


_maybe_reexec()

import numpy as np
import trimesh
from PIL import Image, ImageDraw

WALL_TOKENS = {
    "wall", "walls", "partition", "backdrop", "railing", "fence", "facade",
    "curtainwall", "wainscot", "wainscoting", "parapet", "backsplash", "soffit",
}
FLOOR_TOKENS = {
    "floor", "floors", "ground", "tarmac", "pavement", "road", "sidewalk",
    "slab", "terrain", "turf", "lawn", "driveway", "walkway", "asphalt",
    "concrete", "runway", "decking", "flooring",
}
FLOOR_EXCLUDE_TOKENS = {
    "raceway", "cable", "wire", "cord", "trim", "baseboard", "baseboards",
    "stand", "lamp", "mat", "rug", "pillow", "cushion", "plant", "railing",
    "chair", "table", "grill", "umbrella", "sofa", "pot", "planter", "drain",
    "vent", "grate", "sign", "marker", "decal", "tape", "strip", "skirt",
    "skirting", "molding", "cabinet", "shelf", "rack", "bin",
}
WALL_MOUNT_EXCLUDE_TOKENS = {
    "clock", "art", "painting", "poster", "frame", "mirror", "lamp", "light",
    "sconce", "shelf", "cabinet", "cupboard", "hook", "outlet", "switch",
    "sign", "board", "whiteboard", "blackboard", "chalkboard", "tv", "screen",
    "monitor", "speaker", "ac", "thermostat", "decor", "sticker", "banner",
    "calendar", "map", "chart", "rack", "hanger", "dispenser",
}
SHELL_TOKENS = {
    "ceiling", "ceilings", "room", "baseboard", "baseboards", "window", "windows",
    "doorway", "opening", "balcony", "exterior", "trim", "molding", "skirting",
    "pillar", "column", "beam", "sky", "horizon", "mountain", "mountains",
    "landscape", "environment", "arch", "archway", "stair", "stairs", "staircase",
    "roof", "eave", "corridor", "hallway", "tile", "tiles", "countertop", "countertops",
}
ARTICULATED_HEADS = {
    "wardrobe", "closet", "cabinet", "nightstand", "dresser", "chest", "drawer",
    "vanity", "desk", "fridge", "refrigerator", "oven", "microwave", "dishwasher",
    "washer", "dryer", "bin", "trash", "pedestal", "filing", "cupboard", "sideboard",
    "credenza", "locker", "bookcase", "shelving", "chair", "monitor", "laptop",
}
PROP_HEADS = {
    "bag", "cloth", "clothes", "tote", "box", "case", "lamp", "light", "mirror",
    "rug", "carpet", "pillow", "duvet", "blanket", "mattress", "art", "frame",
    "painting", "poster", "switch", "outlet", "plant", "vase", "bottle", "cup",
    "mug", "book", "instrument", "pet", "stand", "hanger", "curtain", "blind",
}


def _name_tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def is_floor_root(name: str, bbox_size: list[float]) -> bool:
    tokens = set(_name_tokens(name))
    if not tokens or (tokens & FLOOR_EXCLUDE_TOKENS):
        return False
    sx, sy, sz = float(bbox_size[0]), float(bbox_size[1]), float(bbox_size[2])
    broad_flat = (min(sx, sy) >= 0.8) and (sx * sy >= 1.5) and (sz <= max(1.5, 0.25 * max(sx, sy)))
    if not broad_flat:
        return False
    if tokens & FLOOR_TOKENS:
        return True
    if (tokens & {"deck", "patio"}) and (sz <= 0.45) and not (tokens & WALL_TOKENS):
        return True
    return False


def is_wall_root(name: str, bbox_size: list[float]) -> bool:
    tokens = set(_name_tokens(name))
    if not tokens or (tokens & WALL_MOUNT_EXCLUDE_TOKENS):
        return False
    return bool(tokens & WALL_TOKENS)


def _resolve_blender(cfg: dict) -> str:
    bl_cfg = cfg["environments"].get("blender_bin", "blender")
    bl = bl_cfg if Path(bl_cfg).is_file() else shutil.which(bl_cfg)
    if not bl:
        raise FileNotFoundError(
            f"Blender binary not found ({bl_cfg!r}). Install Blender (or set environments.blender_bin in "
            "runtime_config.json) to ingest AHA-3D .blend scenes."
        )
    return bl


def resolve_aha3d_blend(aha3d_run: Path | None, blend_arg: Path | None) -> tuple[Path, Path | None]:
    if blend_arg:
        p = blend_arg.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Blend file not found: {p}")
        return p, aha3d_run.expanduser().resolve() if aha3d_run else None
    if not aha3d_run:
        raise ValueError("Provide either --aha3d-run or --blend")
    run_dir = aha3d_run.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"AHA-3D run directory not found: {run_dir}")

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
    # 4. Minimum mode result (both top-level run_dir/minimum_result.json and minimum/minimum_result.json)
    for res_p in (run_dir / "minimum_result.json", run_dir / "minimum" / "minimum_result.json"):
        if res_p.is_file():
            d = json.loads(res_p.read_text())
            cand_s = (d.get("minimum") or {}).get("scene") if isinstance(d.get("minimum"), dict) else None
            cand_s = cand_s or d.get("scene", "")
            if cand_s:
                sp = Path(cand_s)
                if not sp.is_absolute():
                    sp = (run_dir / sp).resolve()
                if sp.is_file():
                    return sp, run_dir
    for min_b in (run_dir / "minimum" / "work" / "scene.blend", run_dir / "minimum" / "scene.blend"):
        if min_b.is_file():
            return min_b, run_dir
    raise FileNotFoundError(f"Could not find final scene.blend inside AHA-3D run dir: {run_dir}")


def classify_root(name: str, bbox_size: list[float]) -> str:
    tokens = _name_tokens(name)
    tset = set(tokens)
    head = tokens[0] if tokens else name.lower()
    if is_floor_root(name, bbox_size) or is_wall_root(name, bbox_size):
        return "shell"
    if (tset & SHELL_TOKENS) and not (tset & ARTICULATED_HEADS):
        return "shell"
    if max(bbox_size) > 15.0:
        return "shell"
    if len(tokens) >= 2 and (tokens[-1] in PROP_HEADS or "top" in tokens[1:]):
        return "small_prop"
    if head in PROP_HEADS or (head == "floor" and (tset & FLOOR_EXCLUDE_TOKENS)):
        return "small_prop"
    if (head in ARTICULATED_HEADS) or (tset & ARTICULATED_HEADS):
        return "articulated_furniture" if bbox_size[2] >= 0.20 else "small_prop"
    if max(bbox_size) >= 0.45 and bbox_size[2] >= 0.20:
        return "foreground_object"
    return "small_prop"


def guess_front_dir(bmin: list[float], bmax: list[float], room_center: list[float], obb_short_axis: list[float] | None) -> list[float]:
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    dx = room_center[0] - cx
    dy = room_center[1] - cy
    dn = math.hypot(dx, dy)
    to_ctr = [dx / dn, dy / dn] if dn > 1e-4 else [0.0, -1.0]
    if obb_short_axis is not None:
        ax, ay = float(obb_short_axis[0]), float(obb_short_axis[1])
        an = math.hypot(ax, ay)
        if an > 1e-4:
            ax /= an
            ay /= an
            dot = ax * to_ctr[0] + ay * to_ctr[1]
            if abs(dot) >= 0.45:
                s = 1.0 if dot >= 0.0 else -1.0
                return [round(s * ax, 4), round(s * ay, 4), 0.0]
    return [round(to_ctr[0], 4), round(to_ctr[1], 4), 0.0]


def inspect_blend_roots(blend_path: Path, bl_bin: str) -> dict:
    code = r"""
import bpy, json, mathutils, sys
import numpy as np

out_p = sys.argv[-1]
def desc(o):
    res = [o]
    for c in o.children:
        res.extend(desc(c))
    return res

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
    vxy = []
    for o in ms:
        mw = o.matrix_world
        verts = o.data.vertices
        step = max(1, len(verts) // 2000)
        for vi in range(0, len(verts), step):
            p = mw @ verts[vi].co
            vxy.append([p.x, p.y])
    front_axis = [0.0, -1.0]
    if len(vxy) >= 4:
        arr = np.asarray(vxy, dtype=np.float64)
        xc = arr - arr.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov(xc.T))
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
    })

with open(out_p, "w") as f:
    json.dump({"roots": info}, f, indent=2)
"""
    with tempfile.TemporaryDirectory(prefix="aha3d_inspect_") as td:
        sp = Path(td) / "inspect.py"
        op = Path(td) / "roots.json"
        sp.write_text(code)
        proc = subprocess.run(
            [bl_bin, "-b", str(blend_path), "--python-exit-code", "1", "--python", str(sp), "--", str(op)],
            env=clean_runtime_env(), capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender inspect_blend_roots failed (rc={proc.returncode}) on {blend_path}:\n"
                + (proc.stderr or proc.stdout)[-1500:]
            )
        return json.loads(op.read_text())


def _find_observations(run_dir: Path | None) -> tuple[Path | None, list[dict], str]:
    """Locate AHA-3D observations.json mapping timeline_frame -> lossless source frame PNG."""
    if not run_dir:
        return None, [], "unknown"
    obs_p = run_dir / "observations.json"
    if not obs_p.is_file():
        return None, [], "unknown"
    obs = json.loads(obs_p.read_text())
    frames = []
    for fr in obs.get("frames", []):
        p = Path(fr.get("path", ""))
        if not p.is_file():
            cand = run_dir / "source_frames" / p.name
            if cand.is_file():
                p = cand
        if p.is_file():
            frames.append({
                "slot": int(fr.get("slot", 0)),
                "timeline_frame": int(fr.get("timeline_frame", 1)),
                "path": str(p.resolve()),
            })
    return obs_p, frames, str(obs.get("source_kind", "unknown"))


def run_blender_bridge_and_crops(
    blend_path: Path,
    targets: list[dict],
    wall_roots: list[str],
    obs_frames: list[dict],
    crop_source: str,
    work: Path,
    bl_bin: str,
) -> dict:
    """Single Blender pass: export proxy OBJs, extract wall boxes, compute photo visibility boxes,
    render fallback/requested RGBA studio crops, and save aha3d_shell.blend."""
    proxy_dir = ensure_dir(work / "proxy_meshes")
    shell_blend = work / "aha3d_shell.blend"
    walls_json = work / "room_walls.json"
    photo_boxes_json = work / "_aha3d_photo_boxes.json"

    payload = {
        "targets": targets,
        "wall_roots": wall_roots,
        "obs_frames": obs_frames,
        "crop_source": crop_source,
        "work": str(work.resolve()),
        "proxy_dir": str(proxy_dir.resolve()),
        "shell_blend": str(shell_blend.resolve()),
        "walls_json": str(walls_json.resolve()),
        "photo_boxes_json": str(photo_boxes_json.resolve()),
    }
    payload_p = work / "_aha3d_bridge_payload.json"
    payload_p.write_text(json.dumps(payload, indent=2))

    bl_code = r"""
import bpy, json, math, os, sys
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
import numpy as np

payload = json.loads(open(sys.argv[-1]).read())
scene = bpy.context.scene
deps = bpy.context.evaluated_depsgraph_get()

def desc(o):
    res = [o]
    for c in o.children:
        res.extend(desc(c))
    return res

def dominant_rgba(objs):
    best_area, best_rgba = -1.0, [0.78, 0.78, 0.76, 1.0]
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
                    if area > best_area:
                        best_area, best_rgba = area, col
                    break
    return [round(float(x), 4) for x in best_rgba]

def oriented_box_2d(pts_xyz):
    pts = np.asarray(pts_xyz, dtype=np.float64)
    zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
    xy = pts[:, :2]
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

def collect_target_meshes(rnames):
    ms, seen = [], set()
    for rn in rnames:
        robj = bpy.data.objects.get(rn)
        if robj is None:
            continue
        for o in desc(robj):
            if o.type == "MESH" and not o.hide_render and len(o.data.polygons) > 0 and o.name not in seen:
                ms.append(o)
                seen.add(o.name)
    return ms

# 1. Extract oriented thin wall boxes for MuJoCo scene_room.xml
walls = []
for wname in payload["wall_roots"]:
    robj = bpy.data.objects.get(wname)
    if robj is None:
        continue
    ms = [o for o in desc(robj) if o.type == "MESH" and not o.hide_render and len(o.data.polygons) > 0]
    if not ms:
        continue
    rgba = dominant_rgba(ms)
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
        # Skip non-planar slabs (half-thickness > 0.35 m) AND small wall-mounted signage/posters/trim (full width < 0.50 m or full height < 0.80 m)
        if min(size[0], size[1]) > 0.35 or max(size[0], size[1]) < 0.25 or size[2] < 0.40:
            continue
        sub_name = wname if len(ms) == 1 else f"{wname}_{mi}"
        walls.append({"name": sub_name, "pos": pos, "size": size, "quat": quat, "rgba": rgba})

with open(payload["walls_json"], "w") as f:
    json.dump({"walls": walls}, f, indent=2)

# 2. Export metric +Z-up proxy OBJs and gather world-space sample vertices per target
target_meshes_by_name = {}
target_sample_pts = {}
for t in payload["targets"]:
    name = t["name"]
    ms = collect_target_meshes(t["roots"])
    if not ms:
        raise RuntimeError(f"Target {name!r} matched 0 meshes for roots={t['roots']}")
    target_meshes_by_name[name] = ms

    all_v, all_f, v_off = [], [], 0
    for o in ms:
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        me.calc_loop_triangles()
        mw = eo.matrix_world
        for v in me.vertices:
            p = mw @ v.co
            all_v.append((p.x, p.y, p.z))
        for tri in me.loop_triangles:
            a, b, c = tri.vertices
            all_f.append((a + v_off + 1, b + v_off + 1, c + v_off + 1))
        v_off += len(me.vertices)
        eo.to_mesh_clear()

    obj_p = os.path.join(payload["proxy_dir"], f"{name}.obj")
    with open(obj_p, "w") as f:
        f.write(f"# AHA-3D metric +Z-up proxy mesh for {name}\n")
        for x, y, z in all_v:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in all_f:
            f.write(f"f {a} {b} {c}\n")

    step = max(1, len(all_v) // 160)
    target_sample_pts[name] = [Vector(p) for p in all_v[::step]]

# 3. Evaluate real-photo camera visibility across observations.json frames (for crop_source in auto/photo)
photo_boxes = {}
cam = scene.camera
obs_frames = payload.get("obs_frames") or []
if cam is not None and obs_frames and payload["crop_source"] in ("auto", "photo"):
    W = int(scene.render.resolution_x)
    H = int(scene.render.resolution_y)
    # Stride long frame lists to at most 48 views for fast visibility evaluation
    stride = max(1, len(obs_frames) // 48)
    eval_frames = obs_frames[::stride]
    if obs_frames[-1] not in eval_frames:
        eval_frames.append(obs_frames[-1])

    best_by_name = {t["name"]: None for t in payload["targets"]}
    for fr in eval_frames:
        scene.frame_set(int(fr["timeline_frame"]))
        bpy.context.view_layer.update()
        deps_f = bpy.context.evaluated_depsgraph_get()
        cam_pos = cam.matrix_world.translation.copy()

        for t in payload["targets"]:
            name = t["name"]
            if t.get("rgb_crop"):
                continue
            own_names = {o.name for o in target_meshes_by_name[name]}
            pts = target_sample_pts[name]
            u_vis, v_vis = [], []
            n_in_frame, n_visible = 0, 0
            depths = []
            for p in pts:
                co = world_to_camera_view(scene, cam, p)
                if co.z <= 0.15:
                    continue
                if 0.0 <= co.x <= 1.0 and 0.0 <= co.y <= 1.0:
                    n_in_frame += 1
                    vec = p - cam_pos
                    dist = vec.length
                    if dist < 1e-4:
                        continue
                    hit, loc, norm, idx, hobj, mat = scene.ray_cast(deps_f, cam_pos, vec / dist, distance=dist + 0.02)
                    if (not hit) or (hobj is not None and hobj.name in own_names) or ((loc - p).length <= 0.06):
                        n_visible += 1
                        u_vis.append(co.x * W)
                        v_vis.append((1.0 - co.y) * H)
                        depths.append(dist)
            if n_visible < 8:
                continue
            in_frame_frac = n_in_frame / max(len(pts), 1)
            vis_frac = n_visible / max(len(pts), 1)
            u0, u1 = min(u_vis), max(u_vis)
            v0, v1 = min(v_vis), max(v_vis)
            bw, bh = u1 - u0, v1 - v0
            if bw < 48 or bh < 48:
                continue
            area_frac = (bw * bh) / max(float(W * H), 1.0)
            mean_d = sum(depths) / max(len(depths), 1)
            score = (vis_frac ** 1.5) * in_frame_frac * min(area_frac, 0.45) / max(mean_d, 0.4)
            prev = best_by_name[name]
            if prev is None or score > prev["score"]:
                best_by_name[name] = {
                    "score": round(float(score), 6),
                    "vis_frac": round(float(vis_frac), 4),
                    "in_frame_frac": round(float(in_frame_frac), 4),
                    "frame_path": fr["path"],
                    "timeline_frame": int(fr["timeline_frame"]),
                    "render_wh": [W, H],
                    "bbox_xyxy_norm": [u0 / W, v0 / H, u1 / W, v1 / H],
                    "bbox_wh_px": [round(bw, 1), round(bh, 1)],
                }
    photo_boxes = {k: v for k, v in best_by_name.items() if v is not None}

with open(payload["photo_boxes_json"], "w") as f:
    json.dump(photo_boxes, f, indent=2)

# 4. Render isolated transparent-RGBA studio renders for targets that need them (studio mode or auto fallback)
need_studio = []
for t in payload["targets"]:
    name = t["name"]
    if t.get("rgb_crop"):
        continue
    if payload["crop_source"] == "studio":
        need_studio.append(t)
    elif payload["crop_source"] == "auto":
        pb = photo_boxes.get(name)
        ok_photo = bool(
            pb
            and pb["vis_frac"] >= 0.55
            and pb["in_frame_frac"] >= 0.72
            and min(pb["bbox_wh_px"][0], pb["bbox_wh_px"][1]) >= 80.0
        )
        if not ok_photo:
            need_studio.append(t)

# Save clean aha3d_shell.blend BEFORE modifying scene lighting/visibility for studio renders!
# First record what needs to be removed for shell blend, then save shell on a clean duplicate or after studio!
# Better: save current scene state -> render studio -> reload original scene -> delete target roots -> save shell!
orig_blend = bpy.data.filepath

if need_studio:
    scene.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == dev_type]
                if devs:
                    for d in prefs.devices:
                        d.use = (d.type == dev_type)
                    scene.cycles.device = "GPU"
                    break
            except Exception:
                continue
    except Exception:
        pass
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
    except Exception:
        pass

    w = bpy.data.worlds.new("_StudioWorld")
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 0.85
    scene.world = w

    for o in bpy.data.objects:
        o.hide_render = True
        o.hide_viewport = True

    cam_d = bpy.data.cameras.new("_StudioCam")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("_StudioCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    ld1 = bpy.data.lights.new("_KeyLight", "AREA")
    lo1 = bpy.data.objects.new("_KeyLight", ld1)
    scene.collection.objects.link(lo1)
    ld2 = bpy.data.lights.new("_FillLight", "AREA")
    lo2 = bpy.data.objects.new("_FillLight", ld2)
    scene.collection.objects.link(lo2)

    for t in need_studio:
        name = t["name"]
        ms = target_meshes_by_name[name]
        for o in ms:
            o.hide_render = False
            o.hide_viewport = False
        fdir = Vector(t.get("front_dir", [0.0, -1.0, 0.0]))
        if fdir.length < 1e-4:
            fdir = Vector((0.0, -1.0, 0.0))
        fdir.normalize()
        up = Vector((0.0, 0.0, 1.0))
        right = up.cross(fdir).normalized()
        pts = [o.matrix_world @ Vector(c) for o in ms for c in o.bound_box]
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

        out_png = os.path.join(payload["work"], "objects", name, "studio_crop.png")
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)

        for o in ms:
            o.hide_render = True
            o.hide_viewport = True

    # Reload original AHA-3D scene cleanly so aha3d_shell.blend preserves exact lighting, cameras & world!
    bpy.ops.wm.open_mainfile(filepath=orig_blend)

# 5. Delete replaced target roots from original AHA-3D scene and save aha3d_shell.blend
to_delete = set()
for t in payload["targets"]:
    for rn in t["roots"]:
        robj = bpy.data.objects.get(rn)
        if robj is not None:
            for o in desc(robj):
                to_delete.add(o)
for o in list(to_delete):
    bpy.data.objects.remove(o, do_unlink=True)

bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=payload["shell_blend"])
print(f"Saved aha3d_shell.blend -> {payload['shell_blend']} (walls={len(walls)}, studio_crops={len(need_studio)})")
"""
    bl_script = work / "_aha3d_bridge_tmp.py"
    bl_script.write_text(bl_code)
    gpu = pick_best_gpu()
    env = clean_runtime_env({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu} if gpu else None)
    subprocess.run(
        [bl_bin, "-b", str(blend_path), "--python-exit-code", "1", "--python", str(bl_script), "--", str(payload_p)],
        env=env, check=True,
    )
    return {
        "proxy_dir": proxy_dir,
        "shell_blend": shell_blend,
        "walls_json": walls_json,
        "photo_boxes": json.loads(photo_boxes_json.read_text()) if photo_boxes_json.is_file() else {},
    }


def _crop_photo_frame(frame_path: Path, bbox_xyxy_norm: list[float], out_png: Path, pad_frac: float = 0.10):
    with Image.open(frame_path) as im:
        im_rgb = im.convert("RGB")
        W, H = im_rgb.size
        u0 = bbox_xyxy_norm[0] * W
        v0 = bbox_xyxy_norm[1] * H
        u1 = bbox_xyxy_norm[2] * W
        v1 = bbox_xyxy_norm[3] * H
        pad = pad_frac * max(u1 - u0, v1 - v0)
        x0 = max(0, int(math.floor(u0 - pad)))
        y0 = max(0, int(math.floor(v0 - pad)))
        x1 = min(W, int(math.ceil(u1 + pad)))
        y1 = min(H, int(math.ceil(v1 + pad)))
        cropped = im_rgb.crop((x0, y0, x1, y1))
        cropped.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        cropped.save(out_png)


def _render_crop_qa_sheet(entries: list[dict], out_jpg: Path):
    if not entries:
        return
    cols = min(4, len(entries))
    rows = math.ceil(len(entries) / cols)
    S = 320
    canvas = Image.new("RGB", (cols * S, rows * (S + 34)), (20, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, item in enumerate(entries):
        r, c = divmod(idx, cols)
        ox, oy = c * S, r * (S + 34)
        draw.rectangle([(ox, oy), (ox + S, oy + 34)], fill=(28, 32, 42))
        src_tag = item.get("crop_source", "crop")
        draw.text((ox + 8, oy + 9), f"{item['name'][:22]} [{src_tag}]", fill=(240, 245, 255))
        with Image.open(item["best_rgb_crop"]) as im:
            im_rgba = im.convert("RGBA")
            bg = Image.new("RGBA", im_rgba.size, (245, 245, 248, 255))
            comp = Image.alpha_composite(bg, im_rgba).convert("RGB")
            comp.thumbnail((S - 8, S - 8), Image.Resampling.LANCZOS)
            px = ox + (S - comp.width) // 2
            py = oy + 34 + (S - comp.height) // 2
            canvas.paste(comp, (px, py))
    canvas.save(out_jpg, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aha3d-run", type=Path, default=None, help="AHA-3D run directory (auto-resolves final scene.blend)")
    ap.add_argument("--blend", type=Path, default=None, help="Explicit AHA-3D scene.blend path")
    ap.add_argument("--list-roots", action="store_true", help="List top-level object roots in AHA-3D blend and exit")
    ap.add_argument("--work-dir", type=Path, default=None, help="Output real2sim workspace directory")
    ap.add_argument("--targets-json", type=Path, default=None, help="JSON listing target objects & AHA-3D roots")
    ap.add_argument("--auto-targets", action="store_true", help="Auto-select all roots classified as articulated_furniture")
    ap.add_argument("--all-foreground", action="store_true", help="Auto-select all non-shell foreground roots (furniture, toys, props)")
    ap.add_argument("--crop-source", choices=("studio", "photo", "auto"), default="studio",
                    help="RGB crop source for Stage 2: studio (default: clean isolated RGBA render of the AHA-3D object, zero background clutter), photo (raw calibrated frame crop), or auto")
    ap.add_argument("--z-floor", type=float, default=None, help="Explicit room floor datum Z in metres (overrides auto detection)")
    ap.add_argument("--wall-roots", default="", help="Optional comma-separated AHA-3D wall root names for room_walls.json")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    bl_bin = _resolve_blender(cfg)
    blend_path, run_dir = resolve_aha3d_blend(args.aha3d_run, args.blend)
    print(f"[aha3d] Resolved blend: {blend_path}")

    inspected = inspect_blend_roots(blend_path, bl_bin)
    roots = inspected["roots"]
    for r in roots:
        r["kind"] = classify_root(r["name"], r["size"])

    floor_cands = [r for r in roots if is_floor_root(r["name"], r["size"])]
    if floor_cands:
        best_fl = max(
            floor_cands,
            key=lambda r: (
                1 if ("floor" in _name_tokens(r["name"]) or "ground" in _name_tokens(r["name"])) else 0,
                float(r["size"][0]) * float(r["size"][1]),
            ),
        )
        z_floor = float(best_fl["bbox_max"][2])
        # On uneven terrain/mounds (vertical span > 0.20 m), bbox_max[2] reflects the highest hill/berm rather than
        # where foreground objects stand; anchor z_floor to the lower of terrain top and foreground object support.
        if float(best_fl["size"][2]) > 0.20:
            fg_mins = sorted(
                float(r["bbox_min"][2])
                for r in roots
                if r["kind"] != "shell" and float(r["bbox_min"][2]) >= float(best_fl["bbox_min"][2]) - 0.1
            )
            if fg_mins:
                z_floor = min(z_floor, fg_mins[0])
        room_center = [
            0.5 * (best_fl["bbox_min"][0] + best_fl["bbox_max"][0]),
            0.5 * (best_fl["bbox_min"][1] + best_fl["bbox_max"][1]),
            z_floor,
        ]
    else:
        fg_z = sorted(float(r["bbox_min"][2]) for r in roots if max(r["size"]) <= 15.0)
        z_floor = float(fg_z[0]) if fg_z else 0.0
        if abs(z_floor) < 0.05:
            z_floor = 0.0
        room_center = [0.0, 0.0, z_floor]
    if args.z_floor is not None:
        z_floor = float(args.z_floor)
        room_center[2] = z_floor

    ceil_cands = [r for r in roots if "ceiling" in _name_tokens(r["name"])]
    z_ceil = float(min(r["bbox_min"][2] for r in ceil_cands)) if ceil_cands else (z_floor + 2.5)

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
        tcfg = json.loads(args.targets_json.expanduser().resolve().read_text())
        targets = tcfg["objects"] if isinstance(tcfg, dict) else tcfg
        t_base = args.targets_json.expanduser().resolve().parent
    elif args.auto_targets or args.all_foreground:
        wanted_kinds = {"articulated_furniture"} if args.auto_targets else {"articulated_furniture", "foreground_object", "small_prop"}
        targets = [
            {
                "name": r["name"],
                "roots": [r["name"]],
                "category": r["name"],
                "articulated": (r["kind"] == "articulated_furniture"),
            }
            for r in roots
            if r["kind"] in wanted_kinds
        ]
        t_base = Path.cwd()
    else:
        raise ValueError("Provide one of --targets-json, --auto-targets, or --all-foreground")

    if not targets:
        raise RuntimeError("Zero target objects selected (run with --list-roots to inspect available AHA-3D roots).")

    seen_names = set()
    for item in targets:
        name = validate_safe_name(item["name"], "target object name")
        if name in seen_names:
            raise ValueError(f"Duplicate target object name: {name!r}")
        seen_names.add(name)
        item["name"] = name
        rnames = item.get("roots") or [name]
        item["roots"] = rnames
        if item.get("rgb_crop"):
            cp = Path(str(item["rgb_crop"])).expanduser()
            item["rgb_crop"] = str(cp.resolve() if cp.is_absolute() else (t_base / cp).resolve())
        mns = [root_map[rn]["bbox_min"] for rn in rnames if rn in root_map]
        mxs = [root_map[rn]["bbox_max"] for rn in rnames if rn in root_map]
        if mns and mxs:
            bmin = [min(p[i] for p in mns) for i in range(3)]
            bmax = [max(p[i] for p in mxs) for i in range(3)]
            if "front_dir" not in item:
                ax = root_map[rnames[0]].get("obb_short_axis") if (len(rnames) == 1 and rnames[0] in root_map) else None
                item["front_dir"] = guess_front_dir(bmin, bmax, room_center, ax)
            if item.get("support_z") is None:
                sz_val = float(bmin[2])
                if abs(sz_val - z_floor) < 0.015:
                    sz_val = z_floor
                item["support_z"] = round(sz_val, 4)

    obs_p, obs_frames, source_kind = _find_observations(run_dir)
    if args.wall_roots.strip():
        wall_roots = [s.strip() for s in args.wall_roots.split(",") if s.strip()]
    else:
        wall_roots = [r["name"] for r in roots if is_wall_root(r["name"], r["size"])]

    bridge = run_blender_bridge_and_crops(
        blend_path=blend_path,
        targets=targets,
        wall_roots=wall_roots,
        obs_frames=obs_frames,
        crop_source=args.crop_source,
        work=work,
        bl_bin=bl_bin,
    )
    photo_boxes = bridge["photo_boxes"]

    # Build per-object directories: best_rgb_crop.png + proxy_surface.npz (for Stage 3 pose/scale alignment) + transform.json
    manifest_objs = []
    for item in targets:
        name = item["name"]
        obj_dir = ensure_dir(work / "objects" / name)
        proxy_obj = bridge["proxy_dir"] / f"{name}.obj"
        mesh = trimesh.load(proxy_obj, force="mesh", process=False)
        pts_surf, _ = trimesh.sample.sample_surface(mesh, 8192, seed=0)
        pts_surf = np.asarray(pts_surf, dtype=np.float32)
        surf_npz = obj_dir / "proxy_surface.npz"
        np.savez_compressed(surf_npz, points_xyz=pts_surf)

        v = np.asarray(mesh.vertices, dtype=np.float64)
        bmin, bmax = v.min(0), v.max(0)
        center = 0.5 * (bmin + bmax)
        extent = float((bmax - bmin).max())

        fdir = np.asarray(item.get("front_dir", [0.0, -1.0, 0.0]), dtype=np.float64)
        init_yaw_deg = math.degrees(math.atan2(float(fdir[1]), float(fdir[0])) - (-0.5 * math.pi))

        crop_out = obj_dir / "best_rgb_crop.png"
        studio_png = obj_dir / "studio_crop.png"
        pb = photo_boxes.get(name)
        crop_src_used = ""
        if item.get("rgb_crop"):
            src_override = Path(item["rgb_crop"])
            if not src_override.is_file():
                raise FileNotFoundError(f"Explicit rgb_crop for {name!r} not found: {src_override}")
            with Image.open(src_override) as im:
                im.save(crop_out)
            crop_src_used = "override"
        elif args.crop_source == "photo":
            if not pb:
                raise RuntimeError(
                    f"No visible real photo frame found for {name!r} (--crop-source photo). "
                    "Use --crop-source auto or studio, or provide explicit rgb_crop in --targets-json."
                )
            _crop_photo_frame(Path(pb["frame_path"]), pb["bbox_xyxy_norm"], crop_out)
            crop_src_used = f"photo:f{pb['timeline_frame']}"
        elif args.crop_source == "studio":
            if not studio_png.is_file():
                raise FileNotFoundError(f"Expected studio crop missing for {name!r}: {studio_png}")
            shutil.copy2(studio_png, crop_out)
            crop_src_used = "studio"
        else:
            # auto: prefer photo crop if clean & visible, otherwise studio RGBA render
            ok_photo = bool(
                pb
                and pb["vis_frac"] >= 0.55
                and pb["in_frame_frac"] >= 0.72
                and min(pb["bbox_wh_px"][0], pb["bbox_wh_px"][1]) >= 80.0
            )
            if ok_photo:
                _crop_photo_frame(Path(pb["frame_path"]), pb["bbox_xyxy_norm"], crop_out)
                crop_src_used = f"photo:f{pb['timeline_frame']}"
            elif studio_png.is_file():
                shutil.copy2(studio_png, crop_out)
                crop_src_used = "studio"
            elif pb:
                _crop_photo_frame(Path(pb["frame_path"]), pb["bbox_xyxy_norm"], crop_out)
                crop_src_used = f"photo_fallback:f{pb['timeline_frame']}"
            else:
                raise RuntimeError(f"Failed to produce any RGB crop for {name!r}")

        support_z = float(item["support_z"] if item.get("support_z") is not None else bmin[2])
        tr = {
            "name": name,
            "mode": "aha3d-scene",
            "category": item.get("category", name),
            "aha3d_roots": item["roots"],
            "support_z": support_z,
            "front_dir": [float(x) for x in fdir],
            "init_yaw_deg": round(float(init_yaw_deg), 3),
            "proxy_center": center.tolist(),
            "proxy_extent_m": round(extent, 5),
            "proxy_bbox_min": bmin.tolist(),
            "proxy_bbox_max": bmax.tolist(),
            "proxy_obj": str(proxy_obj.resolve()),
            "proxy_surface_npz": str(surf_npz.resolve()),
            "rgb_crop": str(crop_out.resolve()),
            "crop_source": crop_src_used,
        }
        (obj_dir / "transform.json").write_text(json.dumps(tr, indent=2))
        manifest_objs.append({
            "name": name,
            "articulated": bool(item.get("articulated", False)),
            "dir": str(obj_dir.resolve()),
            "transform_json": str((obj_dir / "transform.json").resolve()),
            "best_rgb_crop": str(crop_out.resolve()),
            "rgb_crop": str(crop_out.resolve()),
            "crop_source": crop_src_used,
            "proxy_obj": str(proxy_obj.resolve()),
            "proxy_surface_npz": str(surf_npz.resolve()),
        })
        print(
            f"[aha3d:obj] {name:22s} | extent={extent:.3f}m | z={support_z:+.3f}m | "
            f"crop={crop_src_used}"
        )

    qa_sheet = work / "objects_crop_qa.jpg"
    _render_crop_qa_sheet(manifest_objs, qa_sheet)

    # Pre-populate _compile_state.json so Stage 4 automatically preserves aha3d_shell.blend + wall boxes!
    (work / "_compile_state.json").write_text(json.dumps({
        "room_shell_json": str(bridge["walls_json"].resolve()),
        "room_shell_py": None,
        "base_blend": str(bridge["shell_blend"].resolve()),
    }, indent=2))

    scene_meta = {
        "mode": "aha3d-scene",
        "work_dir": str(work),
        "room_yaw_deg": 0.0,
        "z_floor": round(z_floor, 4),
        "z_ceil": round(z_ceil, 4),
        "source_aha3d_blend": str(blend_path),
        "source_aha3d_run": str(run_dir) if run_dir else None,
        "aha3d_shell_blend": str(bridge["shell_blend"].resolve()),
        "room_walls_json": str(bridge["walls_json"].resolve()),
        "observations_json": str(obs_p.resolve()) if obs_p else None,
        "source_frames_dir": str((run_dir / "source_frames").resolve()) if (run_dir and (run_dir / "source_frames").is_dir()) else None,
        "source_kind": source_kind,
        "crop_qa_sheet": str(qa_sheet.resolve()),
    }
    (work / "scene_meta.json").write_text(json.dumps(scene_meta, indent=2))

    manifest = {
        "mode": "aha3d-scene",
        "work_dir": str(work),
        "scene_meta": str((work / "scene_meta.json").resolve()),
        "objects": manifest_objs,
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[aha3d] Bridge complete ({len(manifest_objs)} object(s)) -> {work}")
    print(f"  Crop QA sheet -> {qa_sheet}")
    print(f"  Next stage    -> python3 02_tenon_img2parts.py --work-dir {work} --texture")


if __name__ == "__main__":
    main()
