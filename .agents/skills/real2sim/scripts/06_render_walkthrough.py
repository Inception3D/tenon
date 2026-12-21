#!/usr/bin/env python3
"""Stage 6 (Optional): Render an animated Cycles GPU Real2Sim walkthrough MP4 from `scene_real2sim.blend`.

Smoothly animates every articulated / disassembly `Pivot_*` empty (0% -> 100% -> 0% with ease-in-out)
along either:
  - AHA-3D's calibrated camera trajectory (automatically detected when `scene_real2sim.blend` has a
    multi-keyframe Camera from `aha3d_shell.blend`), OR
  - A smooth studio orbit / push-in camera framed around the `Asset_*` collections (default for
    single-image AHA-3D scenes, standalone `object-image` assets, or when `--orbit` is passed).

Encodes `<work_dir>/walkthrough.mp4` via system `ffmpeg` (H.264 `yuv420p`, `+faststart`).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from _common import clean_runtime_env, load_runtime_config, pick_best_gpu


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="Workspace containing scene_real2sim.blend")
    ap.add_argument("--blend", type=Path, default=None, help="Optional explicit .blend path (default: <work_dir>/scene_real2sim.blend)")
    ap.add_argument("--out", type=Path, default=None, help="Output MP4 path (default: <work_dir>/walkthrough.mp4)")
    ap.add_argument("--frames", type=int, default=96, help="Total rendered frames (default: 96 = 4.0s @ 24fps)")
    ap.add_argument("--fps", type=int, default=24, help="Output video FPS (default: 24)")
    ap.add_argument("--width", type=int, default=960, help="Render width in pixels (default: 960)")
    ap.add_argument("--height", type=int, default=540, help="Render height in pixels (default: 540)")
    ap.add_argument("--samples", type=int, default=32, help="Cycles samples per frame (default: 32)")
    ap.add_argument("--orbit", action="store_true", help="Force studio 3/4 orbit camera around Asset_* collections")
    ap.add_argument("--static-camera", action="store_true", help="Keep the scene's existing camera fixed at frame 1")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    bl_cfg = cfg["environments"].get("blender_bin", "blender")
    bl_bin = bl_cfg if Path(bl_cfg).is_file() else shutil.which(bl_cfg)
    if not bl_bin:
        raise FileNotFoundError(f"Blender binary not found ({bl_cfg!r}); install Blender to render walkthroughs.")
    ff = shutil.which("ffmpeg")
    if not ff:
        raise FileNotFoundError("ffmpeg binary not found on PATH; required to encode walkthrough MP4.")

    work = args.work_dir.expanduser().resolve()
    blend_p = (args.blend or (work / "scene_real2sim.blend")).expanduser().resolve()
    if not blend_p.is_file():
        raise FileNotFoundError(f"Missing Blender scene: {blend_p} (run Stage 4 without --skip-blender first)")
    out_mp4 = (args.out or (work / "walkthrough.mp4")).expanduser().resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    if args.frames < 4:
        raise ValueError(f"--frames must be >= 4, got {args.frames}")
    if args.fps <= 0:
        raise ValueError(f"--fps must be positive, got {args.fps}")
    if args.samples <= 0:
        raise ValueError(f"--samples must be positive, got {args.samples}")
    if args.width < 16 or args.height < 16 or (args.width % 2 != 0) or (args.height % 2 != 0):
        raise ValueError(f"--width and --height must be even integers >= 16 (for H.264 yuv420p), got {args.width}x{args.height}")

    with tempfile.TemporaryDirectory(prefix="tenon_walkthrough_") as td:
        td_p = Path(td)
        frames_dir = td_p / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        payload_p = td_p / "render_payload.json"
        payload_p.write_text(json.dumps({
            "frames_dir": str(frames_dir),
            "num_frames": int(args.frames),
            "width": int(args.width),
            "height": int(args.height),
            "samples": int(args.samples),
            "force_orbit": bool(args.orbit),
            "static_camera": bool(args.static_camera),
        }, indent=2))

        bl_code = r"""
import bpy, json, math, os, sys
from mathutils import Vector

cfg = json.loads(open(sys.argv[-1]).read())
scene = bpy.context.scene

# Configure Cycles GPU (OPTIX/CUDA) with automatic CPU fallback + denoising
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
scene.cycles.samples = int(cfg["samples"])
scene.cycles.use_denoising = True
scene.render.resolution_x = int(cfg["width"])
scene.render.resolution_y = int(cfg["height"])
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"

# Detect existing calibrated camera keyframe range (from AHA-3D), filtering to camera's action slot in Blender 5.x!
cam = scene.camera
key_frames = []
if cam is not None and cam.animation_data and cam.animation_data.action:
    act = cam.animation_data.action
    slot = getattr(cam.animation_data, "action_slot", None)
    slot_handle = getattr(slot, "handle", None) if slot is not None else None
    fcurves = getattr(act, "fcurves", None)
    if fcurves is None and hasattr(act, "layers"):
        fcurves = []
        for layer in act.layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", []):
                    if slot_handle is not None and getattr(bag, "slot_handle", None) != slot_handle:
                        continue
                    fcurves.extend(bag.fcurves)
    for fc in (fcurves or []):
        for kp in fc.keyframe_points:
            key_frames.append(float(kp.co.x))

unique_kfs = sorted(set(round(x, 3) for x in key_frames))
has_cam_traj = (len(unique_kfs) >= 2) and (not cfg["force_orbit"]) and (not cfg["static_camera"])
use_static_cam = (cam is not None) and (cfg["static_camera"] or (not cfg["force_orbit"] and not has_cam_traj and len(unique_kfs) == 1))

# Compute Asset_* world bounding box for studio orbit / lighting
asset_pts = []
for obj in bpy.data.objects:
    if obj.type != "MESH" or obj.hide_render:
        continue
    cols = [c.name for c in obj.users_collection]
    if any(cn.startswith("Asset_") for cn in cols):
        for corner in obj.bound_box:
            asset_pts.append(obj.matrix_world @ Vector(corner))
if not asset_pts:
    for obj in bpy.data.objects:
        if obj.type == "MESH" and not obj.hide_render:
            for corner in obj.bound_box:
                asset_pts.append(obj.matrix_world @ Vector(corner))
if asset_pts:
    bmin = Vector((min(p.x for p in asset_pts), min(p.y for p in asset_pts), min(p.z for p in asset_pts)))
    bmax = Vector((max(p.x for p in asset_pts), max(p.y for p in asset_pts), max(p.z for p in asset_pts)))
    ctr = 0.5 * (bmin + bmax)
    rad = max((bmax - bmin).length * 0.5, 0.25)
else:
    ctr, rad = Vector((0.0, 0.0, 0.3)), 0.6

use_orbit = (not has_cam_traj) and (not use_static_cam)
orbit_dist = rad * 2.85
if use_orbit:
    cam_d = bpy.data.cameras.new("_WalkthroughOrbitCam")
    cam_d.lens = 45.0
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = 36.0
    aspect = float(cfg["width"]) / max(float(cfg["height"]), 1.0)
    fov_h = 2.0 * math.atan(cam_d.sensor_width / (2.0 * cam_d.lens))
    fov_v = 2.0 * math.atan(math.tan(0.5 * fov_h) / max(aspect, 1e-4))
    half_fov = 0.5 * min(fov_h, fov_v)
    orbit_dist = (rad / max(math.sin(half_fov), 1e-4)) * 1.18
    cam_o = bpy.data.objects.new("_WalkthroughOrbitCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    cam = cam_o
    if not any(o.type == "LIGHT" for o in bpy.data.objects):
        ld = bpy.data.lights.new("_StudioKey", "AREA")
        ld.energy = 160.0 * (rad ** 2)
        ld.size = 1.8 * rad
        lo = bpy.data.objects.new("_StudioKey", ld)
        lo.location = ctr + Vector((1.6, -2.0, 2.2)) * rad
        lo.rotation_euler = (ctr - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

pivots = [o for o in bpy.data.objects if "joint_type" in o and "joint_range" in o]
n_frames = int(cfg["num_frames"])
kf_min, kf_max = (unique_kfs[0], unique_kfs[-1]) if has_cam_traj else (1.0, 1.0)

def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)

def joint_frac(u):
    # 0.00..0.15 hold closed -> 0.15..0.50 open -> 0.50..0.65 hold open -> 0.65..0.95 close -> hold closed
    if u < 0.15:
        return 0.0
    if u < 0.50:
        return ease((u - 0.15) / 0.35)
    if u < 0.65:
        return 1.0
    if u < 0.95:
        return 1.0 - ease((u - 0.65) / 0.30)
    return 0.0

for i in range(n_frames):
    u = i / float(max(n_frames - 1, 1))
    if has_cam_traj:
        f_exact = kf_min + u * (kf_max - kf_min)
        f_int = int(math.floor(f_exact))
        scene.frame_set(f_int, subframe=f_exact - f_int)
    elif use_static_cam and unique_kfs:
        scene.frame_set(int(round(unique_kfs[0])))
    elif use_orbit:
        az = math.radians(-130.0 + 95.0 * u)
        el = math.radians(22.0)
        dist = orbit_dist
        cam.location = ctr + Vector((dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)))
        cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()

    jf = joint_frac(u)
    for p in pivots:
        lo, hi = float(p["joint_range"][0]), float(p["joint_range"][1])
        q_closed = 0.0 if (lo <= 0.0 <= hi) else lo
        q_open = hi if abs(hi - q_closed) >= abs(lo - q_closed) else lo
        q = q_closed + jf * (q_open - q_closed)
        if p["joint_type"] == "prismatic":
            p.location = (0.0, 0.0, q)
        else:
            p.rotation_euler = (0.0, 0.0, q)

    scene.render.filepath = os.path.join(cfg["frames_dir"], f"frame_{i:04d}.png")
    bpy.ops.render.render(write_still=True)

mode_lbl = "calibrated_trajectory" if has_cam_traj else ("static_aha3d_cam" if use_static_cam else "studio_orbit")
print(f"Rendered {n_frames} frames ({mode_lbl}, pivots={len(pivots)})")
"""
        bl_script = td_p / "render_walkthrough.py"
        bl_script.write_text(bl_code)
        gpu = pick_best_gpu()
        env = clean_runtime_env({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu} if gpu else None)
        print(f"[walkthrough] Rendering {args.frames} Cycles frames ({args.width}x{args.height}, {args.samples} spp) from {blend_p.name}...", flush=True)
        subprocess.run(
            [bl_bin, "-b", str(blend_p), "--python-exit-code", "1", "--python", str(bl_script), "--", str(payload_p)],
            env=env, check=True,
        )
        subprocess.run(
            [
                ff, "-y", "-loglevel", "error",
                "-framerate", str(args.fps),
                "-i", str(frames_dir / "frame_%04d.png"),
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
    print(f"[walkthrough] Wrote {out_mp4}")


if __name__ == "__main__":
    main()
