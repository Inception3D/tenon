#!/usr/bin/env python3
"""Stage 1: Unified scene or single-object ingest into the canonical +Z-up metric real2sim workspace.

Supports 3 input modes:
  1. --mode object-pcd : Single-object partial point cloud (.ply or .npz) -> directly ready for Stage 3!
  2. --mode scene-pcd  : Scene 3DGS splat.ply or dense scene .ply (+ optional transforms.json) ->
                         room-yaw alignment, floor/ceiling datums, topdown tomography map & scene_points_room.npz
  3. --mode video      : Unposed RGB video or single image -> runs aha-3d Pi3X (with proper --video/--upstream/--checkpoint),
                         converts reference_samples.npz + OpenCV cameras.json -> OpenGL transforms.json + scene_points_room.npz!
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import clean_offline_env, ensure_dir, load_runtime_config, pick_best_gpu, rot_z, y_up_to_z_up

UP_TO_Z = {
    "z": np.eye(3, dtype=np.float64),
    "y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
}


def load_ply_xyz_rgb(ply_path: Path, opacity_thresh: float = 0.35, max_scale: float = 0.25):
    """Fast binary/ASCII PLY loader handling both 3DGS splat.ply (with flat-surfel disk sampling) and standard PLYs."""
    with open(ply_path, "rb") as f:
        header_lines = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Truncated PLY header (EOF before end_header): {ply_path}")
            line = raw.decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        is_binary = any("binary_little_endian" in l for l in header_lines)
        n_verts = 0
        props = []
        in_vertex = False
        for l in header_lines:
            if l.startswith("element vertex"):
                n_verts = int(l.split()[-1])
                in_vertex = True
            elif l.startswith("element "):
                in_vertex = False
            elif in_vertex and l.startswith("property ") and not l.startswith("property list"):
                parts = l.split()
                props.append((parts[1], parts[2]))

        if is_binary and props:
            dtype_map = {
                "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
                "uchar": "u1", "uint8": "u1", "int": "<i4", "int32": "<i4",
                "short": "<i2", "ushort": "<u2", "char": "i1",
            }
            dt = np.dtype([(name, dtype_map[t]) for t, name in props])
            data = np.fromfile(f, dtype=dt, count=n_verts)
            names = set(data.dtype.names or ())
            xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)

            mask = np.isfinite(xyz).all(axis=1)
            if "opacity" in names:
                op = 1.0 / (1.0 + np.exp(-np.clip(data["opacity"].astype(np.float32), -20.0, 20.0)))
                mask &= op > opacity_thresh
            if {"scale_0", "scale_1", "scale_2"} <= names:
                sc = np.exp(np.stack([data["scale_0"], data["scale_1"], data["scale_2"]], axis=1).astype(np.float32))
                mask &= sc.max(axis=1) < max_scale

            xyz = xyz[mask]
            if {"f_dc_0", "f_dc_1", "f_dc_2"} <= names:
                c0 = 0.28209479177387814
                dc = np.stack([data["f_dc_0"][mask], data["f_dc_1"][mask], data["f_dc_2"][mask]], axis=1).astype(np.float32)
                rgb = np.clip(0.5 + c0 * dc, 0.0, 1.0)
            elif {"red", "green", "blue"} <= names:
                rgb = np.stack([data["red"][mask], data["green"][mask], data["blue"][mask]], axis=1).astype(np.float32)
                if rgb.size and rgb.max() > 1.0:
                    rgb /= 255.0
            else:
                rgb = np.full_like(xyz, 0.65)

            # Surface-sample flat opaque 3DGS surfels uniformly over their 1.5-sigma ellipse (r = 1.5*sqrt(U), theta = 2*pi*V)
            if {"scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"} <= names and len(xyz):
                sc_m = np.exp(np.stack([data["scale_0"][mask], data["scale_1"][mask], data["scale_2"][mask]], axis=1).astype(np.float32))
                qt = np.stack([data["rot_0"][mask], data["rot_1"][mask], data["rot_2"][mask], data["rot_3"][mask]], axis=1).astype(np.float32)
                qt /= np.linalg.norm(qt, axis=1, keepdims=True) + 1e-12
                s_sorted = np.sort(sc_m, axis=1)
                # Gate surfel sampling on flatness (s_min < 0.45 * s_mid) and non-tiny scale (s_max > 1.2 cm)
                flat_big = (s_sorted[:, 2] > 0.012) & (s_sorted[:, 0] < 0.45 * np.maximum(s_sorted[:, 1], 1e-6))
                if flat_big.any():
                    sc_b = sc_m[flat_big]
                    qt_b = qt[flat_big]
                    xyz_b = xyz[flat_big]
                    rgb_b = rgb[flat_big]
                    ss_b = s_sorted[flat_big]
                    area_est = math.pi * ss_b[:, 1] * ss_b[:, 2]
                    n_extra = np.clip((area_est / (0.012 ** 2)).astype(np.int32), 1, 12)

                    # Scalar-first (w, x, y, z) quaternion -> rotation matrix
                    w, x, y, z = qt_b[:, 0], qt_b[:, 1], qt_b[:, 2], qt_b[:, 3]
                    R = np.empty((len(qt_b), 3, 3), dtype=np.float32)
                    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
                    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
                    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)

                    # Find the 2 principal axes (indices of the 2 largest scales per surfel)
                    ax_order = np.argsort(sc_b, axis=1)
                    ax1 = ax_order[:, 1]
                    ax2 = ax_order[:, 2]
                    idx_rep = np.repeat(np.arange(len(xyz_b)), n_extra)
                    rng = np.random.default_rng(42)
                    rad = 1.5 * np.sqrt(rng.uniform(0.0, 1.0, size=len(idx_rep))).astype(np.float32)
                    theta = rng.uniform(0.0, 2.0 * math.pi, size=len(idx_rep)).astype(np.float32)
                    u_loc = np.zeros((len(idx_rep), 3), dtype=np.float32)
                    rows = np.arange(len(idx_rep))
                    u_loc[rows, ax1[idx_rep]] = rad * np.cos(theta) * sc_b[idx_rep, ax1[idx_rep]]
                    u_loc[rows, ax2[idx_rep]] = rad * np.sin(theta) * sc_b[idx_rep, ax2[idx_rep]]
                    offsets = np.einsum("nij,nj->ni", R[idx_rep], u_loc)
                    xyz = np.concatenate([xyz, xyz_b[idx_rep] + offsets], axis=0)
                    rgb = np.concatenate([rgb, rgb_b[idx_rep]], axis=0)
            return xyz, rgb

    import trimesh

    geom = trimesh.load(ply_path, process=False)
    xyz = np.asarray(geom.vertices, dtype=np.float32)
    colors = getattr(geom, "colors", None)
    if colors is not None and len(colors) == len(xyz):
        rgb = np.asarray(colors[:, :3], dtype=np.float32)
        if rgb.size and rgb.max() > 1.0:
            rgb /= 255.0
    else:
        rgb = np.full_like(xyz, 0.65)
    return xyz, rgb


def load_any_pcd(path: Path, up_axis: str = "z", opacity_thresh: float = 0.35):
    suf = path.suffix.lower()
    if suf == ".npz":
        with np.load(path) as d:
            key_x = "points_xyz" if "points_xyz" in d else ("vertices" if "vertices" in d else "xyz")
            xyz = np.asarray(d[key_x], dtype=np.float32)
            key_c = "points_rgb" if "points_rgb" in d else ("colors" if "colors" in d else None)
            rgb = np.asarray(d[key_c], dtype=np.float32) if key_c else np.full_like(xyz, 0.65)
            if rgb.size and rgb.max() > 1.0:
                rgb /= 255.0
    elif suf == ".npy":
        arr = np.load(path).astype(np.float32)
        xyz = arr[:, :3]
        rgb = arr[:, 3:6] if arr.shape[1] >= 6 else np.full_like(xyz, 0.65)
        if rgb.size and rgb.max() > 1.0:
            rgb /= 255.0
    else:
        xyz, rgb = load_ply_xyz_rgb(path, opacity_thresh=opacity_thresh)

    if len(xyz) == 0:
        raise ValueError(f"Loaded empty point cloud from {path}")
    if up_axis.lower() == "y":
        xyz = y_up_to_z_up(xyz).astype(np.float32)
    return xyz, rgb


def estimate_room_yaw_deg(xyz: np.ndarray, z_floor: float, z_ceil: float) -> float:
    mid = xyz[(xyz[:, 2] > z_floor + 0.35) & (xyz[:, 2] < z_ceil - 0.35)]
    if len(mid) < 500:
        return 0.0
    rng = np.random.default_rng(0)
    if len(mid) > 40000:
        mid = mid[rng.choice(len(mid), 40000, replace=False)]
    xy = mid[:, :2]
    best_yaw, best_score = 0.0, -1.0
    for deg in np.arange(-45.0, 45.0, 0.5):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        xr = c * xy[:, 0] + s * xy[:, 1]
        yr = -s * xy[:, 0] + c * xy[:, 1]
        hx, _ = np.histogram(xr, bins=160)
        hy, _ = np.histogram(yr, bins=160)
        score = float((hx.astype(np.float64) ** 2).sum() + (hy.astype(np.float64) ** 2).sum())
        if score > best_score:
            best_score, best_yaw = score, float(deg)
    return best_yaw


def render_topdown_map(xyz_room: np.ndarray, rgb: np.ndarray, z_floor: float, z_ceil: float, out_path: Path):
    from PIL import Image, ImageDraw

    mask = (xyz_room[:, 2] >= z_floor - 0.05) & (xyz_room[:, 2] <= z_ceil - 0.25)
    pts, cols = xyz_room[mask], rgb[mask]
    if len(pts) == 0:
        return
    order = np.argsort(pts[:, 2])
    pts, cols = pts[order], cols[order]

    p05, p95 = np.percentile(pts[:, :2], [1, 99], axis=0)
    x0, y0 = math.floor((p05[0] - 0.4) * 2) / 2.0, math.floor((p05[1] - 0.4) * 2) / 2.0
    x1, y1 = math.ceil((p95[0] + 0.4) * 2) / 2.0, math.ceil((p95[1] + 0.4) * 2) / 2.0
    ppm = 220
    W = max(512, min(2200, int((x1 - x0) * ppm)))
    H = max(512, min(2200, int((y1 - y0) * ppm)))
    canvas = np.full((H, W, 3), 18, dtype=np.uint8)

    u = np.clip(((pts[:, 0] - x0) / max(x1 - x0, 1e-4) * (W - 1)).astype(np.int32), 0, W - 1)
    v = np.clip(((y1 - pts[:, 1]) / max(y1 - y0, 1e-4) * (H - 1)).astype(np.int32), 0, H - 1)
    canvas[v, u] = (np.clip(cols, 0, 1) * 255).astype(np.uint8)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    for gx in np.arange(math.ceil(x0 * 2) / 2.0, x1 + 1e-6, 0.5):
        px = int((gx - x0) / (x1 - x0) * (W - 1))
        draw.line([(px, 0), (px, H - 1)], fill=(210, 185, 60), width=1)
        draw.text((px + 3, 4), f"X={gx:.1f}", fill=(255, 230, 90))
    for gy in np.arange(math.ceil(y0 * 2) / 2.0, y1 + 1e-6, 0.5):
        py = int((y1 - gy) / (y1 - y0) * (H - 1))
        draw.line([(0, py), (W - 1, py)], fill=(210, 185, 60), width=1)
        draw.text((4, py + 2), f"Y={gy:.1f}", fill=(255, 230, 90))
    img.save(out_path)


def render_object_3view(xyz_norm: np.ndarray, out_path: Path, title: str = "partial_pcd"):
    from PIL import Image, ImageDraw

    S = 384
    canvas = np.full((S, S * 3, 3), 20, dtype=np.uint8)
    views = [("Front (X-Z)", (0, 2), (70, 220, 255)), ("Side (Y-Z)", (1, 2), (255, 130, 200)), ("Top (X-Y)", (0, 1), (255, 220, 80))]
    for i, (_, axes, col) in enumerate(views):
        xy = np.clip(xyz_norm[:, axes] + 0.5, 0.0, 1.0)
        u = (xy[:, 0] * (S - 1)).astype(np.int32) + i * S
        v = ((1.0 - xy[:, 1]) * (S - 1)).astype(np.int32)
        for du, dv in ((0, 0), (1, 0), (0, 1)):
            canvas[np.clip(v + dv, 0, S - 1), np.clip(u + du, 0, S * 3 - 1)] = col
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    for i, (lbl, _, _) in enumerate(views):
        d.text((i * S + 10, 8), f"{title} — {lbl}", fill=(240, 240, 240))
    img.save(out_path)


def denoise_object_pcd(xyz: np.ndarray, rgb: np.ndarray, k_nn: int = 16, std_ratio: float = 2.0):
    from scipy.spatial import cKDTree

    if len(xyz) < max(32, k_nn + 2):
        return xyz, rgb
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=k_nn + 1, workers=4)
    mean_d = dists[:, 1:].mean(axis=1)
    keep = mean_d <= float(mean_d.mean() + std_ratio * mean_d.std())
    return xyz[keep], rgb[keep]


def run_pi3x_video_ingest(input_path: Path, work_dir: Path, cfg: dict):
    """Step 0: lift unposed RGB video or single image via aha-3d Pi3X (or reuse an existing Pi3X output dir)."""
    if input_path.is_dir() and (input_path / "reference_samples.npz").is_file():
        pi3x_out = input_path
        print(f"[ingest:video] Reusing existing Pi3X directory: {pi3x_out}", flush=True)
    else:
        if not cfg.get("aha3d_repo"):
            raise ValueError("`aha3d_repo` is not set in runtime_config.json (required only for --mode video).")
        aha_repo = Path(cfg["aha3d_repo"])
        prep_py = cfg["environments"].get("prep_python") or sys.executable
        pi3x_ckpt = cfg["checkpoints"].get("pi3x_ckpt") or ""
        pi3x_upstream = cfg["checkpoints"].get("pi3x_upstream_dir") or str(aha_repo / ".runtime" / "pi3")
        reconstruct_py = aha_repo / "tools" / "pi3x" / "reconstruct.py"
        if not reconstruct_py.is_file():
            raise FileNotFoundError(f"Pi3X reconstruct script not found: {reconstruct_py}")
        if not pi3x_ckpt or not Path(pi3x_ckpt).is_file():
            raise FileNotFoundError(f"Pi3X checkpoint not found (`checkpoints.pi3x_ckpt`): {pi3x_ckpt!r}")
        if not Path(pi3x_upstream).is_dir():
            raise FileNotFoundError(f"Pi3X upstream directory not found (`checkpoints.pi3x_upstream_dir`): {pi3x_upstream!r}")
        if input_path.is_dir():
            raise ValueError(
                "Directory passed to --mode video has no reference_samples.npz. "
                "Pass a video/image file or a completed Pi3X output directory."
            )

        # Pi3X creates --output with exist_ok=False: run into a staging dir and swap atomically on success!
        pi3x_out = work_dir / "pi3x_prep"
        pi3x_tmp = work_dir / "pi3x_prep_tmp"
        if pi3x_tmp.exists():
            shutil.rmtree(pi3x_tmp)

        img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        in_flag = "--image" if input_path.suffix.lower() in img_exts else "--video"

        gpu = pick_best_gpu()
        env = clean_offline_env({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu} if gpu else None)
        cmd = [
            prep_py, str(reconstruct_py),
            in_flag, str(input_path),
            "--upstream", str(pi3x_upstream),
            "--checkpoint", str(pi3x_ckpt),
            "--output", str(pi3x_tmp),
        ]
        print(f"[ingest:video] Running Pi3X on GPU {gpu}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, env=env, check=True)
        if pi3x_out.exists():
            shutil.rmtree(pi3x_out)
        pi3x_tmp.rename(pi3x_out)

    ref_npz = pi3x_out / "reference_samples.npz"
    pred_npz = pi3x_out / "predictions.npz"
    cams_json = pi3x_out / "cameras.json"
    frames_dir = pi3x_out / "frames"
    if not ref_npz.is_file():
        raise RuntimeError(f"Pi3X did not produce {ref_npz}")

    # Convert Pi3X OpenCV cameras.json -> OpenGL transforms.json (supports both source_frame/c2w & frame_id/camera_to_world!)
    tf_out = None
    world_tf = None
    with np.load(ref_npz) as rd:
        if "world_transform" in rd:
            world_tf = np.asarray(rd["world_transform"], dtype=np.float64).tolist()

    if cams_json.is_file():
        cdata = json.loads(cams_json.read_text())
        if world_tf is None and "world_transform" in cdata:
            world_tf = np.asarray(cdata["world_transform"], dtype=np.float64).tolist()
        gl_flip = np.diag([1.0, -1.0, -1.0, 1.0])
        frames_out = []
        w0, h0, fx0, fy0, cx0, cy0 = 0, 0, 0.0, 0.0, 0.0, 0.0
        from PIL import Image

        for slot_i, fr in enumerate(cdata.get("frames", [])):
            fid = int(fr.get("source_frame", fr.get("frame_id", slot_i)))
            cand_names = [
                frames_dir / f"{fid:06d}.jpg",
                frames_dir / f"{fid:06d}.png",
                frames_dir / f"frame_{fid:04d}.png",
                frames_dir / f"frame_{fid:04d}.jpg",
            ]
            img_p = next((p for p in cand_names if p.is_file()), None)
            if img_p is None:
                cands = sorted(frames_dir.glob(f"*{fid:04d}*"))
                img_p = cands[0] if cands else cand_names[0]
            if w0 == 0 and img_p.is_file():
                with Image.open(img_p) as im:
                    w0, h0 = im.size
            K = np.asarray(fr["intrinsics"], dtype=np.float64)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            if fx0 == 0.0:
                fx0, fy0, cx0, cy0 = fx, fy, cx, cy
            c2w_cv = np.asarray(fr.get("c2w", fr.get("camera_to_world")), dtype=np.float64)
            c2w_gl = c2w_cv @ gl_flip
            frames_out.append({
                "slot": slot_i,
                "source_frame": fid,
                "file_path": str(img_p.resolve()),
                "transform_matrix": c2w_gl.tolist(),
                "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
            })
        tf_out = work_dir / "pi3x_transforms.json"
        tf_out.write_text(json.dumps({
            "w": w0, "h": h0, "fl_x": fx0, "fl_y": fy0, "cx": cx0, "cy": cy0,
            "scale_calibrated": False, "frames": frames_out,
        }, indent=2))
    return ref_npz, pred_npz if pred_npz.is_file() else None, world_tf, tf_out, frames_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("object-image", "object-pcd", "scene-pcd", "video"), required=True)
    ap.add_argument("--input", type=Path, required=True, help="Single RGB/RGBA image, partial PCD (.ply/.npz), scene .ply, or RGB video")
    ap.add_argument("--work-dir", type=Path, required=True, help="Output workspace directory for this real2sim run")
    ap.add_argument("--name", default="object_00", help="Object name (object-image / object-pcd mode)")
    ap.add_argument("--target-extent-m", type=float, default=0.60, help="Target metric max dimension in metres (object-image mode)")
    ap.add_argument("--up", choices=("z", "y"), default="z", help="Input up axis (converted to canonical +Z)")
    ap.add_argument("--yaw-deg", default="auto", help="Room yaw in deg for scene-pcd ('auto' or float)")
    ap.add_argument("--z-floor", type=float, default=None, help="Override floor/support Z datum (meters)")
    ap.add_argument("--z-ceil", type=float, default=None, help="Override ceiling Z datum (meters)")
    ap.add_argument("--transforms", type=Path, default=None, help="Optional transforms.json matching scene-pcd")
    ap.add_argument("--images-dir", type=Path, default=None, help="Optional RGB capture directory")
    ap.add_argument("--rgb-image", type=Path, default=None, help="Optional RGB crop for single-object PBR texturing")
    ap.add_argument("--opacity-thresh", type=float, default=0.35, help="3DGS opacity cutoff for splat.ply")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    work = ensure_dir(args.work_dir.expanduser().resolve())
    Q_in2z = UP_TO_Z[args.up.lower()]

    if args.mode == "object-image":
        src_img = args.input.expanduser().resolve()
        if not src_img.is_file():
            raise FileNotFoundError(f"Input image not found: {src_img}")
        support_z = float(args.z_floor) if args.z_floor is not None else 0.0
        obj_dir = ensure_dir(work / "objects" / args.name)
        from PIL import Image

        crop_out = obj_dir / "best_rgb_crop.png"
        with Image.open(src_img) as im:
            im.save(crop_out)
        tr = {
            "name": args.name,
            "mode": "object-image",
            "source_input": str(src_img),
            "target_extent_m": float(args.target_extent_m),
            "support_z": support_z,
            "init_yaw_deg": 0.0,
            "rgb_crop": str(crop_out),
        }
        (obj_dir / "transform.json").write_text(json.dumps(tr, indent=2))
        (work / "scene_meta.json").write_text(json.dumps({
            "mode": "object-image",
            "work_dir": str(work),
            "room_yaw_deg": 0.0,
            "z_floor": support_z,
            "metric_scale_calibrated": False,
        }, indent=2))
        manifest = {
            "mode": "object-image",
            "work_dir": str(work),
            "scene_meta": str(work / "scene_meta.json"),
            "objects": [{
                "name": args.name,
                "articulated": False,
                "dir": str(obj_dir),
                "partial_npz": None,
                "partial_world_npz": None,
                "transform_json": str(obj_dir / "transform.json"),
                "best_rgb_crop": str(crop_out),
                "rgb_crop": str(crop_out),
            }],
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[ingest:object-image] {args.name}: {src_img.name} -> {crop_out} (target_extent={args.target_extent_m:.3f}m)")
        return

    if args.mode == "object-pcd":
        xyz, rgb = load_any_pcd(args.input.expanduser().resolve(), up_axis=args.up, opacity_thresh=args.opacity_thresh)
        raw_n = len(xyz)
        xyz, rgb = denoise_object_pcd(xyz, rgb)
        lo, hi = xyz.min(axis=0).copy(), xyz.max(axis=0).copy()
        # Honor explicit --z-floor in object-pcd mode for support-constrained amodal normalization!
        support_z = float(args.z_floor) if args.z_floor is not None else float(lo[2])
        am_lo = lo.copy()
        am_lo[2] = min(am_lo[2], support_z)
        center = 0.5 * (am_lo + hi)
        extent = float((hi - am_lo).max())
        scale = 0.99999 / max(extent, 1e-6)
        xyz_norm = ((xyz - center) * scale).astype(np.float32)

        obj_dir = ensure_dir(work / "objects" / args.name)
        np.savez(obj_dir / "partial_norm.npz", points_xyz=xyz_norm, points_rgb=rgb.astype(np.float32))
        np.savez(obj_dir / "partial_world.npz", points_xyz=xyz.astype(np.float32), points_rgb=rgb.astype(np.float32))
        render_object_3view(xyz_norm, obj_dir / "partial_preview.png", title=args.name)

        tr = {
            "name": args.name,
            "mode": "object-pcd",
            "source_input": str(args.input.resolve()),
            "raw_points": int(raw_n),
            "clean_points": int(len(xyz)),
            "bbox_world_min": am_lo.tolist(),
            "bbox_world_max": hi.tolist(),
            "amodal_center": center.tolist(),
            "amodal_extent": extent,
            "norm_scale": scale,
            "support_z": support_z,
            "rgb_crop": str(args.rgb_image.resolve()) if args.rgb_image else None,
        }
        (obj_dir / "transform.json").write_text(json.dumps(tr, indent=2))
        # Persist scene_meta.json in object-pcd mode too so Stage 5 knows the exact floor datum!
        (work / "scene_meta.json").write_text(json.dumps({
            "mode": "object-pcd",
            "work_dir": str(work),
            "room_yaw_deg": 0.0,
            "z_floor": support_z,
            "input_to_zup_matrix": Q_in2z.tolist(),
            "metric_scale_calibrated": True,
        }, indent=2))
        manifest = {
            "mode": "object-pcd",
            "work_dir": str(work),
            "scene_meta": str(work / "scene_meta.json"),
            "objects": [{
                "name": args.name,
                "articulated": False,
                "dir": str(obj_dir),
                "partial_npz": str(obj_dir / "partial_norm.npz"),
                "partial_world_npz": str(obj_dir / "partial_world.npz"),
                "transform_json": str(obj_dir / "transform.json"),
                "rgb_crop": tr["rgb_crop"],
            }],
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[ingest:object-pcd] {args.name}: {raw_n:,} -> {len(xyz):,} pts, extent={extent:.3f}m, z_floor={support_z:.3f}m -> {obj_dir}")
        return

    # Scene-PCD or Video mode
    pcd_path = args.input.expanduser().resolve()
    transforms_path = args.transforms.expanduser().resolve() if args.transforms else None
    images_dir = args.images_dir.expanduser().resolve() if args.images_dir else None
    scale_calibrated = True

    pi3x_pred_npz = None
    pi3x_world_tf = None
    if args.mode == "video":
        pcd_path, pi3x_pred_npz, pi3x_world_tf, tf_pi3x, fr_pi3x = run_pi3x_video_ingest(pcd_path, work, cfg)
        if transforms_path is None:
            transforms_path = tf_pi3x
        if images_dir is None:
            images_dir = fr_pi3x
        scale_calibrated = False
        # Pi3X world alignment is already +Z up (gravity aligned)
        Q_in2z = np.eye(3, dtype=np.float64)

    xyz_w, rgb = load_any_pcd(pcd_path, up_axis=("z" if args.mode == "video" else args.up), opacity_thresh=args.opacity_thresh)
    p02, p98 = np.percentile(xyz_w[:, 2], [2, 98])
    hist, edges = np.histogram(xyz_w[:, 2], bins=200, range=(p02 - 0.1, p98 + 0.1))
    mid_bin = len(hist) // 2
    z_floor = args.z_floor if args.z_floor is not None else float(0.5 * (edges[np.argmax(hist[:mid_bin])] + edges[np.argmax(hist[:mid_bin]) + 1]))
    z_ceil = args.z_ceil if args.z_ceil is not None else float(np.percentile(xyz_w[:, 2], 99.0))

    yaw_deg = estimate_room_yaw_deg(xyz_w, z_floor, z_ceil) if str(args.yaw_deg).lower() == "auto" else float(args.yaw_deg)
    R_w2r = rot_z(-math.radians(yaw_deg))
    xyz_room = (xyz_w @ R_w2r.T).astype(np.float32)

    np.savez(work / "scene_points_room.npz", points_xyz=xyz_room, points_rgb=rgb.astype(np.float32))
    render_topdown_map(xyz_room, rgb, z_floor, z_ceil, work / "topdown_map.png")

    p05, p95 = np.percentile(xyz_room, [2, 98], axis=0)
    meta = {
        "mode": args.mode,
        "work_dir": str(work),
        "source_pcd": str(pcd_path),
        "num_points": int(len(xyz_room)),
        "room_yaw_deg": yaw_deg,
        "z_floor": z_floor,
        "z_ceil": z_ceil,
        "input_to_zup_matrix": Q_in2z.tolist(),
        "metric_scale_calibrated": scale_calibrated,
        "room_p02_p98": {"min": p05.tolist(), "max": p95.tolist()},
        "transforms_json": str(transforms_path) if transforms_path else None,
        "images_dir": str(images_dir) if images_dir else None,
        "pi3x_predictions_npz": str(pi3x_pred_npz) if pi3x_pred_npz else None,
        "pi3x_world_transform": pi3x_world_tf,
        "scene_points_room_npz": str(work / "scene_points_room.npz"),
        "topdown_map": str(work / "topdown_map.png"),
    }
    (work / "scene_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ingest:{args.mode}] {len(xyz_room):,} pts | yaw={yaw_deg:.2f} deg | floor={z_floor:.3f}m ceil={z_ceil:.3f}m | calibrated={scale_calibrated}")
    print(f"  topdown_map -> {work / 'topdown_map.png'}")
    print(f"  scene_meta  -> {work / 'scene_meta.json'}")


if __name__ == "__main__":
    main()
