#!/usr/bin/env python3
"""Stage 2: Extract clean, denoised, support-constrained partial point clouds + best RGB crops per object.

Reads <work_dir>/scene_meta.json + an agent-authored objects_spec.json, crops each object's 3D points
from scene_points_room.npz (trimming floor/wall surfaces to avoid background bleed), removes flying
outliers & stray neighbor fragments, applies support-constrained amodal normalization into [-0.5, 0.5]^3
(+Z up, pure XYZ for Utonia), selects the sharpest frontal RGB crop from transforms.json (if available),
and renders an objects_partial_qa.jpg contact sheet for visual QA before Stage 3!

objects_spec.json format:
{
  "objects": [
    {
      "name": "nightstand_west",
      "category": "nightstand",
      "bbox_room": [1.83, 2.29, -0.97, -0.55, 0.355, 0.80],
      "support_z": 0.355,
      "backed_walls": ["y_min"],
      "articulated": true
    }
  ]
}
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ensure_dir, rot_z


def denoise_and_cluster(xyz: np.ndarray, rgb: np.ndarray, k_nn: int = 16, std_ratio: float = 1.8,
                        cluster_radius: float = 0.055, min_cluster_frac: float = 0.08):
    """Statistical outlier removal + Euclidean connected-component filtering to drop neighbor bleed."""
    if len(xyz) < 40:
        return xyz, rgb
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=min(k_nn + 1, len(xyz)), workers=4)
    mean_d = dists[:, 1:].mean(axis=1)
    keep = mean_d <= (mean_d.mean() + std_ratio * mean_d.std())
    xyz, rgb = xyz[keep], rgb[keep]
    if len(xyz) < 40:
        return xyz, rgb

    # Downsample to 1.5 cm voxel grid for fast connected-component clustering
    v_idx = np.floor(xyz / 0.015).astype(np.int64)
    uniq, inv = np.unique(v_idx, axis=0, return_inverse=True)
    v_centers = (uniq + 0.5) * 0.015
    vtree = cKDTree(v_centers)
    pairs = vtree.query_pairs(r=cluster_radius, output_type="ndarray")
    if len(pairs) > 0:
        n_v = len(v_centers)
        g = coo_matrix(
            (np.ones(2 * len(pairs), dtype=np.int8),
             (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
            shape=(n_v, n_v),
        )
        n_comp, labels = connected_components(g, directed=False)
        pt_labels = labels[inv]
        counts = np.bincount(pt_labels, minlength=n_comp)
        largest = int(counts.max())
        valid = counts >= max(20, int(min_cluster_frac * largest))
        keep_c = valid[pt_labels]
        if keep_c.sum() >= 30:
            xyz, rgb = xyz[keep_c], rgb[keep_c]
    return xyz, rgb


def select_best_rgb_crop(bbox_room, yaw_deg: float, transforms_path: Path | None, images_dir: Path | None,
                         out_crop: Path, scene_xyz_room: np.ndarray | None = None,
                         backed_walls: set[str] | None = None, Q_in2z: np.ndarray | None = None):
    """Project the 3D room bounding box into every capture frame and crop the sharpest, unoccluded frontal view."""
    if not transforms_path or not transforms_path.is_file():
        return None
    tf = json.loads(transforms_path.read_text())
    frames = tf.get("frames", [])
    if not frames:
        return None
    W, H = int(tf["w"]), int(tf["h"])
    fl_x0, fl_y0 = float(tf["fl_x"]), float(tf["fl_y"])
    cx0, cy0 = float(tf["cx"]), float(tf["cy"])
    base_dir = images_dir if (images_dir and images_dir.is_dir()) else transforms_path.parent
    Q = np.eye(4, dtype=np.float64)
    if Q_in2z is not None:
        Q[:3, :3] = np.asarray(Q_in2z, dtype=np.float64)

    x0, x1, y0, y1, z0, z1 = bbox_room
    obj_cen_r = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)], dtype=np.float64)
    obj_rad = 0.5 * math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
    corners_room = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    R_r2w = rot_z(math.radians(yaw_deg))
    R_w2r = R_r2w.T
    corners_w = corners_room @ R_r2w.T
    corners_wh = np.concatenate([corners_w, np.ones((8, 1))], axis=1)

    # Subsample scene points outside the object's own bbox for fast 3D ray-occlusion check
    occ_pts = None
    if scene_xyz_room is not None and len(scene_xyz_room) > 0:
        out_m = ~(
            (scene_xyz_room[:, 0] >= x0 - 0.08) & (scene_xyz_room[:, 0] <= x1 + 0.08)
            & (scene_xyz_room[:, 1] >= y0 - 0.08) & (scene_xyz_room[:, 1] <= y1 + 0.08)
            & (scene_xyz_room[:, 2] >= z0 - 0.08) & (scene_xyz_room[:, 2] <= z1 + 0.08)
        )
        cand = scene_xyz_room[out_m]
        if len(cand) > 35000:
            rng = np.random.default_rng(0)
            cand = cand[rng.choice(len(cand), 35000, replace=False)]
        occ_pts = cand.astype(np.float64)

    # Preferred front-facing direction away from backed_walls
    front_dir = np.zeros(3, dtype=np.float64)
    if backed_walls:
        if "x_min" in backed_walls: front_dir[0] += 1.0
        if "x_max" in backed_walls: front_dir[0] -= 1.0
        if "y_min" in backed_walls: front_dir[1] += 1.0
        if "y_max" in backed_walls: front_dir[1] -= 1.0
        fn = float(np.linalg.norm(front_dir))
        if fn > 1e-6:
            front_dir /= fn

    best_score, best_info = -1e9, None
    for fr in frames:
        # Apply input-to-Z-up transform Q to the world side of c2w (fixes --up y camera alignment!)
        c2w = Q @ np.asarray(fr["transform_matrix"], dtype=np.float64)
        fl_x = float(fr.get("fl_x", fl_x0))
        fl_y = float(fr.get("fl_y", fl_y0))
        cx = float(fr.get("cx", cx0))
        cy = float(fr.get("cy", cy0))
        cam_r = (c2w[:3, 3] @ R_w2r.T)
        w2c = np.linalg.inv(c2w)
        pc = (w2c @ corners_wh.T).T[:, :3]
        z_cv = -pc[:, 2]
        if (z_cv < 0.25).any():
            continue
        u = fl_x * (pc[:, 0] / z_cv) + cx
        v = fl_y * (-pc[:, 1] / z_cv) + cy
        in_u = (u >= 0) & (u < W)
        in_v = (v >= 0) & (v < H)
        vis_frac = float((in_u & in_v).mean())
        if vis_frac < 0.75:
            continue
        u0, u1 = max(0.0, float(u.min())), min(float(W - 1), float(u.max()))
        v0, v1 = max(0.0, float(v.min())), min(float(H - 1), float(v.max()))
        area = (u1 - u0) * (v1 - v0)
        if area < 5000:
            continue

        # 3D ray-occlusion penalty: count scene points inside a 14 cm cylinder along cam -> obj
        ray = obj_cen_r - cam_r
        dist = float(np.linalg.norm(ray))
        ray_u = ray / max(dist, 1e-6)
        occ_pen = 0.0
        if occ_pts is not None and dist > obj_rad + 0.20:
            rel = occ_pts - cam_r
            proj = rel @ ray_u
            in_seg = (proj > 0.25) & (proj < dist - obj_rad * 0.85)
            if in_seg.any():
                perp2 = np.sum((rel[in_seg] - proj[in_seg, None] * ray_u[None, :]) ** 2, axis=1)
                n_block = int((perp2 < (0.14 ** 2)).sum())
                occ_pen = min(4.0, n_block / 25.0)

        # Prefer closer, unoccluded, front-facing views
        front_bonus = float(np.dot(-ray_u, front_dir)) if np.linalg.norm(front_dir) > 0.5 else 0.0
        center_dist = math.hypot((0.5 * (u0 + u1) - cx) / W, (0.5 * (v0 + v1) - cy) / H)
        dist_score = -0.35 * dist
        score = vis_frac * 2.5 + front_bonus * 1.2 + dist_score - 0.8 * center_dist - occ_pen * 1.5
        if score > best_score:
            fpath = Path(fr["file_path"])
            img_path = fpath if fpath.is_file() else (base_dir / fpath)
            if not img_path.is_file() and images_dir:
                img_path = images_dir / fpath.name
            if img_path.is_file():
                best_score = score
                best_info = (img_path, (u0, v0, u1, v1), fr.get("file_path", img_path.name))

    if best_info is None:
        return None
    img_path, (u0, v0, u1, v1), rel_name = best_info
    im = Image.open(img_path).convert("RGB")
    pad_x = 0.14 * (u1 - u0)
    pad_y = 0.14 * (v1 - v0)
    box = (
        int(max(0, u0 - pad_x)),
        int(max(0, v0 - pad_y)),
        int(min(im.width, u1 + pad_x)),
        int(min(im.height, v1 + pad_y)),
    )
    im.crop(box).save(out_crop)
    return {"crop_path": str(out_crop), "source_frame": str(img_path), "crop_box": list(box)}


def render_3view_tile(xyz_norm: np.ndarray, rgb_crop_path: str | None, name: str):
    S = 280
    canvas = np.full((S, S * 4, 3), 18, dtype=np.uint8)
    views = [("Front X-Z", (0, 2), (70, 220, 255)), ("Side Y-Z", (1, 2), (255, 130, 200)), ("Top X-Y", (0, 1), (255, 220, 80))]
    for i, (_, axes, col) in enumerate(views):
        xy = np.clip(xyz_norm[:, axes] + 0.5, 0.0, 1.0)
        u = (xy[:, 0] * (S - 1)).astype(np.int32) + i * S
        v = ((1.0 - xy[:, 1]) * (S - 1)).astype(np.int32)
        for du, dv in ((0, 0), (1, 0), (0, 1)):
            canvas[np.clip(v + dv, 0, S - 1), np.clip(u + du, 0, S * 3 - 1)] = col
    img = Image.fromarray(canvas)
    if rgb_crop_path and Path(rgb_crop_path).is_file():
        crop = Image.open(rgb_crop_path).convert("RGB")
        crop.thumbnail((S - 8, S - 28), Image.Resampling.LANCZOS)
        img.paste(crop, (S * 3 + (S - crop.width) // 2, 24 + (S - 28 - crop.height) // 2))
    d = ImageDraw.Draw(img)
    for i, (lbl, _, _) in enumerate(views):
        d.text((i * S + 8, 6), f"{name} | {lbl}", fill=(240, 240, 240))
    d.text((S * 3 + 8, 6), f"{name} | Best RGB Crop", fill=(130, 245, 175))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--objects-spec", type=Path, required=True, help="JSON listing objects & room bounding boxes")
    ap.add_argument("--support-trim", type=float, default=0.018, help="Meters trimmed above support_z to drop floor/table points")
    ap.add_argument("--wall-trim", type=float, default=0.022, help="Meters trimmed inside backed_walls to drop drywall points")
    ap.add_argument("--pcd-source", choices=("auto", "best-frame", "scene"), default="auto",
                    help="auto: use Pi3X best single-frame dense depth when pi3x_predictions_npz is present (matches training); else scene_points_room.npz")
    ap.add_argument("--max-points", type=int, default=8192, help="Max points saved per partial_norm.npz (default 8192)")
    args = ap.parse_args()

    work = args.work_dir.expanduser().resolve()
    meta = json.loads((work / "scene_meta.json").read_text())
    spec = json.loads(args.objects_spec.expanduser().resolve().read_text())
    data = np.load(meta["scene_points_room_npz"])
    scene_xyz = data["points_xyz"]
    scene_rgb = data["points_rgb"]

    tf_path = Path(meta["transforms_json"]) if meta.get("transforms_json") else None
    img_dir = Path(meta["images_dir"]) if meta.get("images_dir") else None
    yaw_deg = float(meta["room_yaw_deg"])
    z_floor = float(meta["z_floor"])

    # Load Pi3X per-frame dense pointmaps once if available and requested (single-view first-surface matches training!)
    pi3x_frames_room = None
    pi3x_pred_path = Path(meta["pi3x_predictions_npz"]) if meta.get("pi3x_predictions_npz") else None
    if args.pcd_source in ("auto", "best-frame") and pi3x_pred_path and pi3x_pred_path.is_file() and meta.get("pi3x_world_transform"):
        W_tf = np.asarray(meta["pi3x_world_transform"], dtype=np.float64)
        R_w2r = rot_z(-math.radians(yaw_deg))
        M_p2r = R_w2r @ W_tf[:3, :3]
        t_p2r = R_w2r @ W_tf[:3, 3]
        with np.load(pi3x_pred_path) as pd:
            pts_all = pd["points"]        # (N, H, W, 3)
            conf_all = pd["conf"][..., 0]
            non_edge_all = pd["non_edge"]
        pi3x_frames_room = []
        for fi in range(pts_all.shape[0]):
            c_thr = float(np.percentile(conf_all[fi], 25.0))
            valid = non_edge_all[fi] & (conf_all[fi] >= c_thr)
            pf = (pts_all[fi][valid].astype(np.float64) @ M_p2r.T + t_p2r).astype(np.float32)
            pi3x_frames_room.append(pf)
        print(f"[extract] Loaded {len(pi3x_frames_room)} Pi3X per-frame dense pointmaps for single-view extraction", flush=True)

    manifest_objs = []
    qa_tiles = []

    for item in spec["objects"]:
        name = item["name"]
        x0, x1, y0, y1, z0, z1 = [float(v) for v in item["bbox_room"]]
        support_z = float(item.get("support_z", z0 if z0 > z_floor + 0.05 else z_floor))
        backed = set(item.get("backed_walls", []))

        # Trim floor/support plane and backed wall planes to avoid background point leakage
        cx0 = x0 + (args.wall_trim if "x_min" in backed else 0.0)
        cx1 = x1 - (args.wall_trim if "x_max" in backed else 0.0)
        cy0 = y0 + (args.wall_trim if "y_min" in backed else 0.0)
        cy1 = y1 - (args.wall_trim if "y_max" in backed else 0.0)
        cz0 = max(z0, support_z + args.support_trim)

        obj_src = item.get("pcd_source", args.pcd_source)
        use_pi3x_single = (pi3x_frames_room is not None) and (obj_src in ("auto", "best-frame", "best_frame"))
        selected_pi3x_slot = None

        if use_pi3x_single:
            frame_hits = []
            box_dx = max(cx1 - cx0, 1e-3)
            box_dy = max(cy1 - cy0, 1e-3)
            box_dz = max(z1 - cz0, 1e-3)
            for fi, pf in enumerate(pi3x_frames_room):
                m_f = (
                    (pf[:, 0] >= cx0) & (pf[:, 0] <= cx1)
                    & (pf[:, 1] >= cy0) & (pf[:, 1] <= cy1)
                    & (pf[:, 2] >= cz0) & (pf[:, 2] <= z1)
                )
                cnt = int(m_f.sum())
                if cnt >= 250:
                    sub = pf[m_f]
                    # Score frames by 3D volumetric coverage (especially vertical Z-span!) so we prefer 3/4 frontal
                    # views seeing both top + front/sides rather than pure top-down views that miss vertical faces!
                    sp = np.percentile(sub, 97, axis=0) - np.percentile(sub, 3, axis=0)
                    cov_x = min(1.0, float(sp[0]) / box_dx)
                    cov_y = min(1.0, float(sp[1]) / box_dy)
                    cov_z = min(1.0, float(sp[2]) / box_dz)
                    vol_score = (0.15 + cov_z) ** 2 * (0.2 + cov_x) * (0.2 + cov_y) * math.sqrt(min(cnt, 10000))
                    frame_hits.append((vol_score, cov_z, cnt, fi, sub))
            frame_hits.sort(key=lambda t: t[0], reverse=True)
            if frame_hits:
                best_vol, best_cz, best_cnt, best_fi, best_sub = frame_hits[0]
                selected_pi3x_slot = int(best_fi)
                raw_xyz = best_sub
                # If single best view misses vertical faces (cov_z < 0.45) or is sparse (< 1500 pts),
                # complement with the highest-Z-coverage alternate frame (or fused scene cloud for large objects)
                if (best_cz < 0.45 or len(raw_xyz) < 1500) and len(frame_hits) > 1:
                    alt = max(frame_hits[1:6], key=lambda t: t[1])
                    raw_xyz = np.concatenate([raw_xyz, alt[4]], axis=0)
                raw_rgb = np.full_like(raw_xyz, 0.65)
            else:
                use_pi3x_single = False

        if not use_pi3x_single:
            m = (
                (scene_xyz[:, 0] >= cx0) & (scene_xyz[:, 0] <= cx1)
                & (scene_xyz[:, 1] >= cy0) & (scene_xyz[:, 1] <= cy1)
                & (scene_xyz[:, 2] >= cz0) & (scene_xyz[:, 2] <= z1)
            )
            raw_xyz, raw_rgb = scene_xyz[m], scene_rgb[m]
            if len(raw_xyz) < 30:
                print(f"[WARN] {name}: only {len(raw_xyz)} points inside bbox, relaxing trims!")
                m = (
                    (scene_xyz[:, 0] >= x0) & (scene_xyz[:, 0] <= x1)
                    & (scene_xyz[:, 1] >= y0) & (scene_xyz[:, 1] <= y1)
                    & (scene_xyz[:, 2] >= z0) & (scene_xyz[:, 2] <= z1)
                )
                raw_xyz, raw_rgb = scene_xyz[m], scene_rgb[m]
            if len(raw_xyz) == 0:
                raise ValueError(f"Object {name!r} has 0 points inside bbox_room={item['bbox_room']}; check coordinates in topdown_map.png")

        # Keep single-view density crisp: subsample raw > 24k before k-NN denoising, then cap at max_points (8192)
        if len(raw_xyz) > 24000:
            rng_pre = np.random.default_rng(0)
            sel_pre = rng_pre.choice(len(raw_xyz), 24000, replace=False)
            raw_xyz, raw_rgb = raw_xyz[sel_pre], raw_rgb[sel_pre]

        xyz, rgb = denoise_and_cluster(
            raw_xyz, raw_rgb,
            cluster_radius=float(item.get("cluster_radius", 0.045 if use_pi3x_single else 0.055)),
            min_cluster_frac=float(item.get("min_cluster_frac", 0.12 if use_pi3x_single else 0.08)),
        )
        if args.max_points > 0 and len(xyz) > args.max_points:
            rng_cap = np.random.default_rng(0)
            sel_cap = rng_cap.choice(len(xyz), args.max_points, replace=False)
            xyz, rgb = xyz[sel_cap], rgb[sel_cap]

        # Support-constrained AMODAL bounding box (solves partial-vs-full normalization bias!)
        p_lo = np.percentile(xyz, 0.5, axis=0)
        p_hi = np.percentile(xyz, 99.5, axis=0)
        # Drop extreme 0.5% stray edge outliers before normalization so one wall sliver never stretches the box
        in_p = np.all((xyz >= p_lo - 0.015) & (xyz <= p_hi + 0.015), axis=1)
        if in_p.sum() >= max(60, int(0.85 * len(xyz))):
            xyz, rgb = xyz[in_p], rgb[in_p]
        am_lo = xyz.min(axis=0).copy()
        am_hi = xyz.max(axis=0).copy()
        am_lo[2] = min(am_lo[2], support_z)  # anchor bottom cleanly to support surface!
        if "x_min" in backed:
            am_lo[0] = min(am_lo[0], x0)
        if "x_max" in backed:
            am_hi[0] = max(am_hi[0], x1)
        if "y_min" in backed:
            am_lo[1] = min(am_lo[1], y0)
        if "y_max" in backed:
            am_hi[1] = max(am_hi[1], y1)

        # Ensure points stay strictly inside [-0.5, 0.5]^3 after normalization
        tight_lo = np.minimum(am_lo, xyz.min(axis=0))
        tight_hi = np.maximum(am_hi, xyz.max(axis=0))
        amodal_center = 0.5 * (tight_lo + tight_hi)
        amodal_extent = float((tight_hi - tight_lo).max())
        norm_scale = 0.99999 / max(amodal_extent, 1e-6)
        xyz_norm = ((xyz - amodal_center) * norm_scale).astype(np.float32)

        obj_dir = ensure_dir(work / "objects" / name)
        np.savez(obj_dir / "partial_norm.npz", points_xyz=xyz_norm, points_rgb=rgb.astype(np.float32))
        np.savez(obj_dir / "partial_world.npz", points_xyz=xyz.astype(np.float32), points_rgb=rgb.astype(np.float32))

        Q_in2z = np.asarray(meta.get("input_to_zup_matrix", np.eye(3).tolist()), dtype=np.float64)
        crop_info = select_best_rgb_crop(
            [x0, x1, y0, y1, z0, z1], yaw_deg, tf_path, img_dir, obj_dir / "best_rgb_crop.png",
            scene_xyz_room=scene_xyz, backed_walls=backed, Q_in2z=Q_in2z,
        )
        crop_path = crop_info["crop_path"] if crop_info else None
        tile = render_3view_tile(xyz_norm, crop_path, name)
        tile.save(obj_dir / "partial_preview.png")
        qa_tiles.append(tile)

        tr = {
            "name": name,
            "category": item.get("category", "object"),
            "articulated": bool(item.get("articulated", False)),
            "pcd_source_used": f"pi3x_frame_{selected_pi3x_slot}" if use_pi3x_single else "scene_points_room",
            "bbox_room": [x0, x1, y0, y1, z0, z1],
            "backed_walls": sorted(backed),
            "support_z": support_z,
            "raw_points": int(len(raw_xyz)),
            "clean_points": int(len(xyz)),
            "amodal_min": tight_lo.tolist(),
            "amodal_max": tight_hi.tolist(),
            "amodal_center": amodal_center.tolist(),
            "amodal_extent": amodal_extent,
            "norm_scale": norm_scale,
            "room_yaw_deg": yaw_deg,
            "rgb_crop": crop_path,
            "rgb_crop_meta": crop_info,
        }
        (obj_dir / "transform.json").write_text(json.dumps(tr, indent=2))
        manifest_objs.append({
            "name": name,
            "category": tr["category"],
            "articulated": tr["articulated"],
            "dir": str(obj_dir),
            "partial_npz": str(obj_dir / "partial_norm.npz"),
            "partial_world_npz": str(obj_dir / "partial_world.npz"),
            "transform_json": str(obj_dir / "transform.json"),
            "rgb_crop": crop_path,
        })
        print(f"[extract] {name:22s}: {len(raw_xyz):5d} -> {len(xyz):5d} pts ({tr['pcd_source_used']}) | amodal_ext={amodal_extent:.3f}m | crop={'OK' if crop_path else 'none'}")

    if qa_tiles:
        w, h = qa_tiles[0].size
        sheet = Image.new("RGB", (w, h * len(qa_tiles) + 4 * len(qa_tiles)), (10, 10, 12))
        for i, t in enumerate(qa_tiles):
            sheet.paste(t, (0, i * (h + 4)))
        qa_path = work / "objects_partial_qa.jpg"
        sheet.save(qa_path, quality=92)
        print(f"[extract] QA contact sheet -> {qa_path}")

    manifest = {
        "mode": meta["mode"],
        "work_dir": str(work),
        "scene_meta": str(work / "scene_meta.json"),
        "objects": manifest_objs,
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[extract] Wrote manifest ({len(manifest_objs)} objects) -> {work / 'manifest.json'}")


if __name__ == "__main__":
    main()
