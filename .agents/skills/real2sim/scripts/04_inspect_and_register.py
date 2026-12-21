#!/usr/bin/env python3
"""Stage 4: Constrained Partial-to-Full Registration (+Z up locked) & Deterministic Part-Seam PCA Analysis.

For one or all objects in <work_dir>/manifest.json:
  1. Loads the generated res512 mesh & chosen K (default: auto best_k, or --k), validating --merge-groups
     as an exact disjoint partition covering all part IDs.
  2. Converts Y-up OBJ mesh -> internal +Z-up and aligns it back onto the raw metric partial point cloud
     via bounded Sim(3) registration (optimizing scale, translation, and bounded yaw via tanh while locking +Z up),
     measures exact point-to-triangle distance via trimesh.proximity.closest_point, and logs signed_support_gap_cm.
  3. Computes deterministic part-seam geometry (`seam_report.json`) in the EXACT Y-up OBJ mesh frame
     expected by parts_to_sim.py, projecting hinge edge candidates onto actual child/seam
     mesh vertices (zero floating off-mesh AABB corners!) and reporting pivot_to_mesh_dist_mm.
  4. Writes or safely refreshes `joint_spec.json` (preserving user-authored joints while updating scale,
     parts_dir, and world_placement if link mesh names match).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from _common import clean_offline_env, ensure_dir, load_runtime_config, rot_z, y_up_to_z_up


def _maybe_reexec():
    if os.environ.get("_REAL2SIM_IN_SIM_ENV") == "1":
        return
    cfg_arg = None
    for i, a in enumerate(sys.argv):
        if a == "--config" and i + 1 < len(sys.argv):
            cfg_arg = sys.argv[i + 1]
    cfg = load_runtime_config(cfg_arg)
    target_py = Path(cfg["environments"]["sim_python"]).resolve()
    cur_py = Path(sys.executable).resolve()
    if cur_py != target_py and target_py.is_file():
        env = clean_offline_env({"_REAL2SIM_IN_SIM_ENV": "1"})
        os.execvpe(str(target_py), [str(target_py), *sys.argv], env)


_maybe_reexec()

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.spatial import cKDTree


def sample_mesh_surface(mesh_zup: trimesh.Trimesh, n: int = 12000, seed: int = 0) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh_zup, n, seed=seed)
    return np.asarray(pts, dtype=np.float64)


def register_partial_to_mesh(mesh_zup: trimesh.Trimesh, partial_world_xyz: np.ndarray,
                             init_center: np.ndarray, init_scale: float, support_z: float | None,
                             max_yaw_deg: float = 20.0, init_yaw_deg: float = 0.0):
    """Bounded Sim(3) registration (+Z up locked) with exact final point-to-triangle distance metric."""
    if len(partial_world_xyz) < 4:
        raise ValueError(f"Need >= 4 partial points for registration, got {len(partial_world_xyz)}")

    surf = sample_mesh_surface(mesh_zup, n=14000, seed=0)
    rng = np.random.default_rng(0)
    pcd = partial_world_xyz.astype(np.float64)
    if len(pcd) > 4000:
        pcd = pcd[rng.choice(len(pcd), 4000, replace=False)]

    s0 = 1.0 / max(init_scale, 1e-6)
    c0 = np.asarray(init_center, dtype=np.float64)
    z_mesh_min = float(mesh_zup.vertices[:, 2].min())
    init_yaw_rad = math.radians(float(init_yaw_deg))
    max_yaw_rad = math.radians(max(0.5, float(max_yaw_deg)))
    tree = cKDTree(surf)

    def decode_params(params):
        log_s, dx, dy, dz, yaw_raw = params
        s = s0 * math.exp(0.45 * math.tanh(log_s / 0.45))
        t = c0 + np.array([dx, dy, dz], dtype=np.float64)
        yaw_rad = init_yaw_rad + max_yaw_rad * math.tanh(yaw_raw)
        return s, t, yaw_rad

    def loss(params):
        s, t, yaw_rad = decode_params(params)
        R_inv = rot_z(-yaw_rad)
        p_in_m = ((pcd - t) @ R_inv.T) / s
        dists, _ = tree.query(p_in_m, workers=4)
        d_m = dists * s
        # Safe trimmed mean index (fixes kth out-of-bounds for small clouds!)
        keep_n = max(1, min(len(d_m), int(round(0.85 * len(d_m)))))
        d_trim = np.partition(d_m, keep_n - 1)[:keep_n]
        err = float(np.mean(d_trim ** 2))
        if support_z is not None:
            mesh_bottom_w = z_mesh_min * s + t[2]
            err += 0.35 * ((mesh_bottom_w - support_z) ** 2)
        err += 1e-4 * (math.log(s / s0) ** 2) + 5e-4 * ((yaw_rad - init_yaw_rad) ** 2)
        return err

    best_x = np.zeros(5)
    best_v = loss(best_x)
    for frac in np.linspace(-0.85, 0.85, 9):
        x_try = np.array([0.0, 0.0, 0.0, 0.0, math.atanh(frac)])
        v = loss(x_try)
        if v < best_v:
            best_v, best_x = v, x_try

    res = minimize(loss, best_x, method="Powell", options={"maxiter": 140, "ftol": 1e-6})
    s_opt, t_opt, yaw_rad = decode_params(res.x)

    # Support-plane bottom check & snap (log signed gap before/after!)
    raw_bottom_w = z_mesh_min * s_opt + t_opt[2]
    signed_gap_pre_cm = float((raw_bottom_w - support_z) * 100.0) if support_z is not None else 0.0
    snapped = False
    if support_z is not None and abs(raw_bottom_w - support_z) < 0.06:
        t_opt[2] += (support_z + 0.002) - raw_bottom_w
        snapped = True
    final_bottom_w = z_mesh_min * s_opt + t_opt[2]
    signed_gap_post_cm = float((final_bottom_w - support_z) * 100.0) if support_z is not None else 0.0

    # Exact point-to-triangle distance metric via trimesh.proximity.closest_point (rtree-backed)
    R_inv = rot_z(-yaw_rad)
    pcd_eval = pcd if len(pcd) <= 1000 else pcd[rng.choice(len(pcd), 1000, replace=False)]
    p_in_m_eval = ((pcd_eval - t_opt) @ R_inv.T) / s_opt
    _, tri_dists, _ = trimesh.proximity.closest_point(mesh_zup, p_in_m_eval)
    dists_m = np.asarray(tri_dists, dtype=np.float64) * s_opt
    med_cm = float(np.median(dists_m) * 100.0)
    p90_cm = float(np.percentile(dists_m, 90) * 100.0)

    R_fwd = rot_z(yaw_rad)
    v_world = (mesh_zup.vertices * s_opt) @ R_fwd.T + t_opt
    return {
        "scale_m_per_unit": float(s_opt),
        "translation_room": t_opt.tolist(),
        "yaw_deg": float(math.degrees(yaw_rad)),
        "median_fit_err_cm": round(med_cm, 3),
        "p90_fit_err_cm": round(p90_cm, 3),
        "support_z": support_z,
        "signed_support_gap_pre_snap_cm": round(signed_gap_pre_cm, 3),
        "signed_support_gap_cm": round(signed_gap_post_cm, 3),
        "support_snapped": snapped,
        "world_bbox_min": v_world.min(0).tolist(),
        "world_bbox_max": v_world.max(0).tolist(),
        "world_size_m": (v_world.max(0) - v_world.min(0)).tolist(),
    }, v_world


def render_fit_overlay(v_world: np.ndarray, pcd_world: np.ndarray, out_path: Path, title: str, med_cm: float):
    S = 360
    canvas = np.full((S, S * 3, 3), 18, dtype=np.uint8)
    both = np.concatenate([v_world, pcd_world], axis=0)
    lo, hi = both.min(0), both.max(0)
    cen = 0.5 * (lo + hi)
    ext = float((hi - lo).max()) * 1.12 + 1e-6

    views = [("Front X-Z", (0, 2)), ("Side Y-Z", (1, 2)), ("Top X-Y", (0, 1))]
    for i, (_, axes) in enumerate(views):
        for pts, col, rad in ((v_world, (75, 200, 240), 0), (pcd_world, (255, 65, 65), 1)):
            xy = (pts[:, axes] - cen[list(axes)]) / ext + 0.5
            u = np.clip((xy[:, 0] * (S - 1)).astype(np.int32), 0, S - 1) + i * S
            v = np.clip(((1.0 - xy[:, 1]) * (S - 1)).astype(np.int32), 0, S - 1)
            canvas[v, u] = col
            if rad:
                canvas[np.clip(v + 1, 0, S - 1), np.clip(u + 1, 0, S * 3 - 1)] = col
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    for i, (lbl, _) in enumerate(views):
        d.text((i * S + 8, 6), f"{title} | {lbl} | med={med_cm:.2f}cm (cyan=mesh, red=pcd)", fill=(245, 245, 245))
    img.save(out_path)


def _snap_to_mesh_verts(pt: np.ndarray, verts: np.ndarray, scale_m: float) -> tuple[list[float], float]:
    """Project a candidate hinge pivot onto the nearest real mesh vertex so it never floats in empty space."""
    d2 = np.sum((verts - pt[None, :]) ** 2, axis=1)
    idx = int(np.argmin(d2))
    snapped = verts[idx]
    dist_mm = float(math.sqrt(float(d2[idx])) * scale_m * 1000.0)
    return snapped.tolist(), round(dist_mm, 2)


def analyze_part_seams(parts_dir: Path, scale_m: float):
    """Compute exact inter-part seam geometry & mesh-snapped hinge/drawer candidates in OBJ Y-up mesh frame."""
    meta = json.loads((parts_dir / "parts_meta.json").read_text())
    parts = meta["parts"]
    loaded, samples = {}, {}
    for p in parts:
        m = trimesh.load(parts_dir / p["mesh"], force="mesh", process=False)
        loaded[p["part_id"]] = m
        pts, _ = trimesh.sample.sample_surface(m, min(6000, max(1200, len(m.faces) // 2)), seed=p["part_id"])
        samples[p["part_id"]] = np.asarray(pts, dtype=np.float64)

    base_id = parts[0]["part_id"]
    trees = {pid: cKDTree(pts) for pid, pts in samples.items()}
    seam_thresh = max(0.015, 0.028 / max(scale_m, 1e-4))
    seams = []

    for i in range(len(parts)):
        pi = parts[i]["part_id"]
        for j in range(i + 1, len(parts)):
            pj = parts[j]["part_id"]
            d_ij = trees[pj].query(samples[pi], workers=4)[0]
            near_i = samples[pi][d_ij <= seam_thresh]
            d_ji = trees[pi].query(samples[pj], workers=4)[0]
            near_j = samples[pj][d_ji <= seam_thresh]
            seam_pts = np.concatenate([near_i, near_j], axis=0) if (len(near_i) or len(near_j)) else np.zeros((0, 3))
            if len(seam_pts) < 12:
                continue

            seam_cen = seam_pts.mean(0)
            _, sv, vt = np.linalg.svd(seam_pts - seam_cen, full_matrices=False)
            pca_axis = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)

            ci = np.asarray(parts[i]["centroid_yup"], dtype=np.float64)
            cj = np.asarray(parts[j]["centroid_yup"], dtype=np.float64)
            out_vec = cj - ci
            out_horiz = np.array([out_vec[0], 0.0, out_vec[2]], dtype=np.float64)
            hn = float(np.linalg.norm(out_horiz))
            out_horiz = (out_horiz / hn) if hn > 1e-6 else np.array([0.0, 0.0, 1.0])

            # Tangent horizontal axis perpendicular to outward normal (exact horizontal width axis of a rotated door!)
            horiz_tan = np.array([-out_horiz[2], 0.0, out_horiz[0]], dtype=np.float64)
            child_verts = np.asarray(loaded[pj].vertices, dtype=np.float64)
            # Use the child's seam-side vertices (near_j if enough, else all child verts) to find true door edges!
            ref_pts = near_j if len(near_j) >= 20 else child_verts
            proj_t = (ref_pts - seam_cen) @ horiz_tan
            p_left = ref_pts[int(np.argmin(proj_t))]
            p_right = ref_pts[int(np.argmax(proj_t))]
            p_top = ref_pts[int(np.argmax(ref_pts[:, 1]))]
            p_bot = ref_pts[int(np.argmin(ref_pts[:, 1]))]

            # Snap each pivot onto actual child mesh vertices and report distance!
            piv_l, d_l = _snap_to_mesh_verts(np.array([p_left[0], seam_cen[1], p_left[2]]), child_verts, scale_m)
            piv_r, d_r = _snap_to_mesh_verts(np.array([p_right[0], seam_cen[1], p_right[2]]), child_verts, scale_m)
            piv_t, d_t = _snap_to_mesh_verts(np.array([seam_cen[0], p_top[1], seam_cen[2]]), child_verts, scale_m)
            piv_b, d_b = _snap_to_mesh_verts(np.array([seam_cen[0], p_bot[1], seam_cen[2]]), child_verts, scale_m)
            piv_s, d_s = _snap_to_mesh_verts(seam_cen, child_verts, scale_m)

            edge_candidates = {
                "left_vertical_edge": {"pivot": piv_l, "axis": [0.0, 1.0, 0.0], "pivot_to_mesh_dist_mm": d_l},
                "right_vertical_edge": {"pivot": piv_r, "axis": [0.0, -1.0, 0.0], "pivot_to_mesh_dist_mm": d_r},
                "top_horizontal_edge": {"pivot": piv_t, "axis": horiz_tan.tolist(), "pivot_to_mesh_dist_mm": d_t},
                "bottom_horizontal_edge": {"pivot": piv_b, "axis": (-horiz_tan).tolist(), "pivot_to_mesh_dist_mm": d_b},
                "seam_pca_hinge": {"pivot": piv_s, "axis": pca_axis.tolist(), "pivot_to_mesh_dist_mm": d_s},
                "prismatic_outward": {
                    "pivot": cj.tolist(),
                    "axis": out_horiz.tolist(),
                    "example_0p25m_range_mesh_units": [0.0, round(0.25 / max(scale_m, 1e-4), 4)],
                },
            }
            seams.append({
                "parent_id": pi,
                "child_id": pj,
                "contact_points": int(len(seam_pts)),
                "seam_centroid_yup": seam_cen.tolist(),
                "seam_pca_axis_yup": pca_axis.tolist(),
                "seam_singular_vals": sv.tolist(),
                "outward_horiz_yup": out_horiz.tolist(),
                "edge_candidates_yup": edge_candidates,
            })

    return {"base_part_id": base_id, "scale_m_per_unit": scale_m, "parts": parts, "seams": seams}


def merge_part_objs(src_parts_dir: Path, merge_groups_str: str, dst_parts_dir: Path):
    """Merge over-segmented static part OBJs after validating merge_groups as an exact partition of all part IDs."""
    src_meta = json.loads((src_parts_dir / "parts_meta.json").read_text())
    src_by_id = {p["part_id"]: p for p in src_meta["parts"]}
    expected_ids = sorted(src_by_id.keys())
    groups = [[int(x) for x in g.split("+") if x.strip()] for g in merge_groups_str.split(",") if g.strip()]
    flat = [pid for g in groups for pid in g]
    if sorted(flat) != expected_ids:
        raise ValueError(
            f"--merge-groups must be an exact disjoint partition of part IDs {expected_ids}, got {flat}"
        )

    ensure_dir(dst_parts_dir)
    for stale in dst_parts_dir.glob("part_*.obj"):
        stale.unlink()

    new_parts, meshes = [], []
    total_area = 0.0
    for new_id, g in enumerate(groups):
        ms = [trimesh.load(src_parts_dir / src_by_id[pid]["mesh"], force="mesh", process=False) for pid in g]
        merged = trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]
        obj_p = dst_parts_dir / f"part_{new_id:03d}.obj"
        merged.export(obj_p)
        area = float(merged.area)
        total_area += area
        meshes.append((new_id, g, merged, obj_p.name, area))

    for new_id, g, m, fname, area in meshes:
        v = np.asarray(m.vertices)
        new_parts.append({
            "part_id": new_id,
            "merged_from": g,
            "mesh": fname,
            "faces": int(len(m.faces)),
            "area_frac": round(area / max(total_area, 1e-12), 4),
            "bbox_yup_min": v.min(0).tolist(),
            "bbox_yup_max": v.max(0).tolist(),
            "centroid_yup": v.mean(0).tolist(),
            "rgba_u8": src_by_id[g[0]]["rgba_u8"],
        })
    (dst_parts_dir / "parts_meta.json").write_text(json.dumps({"k": len(new_parts), "parts": new_parts}, indent=2))
    return dst_parts_dir


def write_or_refresh_joint_spec(name: str, parts_dir: Path, reg: dict, seam_report: dict,
                                out_spec: Path, overwrite: bool):
    """Write starter joint_spec.json, or safely refresh derived fields when link meshes still match."""
    parts = seam_report["parts"]
    expected_meshes = [p["mesh"] for p in parts]
    world_placement = {
        "translation_room": reg["translation_room"],
        "yaw_deg": reg["yaw_deg"],
        "world_bbox_min": reg["world_bbox_min"],
        "world_bbox_max": reg["world_bbox_max"],
    }

    if out_spec.is_file() and not overwrite:
        existing = json.loads(out_spec.read_text())
        old_meshes = [L["mesh"] for L in existing.get("links", [])]
        same_dir = Path(existing.get("parts_dir", "")).resolve() == parts_dir.resolve()
        if same_dir and sorted(old_meshes) == sorted(expected_meshes):
            existing["parts_dir"] = str(parts_dir.resolve())
            existing["scale"] = round(float(reg["scale_m_per_unit"]), 6)
            existing["world_placement"] = world_placement
            out_spec.write_text(json.dumps(existing, indent=2))
            return "refreshed"
        raise RuntimeError(
            f"Existing {out_spec} links/parts_dir ({existing.get('parts_dir')}, {old_meshes}) do not match "
            f"new K/merge ({parts_dir.resolve()}, {expected_meshes}); pass --overwrite-spec to regenerate starter joint_spec.json."
        )

    base_name = "base"
    links, joints = [], []
    for idx, p in enumerate(parts):
        lname = base_name if idx == 0 else f"part_{p['part_id']:03d}"
        rgba = [round(c / 255.0, 3) for c in p.get("rgba_u8", [180, 180, 180, 255])]
        rgba[3] = 1.0
        mass = round(max(0.4, 8.0 * float(p["area_frac"])), 2)
        links.append({"name": lname, "mesh": p["mesh"], "mass": mass, "rgba": rgba})
        if idx > 0:
            joints.append({"name": f"joint_{lname}", "parent": base_name, "child": lname, "type": "fixed"})

    spec = {
        "name": name,
        "parts_dir": str(parts_dir.resolve()),
        "up": "y",
        "scale": round(float(reg["scale_m_per_unit"]), 6),
        "world_placement": world_placement,
        "links": links,
        "joints": joints,
        "exclude_collisions": [],
    }
    out_spec.write_text(json.dumps(spec, indent=2))
    return "created"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--object", default="", help="Single object name (omit to process all objects in manifest)")
    ap.add_argument("--k", type=int, default=None, help="Override part count K (default: auto best_k)")
    ap.add_argument("--merge-groups", default="", help="Exact disjoint partition e.g. '0+3,1,2' (single object only)")
    ap.add_argument("--max-yaw-deg", type=float, default=20.0, help="Bounded max ICP yaw adjustment around +Z")
    ap.add_argument("--target-extent-m", type=float, default=None,
                    help="Metric max-dimension scale (metres) for image-only objects without a partial point cloud")
    ap.add_argument("--overwrite-spec", action="store_true", help="Overwrite existing joint_spec.json")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    work = args.work_dir.expanduser().resolve()
    manifest = json.loads((work / "manifest.json").read_text())

    for obj in manifest["objects"]:
        name = obj["name"]
        if args.object and name != args.object:
            continue
        obj_dir = Path(obj["dir"])
        res_dir = obj_dir / "res512"
        if not (res_dir / "mesh.obj").is_file():
            print(f"[skip] {name}: res512/mesh.obj missing (run Stage 3 first)")
            continue

        tr = json.loads((obj_dir / "transform.json").read_text())
        best_k = json.loads((res_dir / "best_k.json").read_text())["best_k"]
        chosen_k = args.k if args.k is not None else int(best_k)
        parts_dir = res_dir / f"parts_k{chosen_k:02d}"
        if not (parts_dir / "parts_meta.json").is_file():
            raise FileNotFoundError(f"Missing {parts_dir}/parts_meta.json (re-run Stage 3 with --force-k {chosen_k})")

        if args.merge_groups and args.object:
            parts_dir = merge_part_objs(parts_dir, args.merge_groups, res_dir / f"parts_k{chosen_k:02d}_merged")

        mesh_yup = trimesh.load(res_dir / "mesh.obj", force="mesh", process=False)
        v_zup = y_up_to_z_up(np.asarray(mesh_yup.vertices, dtype=np.float64))
        mesh_zup = trimesh.Trimesh(vertices=v_zup, faces=np.asarray(mesh_yup.faces), process=False)

        pcd_path = obj.get("partial_world_npz")
        is_image_only = (
            manifest.get("mode") == "object-image"
            and tr.get("mode") == "object-image"
            and not pcd_path
        )
        if is_image_only:
            # Image-only standalone object: scale to target_extent_m, center XY at 0, stand cleanly on support_z + 2 mm
            target_ext = float(
                args.target_extent_m if args.target_extent_m is not None else tr.get("target_extent_m", 0.60)
            )
            support_z = float(tr.get("support_z", 0.0) or 0.0)
            v0 = np.asarray(mesh_zup.vertices, dtype=np.float64)
            ext = float((v0.max(0) - v0.min(0)).max())
            s_opt = target_ext / max(ext, 1e-6)
            v_sc = v0 * s_opt
            t_opt = np.array([
                -0.5 * (v_sc[:, 0].min() + v_sc[:, 0].max()),
                -0.5 * (v_sc[:, 1].min() + v_sc[:, 1].max()),
                (support_z + 0.002) - v_sc[:, 2].min(),
            ], dtype=np.float64)
            v_world = v_sc + t_opt
            pcd_world = None
            reg = {
                "registration_mode": "image_only",
                "scale_m_per_unit": float(s_opt),
                "translation_room": t_opt.tolist(),
                "yaw_deg": float(tr.get("init_yaw_deg", 0.0)),
                "median_fit_err_cm": None,
                "p90_fit_err_cm": None,
                "support_z": support_z,
                "signed_support_gap_pre_snap_cm": 0.0,
                "signed_support_gap_cm": 0.2,
                "support_snapped": True,
                "world_bbox_min": v_world.min(0).tolist(),
                "world_bbox_max": v_world.max(0).tolist(),
                "world_size_m": (v_world.max(0) - v_world.min(0)).tolist(),
            }
        else:
            if not pcd_path or not Path(pcd_path).is_file():
                raise FileNotFoundError(
                    f"Missing partial_world_npz for '{name}' (mode={tr.get('mode')!r}): {pcd_path!r}"
                )
            pcd_world = np.load(pcd_path)["points_xyz"]
            reg, v_world = register_partial_to_mesh(
                mesh_zup,
                pcd_world,
                init_center=np.asarray(tr["amodal_center"], dtype=np.float64),
                init_scale=float(tr["norm_scale"]),
                support_z=tr.get("support_z"),
                max_yaw_deg=args.max_yaw_deg,
                init_yaw_deg=float(tr.get("init_yaw_deg", 0.0)),
            )
            reg["registration_mode"] = "partial_pcd_icp"
        reg["chosen_k"] = chosen_k
        reg["parts_dir"] = str(parts_dir.resolve())
        seam_rep = analyze_part_seams(parts_dir, reg["scale_m_per_unit"])
        # Validate/update joint_spec BEFORE writing registration.json so incompatible specs fail atomically!
        spec_status = write_or_refresh_joint_spec(
            name, parts_dir, reg, seam_rep, obj_dir / "joint_spec.json", overwrite=args.overwrite_spec
        )
        (obj_dir / "registration.json").write_text(json.dumps(reg, indent=2))
        if pcd_world is not None:
            render_fit_overlay(v_world, pcd_world, obj_dir / "fit_overlay.png", name, reg["median_fit_err_cm"])
        (obj_dir / "seam_report.json").write_text(json.dumps(seam_rep, indent=2))
        print(
            f"[register] {name:20s}: K={chosen_k} | scale={reg['scale_m_per_unit']:.3f}m | "
            f"yaw={reg['yaw_deg']:+.1f} deg | "
            + (
                f"tri_med={reg['median_fit_err_cm']:.2f}cm (p90={reg['p90_fit_err_cm']:.2f}cm) | "
                if reg.get("median_fit_err_cm") is not None
                else "mode=image_only | "
            )
            + f"gap={reg['signed_support_gap_cm']:+.2f}cm | spec={spec_status}"
        )


if __name__ == "__main__":
    main()
