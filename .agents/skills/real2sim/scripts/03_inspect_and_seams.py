#!/usr/bin/env python3
"""Stage 3: Metric Placement & Deterministic Part-Seam PCA Analysis for Image-to-3D-Parts Assets.

For one or all objects in <work_dir>/manifest.json:
  1. Loads the generated res512 mesh & chosen K (default: auto best_k, or --k), validating --merge-groups
     as an exact disjoint partition covering all part IDs.
  2. Converts Y-up OBJ mesh -> internal +Z-up, scales to metric `target_extent_m`, rotates by `yaw_deg`
     around +Z, centers XY at `pos_xy`, and seats `min_z` cleanly on `support_z + 2 mm`.
  3. Computes deterministic part-seam geometry (`seam_report.json`) in the EXACT Y-up OBJ mesh frame
     expected by parts_to_sim.py, projecting hinge edge candidates onto actual child/seam mesh vertices
     (zero floating off-mesh AABB corners!) and reporting `pivot_to_mesh_dist_mm`.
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
from _common import clean_runtime_env, ensure_dir, load_runtime_config, parse_config_arg, rot_z, y_up_to_z_up


def _maybe_reexec():
    if os.environ.get("_REAL2SIM_IN_SIM_ENV") == "1":
        return
    cfg = load_runtime_config(parse_config_arg())
    target_py = Path(cfg["environments"]["sim_python"]).resolve()
    cur_py = Path(sys.executable).resolve()
    if cur_py != target_py and target_py.is_file():
        env = clean_runtime_env({"_REAL2SIM_IN_SIM_ENV": "1"})
        os.execvpe(str(target_py), [str(target_py), *sys.argv], env)


_maybe_reexec()

import numpy as np
import trimesh
from scipy.spatial import cKDTree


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

            horiz_tan = np.array([-out_horiz[2], 0.0, out_horiz[0]], dtype=np.float64)
            child_verts = np.asarray(loaded[pj].vertices, dtype=np.float64)
            ref_pts = near_j if len(near_j) >= 20 else child_verts
            proj_t = (ref_pts - seam_cen) @ horiz_tan
            p_left = ref_pts[int(np.argmin(proj_t))]
            p_right = ref_pts[int(np.argmax(proj_t))]
            p_top = ref_pts[int(np.argmax(ref_pts[:, 1]))]
            p_bot = ref_pts[int(np.argmin(ref_pts[:, 1]))]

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
    ap.add_argument("--target-extent-m", type=float, default=None,
                    help="Override metric max-dimension scale in metres")
    ap.add_argument("--yaw-deg", type=float, default=None, help="Override world yaw around +Z (degrees)")
    ap.add_argument("--overwrite-spec", action="store_true", help="Overwrite existing joint_spec.json")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    work = args.work_dir.expanduser().resolve()
    manifest = json.loads((work / "manifest.json").read_text())
    scene_meta = json.loads((work / "scene_meta.json").read_text()) if (work / "scene_meta.json").is_file() else {}
    default_z_floor = float(scene_meta.get("z_floor", 0.0))

    if args.merge_groups and not args.object and len(manifest["objects"]) > 1:
        raise ValueError("--merge-groups requires --object when manifest.json contains multiple objects")

    processed = 0
    for obj in manifest["objects"]:
        name = obj["name"]
        if args.object and name != args.object:
            continue
        obj_dir = Path(obj["dir"])
        res_dir = obj_dir / "res512"
        if not (res_dir / "mesh.obj").is_file():
            print(f"[skip] {name}: res512/mesh.obj missing (run Stage 2 first)")
            continue

        tr = json.loads((obj_dir / "transform.json").read_text())
        best_k = json.loads((res_dir / "best_k.json").read_text())["best_k"]
        chosen_k = args.k if args.k is not None else int(best_k)
        parts_dir = res_dir / f"parts_k{chosen_k:02d}"
        if not (parts_dir / "parts_meta.json").is_file():
            raise FileNotFoundError(f"Missing {parts_dir}/parts_meta.json (re-run Stage 2 with --force-k {chosen_k})")

        if args.merge_groups:
            parts_dir = merge_part_objs(parts_dir, args.merge_groups, res_dir / f"parts_k{chosen_k:02d}_merged")

        mesh_yup = trimesh.load(res_dir / "mesh.obj", force="mesh", process=False)
        v_zup = y_up_to_z_up(np.asarray(mesh_yup.vertices, dtype=np.float64))

        target_ext = float(args.target_extent_m if args.target_extent_m is not None else tr.get("target_extent_m", 0.60))
        if target_ext <= 0.0:
            raise ValueError(f"target_extent_m for {name!r} must be positive, got {target_ext}")
        raw_sz = tr.get("support_z")
        support_z = float(default_z_floor if raw_sz is None else raw_sz)
        pos_xy = [float(x) for x in tr.get("pos_xy", [0.0, 0.0])]
        yaw_deg = float(args.yaw_deg if args.yaw_deg is not None else tr.get("yaw_deg", 0.0))

        ext = float((v_zup.max(0) - v_zup.min(0)).max())
        s_opt = target_ext / max(ext, 1e-6)
        R_yaw = rot_z(math.radians(yaw_deg))
        v_rot = (v_zup * s_opt) @ R_yaw.T
        t_opt = np.array([
            pos_xy[0] - 0.5 * (v_rot[:, 0].min() + v_rot[:, 0].max()),
            pos_xy[1] - 0.5 * (v_rot[:, 1].min() + v_rot[:, 1].max()),
            (support_z + 0.002) - v_rot[:, 2].min(),
        ], dtype=np.float64)
        v_world = v_rot + t_opt

        reg = {
            "registration_mode": "image_only",
            "scale_m_per_unit": float(s_opt),
            "translation_room": t_opt.tolist(),
            "yaw_deg": yaw_deg,
            "support_z": support_z,
            "signed_support_gap_cm": 0.2,
            "support_snapped": True,
            "world_bbox_min": v_world.min(0).tolist(),
            "world_bbox_max": v_world.max(0).tolist(),
            "world_size_m": (v_world.max(0) - v_world.min(0)).tolist(),
            "chosen_k": chosen_k,
            "parts_dir": str(parts_dir.resolve()),
        }

        seam_rep = analyze_part_seams(parts_dir, reg["scale_m_per_unit"])
        # Validate/update joint_spec BEFORE writing registration.json so incompatible specs fail atomically!
        spec_status = write_or_refresh_joint_spec(
            name, parts_dir, reg, seam_rep, obj_dir / "joint_spec.json", overwrite=args.overwrite_spec
        )
        (obj_dir / "registration.json").write_text(json.dumps(reg, indent=2))
        (obj_dir / "seam_report.json").write_text(json.dumps(seam_rep, indent=2))
        processed += 1
        print(
            f"[seams] {name:20s}: K={chosen_k} | scale={reg['scale_m_per_unit']:.3f}m | "
            f"yaw={yaw_deg:+.1f} deg | seams={len(seam_rep['seams'])} | "
            f"gap={reg['signed_support_gap_cm']:+.2f}cm | spec={spec_status}"
        )

    if processed == 0:
        raise RuntimeError(f"No objects processed (filter={args.object!r}); run Stage 2 first.")


if __name__ == "__main__":
    main()
