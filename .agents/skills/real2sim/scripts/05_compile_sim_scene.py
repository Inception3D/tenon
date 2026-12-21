#!/usr/bin/env python3
"""Stage 5: Compile per-object MuJoCo MJCF + URDF (via bundled parts_to_sim.py),
assemble a unified multi-object MuJoCo `scene_room.xml`, and assemble `scene_real2sim.blend`
with exact rigid-body attachment math (`translation_room - R_yaw @ build_info.transform.t`),
optional PBR textured GLB parts, and articulated Blender pivot empties.

Auto-dispatches into runtime_config.json's `sim_python` (MuJoCo + CoACD).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from _common import clean_offline_env, ensure_dir, load_runtime_config, pick_best_gpu, rot_z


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
        env = clean_offline_env({"_REAL2SIM_IN_SIM_ENV": "1", "MUJOCO_GL": "egl"})
        os.execvpe(str(target_py), [str(target_py), *sys.argv], env)


_maybe_reexec()

import mujoco
import numpy as np


def _validate_joint_spec(spec: dict, spec_p: Path) -> None:
    """Fast pre-flight schema check so typos fail in 1 ms instead of after minutes of CoACD."""
    pdir = Path(spec["parts_dir"])
    links = spec.get("links", [])
    if not links:
        raise ValueError(f"{spec_p}: 'links' must be non-empty")
    link_names = set()
    for L in links:
        name = L.get("name")
        if not name or name in link_names:
            raise ValueError(f"{spec_p}: duplicate or missing link name: {name!r}")
        link_names.add(name)
        if not (pdir / L["mesh"]).is_file():
            raise FileNotFoundError(f"{spec_p}: missing mesh {pdir / L['mesh']}")
        if float(L.get("mass", 0.0)) <= 0.0:
            raise ValueError(f"{spec_p}: link {name!r} must have positive mass")
    attached_children = set()
    for j in spec.get("joints", []):
        jname = j.get("name", "<unnamed>")
        jtype = j.get("type")
        if jtype not in ("fixed", "free", "revolute", "prismatic"):
            raise ValueError(f"{spec_p}: joint {jname!r} invalid type {jtype!r}")
        if j.get("parent") not in link_names or j.get("child") not in link_names:
            raise ValueError(f"{spec_p}: joint {jname!r} references unknown parent/child ({j.get('parent')} -> {j.get('child')})")
        attached_children.add(j["child"])
        if jtype in ("revolute", "prismatic"):
            if "pivot" not in j:
                hint = " (found 'origin' — rename to 'pivot'!)" if "origin" in j else ""
                raise ValueError(f"{spec_p}: joint {jname!r} missing required 'pivot'{hint}")
            piv = np.asarray(j["pivot"], dtype=np.float64)
            if piv.shape != (3,) or not np.isfinite(piv).all():
                raise ValueError(f"{spec_p}: joint {jname!r} 'pivot' must be 3 finite numbers, got {j['pivot']!r}")
            ax = np.asarray(j.get("axis", []), dtype=np.float64)
            if ax.shape != (3,) or not np.isfinite(ax).all() or float(np.linalg.norm(ax)) < 1e-6:
                raise ValueError(f"{spec_p}: joint {jname!r} needs nonzero finite 3D 'axis'")
            rng = np.asarray(j.get("range", []), dtype=np.float64)
            if rng.shape != (2,) or not np.isfinite(rng).all() or float(rng[0]) >= float(rng[1]):
                raise ValueError(f"{spec_p}: joint {jname!r} needs finite [lo, hi] range with lo < hi")
    base_name = links[0]["name"]
    orphans = [L["name"] for L in links[1:] if L["name"] not in attached_children]
    if orphans:
        raise ValueError(f"{spec_p}: orphan non-base link(s) without a joint to {base_name!r}: {orphans}")


def _hull_fingerprint(spec: dict, coacd_threshold: float, coacd_res: int) -> str:
    """Hash all geometry-affecting inputs so --reuse-hulls automatically invalidates when scale/meshes change."""
    h = hashlib.sha256()
    pdir = Path(spec["parts_dir"])
    payload = {
        "up": spec.get("up", "y"),
        "scale": float(spec["scale"]),
        "coacd_threshold": float(coacd_threshold),
        "coacd_preprocess_resolution": int(coacd_res),
        "links": [],
    }
    for L in spec["links"]:
        mp = pdir / L["mesh"]
        st = mp.stat() if mp.is_file() else None
        payload["links"].append({
            "name": L["name"],
            "mesh": L["mesh"],
            "size": st.st_size if st else -1,
            "mtime_ns": st.st_mtime_ns if st else -1,
            "hull_clip": L.get("hull_clip"),
            "coacd_threshold": L.get("coacd_threshold"),
        })
    h.update(json.dumps(payload, sort_keys=True).encode())
    return h.hexdigest()


def compile_single_object(obj_dir: Path, cfg: dict, reuse_hulls: bool, coacd_threshold: float, coacd_res: int):
    spec_p = obj_dir / "joint_spec.json"
    if not spec_p.is_file():
        raise FileNotFoundError(f"Missing {spec_p} (run Stage 4 first)")
    spec = json.loads(spec_p.read_text())
    _validate_joint_spec(spec, spec_p)
    sim_dir = ensure_dir(obj_dir / "sim")

    fp = _hull_fingerprint(spec, coacd_threshold, coacd_res)
    fp_file = sim_dir / "_hull_fingerprint.txt"
    safe_reuse = bool(reuse_hulls and fp_file.is_file() and fp_file.read_text().strip() == fp)
    if reuse_hulls and not safe_reuse:
        print(f"[compile] {spec.get('name', obj_dir.name)}: geometry/scale changed -> invalidating --reuse-hulls", flush=True)

    pts_script = _SCRIPTS_DIR / "parts_to_sim.py"
    cmd = [
        sys.executable, str(pts_script),
        "--spec", str(spec_p),
        "--out", str(sim_dir),
        "--coacd-threshold", str(coacd_threshold),
        "--coacd-preprocess-resolution", str(coacd_res),
    ]
    if safe_reuse:
        cmd.append("--reuse-hulls")
    print(f"[compile] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    fp_file.write_text(fp)
    return sim_dir


def _exact_attachment_pose(obj_dir: Path, sim_dir: Path):
    """Exact room-space origin of parts_to_sim.py's sim frame:
       p_sim  = p_zup * s + t_compile
       p_room = R_yaw @ (p_zup * s) + translation_room
              = R_yaw @ p_sim + (translation_room - R_yaw @ t_compile)
    """
    reg = json.loads((obj_dir / "registration.json").read_text())
    binfo = json.loads((sim_dir / "build_info.json").read_text())
    t_compile = np.asarray(binfo["transform"]["t"], dtype=np.float64)
    t_room = np.asarray(reg["translation_room"], dtype=np.float64)
    yaw_deg = float(reg.get("yaw_deg", 0.0))
    R_yaw = rot_z(math.radians(yaw_deg))
    attach_room = t_room - R_yaw @ t_compile
    return attach_room, yaw_deg, reg, binfo


def assemble_mujoco_room(work: Path, compiled_objs: list[dict], room_shell_json: Path | None):
    """Attach all compiled per-object MJCFs into unified MuJoCo scene_room.xml at exact metric poses."""
    meta = json.loads((work / "scene_meta.json").read_text()) if (work / "scene_meta.json").is_file() else {}
    z_floor = float(meta.get("z_floor", 0.0))

    root_xml = """<mujoco model="real2sim_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"><flag multiccd="enable"/></option>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.50 0.50 0.50" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.96 0.97 1.0" rgb2="0.82 0.85 0.90" width="512" height="512"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.52 0.38 0.25" rgb2="0.48 0.34 0.22" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="12 12" reflectance="0.08"/>
  </asset>
  <worldbody>
    <light name="sun" pos="5.5 2.0 3.2" dir="-0.6 -0.2 -0.8" directional="true" castshadow="true" diffuse="0.65 0.65 0.65"/>
    <geom name="floor" type="plane" size="10 10 0.1" material="floor_mat" friction="1 0.01 0.001"/>
  </worldbody>
</mujoco>
"""
    spec = mujoco.MjSpec.from_string(root_xml)

    if room_shell_json and room_shell_json.is_file():
        shell = json.loads(room_shell_json.read_text())
        for w in shell.get("walls", []):
            g = spec.worldbody.add_geom()
            g.name = w["name"]
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = [float(w["pos"][0]), float(w["pos"][1]), float(w["pos"][2]) - z_floor]
            g.size = [float(x) for x in w["size"]]
            if w.get("quat"):
                g.quat = [float(x) for x in w["quat"]]
            g.rgba = [float(x) for x in w.get("rgba", [0.85, 0.83, 0.79, 1.0])]

    for item in compiled_objs:
        name = item["name"]
        obj_dir, sim_dir = Path(item["dir"]), Path(item["sim_dir"])
        attach_room, yaw_deg, _, _ = _exact_attachment_pose(obj_dir, sim_dir)
        pos_mj = np.array([attach_room[0], attach_room[1], attach_room[2] - z_floor], dtype=np.float64)
        if pos_mj[2] < -0.005:
            print(f"[WARN:room] {name} attaches {pos_mj[2]*100:.2f} cm BELOW floor z={z_floor:.3f}m!", flush=True)
        yaw_rad = math.radians(yaw_deg)

        child_spec = mujoco.MjSpec.from_file(str(sim_dir / "scene.xml"))
        for g in list(child_spec.worldbody.geoms):
            if g.name == "floor":
                child_spec.delete(g)
        for l in list(child_spec.worldbody.lights):
            child_spec.delete(l)
        for m in child_spec.meshes:
            mp = Path(m.file)
            if not mp.is_absolute():
                m.file = str((sim_dir / "meshes" / mp.name).resolve())

        frame = spec.worldbody.add_frame()
        frame.pos = pos_mj.tolist()
        frame.quat = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]
        spec.attach(child_spec, prefix=f"{name}/", frame=frame)

    model = spec.compile()
    out_xml = work / "scene_room.xml"
    out_xml.write_text(spec.to_xml())
    print(f"[compile:room] Compiled MuJoCo scene_room.xml ({model.nbody} bodies, {model.njnt} joints) -> {out_xml}")
    return out_xml


def _slice_textured_glbs_for_links(obj_dir: Path, sim_dir: Path, spec: dict, repo: Path) -> tuple[dict[str, str], dict | None]:
    """Slice res512/textured.glb onto the exact final link meshes in spec['links'] (handles merged & trimmed parts!)."""
    res_dir = obj_dir / "res512"
    tex_glb = res_dir / "textured.glb"
    src_obj = res_dir / "mesh.obj"
    if not tex_glb.is_file() or not src_obj.is_file():
        return {}, None

    import trimesh
    from scipy.spatial import cKDTree
    from _part_utils import atomic_export_glb, load_single_mesh, make_textured_part

    src_m = trimesh.load(src_obj, process=False, force="mesh")
    sv = np.asarray(src_m.vertices, dtype=np.float64)
    smin, smax = sv.min(axis=0), sv.max(axis=0)
    center = 0.5 * (smin + smax)
    extent = float((smax - smin).max())
    norm_scale = 0.99999 / extent
    norm_info = {
        "center_zup": [float(center[0]), float(-center[2]), float(center[1])],
        "norm_scale": float(norm_scale),
    }

    parts_dir = Path(spec["parts_dir"])
    if not parts_dir.is_absolute():
        parts_dir = (obj_dir / parts_dir).resolve()

    all_ctrs = []
    all_lids = []
    link_bounds_norm = {}
    for lid, L in enumerate(spec["links"]):
        lp = parts_dir / L["mesh"]
        if not lp.is_file():
            return {}, None
        lm = trimesh.load(lp, process=False, force="mesh")
        lv = (np.asarray(lm.vertices, dtype=np.float64) - center) * norm_scale
        if len(lm.faces) == 0:
            continue
        ctrs = lv[np.asarray(lm.faces, dtype=np.int64)].mean(axis=1)
        all_ctrs.append(ctrs)
        all_lids.append(np.full(len(ctrs), lid, dtype=np.int32))
        link_bounds_norm[lid] = (lv.min(axis=0), lv.max(axis=0))

    if not all_ctrs:
        return {}, None

    all_ctrs_np = np.concatenate(all_ctrs, axis=0)
    all_lids_np = np.concatenate(all_lids, axis=0)
    tex_m = load_single_mesh(tex_glb)
    tv = np.asarray(tex_m.vertices, dtype=np.float64)
    tf = np.asarray(tex_m.faces, dtype=np.int64)
    t_ctrs = tv[tf].mean(axis=1)

    dists, nn = cKDTree(all_ctrs_np).query(t_ctrs, k=1, workers=8)
    assigned = np.where(dists <= 0.025, all_lids_np[nn], -1)

    out_map: dict[str, str] = {}
    mesh_dir = sim_dir / "meshes"
    for lid, L in enumerate(spec["links"]):
        mask = assigned == lid
        if lid in link_bounds_norm:
            bmin, bmax = link_bounds_norm[lid]
            tol = 0.0025
            in_box = np.all((t_ctrs >= bmin - tol) & (t_ctrs <= bmax + tol), axis=1)
            if np.any(mask & in_box):
                mask = mask & in_box
        if not np.any(mask):
            continue
        flab = np.where(mask, lid, -1)
        part_glb = make_textured_part(tex_m, flab, lid)
        out_p = mesh_dir / f"{L['name']}_textured.glb"
        atomic_export_glb(part_glb, out_p)
        out_map[L["name"]] = str(out_p)

    if len(out_map) == len(spec["links"]):
        print(f"  [tex-glb] {obj_dir.name}: sliced textured.glb -> {len(out_map)} link GLBs")
        return out_map, norm_info
    return {}, None


def assemble_blender_scene(
    work: Path,
    compiled_objs: list[dict],
    cfg: dict,
    room_shell_py: Path | None,
    base_blend: Path | None = None,
):
    """Assemble registered multi-part objects (+ textured GLBs if present + kinematic Pivot empties) into scene_real2sim.blend."""
    import shutil

    bl_bin_cfg = cfg["environments"].get("blender_bin", "blender")
    bl_bin = bl_bin_cfg if Path(bl_bin_cfg).is_file() else shutil.which(bl_bin_cfg)
    if not bl_bin:
        print(f"[warn] Blender binary not found ({bl_bin_cfg}); skipping scene_real2sim.blend assembly.", flush=True)
        return None
    repo = Path(cfg["tenon_repo"]).resolve()
    meta = json.loads((work / "scene_meta.json").read_text()) if (work / "scene_meta.json").is_file() else {}
    yaw_deg = float(meta.get("room_yaw_deg", 0.0))
    out_blend = work / "scene_real2sim.blend"

    payload = {
        "out_blend": str(out_blend),
        "room_yaw_deg": yaw_deg,
        "room_shell_py": str(room_shell_py.resolve()) if room_shell_py else None,
        "base_blend": str(base_blend.resolve()) if base_blend else None,
        "objects": [],
    }
    for item in compiled_objs:
        obj_dir, sim_dir = Path(item["dir"]), Path(item["sim_dir"])
        attach_room, obj_yaw_deg, reg, binfo = _exact_attachment_pose(obj_dir, sim_dir)
        spec = json.loads((obj_dir / "joint_spec.json").read_text())
        chosen_k = int(reg.get("chosen_k", len(spec["links"])))
        tex_parts_dir = obj_dir / "res512" / f"textured_parts_k{chosen_k:02d}"
        use_tex_glbs = tex_parts_dir.is_dir() and all((tex_parts_dir / Path(L["mesh"]).with_suffix(".glb").name).is_file() for L in spec["links"])
        link_glbs, tex_norm = _slice_textured_glbs_for_links(obj_dir, sim_dir, spec, repo)

        payload["objects"].append({
            "name": item["name"],
            "sim_meshes_dir": str(sim_dir / "meshes"),
            "tex_parts_dir": str(tex_parts_dir) if use_tex_glbs else None,
            "link_glbs": link_glbs,
            "tex_norm": tex_norm,
            "sim_transform": binfo["transform"],
            "links": spec["links"],
            "joints_sim": binfo.get("joints", []),
            "attach_room": attach_room.tolist(),
            "yaw_deg": obj_yaw_deg,
        })

    payload_p = work / "_blender_assemble_payload.json"
    payload_p.write_text(json.dumps(payload, indent=2))

    bl_code = r"""
import importlib.util, json, math, os, sys, bpy
from mathutils import Matrix, Vector

payload = json.loads(open(sys.argv[-1]).read())

def get_or_create_collection(name):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col

def link_to_collection(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)

def make_pbr_material(name, rgb, roughness=0.48):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
        bsdf.inputs["Roughness"].default_value = float(roughness)
    return mat

def configure_cycles(scene, samples=32, res=(960, 720)):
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
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = int(res[0]), int(res[1])
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = -0.25
    except Exception:
        pass

use_base = bool(payload.get("base_blend") and os.path.isfile(payload["base_blend"]))
if use_base:
    bpy.ops.wm.open_mainfile(filepath=payload["base_blend"])
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
root = bpy.data.objects.get("SCENE_ROOT")
if root is None:
    root = bpy.data.objects.new("SCENE_ROOT", None)
    scene.collection.objects.link(root)
root.rotation_euler = (0.0, 0.0, math.radians(payload["room_yaw_deg"]))

if (not use_base) and payload["room_shell_py"] and os.path.isfile(payload["room_shell_py"]):
    pdir = os.path.dirname(payload["room_shell_py"])
    if pdir not in sys.path:
        sys.path.insert(0, pdir)
    spec_m = importlib.util.spec_from_file_location("room_shell_mod", payload["room_shell_py"])
    mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod)
    if hasattr(mod, "build"):
        mod.build(root, {})

for obj_spec in payload["objects"]:
    col = get_or_create_collection(f"Asset_{obj_spec['name']}")
    asset_root = bpy.data.objects.new(f"{obj_spec['name']}_Root", None)
    link_to_collection(asset_root, col)
    asset_root.parent = root
    asset_root.location = tuple(obj_spec["attach_room"])
    asset_root.rotation_euler = (0.0, 0.0, math.radians(obj_spec["yaw_deg"]))

    # Build kinematic pivot empties using a 2-empty rig (static PivotFrame -> constrained Pivot)
    # so LOCAL-space LIMIT_LOCATION / LIMIT_ROTATION keeps rest pose at exact (0, 0, 0) without clamping!
    joint_by_child = {j["child"]: j for j in obj_spec.get("joints_sim", [])}
    pivot_objs = {}
    pivot_frame_mats = {}
    for j in obj_spec.get("joints_sim", []):
        if j.get("type") in ("revolute", "prismatic"):
            ax = Vector(j.get("axis", [0.0, 0.0, 1.0])).normalized()
            lo_r, hi_r = float(j["range"][0]), float(j["range"][1])
            q_align = Vector((0.0, 0.0, 1.0)).rotation_difference(ax)
            piv_loc = Vector(j.get("pivot", [0.0, 0.0, 0.0]))

            frame = bpy.data.objects.new(f"{obj_spec['name']}_PivotFrame_{j['name']}", None)
            frame.empty_display_type = "PLAIN_AXES"
            frame.empty_display_size = 0.04
            frame.location = tuple(piv_loc)
            frame.rotation_euler = q_align.to_euler()
            link_to_collection(frame, col)
            frame.parent = asset_root

            piv = bpy.data.objects.new(f"{obj_spec['name']}_Pivot_{j['name']}", None)
            piv.empty_display_type = "ARROWS"
            piv.empty_display_size = 0.08
            piv.location = (0.0, 0.0, 0.0)
            piv.rotation_euler = (0.0, 0.0, 0.0)
            piv["joint_type"] = j["type"]
            piv["joint_axis"] = list(ax)
            piv["joint_range"] = [lo_r, hi_r]
            if j["type"] == "prismatic":
                con = piv.constraints.new(type="LIMIT_LOCATION")
                con.owner_space = "LOCAL"
                con.use_min_x = con.use_max_x = True
                con.use_min_y = con.use_max_y = True
                con.use_min_z = con.use_max_z = True
                con.min_x = con.max_x = 0.0
                con.min_y = con.max_y = 0.0
                con.min_z, con.max_z = lo_r, hi_r
            else:
                con = piv.constraints.new(type="LIMIT_ROTATION")
                con.owner_space = "LOCAL"
                con.use_limit_x = con.use_limit_y = con.use_limit_z = True
                con.min_x = con.max_x = 0.0
                con.min_y = con.max_y = 0.0
                con.min_z, con.max_z = lo_r, hi_r
            link_to_collection(piv, col)
            piv.parent = frame
            pivot_objs[j["child"]] = piv
            pivot_frame_mats[piv] = Matrix.Translation(piv_loc) @ q_align.to_matrix().to_4x4()

    s_comp = float(obj_spec["sim_transform"]["scale"])
    t_comp = Vector(obj_spec["sim_transform"]["t"])

    for link in obj_spec["links"]:
        lname = link["name"]
        tex_dir = obj_spec.get("tex_parts_dir")
        link_glbs = obj_spec.get("link_glbs") or {}
        tex_norm = obj_spec.get("tex_norm")
        glb_p = link_glbs.get(lname) or (os.path.join(tex_dir, os.path.splitext(link["mesh"])[0] + ".glb") if tex_dir else None)
        vis_p = os.path.join(obj_spec["sim_meshes_dir"], f"{lname}_visual.obj")

        before = set(bpy.data.objects)
        if glb_p and os.path.isfile(glb_p):
            # Import PBR textured GLB and align rigidly into exact sim visual frame (0.0 mm drift, zero aspect stretch!)
            bpy.ops.import_scene.gltf(filepath=glb_p)
            imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
            for o in list(bpy.data.objects):
                if o not in before and o.type != "MESH":
                    bpy.data.objects.remove(o, do_unlink=True)
            ref_min = ref_max = None
            if os.path.isfile(vis_p):
                vxs, vys, vzs = [], [], []
                with open(vis_p, "r") as vf:
                    for line in vf:
                        if line.startswith("v "):
                            ps = line.split()
                            vxs.append(float(ps[1])); vys.append(float(ps[2])); vzs.append(float(ps[3]))
                if vxs:
                    ref_min = Vector((min(vxs), min(vys), min(vzs)))
                    ref_max = Vector((max(vxs), max(vys), max(vzs)))
            for o in imported:
                o.data.transform(o.matrix_world)
                o.matrix_world = Matrix.Identity(4)
                if tex_norm is not None and len(o.data.vertices) > 0:
                    # Exact rigid inverse of TRELLIS.2 texture normalization + parts_to_sim scale/translation!
                    n_s = float(tex_norm["norm_scale"])
                    c_z = Vector(tex_norm["center_zup"])
                    for v in o.data.vertices:
                        v.co = (v.co / n_s + c_z) * s_comp + t_comp
                        if ref_min is not None:
                            v.co.x = min(max(v.co.x, ref_min.x), ref_max.x)
                            v.co.y = min(max(v.co.y, ref_min.y), ref_max.y)
                            v.co.z = min(max(v.co.z, ref_min.z), ref_max.z)
                    o.data.update()
                elif ref_min is not None and len(o.data.vertices) > 0:
                    gvs = [v.co for v in o.data.vertices]
                    g_min = Vector((min(p.x for p in gvs), min(p.y for p in gvs), min(p.z for p in gvs)))
                    g_max = Vector((max(p.x for p in gvs), max(p.y for p in gvs), max(p.z for p in gvs)))
                    g_ext = g_max - g_min
                    r_ext = ref_max - ref_min
                    sx = (r_ext.x / g_ext.x) if g_ext.x > 1e-6 else s_comp
                    sy = (r_ext.y / g_ext.y) if g_ext.y > 1e-6 else s_comp
                    sz = (r_ext.z / g_ext.z) if g_ext.z > 1e-6 else s_comp
                    g_cen = 0.5 * (g_min + g_max)
                    r_cen = 0.5 * (ref_min + ref_max)
                    for v in o.data.vertices:
                        v.co.x = (v.co.x - g_cen.x) * sx + r_cen.x
                        v.co.y = (v.co.y - g_cen.y) * sy + r_cen.y
                        v.co.z = (v.co.z - g_cen.z) * sz + r_cen.z
                    o.data.update()
                else:
                    o.scale = (s_comp, s_comp, s_comp)
                    o.location = t_comp
        elif os.path.isfile(vis_p):
            bpy.ops.wm.obj_import(filepath=vis_p, forward_axis='Y', up_axis='Z')
            imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
            rgba = link.get("rgba", [0.7, 0.7, 0.7, 1.0])
            mat = make_pbr_material(f"Mat_{obj_spec['name']}_{lname}", tuple(rgba[:3]), roughness=0.48)
            for o in imported:
                o.data.materials.clear()
                o.data.materials.append(mat)
        else:
            imported = []

        parent_node = pivot_objs.get(lname, asset_root)
        for o in imported:
            o.name = f"{obj_spec['name']}_{lname}"
            link_to_collection(o, col)
            if parent_node in pivot_frame_mats:
                # Express mesh vertices in PivotFrame's local frame (Pivot sits at identity inside PivotFrame!)
                M_piv_inv = pivot_frame_mats[parent_node].inverted()
                o.data.transform(M_piv_inv @ o.matrix_world)
                o.matrix_world = Matrix.Identity(4)
                o.data.update()
            o.parent = parent_node
            for poly in o.data.polygons:
                poly.use_smooth = True

if not use_base:
    if scene.world is None:
        w = bpy.data.worlds.new("World_Real2Sim")
        w.use_nodes = True
        bg = w.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.94, 0.96, 1.0, 1.0)
            bg.inputs["Strength"].default_value = 1.4
        scene.world = w

    configure_cycles(scene, samples=32, res=(960, 720))
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=payload["out_blend"])
print(f"Saved Blender scene -> {payload['out_blend']} ({len(bpy.data.objects)} objects)")
"""
    bl_script = work / "_assemble_blender_tmp.py"
    bl_script.write_text(bl_code)
    gpu = pick_best_gpu()
    env = clean_offline_env({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu} if gpu else None)
    subprocess.run([bl_bin, "-b", "--python-exit-code", "1", "--python", str(bl_script), "--", str(payload_p)], env=env, check=True)
    if not out_blend.is_file():
        raise RuntimeError(f"Blender finished without writing {out_blend}")
    return out_blend


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--object", default="", help="Recompile only this object's MJCF/URDF, then re-assemble full scene")
    ap.add_argument("--reuse-hulls", action="store_true", help="Reuse CoACD hulls if geometry/scale fingerprint matches")
    ap.add_argument("--coacd-threshold", type=float, default=None)
    ap.add_argument("--coacd-preprocess-resolution", type=int, default=None)
    ap.add_argument("--room-shell-json", type=Path, default=None, help="Optional static wall boxes for MuJoCo scene_room.xml")
    ap.add_argument("--room-shell-py", type=Path, default=None, help="Optional procedural Blender room-shell script for scene_real2sim.blend")
    ap.add_argument("--base-blend", type=Path, default=None, help="Optional AHA-3D shell .blend (preserving textured room/lights/props) for scene_real2sim.blend")
    ap.add_argument("--skip-blender", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    coacd_thr = args.coacd_threshold if args.coacd_threshold is not None else float(cfg["defaults"]["coacd_threshold"])
    coacd_res = args.coacd_preprocess_resolution if args.coacd_preprocess_resolution is not None else int(cfg["defaults"].get("coacd_preprocess_resolution", 50))
    work = args.work_dir.expanduser().resolve()
    manifest = json.loads((work / "manifest.json").read_text())

    # 1. Compile target object(s)
    compiled_count = 0
    for obj in manifest["objects"]:
        name = obj["name"]
        if args.object and name != args.object:
            continue
        obj_dir = Path(obj["dir"])
        if not (obj_dir / "joint_spec.json").is_file():
            print(f"[skip] {name}: no joint_spec.json")
            continue
        compile_single_object(obj_dir, cfg, args.reuse_hulls, coacd_thr, coacd_res)
        compiled_count += 1

    if compiled_count == 0:
        raise RuntimeError("No objects compiled — check --object name and Stage 4 joint_spec.json files.")

    # 2. Always assemble shared room outputs from ALL compiled objects in manifest (never clobber full room with 1 subset!)
    all_compiled = []
    for obj in manifest["objects"]:
        obj_dir = Path(obj["dir"])
        sim_dir = obj_dir / "sim"
        if (sim_dir / "scene.xml").is_file() and (sim_dir / "build_info.json").is_file():
            all_compiled.append({"name": obj["name"], "dir": str(obj_dir), "sim_dir": str(sim_dir)})

    # Persist room shell args so targeted --object rebuilds keep perimeter walls automatically!
    state_p = work / "_compile_state.json"
    prev_state = json.loads(state_p.read_text()) if state_p.is_file() else {}
    shell_json = args.room_shell_json or (Path(prev_state["room_shell_json"]) if prev_state.get("room_shell_json") else None)
    shell_py = args.room_shell_py or (Path(prev_state["room_shell_py"]) if prev_state.get("room_shell_py") else None)
    base_blend = args.base_blend or (Path(prev_state["base_blend"]) if prev_state.get("base_blend") else None)
    state_p.write_text(json.dumps({
        "room_shell_json": str(shell_json.resolve()) if shell_json else None,
        "room_shell_py": str(shell_py.resolve()) if shell_py else None,
        "base_blend": str(base_blend.resolve()) if base_blend else None,
    }, indent=2))

    if all_compiled:
        assemble_mujoco_room(work, all_compiled, shell_json)
        if not args.skip_blender:
            assemble_blender_scene(work, all_compiled, cfg, shell_py, base_blend=base_blend)


if __name__ == "__main__":
    main()
