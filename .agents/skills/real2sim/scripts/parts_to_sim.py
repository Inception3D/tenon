#!/usr/bin/env python
"""Per-part meshes -> simulation asset (MuJoCo MJCF + URDF). Run in the configured `sim_python` env.

Each part becomes one rigid link:
    visual     the part mesh, components below --min-component-area of the part dropped
    collision  CoACD convex decomposition of that cleaned mesh
    inertial   mass from the spec, COM/inertia from the convex hulls at uniform density
Joints are NOT predicted by the model; they come from the hand-written spec.

Spec (JSON). Pivots/axes/prop positions are in the MESH frame, i.e. the coordinates of the
part OBJs, so they can be read off in any viewer:
    {"parts_dir": ..., "up": "y" | "z", "scale": metres per mesh unit,
     "links":  [{"name", "mesh", "mass", "rgba", ["coacd_threshold"],    first link = welded base
                 ["hull_clip": [axis, min]]}],   hulls only from faces with mesh coordinate axis >= min
                                                 (e.g. a lid's skirt that dips into the pot it rests on)
     "joints": [{"name", "parent", "child", "type": "revolute" | "prismatic",
                 "pivot": [x,y,z], "axis": [x,y,z], "range": [lo, hi]}    deg / mesh units (prismatic range is scaled by `scale` to metres)
                | {"name", "parent", "child", "type": "free"}             loose part (a lid that lifts off):
                                                                          its own free body, resting on the parent
                | {"name", "parent", "child", "type": "fixed"}],          welded to the parent (extra static part)
     "exclude_collisions": [[link, link]],                      siblings that touch at rest
     "props": [{"type": "box" | "cylinder" | "sphere", "size": metres (MJCF half-sizes),
                "xz": [x, z] (mesh), "shelf_y": y (mesh, top surface), "mass", "rgba"}]}

Outputs in --out: meshes/*.obj, scene.xml (MuJoCo, floor + props + position actuators),
<name>.urdf (links/joints only, for SAPIEN / PyBullet / Isaac), build_info.json.
"""
import argparse
import json
import re
import time
from pathlib import Path

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _check_safe_id(raw: str, kind: str) -> str:
    s = str(raw).strip()
    if s in ("", ".", "..") or ".." in s or not _SAFE_ID_RE.match(s):
        raise ValueError(f"Unsafe {kind} {raw!r}: must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}$ without '..'")
    return s

import coacd
import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.csgraph import connected_components

UP = {"y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),  # (x, y, z) -> (x, -z, y)
      "z": np.eye(3)}


def drop_small_components(v, f, min_frac):
    """Remove connected components (shared vertex position) below min_frac of the part's area."""
    _, inv = np.unique(v, axis=0, return_inverse=True)
    fw = inv.reshape(-1)[f]
    nf, nv = len(f), fw.max() + 1
    g = sp.csr_matrix((np.ones(nf * 3, np.int8), (np.repeat(np.arange(nf), 3), fw.reshape(-1))), shape=(nf, nv))
    _, lab = connected_components(sp.bmat([[None, g], [g.T, None]]).tocsr(), directed=False)
    flab = lab[:nf]
    area = trimesh.triangles.area(v[f])
    comp_area = np.bincount(flab, weights=area)
    keep_comp = comp_area >= min_frac * area.sum()
    keep = keep_comp[flab]
    m = trimesh.Trimesh(v, f[keep], process=False)
    m.remove_unreferenced_vertices()
    stats = dict(components=int(keep_comp.size), kept=int(keep_comp.sum()),
                 dropped_area_frac=float(1 - comp_area[keep_comp].sum() / area.sum()))
    return m, stats


def hull_inertia(hulls, mass):
    """COM and inertia (about COM) of the union of convex hulls at uniform density, scaled to mass."""
    vols, coms, inertias = [], [], []
    for h in hulls:
        h = trimesh.Trimesh(*h, process=True).convex_hull
        vols.append(h.volume)
        coms.append(h.center_mass)
        inertias.append(h.moment_inertia)  # density 1, about its own COM
    vols, coms = np.array(vols), np.array(coms)
    com = (vols[:, None] * coms).sum(0) / vols.sum()
    inertia = np.zeros((3, 3))
    for vol, c, ii in zip(vols, coms, inertias):
        d = c - com
        inertia += ii + vol * (d @ d * np.eye(3) - np.outer(d, d))
    return com, inertia * mass / vols.sum()


def fmt(a):
    return " ".join(f"{x:.6g}" for x in np.ravel(a))


def write_mjcf(path, name, links, joints, spec, props):
    """links: name -> dict(vis, cols, com, inertia, mass, rgba); joints in sim frame."""
    child_of = {j["child"]: j for j in joints}
    kids = {}
    for j in joints:
        if j["type"] != "free":  # loose parts are top-level free bodies, not children
            kids.setdefault(j["parent"], []).append(j["child"])
    base = spec["links"][0]["name"]
    loose = [j["child"] for j in joints if j["type"] == "free"]

    asset = [f'    <mesh name="{n}_vis" file="{L["vis"]}" inertia="shell"/>' for n, L in links.items()]
    asset += [f'    <mesh name="{n}_col{i}" file="{c}"/>' for n, L in links.items() for i, c in enumerate(L["cols"])]

    def body_xml(n, ind):
        L, pad = links[n], " " * ind
        out = [f'{pad}<body name="{n}">',
               f'{pad}  <inertial pos="{fmt(L["com"])}" mass="{L["mass"]:.6g}" '
               f'fullinertia="{fmt(L["inertia"][[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])}"/>']
        if n in child_of and child_of[n]["type"] == "free":
            out.append(f'{pad}  <freejoint name="{child_of[n]["name"]}"/>')
        elif n in child_of and child_of[n]["type"] != "fixed":
            j = child_of[n]
            kind = "hinge" if j["type"] == "revolute" else "slide"
            out.append(f'{pad}  <joint name="{j["name"]}" type="{kind}" pos="{fmt(j["pivot"])}" '
                       f'axis="{fmt(j["axis"])}" range="{fmt(j["range"])}" damping="0.5" armature="0.01"/>')
        out.append(f'{pad}  <geom class="visual" mesh="{n}_vis" rgba="{fmt(L["rgba"])}"/>')
        out += [f'{pad}  <geom class="collision" mesh="{n}_col{i}"/>' for i in range(len(L["cols"]))]
        for k in kids.get(n, []):
            out += body_xml(k, ind + 2)
        out.append(f"{pad}</body>")
        return out

    prop_xml = []
    for i, p in enumerate(props):
        prop_xml += [f'    <body name="prop{i}" pos="{fmt(p["pos"])}">', "      <freejoint/>",
                     f'      <geom type="{p["type"]}" size="{fmt(p["size"])}" mass="{p["mass"]}" '
                     f'rgba="{fmt(p["rgba"])}" friction="1 0.01 0.001"/>', "    </body>"]

    act = [
        f'    <position name="{j["name"]}" joint="{j["name"]}" '
        f'kp="{j.get("kp", 1200 if j["type"] == "prismatic" else 200)}" '
        f'kv="{j.get("kv", 44 if j["type"] == "prismatic" else 8)}" '
        f'ctrlrange="{fmt(j["range"])}"/>'
        for j in joints if j["type"] not in ("free", "fixed")
    ]
    # jointed parent/child pairs touch along the cut seam; MuJoCo's parent filter does not cover a
    # parent welded to the world (the base), so exclude them explicitly (a loose part must rest on its parent)
    pairs = [(j["parent"], j["child"]) for j in joints if j["type"] != "free"]
    pairs += [tuple(p) for p in spec.get("exclude_collisions", [])]
    excl = [f'    <exclude body1="{a}" body2="{b}"/>' for a, b in pairs]

    xml = f"""<mujoco model="{name}">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"><flag multiccd="enable"/></option>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="8192"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0 0 0"/>
  </visual>
  <default>
    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="1" density="0"/></default>
    <default class="collision"><geom type="mesh" contype="1" conaffinity="1" group="3" density="0" rgba="0.9 0.3 0.3 0.6" friction="1 0.01 0.001"/></default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="0.85 0.88 0.92" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.93 0.93" rgb2="0.87 0.87 0.87" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="8 8" reflectance="0"/>
{chr(10).join(asset)}
  </asset>
  <worldbody>
    <light name="key" pos="-0.63 -2.14 1.43" dir="0.25 0.85 -0.45" directional="true" castshadow="true" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="plane" pos="0 0 -0.002" size="4 4 0.1" material="floor"/>
{chr(10).join(body_xml(base, 4))}
{chr(10).join(line for n in loose for line in body_xml(n, 4))}
{chr(10).join(prop_xml)}
  </worldbody>
  <contact>
{chr(10).join(excl)}
  </contact>
  <actuator>
{chr(10).join(act)}
  </actuator>
</mujoco>
"""
    Path(path).write_text(xml)


def write_urdf(path, name, links, joints, spec):
    """URDF child-link frames sit at their joint pivot, so meshes/inertials are offset by -pivot."""
    origin = {spec["links"][0]["name"]: np.zeros(3)}
    for j in joints:
        origin[j["child"]] = np.asarray(j.get("pivot", np.zeros(3)))
    out = [f'<robot name="{name}">']
    for n, L in links.items():
        o = -origin[n]
        I = L["inertia"]
        out += [f'  <link name="{n}">',
                f'    <inertial><origin xyz="{fmt(L["com"] + o)}"/><mass value="{L["mass"]:.6g}"/>'
                f'<inertia ixx="{I[0, 0]:.6g}" iyy="{I[1, 1]:.6g}" izz="{I[2, 2]:.6g}" '
                f'ixy="{I[0, 1]:.6g}" ixz="{I[0, 2]:.6g}" iyz="{I[1, 2]:.6g}"/></inertial>',
                f'    <visual><origin xyz="{fmt(o)}"/><geometry><mesh filename="meshes/{L["vis"]}"/></geometry>'
                f'<material name="{n}_mat"><color rgba="{fmt(L["rgba"])}"/></material></visual>']
        out += [f'    <collision><origin xyz="{fmt(o)}"/><geometry><mesh filename="meshes/{c}"/></geometry></collision>'
                for c in L["cols"]]
        out.append("  </link>")
    for j in joints:
        if j["type"] in ("free", "fixed"):
            out += [f'  <joint name="{j["name"]}" type="{"floating" if j["type"] == "free" else "fixed"}">',
                    f'    <parent link="{j["parent"]}"/><child link="{j["child"]}"/>',
                    f'    <origin xyz="{fmt(origin[j["child"]] - origin[j["parent"]])}"/>',
                    "  </joint>"]
            continue
        kind = j["type"]
        lo, hi = j["range"]
        out += [f'  <joint name="{j["name"]}" type="{kind}">',
                f'    <parent link="{j["parent"]}"/><child link="{j["child"]}"/>',
                f'    <origin xyz="{fmt(origin[j["child"]] - origin[j["parent"]])}"/>',
                f'    <axis xyz="{fmt(j["axis"])}"/>',
                f'    <limit lower="{lo:.6g}" upper="{hi:.6g}" effort="20" velocity="2"/>',
                "  </joint>"]
    out.append("</robot>")
    Path(path).write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-component-area", type=float, default=0.01)
    ap.add_argument("--coacd-threshold", type=float, default=0.05, help="CoACD concavity threshold")
    ap.add_argument("--coacd-preprocess-resolution", type=int, default=100,
                    help="manifold preprocessing grid; higher = hulls hug thin walls more tightly")
    ap.add_argument("--reuse-hulls", action="store_true",
                    help="keep the CoACD hulls already in --out/meshes (spec edits to joints/props/masses only)")
    a = ap.parse_args()
    spec = json.loads(a.spec.read_text())
    name = _check_safe_id(spec.get("name", a.spec.stem), "model name")
    out_root = a.out.resolve()
    raw_meshes_dir = a.out / "meshes"
    if raw_meshes_dir.is_symlink():
        raise ValueError(f"Refusing to write into symlinked meshes directory: {raw_meshes_dir}")
    meshes_dir = raw_meshes_dir.resolve()
    if out_root not in meshes_dir.parents:
        raise ValueError(f"Output meshes directory escapes --out: {meshes_dir} (out={out_root})")
    meshes_dir.mkdir(parents=True, exist_ok=True)

    def _safe_out_mesh(fname: str) -> Path:
        p = (meshes_dir / fname).resolve()
        if meshes_dir not in p.parents:
            raise ValueError(f"Export path escapes {meshes_dir}: {p}")
        return p

    R, s = UP[spec.get("up", "y")], float(spec["scale"])

    parts_root = Path(spec["parts_dir"]).resolve()
    raw = {}
    for L in spec["links"]:
        ln = _check_safe_id(L["name"], "link name")
        L["name"] = ln
        mp = (parts_root / L["mesh"]).resolve()
        if parts_root not in mp.parents and mp != parts_root:
            raise ValueError(f"Link {ln!r} mesh escapes parts_dir: {L['mesh']!r}")
        raw[ln] = trimesh.load(mp, force="mesh", process=False)
    for j in spec.get("joints", []):
        j["name"] = _check_safe_id(j["name"], "joint name")
    # mesh frame -> sim frame: rotate up to +Z, scale to metres, centre in XY, stand on z = 0
    allv = np.concatenate([np.asarray(m.vertices) for m in raw.values()]) @ R.T * s
    t = -np.array([*(allv[:, :2].min(0) + allv[:, :2].max(0)) / 2, allv[:, 2].min()])
    to_sim = lambda p: np.asarray(p, float) @ R.T * s + t  # noqa: E731

    coacd.set_log_level("error")
    links, info = {}, dict(spec=str(a.spec), transform=dict(R=R.tolist(), scale=s, t=t.tolist()), links={})
    for L in spec["links"]:
        n, t0 = L["name"], time.time()
        m = raw[n]
        clean, st = drop_small_components(np.asarray(m.vertices, float), np.asarray(m.faces), a.min_component_area)
        v = to_sim(clean.vertices)
        vis = f"{n}_visual.obj"
        trimesh.Trimesh(v, clean.faces, process=False).export(_safe_out_mesh(vis))
        old = sorted(meshes_dir.glob(f"{n}_col*.obj"))
        if a.reuse_hulls and old:
            hulls = [(h.vertices, h.faces) for h in (trimesh.load(p, process=False) for p in old)]
        else:
            for p in old:
                p.unlink()
            hf = np.asarray(clean.faces)
            if "hull_clip" in L:
                ax, lo = L["hull_clip"]
                hf = hf[(np.asarray(clean.vertices)[hf, ax] >= lo).all(1)]
            hulls = coacd.run_coacd(coacd.Mesh(v, hf), threshold=L.get("coacd_threshold", a.coacd_threshold),
                                    preprocess_mode="on", preprocess_resolution=a.coacd_preprocess_resolution, seed=0)
        # Clamp CoACD marching-cubes manifold bloat to the link's exact visual AABB
        vmin, vmax = v.min(0), v.max(0)
        clamped = []
        for hv, hf in hulls:
            hv_c = np.clip(np.asarray(hv, float), vmin, vmax)
            try:
                ch = trimesh.Trimesh(hv_c, hf, process=True).convex_hull
            except Exception:
                continue
            if ch.volume > 1e-9:
                clamped.append((np.asarray(ch.vertices), np.asarray(ch.faces)))
        if clamped:
            hulls = clamped
        cols = []
        for i, (hv, hf) in enumerate(hulls):
            cols.append(f"{n}_col{i:02d}.obj")
            trimesh.Trimesh(hv, hf, process=False).export(_safe_out_mesh(cols[-1]))
        com, inertia = hull_inertia(hulls, L["mass"])
        links[n] = dict(vis=vis, cols=cols, com=com, inertia=inertia, mass=L["mass"],
                        rgba=L.get("rgba", [0.7, 0.7, 0.7, 1]))
        info["links"][n] = dict(**st, faces=int(len(clean.faces)), hulls=len(hulls), mass=L["mass"],
                                com=com.tolist(), seconds=round(time.time() - t0, 1))
        print(f"[{n}] {len(clean.faces):,} faces, dropped {st['components'] - st['kept']} components "
              f"({100 * st['dropped_area_frac']:.2f}% area), {len(hulls)} hulls, {time.time() - t0:.0f}s", flush=True)

    joints = []
    for j in spec["joints"]:
        if j["type"] in ("free", "fixed"):
            joints.append(dict(j))
            continue
        rng = np.radians(j["range"]) if j["type"] == "revolute" else np.asarray(j["range"], float) * s
        ax = R @ np.asarray(j["axis"], float)
        joints.append({**j, "pivot": to_sim(j["pivot"]), "axis": ax / np.linalg.norm(ax), "range": rng})
    props = []
    for p in spec.get("props", []):
        half_h = {"box": lambda z: z[2], "cylinder": lambda z: z[1], "sphere": lambda z: z[0]}[p["type"]](p["size"])
        base = to_sim([p["xz"][0], p["shelf_y"], p["xz"][1]])
        props.append({**p, "pos": base + [0, 0, half_h + 0.005]})  # dropped from 5 mm, settles in sim

    write_mjcf(a.out / "scene.xml", name, links, joints, spec, props)
    write_urdf(a.out / f"{name}.urdf", name, links, joints, spec)
    info["joints"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in j.items()} for j in joints]
    (a.out / "build_info.json").write_text(json.dumps(info, indent=1))
    print("wrote", a.out / "scene.xml", "and", a.out / f"{name}.urdf")


if __name__ == "__main__":
    main()
