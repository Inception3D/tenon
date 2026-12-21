#!/usr/bin/env python3
"""Stage 5: Multi-Modal QA & Physics-in-the-Loop Verification for Image-to-Sim Assets & Scenes.

Enforces strict pass/fail gates (exits with status 1 if any required gate fails) and writes `qa/qa_report.json`:
  Gate 1 (Manifest, Placement & Scene Fit Hygiene):
    • Every requested manifest object must have compiled sim/scene.xml + registration.json
    • Checks support gap (<= 2.5 cm) and floor clearance (>= -0.5 cm below scene z_floor)
    • In `aha3d-scene` mode, checks live median proxy-to-mesh triangle fit error (<= 5.0 cm)
    • Checks that objects marked `articulated: true` actually have >= 1 non-fixed actuator
  Gate 2 (Live MuJoCo Physics & Joint Rollout — via system ffmpeg, zero imageio_ffmpeg dependency):
    • 1.0 s (500-step) gravity settling: checks NaNs, per-step max drift (< 1.5 cm), and quaternion tilt (< 5.0 deg)
    • Per-step tracking error across BOTH open AND close sweeps (< 5.0 deg revolute, < 1.5 cm prismatic)
    • Sweeps prefixed actuators inside unified `scene_room.xml` (individual + simultaneous) to catch wall/neighbor jams
    • Renders 4-frame articulation strip (`verify_joints_<obj>.jpg`) + MP4 (`verify_rollout_<obj>.mp4`)
  Gate 3 (Optional Blender True World-Space BVH + Closed-Solid Containment Audit):
    • Audits all cross-collection & moving-sibling mesh pairs in `scene_real2sim.blend` at 0%..100% joint travel
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from _common import (
    check_placement_consistency,
    ensure_dir,
    load_runtime_config,
    maybe_reexec_python,
    parse_config_arg,
    rot_z,
    validate_mode_contract,
)


def _maybe_reexec():
    cfg = load_runtime_config(parse_config_arg())
    maybe_reexec_python(cfg["environments"]["sim_python"], "_REAL2SIM_IN_SIM_ENV", {"MUJOCO_GL": "egl"})


_maybe_reexec()

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw


def _write_mp4_ffmpeg(frames: list[np.ndarray], out_mp4: Path, fps: int = 25):
    """Encode RGB uint8 frames directly via system ffmpeg (no imageio_ffmpeg/av dependency)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg binary not found on PATH; cannot encode rollout MP4.")
    h, w = frames[0].shape[:2]
    cmd = [
        ff, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with status {rc} while encoding {out_mp4}")


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))
    return float(math.degrees(2.0 * math.acos(dot)))


def _render_frame(renderer, model, data, lookat, dist, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = azimuth
    cam.elevation = elevation
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def verify_mujoco_asset(name: str, xml_path: Path, out_dir: Path, expect_articulated: bool = False):
    """Run 1.0 s gravity settling + per-step open/close joint actuation sweep on a MuJoCo XML."""
    ensure_dir(out_dir)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    centers, radii = [], []
    for gid in range(model.ngeom):
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        centers.append(data.geom_xpos[gid].copy())
        radii.append(float(model.geom_rbound[gid]))
    if centers:
        c_arr, r_arr = np.asarray(centers), np.asarray(radii)
        lo, hi = (c_arr - r_arr[:, None]).min(0), (c_arr + r_arr[:, None]).max(0)
        lookat = 0.5 * (lo + hi)
        dist = max(0.55, 1.05 * float(np.linalg.norm(hi - lo)))
    else:
        lookat, dist = np.array([0.0, 0.0, 0.4]), 1.4

    init_xpos = data.xpos.copy()
    init_xquat = data.xquat.copy()
    nan_detected = False
    max_drift_m = 0.0
    max_tilt_deg = 0.0
    for _ in range(500):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            nan_detected = True
            break
        d_now = float(np.linalg.norm(data.xpos - init_xpos, axis=1).max())
        max_drift_m = max(max_drift_m, d_now)
        for bid in range(1, model.nbody):
            max_tilt_deg = max(max_tilt_deg, _quat_angle_deg(init_xquat[bid], data.xquat[bid]))

    renderer = mujoco.Renderer(model, height=480, width=640)
    video_frames, strip_frames, joint_results = [], [], []

    if model.nu == 0:
        for az in (-45, 45, 135, 225):
            fr = _render_frame(renderer, model, data, lookat, dist, az, -22)
            strip_frames.append((f"az={az}", fr))
            video_frames.append(fr)
    else:
        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"act_{aid}"
            jid = int(model.actuator_trnid[aid, 0])
            jtype = int(model.jnt_type[jid])
            qadr = int(model.jnt_qposadr[jid])
            lo_r, hi_r = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
            q_closed = 0.0 if (lo_r <= 0.0 <= hi_r) else lo_r
            q_open = hi_r if abs(hi_r - q_closed) >= abs(lo_r - q_closed) else lo_r

            n_open, n_hold, n_close, n_end = 700, 150, 700, 150
            snap_steps = {0: "0%", n_open // 3: "33%", (2 * n_open) // 3: "66%", n_open + 100: "100%"}
            j_snaps = {}
            max_open_err, max_close_err = 0.0, 0.0
            end_open_err, end_close_err = 0.0, 0.0

            cam_az = -125.0
            if jtype == mujoco.mjtJoint.mjJNT_SLIDE:
                j_ax = np.asarray(data.xaxis[jid], dtype=np.float64)
                sgn = 1.0 if (q_open >= q_closed) else -1.0
                open_dir = sgn * j_ax
                if math.hypot(open_dir[0], open_dir[1]) > 0.15:
                    cam_az = math.degrees(math.atan2(-open_dir[1], -open_dir[0])) + 34.0
            elif jtype == mujoco.mjtJoint.mjJNT_HINGE:
                bid_c = int(model.jnt_bodyid[jid])
                v_out = data.xpos[bid_c] - lookat
                if math.hypot(v_out[0], v_out[1]) > 0.05:
                    cam_az = math.degrees(math.atan2(-v_out[1], -v_out[0])) + 30.0

            for step in range(n_open + n_hold + n_close + n_end):
                if step < n_open:
                    cmd = q_closed + (step / float(n_open)) * (q_open - q_closed)
                elif step < n_open + n_hold:
                    cmd = q_open
                elif step < n_open + n_hold + n_close:
                    cmd = q_open + ((step - n_open - n_hold) / float(n_close)) * (q_closed - q_open)
                else:
                    cmd = q_closed
                data.ctrl[aid] = cmd
                mujoco.mj_step(model, data)
                err_now = abs(float(data.qpos[qadr]) - cmd)
                if step < n_open + n_hold:
                    max_open_err = max(max_open_err, err_now)
                else:
                    max_close_err = max(max_close_err, err_now)
                if step == n_open + n_hold - 1:
                    end_open_err = abs(float(data.qpos[qadr]) - q_open)
                if step == n_open + n_hold + n_close + n_end - 1:
                    end_close_err = abs(float(data.qpos[qadr]) - q_closed)

                if step in snap_steps:
                    j_snaps[snap_steps[step]] = _render_frame(renderer, model, data, lookat, dist, cam_az, -22)
                if step % 24 == 0:
                    video_frames.append(_render_frame(renderer, model, data, lookat, dist, cam_az, -22))

            unit = "deg" if jtype == mujoco.mjtJoint.mjJNT_HINGE else "m"
            conv = math.degrees if unit == "deg" else (lambda x: x)
            e_open, e_close = conv(end_open_err), conv(end_close_err)
            e_peak = conv(max(max_open_err, max_close_err))
            worst = max(e_open, e_close, e_peak)
            ok_track = (worst < 5.0) if unit == "deg" else (worst < 0.015)
            joint_results.append({
                "actuator": aname,
                "type": "revolute" if unit == "deg" else "prismatic",
                "q_closed": round(conv(q_closed), 3),
                "q_open": round(conv(q_open), 3),
                "end_open_err": round(e_open, 3),
                "end_close_err": round(e_close, 3),
                "peak_transient_err": round(e_peak, 3),
                "unit": unit,
                "passed": bool(ok_track),
            })
            for lbl in ("0%", "33%", "66%", "100%"):
                if lbl in j_snaps:
                    strip_frames.append((f"{aname} {lbl}", j_snaps[lbl]))

    renderer.close()

    strip_path = None
    if strip_frames:
        cols = min(4, len(strip_frames))
        rows = (len(strip_frames) + cols - 1) // cols
        h, w = strip_frames[0][1].shape[:2]
        canvas = Image.new("RGB", (w * cols, h * rows), (15, 16, 20))
        for idx, (lbl, arr) in enumerate(strip_frames):
            im = Image.fromarray(arr)
            d = ImageDraw.Draw(im)
            d.rectangle([(0, 0), (w, 28)], fill=(0, 0, 0))
            d.text((8, 6), f"{name} | {lbl}", fill=(255, 240, 130))
            r, c = divmod(idx, cols)
            canvas.paste(im, (c * w, r * h))
        strip_path = out_dir / f"verify_joints_{name}.jpg"
        canvas.save(strip_path, quality=92)

    mp4_path = None
    if len(video_frames) >= 4:
        mp4_path = out_dir / f"verify_rollout_{name}.mp4"
        _write_mp4_ffmpeg(video_frames, mp4_path, fps=25)

    articulation_ok = (not expect_articulated) or (model.nu > 0)
    passed = (
        (not nan_detected)
        and (max_drift_m < 0.015)
        and (max_tilt_deg < 5.0)
        and articulation_ok
        and all(j["passed"] for j in joint_results)
    )
    return {
        "name": name,
        "xml": str(xml_path),
        "nan_detected": nan_detected,
        "gravity_max_drift_cm": round(max_drift_m * 100.0, 3),
        "gravity_max_tilt_deg": round(max_tilt_deg, 3),
        "expect_articulated": expect_articulated,
        "actuator_count": int(model.nu),
        "articulation_ok": bool(articulation_ok),
        "joints": joint_results,
        "strip_jpg": str(strip_path) if strip_path else None,
        "rollout_mp4": str(mp4_path) if mp4_path else None,
        "passed": bool(passed),
    }


def verify_mujoco_room(room_xml: Path, out_dir: Path, expected_objects: list[str] | None = None,
                       expected_actuators: int = 0,
                       expected_poses: dict[str, tuple[np.ndarray, float]] | None = None):
    """Step unified room XML under gravity, verify manifest/pose/actuator coverage, sweep ALL room actuators, and render 4-view."""
    model = mujoco.MjModel.from_xml_path(str(room_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(1, model.nbody)]
    missing_bodies = [n for n in (expected_objects or []) if not any(bn.startswith((f"{n}/", f"{n}_")) or bn == n for bn in body_names)]
    actuators_ok = (model.nu == expected_actuators) if expected_objects is not None else True

    # Verify compiled scene_room.xml root-body poses match authoritative registration + build_info (catches stale room XML!)
    pose_mismatches = []
    for n, (exp_pos, exp_yaw_deg) in (expected_poses or {}).items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{n}/base")
        if bid < 0:
            for b in range(1, model.nbody):
                bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                if bn.startswith(f"{n}/"):
                    bid = b
                    break
        if bid < 0:
            pose_mismatches.append({"name": n, "error": "root body not found in scene_room.xml"})
            continue
        act_pos = np.asarray(data.xpos[bid], dtype=np.float64)
        pos_err_cm = float(np.linalg.norm(act_pos - exp_pos) * 100.0)
        exp_q = np.array([math.cos(0.5 * math.radians(exp_yaw_deg)), 0.0, 0.0, math.sin(0.5 * math.radians(exp_yaw_deg))])
        yaw_err_deg = _quat_angle_deg(exp_q, np.asarray(data.xquat[bid], dtype=np.float64))
        if pos_err_cm > 0.5 or yaw_err_deg > 0.5:
            pose_mismatches.append({
                "name": n,
                "pos_err_cm": round(pos_err_cm, 3),
                "yaw_err_deg": round(yaw_err_deg, 3),
                "expected_pos": [round(float(x), 4) for x in exp_pos],
                "actual_pos": [round(float(x), 4) for x in act_pos],
            })

    init_xpos, init_xquat = data.xpos.copy(), data.xquat.copy()
    nan_detected = False
    max_drift_m, max_tilt_deg = 0.0, 0.0
    for _ in range(500):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            nan_detected = True
            break
        max_drift_m = max(max_drift_m, float(np.linalg.norm(data.xpos - init_xpos, axis=1).max()))
        for bid in range(1, model.nbody):
            max_tilt_deg = max(max_tilt_deg, _quat_angle_deg(init_xquat[bid], data.xquat[bid]))

    room_joints = []
    for aid in range(model.nu):
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"act_{aid}"
        jid = int(model.actuator_trnid[aid, 0])
        jtype = int(model.jnt_type[jid])
        qadr = int(model.jnt_qposadr[jid])
        lo_r, hi_r = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
        q_closed = 0.0 if (lo_r <= 0.0 <= hi_r) else lo_r
        q_open = hi_r if abs(hi_r - q_closed) >= abs(lo_r - q_closed) else lo_r
        peak_err = 0.0
        for step in range(700):
            cmd = q_closed + (step / 700.0) * (q_open - q_closed)
            data.ctrl[aid] = cmd
            mujoco.mj_step(model, data)
            peak_err = max(peak_err, abs(float(data.qpos[qadr]) - cmd))
        for _ in range(150):
            data.ctrl[aid] = q_open
            mujoco.mj_step(model, data)
            peak_err = max(peak_err, abs(float(data.qpos[qadr]) - q_open))
        err_open = abs(float(data.qpos[qadr]) - q_open)
        for step in range(700):
            cmd = q_open + (step / 700.0) * (q_closed - q_open)
            data.ctrl[aid] = cmd
            mujoco.mj_step(model, data)
            peak_err = max(peak_err, abs(float(data.qpos[qadr]) - cmd))
        for _ in range(150):
            data.ctrl[aid] = q_closed
            mujoco.mj_step(model, data)
            peak_err = max(peak_err, abs(float(data.qpos[qadr]) - q_closed))
        err_close = abs(float(data.qpos[qadr]) - q_closed)
        unit = "deg" if jtype == mujoco.mjtJoint.mjJNT_HINGE else "m"
        conv = math.degrees if unit == "deg" else (lambda x: x)
        worst = conv(max(err_open, err_close, peak_err))
        ok = (worst < 5.0) if unit == "deg" else (worst < 0.015)
        room_joints.append({
            "actuator": aname,
            "end_open_err": round(conv(err_open), 3),
            "end_close_err": round(conv(err_close), 3),
            "peak_transient_err": round(conv(peak_err), 3),
            "unit": unit,
            "passed": bool(ok),
        })

    mujoco.mj_resetData(model, data)
    for _ in range(250):
        mujoco.mj_step(model, data)
    act_meta = []
    for aid in range(model.nu):
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"act_{aid}"
        jid = int(model.actuator_trnid[aid, 0])
        jtype = int(model.jnt_type[jid])
        qadr = int(model.jnt_qposadr[jid])
        lo_r, hi_r = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
        q_closed = 0.0 if (lo_r <= 0.0 <= hi_r) else lo_r
        q_open = hi_r if abs(hi_r - q_closed) >= abs(lo_r - q_closed) else lo_r
        act_meta.append((aid, aname, jtype, qadr, q_closed, q_open))

    sim_penetrations = {}
    sim_peak_err = {aid: 0.0 for aid, *_ in act_meta}
    sim_end_open_err = {aid: 0.0 for aid, *_ in act_meta}
    sim_end_close_err = {aid: 0.0 for aid, *_ in act_meta}

    def _record_contacts():
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.dist < -0.005:
                b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1]) or str(c.geom1)
                b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2]) or str(c.geom2)
                pair = tuple(sorted((b1, b2)))
                sim_penetrations[pair] = max(sim_penetrations.get(pair, 0.0), float(-c.dist * 100.0))

    # Simultaneous open (smoothstep 750 steps) + hold open (200 steps) — check contacts EVERY step (zero subsampling blind spots!)
    for step in range(750):
        u = step / 750.0
        s = u * u * (3.0 - 2.0 * u)
        for aid, _, _, qadr, qc, qo in act_meta:
            data.ctrl[aid] = qc + s * (qo - qc)
        mujoco.mj_step(model, data)
        for aid, _, _, qadr, qc, qo in act_meta:
            sim_peak_err[aid] = max(sim_peak_err[aid], abs(float(data.qpos[qadr]) - float(data.ctrl[aid])))
        _record_contacts()
    for step in range(200):
        for aid, _, _, _, _, qo in act_meta:
            data.ctrl[aid] = qo
        mujoco.mj_step(model, data)
        for aid, _, _, qadr, _, qo in act_meta:
            sim_peak_err[aid] = max(sim_peak_err[aid], abs(float(data.qpos[qadr]) - qo))
        _record_contacts()
    for aid, _, _, qadr, _, qo in act_meta:
        sim_end_open_err[aid] = abs(float(data.qpos[qadr]) - qo)

    # Simultaneous close (smoothstep 750 steps) + hold closed (200 steps) — check contacts EVERY step!
    for step in range(750):
        u = step / 750.0
        s = u * u * (3.0 - 2.0 * u)
        for aid, _, _, _, qc, qo in act_meta:
            data.ctrl[aid] = qo + s * (qc - qo)
        mujoco.mj_step(model, data)
        for aid, _, _, qadr, _, _ in act_meta:
            sim_peak_err[aid] = max(sim_peak_err[aid], abs(float(data.qpos[qadr]) - float(data.ctrl[aid])))
        _record_contacts()
    for step in range(200):
        for aid, _, _, _, qc, _ in act_meta:
            data.ctrl[aid] = qc
        mujoco.mj_step(model, data)
        for aid, _, _, qadr, qc, _ in act_meta:
            sim_peak_err[aid] = max(sim_peak_err[aid], abs(float(data.qpos[qadr]) - qc))
        _record_contacts()
    for aid, _, _, qadr, qc, _ in act_meta:
        sim_end_close_err[aid] = abs(float(data.qpos[qadr]) - qc)

    simultaneous_joints = []
    for aid, aname, jtype, qadr, qc, qo in act_meta:
        unit = "deg" if jtype == mujoco.mjtJoint.mjJNT_HINGE else "m"
        conv = math.degrees if unit == "deg" else (lambda x: x)
        e_open = conv(sim_end_open_err[aid])
        e_close = conv(sim_end_close_err[aid])
        e_peak = conv(sim_peak_err[aid])
        worst = max(e_open, e_close, e_peak)
        ok = (worst < 5.0) if unit == "deg" else (worst < 0.015)
        simultaneous_joints.append({
            "actuator": aname,
            "end_open_err": round(e_open, 3),
            "end_close_err": round(e_close, 3),
            "peak_transient_err": round(e_peak, 3),
            "unit": unit,
            "passed": bool(ok),
        })
    sim_pen_list = [{"a": a, "b": b, "penetration_cm": round(v, 2)} for (a, b), v in sorted(sim_penetrations.items(), key=lambda kv: -kv[1])]
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    centers = [data.geom_xpos[g].copy() for g in range(model.ngeom) if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    if centers:
        c_arr = np.asarray(centers)
        lookat = 0.5 * (c_arr.min(0) + c_arr.max(0))
        dist = max(1.2, 1.45 * float(np.linalg.norm(c_arr.max(0) - c_arr.min(0))))
    else:
        lookat, dist = np.array([0.0, 0.0, 0.5]), 2.5

    renderer = mujoco.Renderer(model, height=480, width=640)
    tiles = [_render_frame(renderer, model, data, lookat, dist, az, el) for az, el in ((-45, -30), (45, -30), (135, -30), (0, -82))]
    renderer.close()
    out_jpg = out_dir / "verify_room_mujoco.jpg"
    canvas = Image.new("RGB", (640 * 2, 480 * 2))
    for i, arr in enumerate(tiles):
        canvas.paste(Image.fromarray(arr), ((i % 2) * 640, (i // 2) * 480))
    canvas.save(out_jpg, quality=92)

    passed = (
        (not nan_detected)
        and (max_drift_m < 0.015)
        and (max_tilt_deg < 5.0)
        and len(missing_bodies) == 0
        and len(pose_mismatches) == 0
        and actuators_ok
        and all(j["passed"] for j in room_joints)
        and all(j["passed"] for j in simultaneous_joints)
        and len(sim_pen_list) == 0
    )
    return {
        "xml": str(room_xml),
        "nan_detected": nan_detected,
        "gravity_max_drift_cm": round(max_drift_m * 100.0, 3),
        "gravity_max_tilt_deg": round(max_tilt_deg, 3),
        "missing_room_objects": missing_bodies,
        "pose_mismatches": pose_mismatches,
        "expected_actuators": int(expected_actuators),
        "actual_actuators": int(model.nu),
        "room_joints": room_joints,
        "simultaneous_joints": simultaneous_joints,
        "simultaneous_penetrations": sim_pen_list,
        "overview_jpg": str(out_jpg),
        "passed": bool(passed),
    }


def run_world_bvh_audit(blend_path: Path, cfg: dict, expected_objects: list[str] | None = None) -> dict:
    """True world-space BMeshed BVHTree cross-collection & swept-pose overlap + closed-solid containment audit."""
    bl_bin_cfg = cfg["environments"].get("blender_bin", "blender")
    bl_bin = bl_bin_cfg if Path(bl_bin_cfg).is_file() else shutil.which(bl_bin_cfg)
    if not bl_bin:
        return {"skipped": True, "reason": f"Blender binary not found ({bl_bin_cfg})", "passed": True}
    exp_json = json.dumps(expected_objects or [])
    code = f"""
import bpy, bmesh, json, sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree

expected_objs = {exp_json}

def is_point_inside_bvh(pt, bvh, bb, is_closed):
    if not is_closed:
        return False
    if not (bb[0].x <= pt.x <= bb[1].x and bb[0].y <= pt.y <= bb[1].y and bb[0].z <= pt.z <= bb[1].z):
        return False
    dirs = [
        Vector((0.9731, 0.1712, 0.1543)).normalized(),
        Vector((-0.1842, 0.9688, 0.1659)).normalized(),
        Vector((0.1417, -0.1924, 0.9710)).normalized(),
    ]
    odd_votes = 0
    for d in dirs:
        hits = 0
        origin = pt.copy()
        for _ in range(32):
            loc, norm, idx, dist = bvh.ray_cast(origin, d)
            if loc is None:
                break
            hits += 1
            origin = loc + d * 1e-4
        if (hits % 2) == 1:
            odd_votes += 1
    return odd_votes >= 2

def get_moving_pivot(obj):
    p = obj.parent
    while p is not None:
        if "joint_type" in p:
            return p
        p = p.parent
    return None

pivots = [o for o in bpy.data.objects if "joint_type" in o and "joint_range" in o]
rest_self_overlaps = {{}}

def audit_at_frac(frac):
    for p in pivots:
        lo, hi = float(p["joint_range"][0]), float(p["joint_range"][1])
        q_closed = 0.0 if (lo <= 0.0 <= hi) else lo
        q_open = hi if abs(hi - q_closed) >= abs(lo - q_closed) else lo
        q = q_closed + frac * (q_open - q_closed)
        if p["joint_type"] == "prismatic":
            p.location = (0.0, 0.0, q)
        else:
            p.rotation_euler = (0.0, 0.0, q)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    entries = []
    seen_cols = set()
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj.hide_render or len(obj.data.polygons) == 0:
            continue
        col = obj.users_collection[0].name if obj.users_collection else 'Scene'
        seen_cols.add(col)
        eo = obj.evaluated_get(deps)
        me = eo.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.transform(eo.matrix_world)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        is_closed = (len(bm.edges) > 0) and all(len(e.link_faces) == 2 for e in bm.edges)
        bm.normal_update()
        bvh = BVHTree.FromBMesh(bm)
        pts = [v.co.copy() for v in bm.verts]
        face_ctrs = [f.calc_center_median() for f in bm.faces]
        # Inset interior sample probes (2 mm inward along normals + face centers + centroid) for exact volume-penetration tests
        probe_pts = []
        v_step = max(1, len(bm.verts) // 128)
        for vi in range(0, len(bm.verts), v_step):
            v = bm.verts[vi]
            probe_pts.append(v.co - v.normal * 0.002)
        f_step = max(1, len(bm.faces) // 128)
        for fi in range(0, len(bm.faces), f_step):
            f = bm.faces[fi]
            probe_pts.append(f.calc_center_median() - f.normal * 0.002)
        bb = (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
              Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))
        sample_pt = sum(pts, Vector((0.0, 0.0, 0.0))) / max(len(pts), 1)
        probe_pts.append(sample_pt)
        bm.free()
        eo.to_mesh_clear()
        mpiv = get_moving_pivot(obj)
        piv_pos = mpiv.matrix_world.translation.copy() if mpiv is not None else None
        piv_axis_w = (mpiv.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized() if mpiv is not None else None
        piv_type = str(mpiv["joint_type"]) if mpiv is not None else None
        entries.append((obj.name, col, bb, bvh, sample_pt, is_closed, mpiv is not None, piv_pos, piv_axis_w, piv_type, face_ctrs, probe_pts))

    def dist_to_axis(pt, piv_pos, piv_axis):
        rel = pt - piv_pos
        return (rel - piv_axis * rel.dot(piv_axis)).length

    hits = []
    for i in range(len(entries)):
        n1, c1, b1, t1, p1, cl1, mv1, pv1, pa1, pt1, fc1, pr1 = entries[i]
        for j in range(i + 1, len(entries)):
            n2, c2, b2, t2, p2, cl2, mv2, pv2, pa2, pt2, fc2, pr2 = entries[j]
            same_col = (c1 == c2)
            if not (c1.startswith("Asset_") or c2.startswith("Asset_")):
                continue
            if same_col and (not mv1) and (not mv2):
                continue
            if not (b1[0].x <= b2[1].x + 0.001 and b1[1].x >= b2[0].x - 0.001
                    and b1[0].y <= b2[1].y + 0.001 and b1[1].y >= b2[0].y - 0.001
                    and b1[0].z <= b2[1].z + 0.001 and b1[1].z >= b2[0].z - 0.001):
                continue
            ov = t1.overlap(t2)
            if same_col and (mv1 != mv2):
                # Same-asset moving vs fixed: audit true volume penetration (catches flush drawers entering base!)
                # while honoring full 3D hinge axis line clearance (eliminates false positives on tall flush outward doors!).
                key = (c1, n1, n2)
                if frac == 0.0:
                    rest_self_overlaps[key] = set(ov)
                    continue
                pv = pv1 if mv1 else pv2
                pa = pa1 if mv1 else pa2
                pt = pt1 if mv1 else pt2
                mv_probes, fx_t, fx_b, fx_cl = (pr1, t2, b2, cl2) if mv1 else (pr2, t1, b1, cl1)
                fx_probes, mv_t, mv_b, mv_cl = (pr2, t1, b1, cl1) if mv1 else (pr1, t2, b2, cl2)
                pen_count = 0
                if fx_cl:
                    for qpt in mv_probes:
                        if pt == "revolute" and pv is not None and pa is not None and dist_to_axis(qpt, pv, pa) <= 0.025:
                            continue
                        if is_point_inside_bvh(qpt, fx_t, fx_b, fx_cl):
                            loc, _, _, d_surf = fx_t.find_nearest(qpt)
                            if d_surf is not None and d_surf >= 0.005:
                                pen_count += 1
                if pen_count == 0 and mv_cl:
                    for qpt in fx_probes:
                        if pt == "revolute" and pv is not None and pa is not None and dist_to_axis(qpt, pv, pa) <= 0.025:
                            continue
                        if is_point_inside_bvh(qpt, mv_t, mv_b, mv_cl):
                            loc, _, _, d_surf = mv_t.find_nearest(qpt)
                            if d_surf is not None and d_surf >= 0.005:
                                pen_count += 1
                if pen_count >= 1:
                    hits.append({{"kind": "self_swept_overlap", "frac": frac, "faces": pen_count, "a": f"{{c1}}/{{n1}}", "b": f"{{c2}}/{{n2}}"}})
                elif (not fx_cl) and (not mv_cl) and len(ov) >= 1:
                    # Open/sheet meshes: check new non-axis surface intersections
                    base_ov = rest_self_overlaps.get(key, set())
                    new_ov = []
                    for f1_idx, f2_idx in ov:
                        if (f1_idx, f2_idx) in base_ov:
                            continue
                        if pt == "revolute" and pv is not None and pa is not None:
                            c_mid = 0.5 * (fc1[f1_idx] + fc2[f2_idx])
                            if dist_to_axis(c_mid, pv, pa) <= 0.025:
                                continue
                        new_ov.append((f1_idx, f2_idx))
                    if len(new_ov) >= 1:
                        hits.append({{"kind": "self_swept_overlap", "frac": frac, "faces": len(new_ov), "a": f"{{c1}}/{{n1}}", "b": f"{{c2}}/{{n2}}"}})
                continue
            if len(ov) >= 1:
                kind = "sibling_swept_overlap" if same_col else ("surface_overlap" if frac == 0.0 else "swept_overlap")
                hits.append({{"kind": kind, "frac": frac, "faces": len(ov), "a": f"{{c1}}/{{n1}}", "b": f"{{c2}}/{{n2}}"}})
            elif (not same_col) and (is_point_inside_bvh(p1, t2, b2, cl2) or is_point_inside_bvh(p2, t1, b1, cl1)):
                hits.append({{"kind": "solid_containment", "frac": frac, "faces": 0, "a": f"{{c1}}/{{n1}}", "b": f"{{c2}}/{{n2}}"}})
    return entries, seen_cols, hits

entries0, seen_cols, rest_hits = audit_at_frac(0.0)
swept_hits = []
if pivots:
    for f in (0.05, 0.25, 0.5, 0.75, 1.0):
        _, _, sh = audit_at_frac(f)
        swept_hits.extend(sh)

missing_cols = [n for n in expected_objs if f"Asset_{{n}}" not in seen_cols]
all_hits = rest_hits + swept_hits
all_hits.sort(key=lambda d: (-d["faces"], d["frac"]))
ok_cov = (len(entries0) >= max(1, len(expected_objs))) and (len(missing_cols) == 0)
out = {{
    "meshes_audited": len(entries0),
    "missing_collections": missing_cols,
    "cross_collection_overlaps": len(rest_hits),
    "swept_overlaps": len(swept_hits),
    "hits": all_hits[:40],
    "passed": (len(all_hits) == 0) and ok_cov,
}}
print("BVH_JSON:" + json.dumps(out))
"""
    proc = subprocess.run([bl_bin, "-b", "--python-exit-code", "1", str(blend_path), "--python-expr", code],
                          capture_output=True, text=True, check=True)
    for line in proc.stdout.splitlines():
        if line.startswith("BVH_JSON:"):
            return json.loads(line[len("BVH_JSON:"):])
    return {"error": "BVH_JSON not found in Blender output", "passed": False}


def _recompute_live_fit_cm(proxy_npz: Path, obj_dir: Path, scale: float, t_room: np.ndarray, yaw_deg: float) -> tuple[float, float]:
    """Recompute exact point-to-triangle fit of res512/mesh.obj against proxy_surface.npz at authoritative pose."""
    import trimesh

    with np.load(proxy_npz) as d:
        pts = np.asarray(d["points_xyz"], dtype=np.float64)
    rng = np.random.default_rng(0)
    if len(pts) > 1000:
        pts = pts[rng.choice(len(pts), 1000, replace=False)]
    inv_yaw = rot_z(math.radians(-yaw_deg))
    zup = (pts - t_room) @ inv_yaw.T / scale
    yup = zup[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
    mesh = trimesh.load(obj_dir / "res512" / "mesh.obj", force="mesh", process=False)
    dists_cm = trimesh.proximity.closest_point(mesh, yup)[1] * scale * 100.0
    return float(np.median(dists_cm)), float(np.percentile(dists_cm, 90))


def _recompute_shipped_min_z(obj_dir: Path, binfo: dict, t_room: np.ndarray, yaw_deg: float) -> float:
    """Recompute actual world min Z directly from shipped sim/meshes/*_visual.obj + exact room attachment pose."""
    import trimesh

    t_compile = np.asarray(binfo["transform"]["t"], dtype=np.float64)
    R_yaw = rot_z(math.radians(yaw_deg))
    attach_room = t_room - R_yaw @ t_compile
    meshes_dir = obj_dir / "sim" / "meshes"
    vis_files = sorted(meshes_dir.glob("*_visual.obj"))
    if not vis_files:
        raise FileNotFoundError(f"No compiled *_visual.obj meshes found in {meshes_dir}")
    min_z_sim = min(float(np.asarray(trimesh.load(p, force="mesh", process=False).vertices, dtype=np.float64)[:, 2].min()) for p in vis_files)
    return float(min_z_sim + attach_room[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--object", default="", help="Verify only this object name")
    ap.add_argument("--skip-bvh", action="store_true")
    ap.add_argument("--max-fit-cm", type=float, default=5.0,
                    help="Max allowed median proxy-to-mesh triangle error in cm (aha3d-scene mode; default: 5.0)")
    ap.add_argument("--max-support-gap-cm", type=float, default=2.5, help="Max allowed |signed_support_gap_cm|")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    work = args.work_dir.expanduser().resolve()
    manifest = json.loads((work / "manifest.json").read_text())
    scene_meta = json.loads((work / "scene_meta.json").read_text()) if (work / "scene_meta.json").is_file() else {}
    z_floor = float(scene_meta.get("z_floor", 0.0))
    qa_dir = ensure_dir(work / "qa")

    requested = [o for o in manifest["objects"] if (not args.object or o["name"] == args.object)]
    if not requested:
        raise RuntimeError(f"No matching objects in manifest (filter={args.object!r})")

    report = {
        "work_dir": str(work),
        "requested_objects": [o["name"] for o in requested],
        "missing_objects": [],
        "placement_checks": [],
        "physics": [],
        "room_physics": None,
        "bvh_audit": None,
        "skipped_gates": [],
    }

    expected_room_poses: dict[str, tuple[np.ndarray, float]] = {}
    for obj in requested:
        name = obj["name"]
        obj_dir = Path(obj["dir"])
        xml_p = obj_dir / "sim" / "scene.xml"
        reg_p = obj_dir / "registration.json"
        spec_p = obj_dir / "joint_spec.json"
        binfo_p = obj_dir / "sim" / "build_info.json"
        if not xml_p.is_file() or not reg_p.is_file() or not spec_p.is_file() or not binfo_p.is_file():
            report["missing_objects"].append(name)
            print(f"[MISSING] {name}: missing sim/scene.xml, sim/build_info.json, joint_spec.json, or registration.json")
            continue

        reg = json.loads(reg_p.read_text())
        spec = json.loads(spec_p.read_text())
        binfo = json.loads(binfo_p.read_text())
        tr_p = Path(obj["transform_json"]) if obj.get("transform_json") else (obj_dir / "transform.json")
        tr = json.loads(tr_p.read_text()) if tr_p.is_file() else {}
        proxy_surf_p = obj.get("proxy_surface_npz") or tr.get("proxy_surface_npz")

        contract_err = None
        mode = None
        scale_auth = t_room_auth = yaw_auth = sup_z_auth = None
        try:
            mode = validate_mode_contract(manifest, scene_meta if scene_meta else None, tr, obj, reg=reg)
            scale_auth, t_room_list, yaw_auth, sup_z_auth = check_placement_consistency(reg, spec, name, binfo=binfo)
            t_room_auth = np.asarray(t_room_list, dtype=np.float64)
        except Exception as exc:
            contract_err = str(exc)

        if contract_err is not None:
            is_image_only = False
            live_fit_cm, live_p90_cm = float("inf"), float("inf")
            fit_ok = False
            gap_cm = float("inf")
            gap_ok = False
            floor_clearance_cm = None
            above_floor_ok = False
            place_ok = False
        else:
            is_image_only = (mode == "object-image")
            if is_image_only:
                live_fit_cm, live_p90_cm = None, None
                fit_ok = True
            else:
                live_fit_cm, live_p90_cm = _recompute_live_fit_cm(Path(proxy_surf_p), obj_dir, scale_auth, t_room_auth, yaw_auth)
                fit_ok = live_fit_cm <= args.max_fit_cm

            actual_min_z = _recompute_shipped_min_z(obj_dir, binfo, t_room_auth, yaw_auth)
            t_comp_v = np.asarray(binfo["transform"]["t"], dtype=np.float64)
            attach_room_v = t_room_auth - rot_z(math.radians(yaw_auth)) @ t_comp_v
            expected_room_poses[name] = (
                np.array([attach_room_v[0], attach_room_v[1], attach_room_v[2] - z_floor], dtype=np.float64),
                float(yaw_auth),
            )
            gap_cm = (actual_min_z - sup_z_auth) * 100.0
            gap_ok = abs(gap_cm) <= args.max_support_gap_cm
            raw_floor_clearance_m = actual_min_z - z_floor
            floor_clearance_cm = round(raw_floor_clearance_m * 100.0, 3)
            above_floor_ok = raw_floor_clearance_m >= -0.005 - 1e-12
            place_ok = bool(fit_ok and gap_ok and above_floor_ok)

        report["placement_checks"].append({
            "name": name,
            "mode": mode,
            "registration_mode": reg.get("registration_mode"),
            "contract_error": contract_err,
            "fit_skipped": bool(is_image_only),
            "median_fit_err_cm": round(live_fit_cm, 3) if (live_fit_cm is not None and math.isfinite(live_fit_cm)) else None,
            "p90_fit_err_cm": round(live_p90_cm, 3) if (live_p90_cm is not None and math.isfinite(live_p90_cm)) else None,
            "signed_support_gap_cm": round(gap_cm, 3) if math.isfinite(gap_cm) else None,
            "floor_clearance_cm": floor_clearance_cm,
            "passed": place_ok,
        })

        res = verify_mujoco_asset(name, xml_p, qa_dir, expect_articulated=bool(obj.get("articulated", False)))
        report["physics"].append(res)
        st = "PASS" if (res["passed"] and place_ok) else "FAIL"
        fc_str = f" floor={floor_clearance_cm:+.2f}cm" if floor_clearance_cm is not None else ""
        fit_str = (
            "image_only(n/a)"
            if live_fit_cm is None
            else (f"ERR({contract_err})" if contract_err else (f"{live_fit_cm:.2f}cm" if math.isfinite(live_fit_cm) else "MISSING_PROXY"))
        )
        gap_str = f"{gap_cm:+.2f}cm" if math.isfinite(gap_cm) else "INVALID"
        print(
            f"[physics:{st}] {name:20s} | drift={res['gravity_max_drift_cm']:.2f}cm tilt={res['gravity_max_tilt_deg']:.2f}deg | "
            f"fit={fit_str} gap={gap_str}{fc_str} | joints={res['joints']}"
        )

    room_xml = work / "scene_room.xml"
    exp_names = [o["name"] for o in requested]
    exp_acts = sum(int(p.get("actuator_count", 0)) for p in report["physics"])
    if not args.object:
        if room_xml.is_file():
            report["room_physics"] = verify_mujoco_room(
                room_xml,
                qa_dir,
                expected_objects=exp_names,
                expected_actuators=exp_acts,
                expected_poses=expected_room_poses,
            )
            rp = report["room_physics"]
            sim_ok = sum(1 for j in rp["simultaneous_joints"] if j["passed"])
            print(
                f"[room_physics:{'PASS' if rp['passed'] else 'FAIL'}] "
                f"drift={rp['gravity_max_drift_cm']:.2f}cm "
                f"pose_err={len(rp['pose_mismatches'])} "
                f"ind={len(rp['room_joints'])}/{exp_acts} sim={sim_ok}/{exp_acts} "
                f"sim_pens={len(rp['simultaneous_penetrations'])}"
            )
        else:
            report["room_physics"] = {"error": "Missing scene_room.xml", "passed": False}
            print("[room_physics:FAIL] Missing scene_room.xml")

    blend_p = work / "scene_real2sim.blend"
    bl_cfg = cfg["environments"].get("blender_bin", "blender")
    bl_available = bool(Path(bl_cfg).is_file() or shutil.which(bl_cfg))
    if not args.skip_bvh and not args.object:
        if blend_p.is_file() and bl_available:
            report["bvh_audit"] = run_world_bvh_audit(blend_p, cfg, expected_objects=exp_names)
            ba = report["bvh_audit"]
            print(
                f"[bvh:{'PASS' if ba['passed'] else 'FAIL'}] audited={ba.get('meshes_audited')} "
                f"rest_overlaps={ba.get('cross_collection_overlaps')} swept_overlaps={ba.get('swept_overlaps')} "
                f"missing_cols={ba.get('missing_collections')}"
            )
        elif not bl_available:
            report["skipped_gates"].append("bvh_audit(blender_not_installed)")
            print(f"[bvh:SKIP] Blender binary not installed ({bl_cfg}); skipping optional BVH audit.")
        else:
            report["skipped_gates"].append("bvh_audit(no_scene_real2sim_blend)")
            print("[bvh:SKIP] scene_real2sim.blend not present (compiled with --skip-blender).")
    elif args.skip_bvh:
        report["skipped_gates"].append("bvh_audit")

    all_pass = (
        len(report["missing_objects"]) == 0
        and len(report["physics"]) == len(requested)
        and all(p["passed"] for p in report["placement_checks"])
        and all(p["passed"] for p in report["physics"])
        and (report["room_physics"] is None or report["room_physics"]["passed"])
        and (report["bvh_audit"] is None or report["bvh_audit"]["passed"])
    )
    report["all_passed"] = bool(all_pass)
    rep_name = f"qa_report_{args.object}.json" if args.object else "qa_report.json"
    out_rep = qa_dir / rep_name
    out_rep.write_text(json.dumps(report, indent=2))
    print(f"\n[qa] Overall: {'ALL GATES PASSED' if all_pass else 'FAILED — NEEDS POLISH'} -> {out_rep}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
