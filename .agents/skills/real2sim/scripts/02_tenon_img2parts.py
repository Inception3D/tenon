#!/usr/bin/env python3
"""Stage 2: Stage-batched Single-Image -> Completed 512^3 Mesh + Semantic Parts (+ optional 2048px PBR Texture).

Uses TENON's released single-image checkpoints (loading each heavy model ONCE across all objects in manifest.json):
  Stage 2a: checkpoints/ss_flow_image_stage2 (step 50k EMA) -> 32^3 active voxels via Trellis2ImageTo3DPipeline
  Stage 2b: checkpoints/shape_flow_image     (step 250k EMA) -> 32-ch co-latent SLat features conditioned on DINOv3-L
  Stage 2c: checkpoints/vae_512              (step 100k EMA) -> 512^3 dual-grid mesh + 512-ch voxel part embeddings ->
            CuMesh remesh (250k faces) -> 26-neighbor voxel-lattice Ward (K=2..12) + 3-NN majority vote ->
            skin-preserving fragment cleanup -> crease-preserving dihedral Potts smoothing ->
            1D tangential seam fairing -> select_parts_k (top-3 Ks) & numbered preview sheet!
  Stage 2d (optional --texture): Trellis2TexturingPipeline (microsoft/TRELLIS.2-4B) -> PBR textured.glb & parts!

Auto-dispatches into runtime_config.json's `tenon_python` if configured.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import clean_runtime_env, ensure_dir, load_runtime_config, parse_config_arg, pick_best_gpu


def _maybe_reexec():
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        gpu = pick_best_gpu()
        if gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    if os.environ.get("_REAL2SIM_IN_TENON_ENV") == "1":
        return
    cfg = load_runtime_config(parse_config_arg())
    target_py = Path(cfg["environments"]["tenon_python"]).resolve()
    cur_py = Path(sys.executable).resolve()
    if cur_py != target_py and target_py.is_file():
        env = clean_runtime_env({"_REAL2SIM_IN_TENON_ENV": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        os.execvpe(str(target_py), [str(target_py), *sys.argv], env)
    os.environ["_REAL2SIM_IN_TENON_ENV"] = "1"


_maybe_reexec()

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from _part_utils import (
    atomic_export_glb,
    clean_face_labels_keep_skins,
    fair_boundary_seams,
    load_single_mesh,
    make_textured_part,
    map_textured_face_labels,
    normalize_like_texture_pipeline,
    render_mesh_nvdiffrast,
    smooth_labels_crease_aware,
)


def _ckpt_file(run_dir: Path, prefix: str, step: int, ema: str | None) -> Path:
    mid = f"_ema{ema}" if ema else ""
    p = run_dir / "ckpts" / f"{prefix}{mid}_step{step:07d}.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {p}")
    return p


def _abs_model_args(args: dict, repo_root: Path) -> dict:
    out = dict(args)
    if "checkpoint_path" in out and isinstance(out["checkpoint_path"], str):
        p = Path(out["checkpoint_path"])
        out["checkpoint_path"] = str(p if p.is_absolute() else (repo_root / p).resolve())
    return out


def _amp_ctx(run_cfg: dict):
    targs = run_cfg.get("trainer", {}).get("args", {})
    if targs.get("mix_precision_mode") != "amp":
        return torch.autocast(device_type="cuda", enabled=False)
    dt = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[
        str(targs.get("mix_precision_dtype", "bfloat16"))
    ]
    return torch.autocast(device_type="cuda", dtype=dt)


def _render_voxel_preview(centers_xyz: np.ndarray, size: int = 256) -> Image.Image:
    """Orthographic 3-view (Front X-Z / Side Y-Z / Top X-Y) preview of 32^3 predicted active voxels."""
    canvas = np.full((size, size * 3, 3), 20, dtype=np.uint8)
    views = (((0, 2), (70, 220, 255)), ((1, 2), (255, 130, 200)), ((0, 1), (255, 220, 80)))
    for i, (axes, col) in enumerate(views):
        xy = np.clip(centers_xyz[:, axes] + 0.5, 0.0, 1.0)
        u = np.clip((xy[:, 0] * (size - 1)).astype(np.int32), 0, size - 1) + i * size
        v = np.clip(((1.0 - xy[:, 1]) * (size - 1)).astype(np.int32), 0, size - 1)
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            canvas[np.clip(v + dv, 0, size - 1), np.clip(u + du, i * size, (i + 1) * size - 1)] = col
    return Image.fromarray(canvas)


def _export_part_objs_and_exploded(
    mesh_yup: trimesh.Trimesh,
    labels: np.ndarray,
    out_dir: Path,
    explosion: float = 0.22,
    fair_iters: int = 14,
):
    """Export area-ranked individual part OBJs (part_000 = largest) with tangentially faired seams + exploded GLB."""
    from inference.readout import part_id_to_rgba

    ensure_dir(out_dir)
    for stale in out_dir.glob("part_*.obj"):
        stale.unlink()

    V_raw = np.asarray(mesh_yup.vertices, dtype=np.float32)
    F = np.asarray(mesh_yup.faces, dtype=np.int64)
    area = mesh_yup.area_faces
    order = np.argsort(-np.bincount(labels, weights=area))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    ranked = rank[labels].astype(np.int32)
    V = fair_boundary_seams(V_raw, F, ranked, iters=fair_iters) if fair_iters > 0 else V_raw

    palette = part_id_to_rgba(np.arange(len(order)))  # (K, 4) uint8
    center = 0.5 * (V.min(0) + V.max(0))
    extent = float(np.ptp(V, 0).max())
    exploded_scene = trimesh.Scene()
    parts_meta = []

    for pid in range(len(order)):
        f_idx = np.flatnonzero(ranked == pid)
        if len(f_idx) == 0:
            continue
        sub_f = F[f_idx]
        uniq_v, inv = np.unique(sub_f.reshape(-1), return_inverse=True)
        sub_v = V[uniq_v]
        sub_f_local = inv.reshape(-1, 3)
        sub_m = trimesh.Trimesh(vertices=sub_v, faces=sub_f_local, process=False)
        obj_path = out_dir / f"part_{pid:03d}.obj"
        sub_m.export(obj_path)

        rgba = palette[pid].tolist()
        col_m = trimesh.Trimesh(vertices=sub_v, faces=sub_f_local, process=False)
        col_m.visual.face_colors = np.tile(palette[pid], (len(sub_f_local), 1))
        cen = sub_v.mean(0)
        d = cen - center
        dn = float(np.linalg.norm(d))
        offset = (d / dn if dn > 1e-6 * extent else np.array([0.0, 1.0, 0.0])) * explosion * extent
        T = np.eye(4)
        T[:3, 3] = offset
        exploded_scene.add_geometry(col_m, node_name=f"part_{pid:03d}", geom_name=f"part_{pid:03d}", transform=T)

        parts_meta.append({
            "part_id": pid,
            "mesh": obj_path.name,
            "faces": int(len(sub_f_local)),
            "area_frac": round(float(area[f_idx].sum() / max(area.sum(), 1e-12)), 4),
            "bbox_yup_min": sub_v.min(0).tolist(),
            "bbox_yup_max": sub_v.max(0).tolist(),
            "centroid_yup": cen.tolist(),
            "rgba_u8": rgba,
        })

    exploded_scene.export(out_dir / "exploded.glb", file_type="glb")
    (out_dir / "parts_meta.json").write_text(json.dumps({"k": len(parts_meta), "parts": parts_meta}, indent=2))
    return ranked, parts_meta, palette


def _render_k_candidates_sheet(
    mesh_yup: trimesh.Trimesh,
    res_dir: Path,
    candidates: list[int],
    best_k: int,
    name: str,
) -> Path:
    """Render a 2-view assembled + exploded contact sheet with numbered color legend for candidate Ks."""
    from inference.readout import part_id_to_rgba

    V = np.asarray(mesh_yup.vertices, dtype=np.float32)
    F = np.asarray(mesh_yup.faces, dtype=np.int64)
    area = mesh_yup.area_faces
    S = 380
    rows = []

    for k in candidates:
        lab = np.load(res_dir / f"face_labels_k{k:02d}.npy")
        order = np.argsort(-np.bincount(lab, weights=area))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        rlab = rank[lab]
        pal = part_id_to_rgba(np.arange(len(order)))[:, :3] / 255.0
        face_rgb = pal[rlab]

        center = 0.5 * (V.min(0) + V.max(0))
        extent = float(np.ptp(V, 0).max())
        V_exp, F_exp, C_exp, v_off = [], [], [], 0
        for pid in range(len(order)):
            sel = np.flatnonzero(rlab == pid)
            if not len(sel):
                continue
            sf = F[sel]
            uv, inv = np.unique(sf.reshape(-1), return_inverse=True)
            sv = V[uv]
            d = sv.mean(0) - center
            dn = float(np.linalg.norm(d))
            off = (d / dn if dn > 1e-6 * extent else np.array([0.0, 1.0, 0.0])) * 0.22 * extent
            V_exp.append(sv + off)
            F_exp.append(inv.reshape(-1, 3) + v_off)
            C_exp.append(np.tile(pal[pid], (len(sel), 1)))
            v_off += len(sv)
        Ve = np.concatenate(V_exp).astype(np.float32)
        Fe = np.concatenate(F_exp).astype(np.int64)
        Ce = np.concatenate(C_exp).astype(np.float32)

        v1 = render_mesh_nvdiffrast(V, F, yaw=-45, pitch=20, size=S, face_rgb=face_rgb)
        v2 = render_mesh_nvdiffrast(V, F, yaw=135, pitch=20, size=S, face_rgb=face_rgb)
        v3 = render_mesh_nvdiffrast(Ve, Fe, yaw=-45, pitch=22, size=S, face_rgb=Ce, dist_scale=2.6)
        v4 = render_mesh_nvdiffrast(Ve, Fe, yaw=135, pitch=22, size=S, face_rgb=Ce, dist_scale=2.6)

        row = Image.new("RGB", (S * 4, S + 44), (248, 248, 250))
        for i, im in enumerate((v1, v2, v3, v4)):
            row.paste(im, (i * S, 44))
        d = ImageDraw.Draw(row)
        badge = " [AUTO BEST]" if k == best_k else ""
        d.rectangle([(0, 0), (S * 4, 44)], fill=(22, 24, 30))
        d.text((12, 12), f"{name} | K={k}{badge}  (Front / Rear / Exploded Front / Exploded Rear)", fill=(245, 245, 245))
        x_sw = S * 4 - 16 - len(order) * 44
        for pid in range(len(order)):
            c_u8 = tuple(int(round(x * 255)) for x in pal[pid])
            d.rectangle([(x_sw, 10), (x_sw + 18, 30)], fill=c_u8, outline=(255, 255, 255))
            d.text((x_sw + 21, 13), f"{pid}", fill=(240, 240, 240))
            x_sw += 44
        rows.append(row)

    out_prev = ensure_dir(res_dir / "preview")
    sheet = Image.new("RGB", (rows[0].width, rows[0].height * len(rows) + 4 * len(rows)), (12, 12, 14))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * (r.height + 4)))
    out_p = out_prev / "k_candidates.jpg"
    sheet.save(out_p, quality=90)
    return out_p


def run_pbr_texturing(
    tex_targets: list[dict],
    ck: dict,
    defs: dict,
    dec_res: int,
    seed: int,
    force_k: int | None,
    crop_resolver,
):
    """Optional Stage 2d PBR texturing via pretrained Trellis2TexturingPipeline."""
    from trellis2.pipelines import Trellis2TexturingPipeline

    tex_src = str(ck.get("texture_pipeline", "microsoft/TRELLIS.2-4B"))
    print(f"\n=== Stage 2d: PBR Texturing ({len(tex_targets)} object(s), pipeline={tex_src}) ===", flush=True)
    tex_pipe = Trellis2TexturingPipeline.from_pretrained(tex_src, config_file="texturing_pipeline.json")
    tex_pipe.low_vram = True
    tex_pipe.cuda()
    tex_res = int(defs.get("texture_resolution", 1024))
    tex_size = int(defs.get("texture_size", 2048))

    for obj in tex_targets:
        name = obj["name"]
        crop = crop_resolver(obj)
        if not crop or not Path(crop).is_file():
            print(f"  [tex] {name}: skipped (no rgb_crop / best_rgb_crop)", flush=True)
            continue
        res_dir = Path(obj["dir"]) / f"res{dec_res}"
        src_m = trimesh.load(res_dir / "mesh.obj", process=False, force="mesh")
        gen_info_p = res_dir / "generation_info.json"
        if gen_info_p.is_file():
            gi = json.loads(gen_info_p.read_text())
            map_ks = list(gi.get("candidate_ks", [gi["best_k"]]))
        else:
            map_ks = [json.loads((res_dir / "best_k.json").read_text())["best_k"]]
        if force_k is not None and force_k not in map_ks:
            if (res_dir / f"face_labels_k{force_k:02d}.npy").is_file():
                map_ks.append(force_k)

        with Image.open(crop) as opened:
            img_in = opened.convert("RGBA")
        # Force background removal when an opaque PNG has near-255 alpha noise (matches tenon/texture_mesh.py)
        if int(np.array(img_in)[..., 3].min()) >= 250:
            img_in = img_in.convert("RGB")

        tt = time.time()
        gc.collect()
        torch.cuda.empty_cache()
        try:
            textured = tex_pipe.run(
                src_m, img_in, seed=seed, preprocess_image=True, resolution=tex_res, texture_size=tex_size
            )
        except torch.OutOfMemoryError:
            print(f"  [tex] {name}: OOM at resolution={tex_res}; retrying at resolution=512 (still {tex_size}px UV)", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            textured = tex_pipe.run(
                src_m, img_in, seed=seed, preprocess_image=True, resolution=512, texture_size=tex_size
            )
        except ValueError as exc:
            print(f"  [tex] {name}: BiRefNet empty mask ({exc}); retrying with preprocess_image=False", flush=True)
            img_sq = img_in.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            textured = tex_pipe.run(
                src_m, img_sq, seed=seed, preprocess_image=False, resolution=tex_res, texture_size=tex_size
            )

        atomic_export_glb(textured, res_dir / "textured.glb")
        tex_m = load_single_mesh(res_dir / "textured.glb")
        area = src_m.area_faces
        for mk in map_ks:
            lab_p = res_dir / f"face_labels_k{mk:02d}.npy"
            if not lab_p.is_file():
                continue
            lab = np.load(lab_p)
            order = np.argsort(-np.bincount(lab, weights=area))
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            rlab = rank[lab].astype(np.int32)
            try:
                tlab, _ = map_textured_face_labels(src_m, tex_m, rlab, 1e-6, 8)
            except ValueError as exc:
                print(f"    [tex:warn] {name} K={mk}: {exc}; falling back to 1-NN face centroid map", flush=True)
                ns = normalize_like_texture_pipeline(src_m.vertices)
                sc = ns[np.asarray(src_m.faces, dtype=np.int64)].mean(axis=1)
                tc = np.asarray(tex_m.vertices)[np.asarray(tex_m.faces, dtype=np.int64)].mean(axis=1)
                _, nn1 = cKDTree(sc).query(tc, k=1, workers=8)
                tlab = rlab[nn1]
            tdir = ensure_dir(res_dir / f"textured_parts_k{mk:02d}")
            for pid in np.unique(tlab).tolist():
                atomic_export_glb(make_textured_part(tex_m, tlab, pid), tdir / f"part_{pid:03d}.glb")
        print(f"  [tex] {name:20s}: textured.glb + mapped Ks={map_ks} in {time.time() - tt:.1f}s", flush=True)

    del tex_pipe
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="Workspace containing manifest.json")
    ap.add_argument("--objects", default="", help="Optional comma-separated subset of object names")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ss-ckpt", type=Path, default=None, help="Override img2coords SS checkpoint .pt")
    ap.add_argument("--use-pretrained-ss", action="store_true",
                    help="Use stock pretrained microsoft/TRELLIS.2-4B sparse_structure_flow_model")
    ap.add_argument("--part-run", type=Path, default=None, help="Override image-conditioned ShapeFlow run dir")
    ap.add_argument("--part-step", type=int, default=None)
    ap.add_argument("--part-steps", type=int, default=None)
    ap.add_argument("--part-cfg", type=float, default=None)
    ap.add_argument("--k-min", type=int, default=None)
    ap.add_argument("--k-max", type=int, default=None)
    ap.add_argument("--force-k", type=int, default=None, help="Also export a specific K alongside auto top-3")
    ap.add_argument("--decimation", type=int, default=None, help="CuMesh remesh face target (default from config: 250000)")
    ap.add_argument("--clustering", choices=("ward_vox26", "ward_face"), default=None,
                    help="Part clustering readout (default: ward_vox26 per TENON paper)")
    ap.add_argument("--keep-skins", type=float, default=None)
    ap.add_argument("--smooth-iters", type=int, default=None)
    ap.add_argument("--crease-deg", type=float, default=None)
    ap.add_argument("--fair-iters", type=int, default=None)
    ap.add_argument("--reuse-active-voxels", action="store_true")
    ap.add_argument("--texture", action="store_true", help="Run Trellis2TexturingPipeline using best_rgb_crop")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)

    print(f"[gpu] Using physical GPU CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for TENON image-to-3D parts inference")

    repo = Path(cfg["tenon_repo"]).resolve()
    sys.path.insert(0, str(repo))

    from agglo_cluster_custom import hc_cut, ward_tree
    from inference import example_parts, select_parts_k
    from inference.example_parts_hires import remesh, ward_cuts
    from inference.readout import lattice_adjacency, vertex_face_pairs, vote_to_faces
    from inference.remesh import export_obj_atomic, exported_y_up_to_internal_z_up
    import trellis2.models as models
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.pipelines.samplers import FlowEulerGuidanceIntervalSampler
    from trellis2.trainers.flow_matching.mixins.image_conditioned import DinoV3FeatureExtractor

    work = args.work_dir.expanduser().resolve()
    manifest = json.loads((work / "manifest.json").read_text())
    wanted = {s.strip() for s in args.objects.split(",") if s.strip()}
    all_objs = [o for o in manifest["objects"] if not wanted or o["name"] in wanted]
    if not all_objs:
        raise ValueError("No matching objects in manifest.json")

    ck = cfg["checkpoints"]
    defs = cfg["defaults"]
    dec_res = int(ck.get("vae_decode_resolution", 512))
    if dec_res != 512:
        raise ValueError(f"Unsupported vae_decode_resolution={dec_res}; must be 512.")
    part_steps = int(args.part_steps or defs.get("part_steps", 12))
    part_cfg = float(args.part_cfg if args.part_cfg is not None else defs.get("part_cfg", 7.5))
    k_min = int(args.k_min if args.k_min is not None else defs.get("k_min", 2))
    k_max = int(args.k_max if args.k_max is not None else defs.get("k_max", 12))
    decimation = int(args.decimation if args.decimation is not None else defs.get("remesh_decimation_target", 250000))
    clustering = args.clustering or defs.get("clustering", "ward_vox26")
    keep_skins = float(args.keep_skins if args.keep_skins is not None else defs.get("keep_skins_vox", 6.0))
    smooth_iters = int(args.smooth_iters if args.smooth_iters is not None else defs.get("smooth_iters", 16))
    crease_deg = float(args.crease_deg if args.crease_deg is not None else defs.get("crease_deg", 25.0))
    fair_iters = int(args.fair_iters if args.fair_iters is not None else defs.get("fair_iters", 14))

    ss_ckpt = None if args.use_pretrained_ss else (args.ss_ckpt or Path(ck["img_ss_ckpt"])).expanduser().resolve()
    part_run = (args.part_run or Path(ck["img_part_run"])).expanduser().resolve()
    part_step = int(args.part_step or ck.get("img_part_step", 250000))
    part_ema = str(ck.get("img_part_ema", "0.9999"))
    vae_run = Path(ck["vae_run"]).resolve()

    if ss_ckpt is not None and not ss_ckpt.is_file():
        raise FileNotFoundError(f"Missing img2coords checkpoint: {ss_ckpt}")
    part_cfg_j = json.loads((part_run / "config.json").read_text())
    vae_cfg_j = json.loads((vae_run / "config.json").read_text())

    def _resolve_crop(obj: dict) -> Path:
        for key in ("best_rgb_crop", "rgb_crop"):
            val = obj.get(key)
            if val and Path(val).is_file():
                return Path(val)
        cand = Path(obj["dir"]) / "best_rgb_crop.png"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"No best_rgb_crop / rgb_crop image found for {obj['name']}")

    targets, tex_targets = [], []
    for o in all_objs:
        res_dir = Path(o["dir"]) / f"res{dec_res}"
        if not (args.skip_existing and (res_dir / "generation_info.json").is_file()):
            targets.append(o)
        if args.texture and not (args.skip_existing and (res_dir / "textured.glb").is_file()):
            tex_targets.append(o)

    if not targets and not tex_targets:
        print("[tenon-img] All target objects already generated and textured (--skip-existing).")
        return

    with torch.inference_mode():
        if targets:
            # STAGE 2a: Image -> 32^3 Active Voxels
            coords_by_obj = {}
            processed_by_obj = {}
            ss_targets = []
            for obj in targets:
                name = obj["name"]
                res_dir = ensure_dir(Path(obj["dir"]) / f"res{dec_res}")
                v_cache = res_dir / "active_voxels_predicted.npz"
                c_cache = res_dir / "cond.png"
                if args.reuse_active_voxels and v_cache.is_file() and c_cache.is_file():
                    with np.load(v_cache) as d:
                        coords_by_obj[name] = np.asarray(d["coords"], dtype=np.int32)
                    processed_by_obj[name] = Image.open(c_cache).convert("RGB")
                    print(f"  [ss:reuse] {name:20s}: {len(coords_by_obj[name]):,} active voxels", flush=True)
                else:
                    ss_targets.append(obj)

            if ss_targets:
                t0 = time.time()
                ss_label = "pretrained:microsoft/TRELLIS.2-4B" if ss_ckpt is None else ss_ckpt.name
                print(f"\n=== Stage 2a: Image SSFlow ({len(ss_targets)} object(s), ckpt={ss_label}) ===", flush=True)
                pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
                pipe.low_vram = True
                if ss_ckpt is not None:
                    example_parts._load_ss_ckpt(pipe, str(ss_ckpt))
                pipe.cuda()
                for obj in ss_targets:
                    name = obj["name"]
                    crop_p = _resolve_crop(obj)
                    res_dir = ensure_dir(Path(obj["dir"]) / f"res{dec_res}")
                    res_prev = ensure_dir(res_dir / "preview")
                    with Image.open(crop_p) as src:
                        source = src.copy()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        processed = pipe.preprocess_image(source)
                    processed.save(res_dir / "cond.png")
                    processed_by_obj[name] = processed
                    torch.manual_seed(args.seed)
                    cond_512 = pipe.get_cond([processed], 512)
                    coords = pipe.sample_sparse_structure(cond_512, 32, 1, {})
                    coords_np = coords[:, 1:].detach().cpu().numpy().astype(np.int32)
                    if len(coords_np) == 0:
                        raise RuntimeError(f"Image SSFlow predicted 0 active voxels for {name}")
                    coords_by_obj[name] = coords_np
                    np.savez_compressed(res_dir / "active_voxels_predicted.npz", coords=coords_np, resolution=np.int32(32))
                    centers = (coords_np.astype(np.float32) + 0.5) / 32.0 - 0.5
                    _render_voxel_preview(centers).save(res_prev / "active_voxels_predicted.png")
                    print(f"  [ss] {name:20s}: {len(coords_np):,} active voxels @ 32^3 (crop={crop_p.name})", flush=True)
                    del cond_512, coords
                del pipe
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Stage 2a finished in {time.time() - t0:.1f}s", flush=True)

            # STAGE 2b: Image + 32^3 Coords -> 32-ch Co-Latent SLat
            t1 = time.time()
            print(f"\n=== Stage 2b: Image ShapeFlow ({len(targets)} object(s), run={part_run.name}, step={part_step}) ===", flush=True)
            pf_den = getattr(models, part_cfg_j["models"]["denoiser"]["name"])(
                **_abs_model_args(part_cfg_j["models"]["denoiser"]["args"], repo)
            )
            pf_ckpt = _ckpt_file(part_run, "denoiser", part_step, part_ema)
            pf_den.load_state_dict(torch.load(pf_ckpt, map_location="cpu", weights_only=True), strict=True)
            pf_den = pf_den.cuda().eval()

            cond_cfg = part_cfg_j["trainer"]["args"]["image_cond_model"]
            cond_args = cond_cfg.get("args", {})
            img_size = int(part_cfg_j["dataset"]["args"].get("image_size", cond_args.get("image_size", 512)))
            dino = DinoV3FeatureExtractor(
                model_name=cond_args.get("model_name", "camenduru/dinov3-vitl16-pretrain-lvd1689m"),
                image_size=img_size,
            )
            dino.cuda()

            pf_sampler = FlowEulerGuidanceIntervalSampler(float(part_cfg_j["trainer"]["args"].get("sigma_min", 1e-5)))
            slats_cpu = {}
            for obj in targets:
                name = obj["name"]
                c_np = coords_by_obj[name]
                b_coords = np.concatenate([np.zeros((len(c_np), 1), dtype=np.int32), c_np], axis=1)
                coords_t = torch.from_numpy(b_coords).int().cuda()
                img_t = example_parts.cond_from_image(processed_by_obj[name], img_size)
                with _amp_ctx(part_cfg_j):
                    cond_feat = dino(img_t)
                    neg_feat = torch.zeros_like(cond_feat)
                    torch.manual_seed(args.seed)
                    noise = SparseTensor(feats=torch.randn(len(c_np), int(pf_den.in_channels), device="cuda"), coords=coords_t)
                    sample = pf_sampler.sample(
                        pf_den, noise=noise, cond=cond_feat, neg_cond=neg_feat,
                        steps=part_steps, guidance_strength=part_cfg, guidance_rescale=0.5,
                        guidance_interval=(0.6, 1.0), rescale_t=3.0, verbose=False,
                    ).samples
                slats_cpu[name] = (sample.feats.detach().float().cpu(), sample.coords.detach().cpu())
                print(f"  [shapeflow] {name:20s}: SLat feats {tuple(sample.feats.shape)}", flush=True)
                del coords_t, img_t, cond_feat, neg_feat, noise, sample
            del pf_den, dino
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Stage 2b finished in {time.time() - t1:.1f}s", flush=True)

            # STAGE 2c: Co-Latent VAE Decoder + CuMesh Remesh + ward_vox26 + Cleanup + Fairing
            t2 = time.time()
            vae_step = int(ck["vae_step"])
            vae_ema = ck["vae_ema"]
            print(f"\n=== Stage 2c: Co-Latent VAE Decoder ({vae_run.name}, step={vae_step}, res={dec_res}) ===", flush=True)
            vae_dec = getattr(models, vae_cfg_j["models"]["decoder"]["name"])(
                **_abs_model_args(vae_cfg_j["models"]["decoder"]["args"], repo)
            )
            vae_dec_ckpt = _ckpt_file(vae_run, "decoder", vae_step, vae_ema)
            vae_dec.load_state_dict(torch.load(vae_dec_ckpt, map_location="cpu", weights_only=True), strict=True)
            vae_dec = vae_dec.cuda().eval()
            if hasattr(vae_dec, "set_resolution"):
                vae_dec.set_resolution(dec_res)

            norm_cfg = part_cfg_j["dataset"]["args"]["normalization"]
            mean_t = torch.tensor(norm_cfg["mean"], dtype=torch.float32, device="cuda")[None]
            std_t = torch.tensor(norm_cfg["std"], dtype=torch.float32, device="cuda")[None]
            ks_sweep = sorted(set(list(range(k_min, k_max + 1)) + ([args.force_k] if args.force_k is not None else [])))

            def _cluster_and_clean(v_yup, f_rm, raw_v, emb, ks):
                pa, pb = vertex_face_pairs(f_rm)
                centroids_yup = v_yup[f_rm].mean(1)

                def _postprocess(raw_lab):
                    lab = np.unique(raw_lab, return_inverse=True)[1].astype(np.int32)
                    if keep_skins >= 0.0:
                        lab = clean_face_labels_keep_skins(
                            lab, pa, pb, centroids=centroids_yup if keep_skins > 0 else None, skin_vox=max(0.0, keep_skins)
                        )
                    if smooth_iters > 0:
                        lab = smooth_labels_crease_aware(v_yup, f_rm, lab, iters=smooth_iters, crease_deg=crease_deg)
                        if keep_skins >= 0.0:
                            lab = clean_face_labels_keep_skins(
                                lab, pa, pb, centroids=centroids_yup if keep_skins > 0 else None, skin_vox=max(0.0, keep_skins)
                            )
                    return np.unique(lab, return_inverse=True)[1].astype(np.int32)

                if clustering == "ward_face":
                    raw_cuts, proj_stats, n_pieces, merge_costs = ward_cuts(v_yup, f_rm, raw_v, emb, ks, repair="spatial")
                    return {k: _postprocess(lab) for k, lab in raw_cuts.items()}, proj_stats, n_pieces, merge_costs

                t_w = time.time()
                graph, _, n_comp = lattice_adjacency(raw_v, 26)
                children, distances = ward_tree(emb, graph, return_distance=True, n_threads=8)
                del graph
                centres_zup = exported_y_up_to_internal_z_up(v_yup)[f_rm].mean(1)
                dists, nn = cKDTree(raw_v).query(centres_zup, k=3, workers=8)
                proj_stats = {"nearest_p50": float(np.median(dists[:, 0]) * dec_res),
                              "nearest_p99": float(np.quantile(dists[:, 0], 0.99) * dec_res)}
                print(f"  [vox26] {len(raw_v):,} voxels ({n_comp} comps), tree {time.time() - t_w:.1f}s -> "
                      f"postproc (skins={keep_skins}, smooth={smooth_iters})", flush=True)
                cuts = {}
                for k in ks:
                    vlab = np.zeros(len(raw_v), np.int64) if k <= 1 else hc_cut(k, children, len(raw_v)).astype(np.int64)
                    cuts[k] = _postprocess(vote_to_faces(vlab, nn))
                return cuts, proj_stats, int(n_comp), distances[-64:]

            for obj in targets:
                name = obj["name"]
                t_obj = time.time()
                obj_dir = Path(obj["dir"])
                res_dir = ensure_dir(obj_dir / f"res{dec_res}")

                feats_cpu, coords_cpu = slats_cpu[name]
                z = SparseTensor(feats=feats_cpu.cuda(), coords=coords_cpu.cuda()) * std_t + mean_t
                meshes, part_emb = vae_dec(z)
                raw_v = meshes[0].vertices.detach().cpu().numpy().astype(np.float32)
                raw_f = meshes[0].faces.detach().cpu().numpy().astype(np.int64)

                sel_rows = torch.nonzero(part_emb.coords[:, 0] == 0, as_tuple=True)[0]
                emb = np.empty((len(sel_rows), part_emb.feats.shape[1]), dtype=np.float32)
                for st in range(0, len(sel_rows), 262144):
                    en = min(st + 262144, len(sel_rows))
                    vals = part_emb.feats[sel_rows[st:en]].float()
                    emb[st:en] = torch.nn.functional.normalize(vals, dim=-1).cpu().numpy()
                    del vals
                del z, meshes, part_emb
                torch.cuda.empty_cache()

                v_yup, f_rm = remesh(raw_v, raw_f, resolution=dec_res, decimation_target=decimation)
                export_obj_atomic(res_dir / "mesh.obj", v_yup, f_rm)

                cuts, proj_stats, n_pieces, merge_costs = _cluster_and_clean(v_yup, f_rm, raw_v, emb, ks_sweep)
                for k, lab in cuts.items():
                    np.save(res_dir / f"face_labels_k{k:02d}.npy", lab)
                np.save(res_dir / "ward_merge_costs.npy", merge_costs)

                best_res = select_parts_k.select(res_dir, k_min=max(2, k_min), k_max=k_max, shell_vox=6.0, top=3)
                (res_dir / "best_k.json").write_text(json.dumps(best_res, indent=2))
                export_ks = list(best_res["candidates"])
                if args.force_k is not None and args.force_k not in export_ks and args.force_k in cuts:
                    export_ks.append(args.force_k)

                mesh_yup = trimesh.Trimesh(vertices=v_yup, faces=f_rm, process=False)
                for k in export_ks:
                    _export_part_objs_and_exploded(mesh_yup, cuts[k], res_dir / f"parts_k{k:02d}", fair_iters=fair_iters)

                crop_ref = str(_resolve_crop(obj))
                prev_p = _render_k_candidates_sheet(mesh_yup, res_dir, export_ks, best_res["best_k"], name)
                gen_info = {
                    "name": name,
                    "mode": "image_to_3d_parts",
                    "ss_ckpt": "pretrained:microsoft/TRELLIS.2-4B" if ss_ckpt is None else str(ss_ckpt),
                    "part_ckpt": str(pf_ckpt),
                    "vae_decoder_ckpt": str(vae_dec_ckpt),
                    "cond_image": crop_ref,
                    "seed": int(args.seed),
                    "resolution": dec_res,
                    "raw_vertices": int(len(raw_v)),
                    "remeshed_faces": int(len(f_rm)),
                    "pieces": int(n_pieces),
                    "clustering": clustering,
                    "keep_skins_vox": keep_skins,
                    "smooth_iters": smooth_iters,
                    "crease_deg": crease_deg,
                    "fair_iters": fair_iters,
                    "best_k": int(best_res["best_k"]),
                    "candidate_ks": export_ks,
                    "preview_sheet": str(prev_p),
                    "seconds_decode_ward": round(time.time() - t_obj, 1),
                }
                (res_dir / "generation_info.json").write_text(json.dumps(gen_info, indent=2))
                print(f"  [decode] {name:20s}: {len(f_rm):,} faces | best_k={best_res['best_k']} (cands={export_ks}) | {gen_info['seconds_decode_ward']}s", flush=True)

            del vae_dec, slats_cpu
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Stage 2c finished in {time.time() - t2:.1f}s", flush=True)

        if args.texture and tex_targets:
            run_pbr_texturing(tex_targets, ck, defs, dec_res, args.seed, args.force_k, lambda o: str(_resolve_crop(o)))

    print("\n[tenon-img] Stage 2 complete.")


if __name__ == "__main__":
    main()
