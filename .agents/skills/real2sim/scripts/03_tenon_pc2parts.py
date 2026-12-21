#!/usr/bin/env python3
"""Stage 3 (Point-Cloud Mode): Stage-batched Partial-PCD -> Completed 512^3 Mesh + Semantic Parts (+ optional PBR Texture).

Uses TENON's released point-cloud checkpoints (loading each heavy model ONCE across all objects in manifest.json):
  Stage 3a: checkpoints/ss_flow_pointcloud    -> 16^3 SS latent -> pretrained ss_dec -> 32^3 active voxels
  Stage 3b: checkpoints/shape_flow_pointcloud -> 32-ch co-latent SLat features on the 32^3 voxels
  Stage 3c: checkpoints/vae_512 (step 100k EMA) -> 512^3 dual-grid mesh + 512-ch voxel part embeddings ->
            CuMesh remesh (250k faces) -> 26-neighbor voxel-lattice Ward (K=2..12) + 3-NN majority vote ->
            skin-preserving fragment cleanup -> crease-preserving dihedral Potts smoothing ->
            1D tangential seam fairing -> select_parts_k (top-3 Ks) & numbered preview sheet!
  Stage 3d (optional --texture): Trellis2TexturingPipeline (microsoft/TRELLIS.2-4B) -> PBR textured.glb & parts!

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

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from _common import clean_runtime_env, ensure_dir, load_runtime_config, pick_best_gpu, resolve_path_or_hf


def _maybe_reexec():
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        gpu = pick_best_gpu()
        if gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    if os.environ.get("_REAL2SIM_IN_TENON_ENV") == "1":
        return
    cfg_arg = None
    for i, a in enumerate(sys.argv):
        if a == "--config" and i + 1 < len(sys.argv):
            cfg_arg = sys.argv[i + 1]
    cfg = load_runtime_config(cfg_arg)
    target_py = Path(cfg["environments"]["tenon_python"]).resolve()
    cur_py = Path(sys.executable).resolve()
    if cur_py != target_py and target_py.is_file():
        env = clean_runtime_env({"_REAL2SIM_IN_TENON_ENV": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        os.execvpe(str(target_py), [str(target_py), *sys.argv], env)
    os.environ["_REAL2SIM_IN_TENON_ENV"] = "1"


_maybe_reexec()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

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


def _abs_model_args(args: dict, repo_root: Path, ckpt_override: str | None = None) -> dict:
    out = dict(args)
    if "checkpoint_path" in out and isinstance(out["checkpoint_path"], str):
        if ckpt_override:
            p = Path(ckpt_override).expanduser()
        else:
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
    rgb_crop: str | None,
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
    """Shared Stage 3d PBR texturing helper via pretrained Trellis2TexturingPipeline."""
    from trellis2.pipelines import Trellis2TexturingPipeline

    tex_src = str(ck.get("texture_pipeline", "microsoft/TRELLIS.2-4B"))
    print(f"\n=== Stage 3d: PBR Texturing ({len(tex_targets)} object(s), pipeline={tex_src}) ===", flush=True)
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


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="Workspace containing manifest.json")
    ap.add_argument("--objects", default="", help="Optional comma-separated subset of object names")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ss-steps", type=int, default=None)
    ap.add_argument("--ss-cfg", type=float, default=None)
    ap.add_argument("--part-steps", type=int, default=None)
    ap.add_argument("--part-cfg", type=float, default=None)
    ap.add_argument("--k-min", type=int, default=None)
    ap.add_argument("--k-max", type=int, default=None)
    ap.add_argument("--force-k", type=int, default=None, help="Also export a specific K alongside auto top-3")
    ap.add_argument("--decimation", type=int, default=None, help="CuMesh remesh face target (default from config: 250000)")
    ap.add_argument("--clustering", choices=("ward_vox26", "ward_face"), default=None,
                    help="Part clustering readout (default: ward_vox26 per TENON paper)")
    ap.add_argument("--keep-skins", type=float, default=None,
                    help="Skin-preserving cleanup threshold in 512-voxels (default 6.0; 0.0 = standard clean; <0 = disable)")
    ap.add_argument("--smooth-iters", type=int, default=None)
    ap.add_argument("--crease-deg", type=float, default=None)
    ap.add_argument("--fair-iters", type=int, default=None)
    ap.add_argument("--reuse-active-voxels", action="store_true")
    ap.add_argument("--texture", action="store_true", help="Run optional Trellis2TexturingPipeline using best_rgb_crop")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    repo = Path(cfg["tenon_repo"]).resolve()
    sys.path.insert(0, str(repo))

    ck = cfg["checkpoints"]
    defs = cfg["defaults"]
    ss_steps = args.ss_steps if args.ss_steps is not None else int(defs["ss_steps"])
    ss_cfg = args.ss_cfg if args.ss_cfg is not None else float(defs["ss_cfg"])
    part_steps = args.part_steps if args.part_steps is not None else int(defs["part_steps"])
    part_cfg = args.part_cfg if args.part_cfg is not None else float(defs["part_cfg"])
    k_min = args.k_min if args.k_min is not None else int(defs["k_min"])
    k_max = args.k_max if args.k_max is not None else int(defs["k_max"])
    decimation = args.decimation if args.decimation is not None else int(defs["remesh_decimation_target"])
    clustering = args.clustering if args.clustering is not None else str(defs.get("clustering", "ward_vox26"))
    keep_skins = args.keep_skins if args.keep_skins is not None else float(defs.get("keep_skins_vox", 6.0))
    smooth_iters = args.smooth_iters if args.smooth_iters is not None else int(defs.get("smooth_iters", 16))
    crease_deg = args.crease_deg if args.crease_deg is not None else float(defs.get("crease_deg", 25.0))
    fair_iters = args.fair_iters if args.fair_iters is not None else int(defs.get("fair_iters", 14))

    dec_res = int(ck.get("vae_decode_resolution", 512))
    if dec_res != 512:
        raise ValueError(f"Unsupported vae_decode_resolution={dec_res}; must be 512.")
    print(f"[gpu] Using physical GPU CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<default>')}", flush=True)

    work = args.work_dir.expanduser().resolve()
    manifest = json.loads((work / "manifest.json").read_text())
    only = {x.strip() for x in args.objects.split(",") if x.strip()} if args.objects else None

    def _resolve_crop(obj: dict) -> str | None:
        for key in ("rgb_crop", "best_rgb_crop"):
            val = obj.get(key)
            if val and Path(val).is_file():
                return str(val)
        cand = Path(obj["dir"]) / "best_rgb_crop.png"
        return str(cand) if cand.is_file() else None

    geo_targets, tex_targets = [], []
    for obj in manifest["objects"]:
        if only and obj["name"] not in only:
            continue
        res_dir = Path(obj["dir"]) / "res512"
        crop_p = _resolve_crop(obj)
        done_geo = (res_dir / "generation_info.json").is_file() and (res_dir / "best_k.json").is_file()
        done_tex = (not args.texture) or (not crop_p) or (res_dir / "textured.glb").is_file()
        if args.skip_existing and done_geo:
            print(f"[skip:geo] {obj['name']} already generated")
        else:
            geo_targets.append(obj)
        if args.texture and crop_p:
            if args.skip_existing and done_tex:
                print(f"[skip:tex] {obj['name']} already textured")
            else:
                tex_targets.append(obj)

    if not geo_targets and not tex_targets:
        print("[tenon-pc] Nothing to run.")
        return

    from agglo_cluster_custom import hc_cut, ward_tree
    from inference import select_parts_k
    from inference.example_parts_hires import remesh, ward_cuts
    from inference.infer_pc_parts import load_point_cloud, project_point_cloud
    from inference.readout import lattice_adjacency, vertex_face_pairs, vote_to_faces
    from inference.remesh import export_obj_atomic, exported_y_up_to_internal_z_up
    from trellis2 import models
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines.samplers import FlowEulerGuidanceIntervalSampler

    ss_run = Path(ck["ss_run"]).resolve()
    part_run = Path(ck["part_run"]).resolve()
    vae_run = Path(ck["vae_run"]).resolve()
    ss_cfg_j = json.loads((ss_run / "config.json").read_text())
    part_cfg_j = json.loads((part_run / "config.json").read_text())
    vae_cfg_j = json.loads((vae_run / "config.json").read_text())

    grid_size = float(part_cfg_j["dataset"]["args"].get("partial_pcd_grid_size", 0.01))
    use_rgb = bool(part_cfg_j["dataset"]["args"].get("partial_pcd_use_rgb", False))
    rand_samp = bool(part_cfg_j["dataset"]["args"].get("partial_pcd_random_grid_sample", True))
    target_res = int(part_cfg_j["models"]["denoiser"]["args"]["resolution"])

    if geo_targets:
        clouds = {}
        for obj in geo_targets:
            cloud, _, raw_n = load_point_cloud(
                Path(obj["partial_npz"]),
                grid_size=grid_size,
                random_sample=rand_samp,
                use_rgb=use_rgb,
                seed=args.seed,
            )
            clouds[obj["name"]] = cloud
            print(f"[pcd] {obj['name']:20s}: {raw_n:,} raw -> {len(cloud['coord']):,} voxel points (grid={grid_size})")

        # STAGE 3a: Partial-PCD SSFlow -> 32^3 coords
        coords_by_obj = {}
        ss_targets = []
        for obj in geo_targets:
            av_p = Path(obj["dir"]) / f"res{dec_res}" / "active_voxels_predicted.npz"
            if args.reuse_active_voxels and av_p.is_file():
                coords_np = np.load(av_p)["coords"].astype(np.int32)
                coords_by_obj[obj["name"]] = coords_np
                print(f"  [ss:reuse] {obj['name']:20s}: {len(coords_np):,} cached active voxels", flush=True)
            else:
                ss_targets.append(obj)

        if ss_targets:
            t0 = time.time()
            print(f"\n=== Stage 3a: Point-Cloud SSFlow ({len(ss_targets)} object(s), step={ck['ss_step']}) ===", flush=True)
            ss_den = getattr(models, ss_cfg_j["models"]["denoiser"]["name"])(**_abs_model_args(ss_cfg_j["models"]["denoiser"]["args"], repo))
            ss_den.load_state_dict(torch.load(_ckpt_file(ss_run, "denoiser", ck["ss_step"], ck["ss_ema"]), map_location="cpu", weights_only=True), strict=True)
            ss_den = ss_den.cuda().eval()

            utonia_override = ck.get("utonia_ckpt") or None
            ss_enc = getattr(models, ss_cfg_j["models"]["condition_encoder"]["name"])(
                **_abs_model_args(ss_cfg_j["models"]["condition_encoder"]["args"], repo, ckpt_override=utonia_override)
            )
            ss_enc.load_state_dict(torch.load(_ckpt_file(ss_run, "condition_encoder", ck["ss_step"], ck["ss_ema"]), map_location="cpu", weights_only=True), strict=True)
            ss_enc = ss_enc.cuda().eval()

            ss_sampler = FlowEulerGuidanceIntervalSampler(float(ss_cfg_j["trainer"]["args"].get("sigma_min", 1e-5)))
            ss_latents = {}
            for obj in ss_targets:
                name = obj["name"]
                cloud_gpu = {k: v.cuda(non_blocking=True) for k, v in clouds[name].items()}
                torch.manual_seed(args.seed)
                noise = torch.randn(1, int(ss_den.in_channels), int(ss_den.resolution), int(ss_den.resolution), int(ss_den.resolution), device="cuda")
                with _amp_ctx(ss_cfg_j):
                    ctx = ss_enc([cloud_gpu])[0].unsqueeze(0)
                    gen = ss_sampler.sample(
                        ss_den, noise=noise, cond=ctx, neg_cond=ctx * 0.0,
                        steps=ss_steps, guidance_strength=ss_cfg, guidance_rescale=0.7,
                        guidance_interval=(0.6, 1.0), rescale_t=5.0, verbose=False,
                    ).samples
                ss_latents[name] = gen.detach().cpu()
                del cloud_gpu, noise, ctx, gen
            del ss_den, ss_enc
            gc.collect()
            torch.cuda.empty_cache()

            ss_dec_ref = resolve_path_or_hf(str(ss_cfg_j["dataset"]["args"]["pretrained_ss_dec"]), repo)
            ss_dec = models.from_pretrained(ss_dec_ref).cuda().eval()
            for obj in ss_targets:
                name = obj["name"]
                z = ss_latents[name].cuda()
                with _amp_ctx(ss_cfg_j):
                    occ = ss_dec(z).gt(0)
                ss_occ_res = int(occ.shape[-1])
                if ss_occ_res != target_res:
                    ratio = ss_occ_res // target_res
                    occ = torch.nn.functional.max_pool3d(occ.float(), kernel_size=ratio, stride=ratio).gt(0.5)
                coords = torch.argwhere(occ)[:, [0, 2, 3, 4]].int()
                if coords.shape[0] == 0:
                    raise RuntimeError(f"SSFlow predicted 0 active voxels for {name}")
                coords_np = coords[:, 1:].cpu().numpy().astype(np.int32)
                coords_by_obj[name] = coords_np
                res_prev = ensure_dir(Path(obj["dir"]) / f"res{dec_res}" / "preview")
                np.savez_compressed(Path(obj["dir"]) / f"res{dec_res}" / "active_voxels_predicted.npz",
                                    coords=coords_np, resolution=np.int32(target_res))
                centers = (coords_np.astype(np.float32) + 0.5) / float(target_res) - 0.5
                project_point_cloud(centers).save(res_prev / "active_voxels_predicted.png")
                print(f"  [ss] {name:20s}: {len(coords_np):,} active voxels @ {target_res}^3", flush=True)
                del z, occ, coords
            del ss_dec, ss_latents
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Stage 3a finished in {time.time() - t0:.1f}s", flush=True)

        # STAGE 3b: Point-Cloud ShapeFlow -> 32-ch co-latent SLat
        t1 = time.time()
        print(f"\n=== Stage 3b: Point-Cloud ShapeFlow ({len(geo_targets)} object(s), step={ck['part_step']}) ===", flush=True)
        pf_den = getattr(models, part_cfg_j["models"]["denoiser"]["name"])(**_abs_model_args(part_cfg_j["models"]["denoiser"]["args"], repo))
        pf_den.load_state_dict(torch.load(_ckpt_file(part_run, "denoiser", ck["part_step"], ck["part_ema"]), map_location="cpu", weights_only=True), strict=True)
        pf_den = pf_den.cuda().eval()

        utonia_override = ck.get("utonia_ckpt") or None
        pf_enc = getattr(models, part_cfg_j["models"]["condition_encoder"]["name"])(
            **_abs_model_args(part_cfg_j["models"]["condition_encoder"]["args"], repo, ckpt_override=utonia_override)
        )
        pf_enc.load_state_dict(torch.load(_ckpt_file(part_run, "condition_encoder", ck["part_step"], ck["part_ema"]), map_location="cpu", weights_only=True), strict=True)
        pf_enc = pf_enc.cuda().eval()

        pf_sampler = FlowEulerGuidanceIntervalSampler(float(part_cfg_j["trainer"]["args"].get("sigma_min", 1e-5)))
        slats_cpu = {}
        for obj in geo_targets:
            name = obj["name"]
            cloud_gpu = {k: v.cuda(non_blocking=True) for k, v in clouds[name].items()}
            c_np = coords_by_obj[name]
            b_coords = np.concatenate([np.zeros((len(c_np), 1), dtype=np.int32), c_np], axis=1)
            coords_t = torch.from_numpy(b_coords).int().cuda()
            torch.manual_seed(args.seed)
            noise = SparseTensor(feats=torch.randn(len(c_np), int(pf_den.in_channels), device="cuda"), coords=coords_t)
            with _amp_ctx(part_cfg_j):
                ctx_list = pf_enc([cloud_gpu])
                neg_list = [tokens[:1] * 0.0 for tokens in ctx_list]
                sample = pf_sampler.sample(
                    pf_den, noise=noise, cond=ctx_list, neg_cond=neg_list,
                    steps=part_steps, guidance_strength=part_cfg, guidance_rescale=0.5,
                    guidance_interval=(0.6, 1.0), rescale_t=3.0, verbose=False,
                ).samples
            slats_cpu[name] = (sample.feats.detach().float().cpu(), sample.coords.detach().cpu())
            print(f"  [shapeflow] {name:20s}: SLat feats {tuple(sample.feats.shape)}", flush=True)
            del cloud_gpu, coords_t, noise, ctx_list, neg_list, sample
        del pf_den, pf_enc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Stage 3b finished in {time.time() - t1:.1f}s", flush=True)

        # STAGE 3c: Co-Latent VAE Decoder + CuMesh Remesh + ward_vox26 + Cleanup + Fairing
        t2 = time.time()
        vae_step = int(ck["vae_step"])
        vae_ema = ck["vae_ema"]
        print(f"\n=== Stage 3c: Co-Latent VAE Decoder ({vae_run.name}, step={vae_step}, res={dec_res}) ===", flush=True)
        vae_dec = getattr(models, vae_cfg_j["models"]["decoder"]["name"])(**_abs_model_args(vae_cfg_j["models"]["decoder"]["args"], repo))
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
                try:
                    raw_cuts, proj_stats, n_pieces, merge_costs = ward_cuts(v_yup, f_rm, raw_v, emb, ks, repair="spatial")
                except IndexError:
                    raw_cuts, proj_stats, n_pieces, merge_costs = ward_cuts(v_yup, f_rm, raw_v, emb, ks, repair="chain")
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

        for obj in geo_targets:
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

            prev_p = _render_k_candidates_sheet(mesh_yup, res_dir, export_ks, best_res["best_k"], _resolve_crop(obj), name)
            gen_info = {
                "name": name,
                "mode": "pointcloud_to_3d_parts",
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
                "vae_decoder_ckpt": str(vae_dec_ckpt),
                "seconds_decode_ward": round(time.time() - t_obj, 1),
            }
            (res_dir / "generation_info.json").write_text(json.dumps(gen_info, indent=2))
            print(f"  [decode] {name:20s}: {len(f_rm):,} faces | best_k={best_res['best_k']} (cands={export_ks}) | {gen_info['seconds_decode_ward']}s", flush=True)

        del vae_dec, slats_cpu
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Stage 3c finished in {time.time() - t2:.1f}s", flush=True)

    if args.texture and tex_targets:
        run_pbr_texturing(tex_targets, ck, defs, dec_res, args.seed, args.force_k, _resolve_crop)

    print("\n[tenon-pc] Stage 3 complete.")


if __name__ == "__main__":
    main()
