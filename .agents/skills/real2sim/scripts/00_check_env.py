#!/usr/bin/env python3
"""Healthcheck for the TENON real2sim skill: verifies Python envs, checkpoints, ffmpeg, Blender, and GPUs."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import is_hf_repo_id, load_runtime_config, pick_best_gpu


def check_ckpt(run_dir: Path, prefix: str, step: int, ema: str | None) -> tuple[bool, Path]:
    mid = f"_ema{ema}" if ema else ""
    p = run_dir / "ckpts" / f"{prefix}{mid}_step{step:07d}.pt"
    return p.is_file(), p


def run_probe(python_bin: str, code: str, env_extra: dict[str, str] | None = None) -> tuple[bool, str]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        out = subprocess.check_output(
            [python_bin, "-c", code], text=True, stderr=subprocess.STDOUT, env=env, timeout=25
        )
        return True, out.strip().splitlines()[-1] if out.strip() else "ok"
    except Exception as e:
        msg = getattr(e, "output", str(e))
        return False, str(msg).strip().splitlines()[-1] if str(msg).strip() else str(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument(
        "--mode",
        choices=("image", "pointcloud", "all"),
        default="image",
        help="Which TENON checkpoint set to require (default: image)",
    )
    args = ap.parse_args()

    cfg = load_runtime_config(args.config)
    repo = Path(cfg["tenon_repo"]).resolve()
    envs = cfg["environments"]
    ck = cfg["checkpoints"]
    ok_all = True

    req_img = args.mode in ("image", "all")
    req_pc = args.mode in ("pointcloud", "all")

    print(f"=== TENON REAL2SIM HEALTHCHECK (mode={args.mode}, repo={repo}) ===")
    gpu = pick_best_gpu()
    print(f"[GPU    ] best free GPU = {gpu}")

    img_ss_p = Path(ck["img_ss_ckpt"]) if ck.get("img_ss_ckpt") else Path("<unset>")
    utonia_p = Path(ck.get("utonia_ckpt") or (repo / "checkpoints" / "pretrained" / "utonia.pth"))
    tex_src = str(ck.get("texture_pipeline", "microsoft/TRELLIS.2-4B"))
    tex_ok = is_hf_repo_id(tex_src, repo_root=repo) or (Path(tex_src) / "texturing_pipeline.json").is_file()

    vae_run = Path(ck["vae_run"])
    img_part_run = Path(ck["img_part_run"])
    ss_run = Path(ck["ss_run"])
    part_run = Path(ck["part_run"])

    checks = [
        ("VAE config.json", True, (vae_run / "config.json").is_file(), vae_run / "config.json"),
        ("VAE decoder", True, *check_ckpt(vae_run, "decoder", ck["vae_step"], ck["vae_ema"])),
        ("VAE encoder (opt)", False, *check_ckpt(vae_run, "encoder", ck["vae_step"], ck["vae_ema"])),
        ("Image SSFlow", req_img, img_ss_p.is_file(), img_ss_p),
        ("Image ShapeFlow cfg", req_img, (img_part_run / "config.json").is_file(), img_part_run / "config.json"),
        ("Image ShapeFlow", req_img, *check_ckpt(img_part_run, "denoiser", ck["img_part_step"], ck["img_part_ema"])),
        ("PC SSFlow cfg", req_pc, (ss_run / "config.json").is_file(), ss_run / "config.json"),
        ("PC SSFlow denoiser", req_pc, *check_ckpt(ss_run, "denoiser", ck["ss_step"], ck["ss_ema"])),
        ("PC SSFlow cond_enc", req_pc, *check_ckpt(ss_run, "condition_encoder", ck["ss_step"], ck["ss_ema"])),
        ("PC ShapeFlow cfg", req_pc, (part_run / "config.json").is_file(), part_run / "config.json"),
        ("PC ShapeFlow denoiser", req_pc, *check_ckpt(part_run, "denoiser", ck["part_step"], ck["part_ema"])),
        ("PC ShapeFlow cond_enc", req_pc, *check_ckpt(part_run, "condition_encoder", ck["part_step"], ck["part_ema"])),
        ("Utonia weights", req_pc, utonia_p.is_file(), utonia_p),
        ("Utonia repo", req_pc, (repo / "Utonia").is_dir(), repo / "Utonia"),
        ("Texture pipe (opt)", False, tex_ok, tex_src),
    ]
    if ck.get("pi3x_upstream_dir"):
        checks.append(("Pi3X upstream (opt)", False, Path(ck["pi3x_upstream_dir"]).is_dir(), Path(ck["pi3x_upstream_dir"])))
    if ck.get("pi3x_ckpt"):
        checks.append(("Pi3X weights (opt)", False, Path(ck["pi3x_ckpt"]).is_file(), Path(ck["pi3x_ckpt"])))
    if ck.get("sam3_ckpt"):
        checks.append(("SAM3 weights (opt)", False, Path(ck["sam3_ckpt"]).is_file(), Path(ck["sam3_ckpt"])))

    for label, required, exists, p in checks:
        status = "OK" if exists else ("MISSING" if required else "OPT")
        if status == "MISSING":
            ok_all = False
        print(f"[{status:7s}] {label:24s} -> {p}")

    # Python environments
    tenon_probe = (
        "import torch, trimesh, nvdiffrast, o_voxel; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        + ("import addict, spconv; " if req_pc else "")
        + "print(f'torch={torch.__version__} cuda=True')"
    )
    probes = [
        ("tenon_python", True, envs["tenon_python"], tenon_probe, None),
        ("sim_python", True, envs["sim_python"],
         "import mujoco, coacd, trimesh, rtree, PIL; print(f'mujoco={mujoco.__version__} rtree=ok pil=ok')",
         {"MUJOCO_GL": "egl"}),
    ]
    for opt_k, code in (
        ("prep_python", "import torch, PIL; print(f'torch={torch.__version__}')"),
        ("sam3_python", "import torch, cv2, scipy; print(f'torch={torch.__version__}')"),
    ):
        if envs.get(opt_k):
            probes.append((f"{opt_k} (opt)", False, envs[opt_k], code, None))

    for label, required, py, code, extra in probes:
        if not py or not Path(py).is_file():
            st = "MISSING" if required else "OPT"
            if required:
                ok_all = False
            print(f"[{st:7s}] {label:24s} -> not found ({py})")
            continue
        ok, msg = run_probe(py, code, extra)
        st = "OK" if ok else ("FAIL" if required else "WARN")
        if st == "FAIL":
            ok_all = False
        print(f"[{st:7s}] {label:24s} -> {msg}")

    # System ffmpeg & optional Blender
    ff = shutil.which("ffmpeg")
    if ff:
        print(f"[OK     ] {'ffmpeg':24s} -> {ff}")
    else:
        ok_all = False
        print(f"[MISSING] {'ffmpeg':24s} -> not found on PATH (needed for Stage 6 rollout MP4)")

    bl = envs.get("blender_bin", "blender")
    bl_resolved = bl if Path(bl).is_file() else shutil.which(bl)
    if bl_resolved:
        try:
            ver = subprocess.check_output([bl_resolved, "--version"], text=True).splitlines()[0]
            print(f"[OK     ] {'blender_bin':24s} -> {ver} ({bl_resolved})")
        except Exception as e:
            print(f"[WARN   ] {'blender_bin':24s} -> {e}")
    else:
        print(f"[OPT    ] {'blender_bin':24s} -> not found ({bl}; optional for Stage 5/6 Blender scenes)")

    print("===" + (" ALL CORE CHECKS PASSED " if ok_all else " MISSING CORE DEPENDENCIES ") + "===")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
