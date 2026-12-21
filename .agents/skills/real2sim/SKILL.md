---
name: real2sim
description: >-
  Single-image Real2Sim agent skill for TENON (Structured Co-Latents for Compositional 3D Generation).
  Turns object photos into articulated or disassemblable, collision-free MuJoCo (MJCF), URDF, and
  optional Blender/Cycles simulation assets with automated physics-in-the-loop QA.
---

# TENON Image-to-Sim (`real2sim`) Skill

Turn single-object RGB/RGBA images into **metric, collision-free, articulated or disassemblable simulation assets** (MuJoCo `scene.xml` / `scene_room.xml`, per-asset `.urdf`, and optional Blender `scene_real2sim.blend`).

- **Single-Image Compositional Core:** Runs TENON's released image checkpoints (`checkpoints/ss_flow_image_stage2` + `checkpoints/shape_flow_image` + `checkpoints/vae_512`) to predict complete `512³` geometry and semantic parts at any granularity `K` in one forward pass, plus optional `2048px` UV PBR texturing via stock `microsoft/TRELLIS.2-4B`.
- **Articulation & 3D Disassembly:** Authors deterministic mesh-snapped revolute hinges, prismatic drawers, loose free lids, or radial 3D disassembly rays (`joint_spec.json`), compiled via CoACD + `parts_to_sim.py` into MuJoCo MJCF and URDF.
- **Zero Third-Party Scene Dependencies:** Runs purely from `tenon` + standard simulation packages (`mujoco`, `coacd`, `rtree`, `trimesh`, `scipy`, `pillow`, `ffmpeg`, plus optional `blender`).
- **Physics-in-the-Loop QA:** Every asset and scene is verified via live MuJoCo 1.0 s gravity settling, open/close joint actuation tracking, and (when Blender is installed) true world-space BVH + closed-solid containment audits.

Reference docs (inside `.agents/skills/real2sim/`):
- [references/canonical_frame.md](references/canonical_frame.md) — `+Z`-up sim frame vs glTF `+Y`-up OBJ coordinate contract
- [references/joint_authoring_guide.md](references/joint_authoring_guide.md) — selecting `K` and authoring hinged/sliding/free/explosion joints from `seam_report.json`
- [references/qa_checklist.md](references/qa_checklist.md) — pass thresholds and fresh-eyes verification protocol

All commands below assume working directory = `tenon` repository root (`SKILL=.agents/skills/real2sim`).

---

## Setup & Configuration

1. **TENON environment & checkpoints:** Follow the root [README.md](../../../README.md) to install `tenon`, authenticate with Hugging Face (`hf auth login`, accepting `facebook/dinov3-vitl16-pretrain-lvd1689m` and `briaai/RMBG-2.0`), and download the image checkpoints from [`weihan1/tenon_checkpoints`](https://huggingface.co/weihan1/tenon_checkpoints):
   ```bash
   hf download weihan1/tenon_checkpoints \
       --include "vae_512/*" \
       --include "ss_flow_image_stage2/*" \
       --include "shape_flow_image/*" \
       --local-dir checkpoints
   ```
2. **Simulation dependencies:** Install `mujoco`, `coacd`, `rtree`, `trimesh`, `scipy`, `pillow`, and `ffmpeg` either into your `tenon` environment or into a dedicated `sim` conda environment.
3. **Optional local overrides:** By default, scripts auto-resolve relative paths from `runtime_config.example.json` using the current Python interpreter. If you use separate `tenon` and `sim` Python environments or a custom Blender binary, copy `runtime_config.example.json` to `runtime_config.json` (gitignored) and fill in your local paths:
   ```bash
   cp .agents/skills/real2sim/runtime_config.example.json \
      .agents/skills/real2sim/runtime_config.json
   ```
4. **Healthcheck (always run first):**
   ```bash
   SKILL=.agents/skills/real2sim
   python3 "$SKILL/scripts/00_check_env.py"
   ```

---

## Stage 1: Ingest Image(s) into Canonical Workspace

- **Single object image (RGB or RGBA):**
  ```bash
  python3 "$SKILL/scripts/01_ingest_image.py" \
      --input examples/image/slimline_laptop.png \
      --name slimline_laptop \
      --target-extent-m 0.35 \
      --work-dir outputs/real2sim_laptop
  ```
- **Multi-object image batch (optional):** Pass `--objects-json scene_objects.json` where each entry specifies `name`, `image`, `target_extent_m`, and optional `pos_xy`, `yaw_deg`, `support_z`, `articulated`.

---

## Stage 2: TENON Single-Image → 3D Parts (+ Optional PBR Texture)

```bash
python3 "$SKILL/scripts/02_tenon_img2parts.py" \
    --work-dir outputs/real2sim_laptop \
    --force-k 3 \
    --texture
```
Writes `objects/<name>/res512/` (`mesh.obj`, `face_labels_kXX.npy`, `parts_kXX/`, optional `textured.glb` & `textured_parts_kXX/`, `best_k.json`, `generation_info.json`, and `preview/k_candidates.jpg`), using TENON's 26-neighbor `512³` voxel-lattice Ward tree (`ward_vox26`), skin-preserving fragment cleanup, crease-preserving dihedral boundary smoothing, and 1D tangential seam fairing.

Useful flags:
- `--objects name1,name2` to run a subset
- `--force-k 5` to export a specific part count alongside auto top-3
- `--keep-skins 6.0` (`0.0` for standard cleanup; `-1` to disable), `--smooth-iters 16`, `--fair-iters 14`, `--decimation 250000`
- `--use-pretrained-ss` to use stock `microsoft/TRELLIS.2-4B` sparse structure flow
- `--reuse-active-voxels` / `--skip-existing` to iterate quickly without re-running completed stages

**Visual Gate:** Open `objects/<name>/res512/preview/k_candidates.jpg` alongside `best_rgb_crop.png` and pick the semantically cleanest `K`.

---

## Stage 3: Metric Placement & Deterministic Part-Seam Joint Authoring

1. Scale each generated mesh to `target_extent_m` (canonical `+Z` up, seated cleanly on `support_z + 2 mm`) and compute exact mesh-snapped hinge/drawer/ray seam candidates (`seam_report.json`):
   ```bash
   python3 "$SKILL/scripts/03_inspect_and_seams.py" --work-dir outputs/real2sim_laptop
   ```
   To choose a specific `K` or merge static sub-parts:
   ```bash
   python3 "$SKILL/scripts/03_inspect_and_seams.py" --work-dir outputs/real2sim_laptop \
       --object slimline_laptop --k 3 --merge-groups "0+2,1" --overwrite-spec
   ```
2. **Author Joints (`objects/<name>/joint_spec.json`):** Upgrade movable links from `fixed` to `revolute` (doors/lids), `prismatic` (drawers or radial 3D disassembly rays), or `free` (lift-off lids) using `seam_report.json` and [references/joint_authoring_guide.md](references/joint_authoring_guide.md).

---

## Stage 4: Compile CoACD + MuJoCo MJCF + URDF (+ Optional Blender Scene)

```bash
python3 "$SKILL/scripts/04_compile_sim.py" --work-dir outputs/real2sim_laptop
```
Useful flags:
- `--object slimline_laptop --reuse-hulls` for fast (<2 s) joint-spec iterations (auto-invalidates hulls if geometry/scale changes)
- `--skip-blender` to compile MuJoCo MJCF + URDF only (Blender is skipped automatically if not installed)
- `--room-shell-json /path/to/room_walls.json` to add static walls to `scene_room.xml`
- `--base-blend /path/to/room.blend` to insert articulated PBR assets into an existing Blender scene

---

## Stage 5: Multi-Modal QA & Live Physics Verification

```bash
python3 "$SKILL/scripts/05_verify_sim.py" --work-dir outputs/real2sim_laptop
```
Exits `0` only when **every active gate passes**: manifest coverage, support gap (`<= 2.5 cm`), MuJoCo 1.0 s (500-step) gravity settling (`drift < 1.5 cm`, `tilt < 5°`), open & close joint tracking (`< 5°` revolute / `< 1.5 cm` prismatic) in both per-asset and unified room XMLs, and world-space BVH + solid-containment audit (`0` unintended overlaps when Blender is available; pass `--skip-bvh` to omit).

Inspect `qa/qa_report.json`, `qa/verify_joints_*.jpg`, `qa/verify_rollout_*.mp4`, and `qa/verify_room_mujoco.jpg`. If any joint opens inward or collides, update `joint_spec.json` → re-run Stage 4 (`--reuse-hulls`) → re-run Stage 5.
