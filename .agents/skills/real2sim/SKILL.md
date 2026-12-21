---
name: real2sim
description: >-
  Part-level Real2Sim agent skill for TENON (Structured Co-Latents for Compositional 3D Generation).
  Turns single object photos, partial point clouds, dense scans, or full-scene reconstructions into
  articulated or disassemblable, collision-free MuJoCo (MJCF), URDF, and optional Blender/Cycles
  simulation scenes with verified physics-in-the-loop QA.
---

# TENON Real2Sim Skill

Turn single-object images, partial point clouds, or full-scene captures into **metric, collision-free, articulated or disassemblable simulation assets** (MuJoCo `scene.xml` / `scene_room.xml`, per-asset `.urdf`, and optional Blender `scene_real2sim.blend`).

- **Single-Image & Point-Cloud Compositional Core:** Runs TENON's released checkpoints (`checkpoints/ss_flow_image_stage2` + `checkpoints/shape_flow_image` for images, or `checkpoints/ss_flow_pointcloud` + `checkpoints/shape_flow_pointcloud` for partial point clouds, with `checkpoints/vae_512` step 100k EMA) to predict complete `512³` geometry and semantic parts at any granularity `K` in one forward pass, plus optional `2048px` UV PBR texturing via stock `microsoft/TRELLIS.2-4B`.
- **Articulation & 3D Disassembly:** Authors deterministic mesh-snapped revolute hinges, prismatic drawers, loose free lids, or radial 3D disassembly rays (`joint_spec.json`), compiled via CoACD + `parts_to_sim.py` into MuJoCo MJCF and URDF.
- **Optional Full-Scene Bridges:** Supports single-object images out of the box with zero third-party repos, plus optional proxy-to-PCD rasterization (`02b_rasterize_proxy_pcds.py`) and optional `aha-3d` Pi3X / full-scene `.blend` bridges (`01_ingest_scene.py --mode video`, `02c_ingest_aha3d.py`) for multi-object room scenes.
- **Physics-in-the-Loop QA:** Every asset and room is verified via live MuJoCo 1.0 s gravity settling, open/close joint actuation tracking, and (when Blender is installed) true world-space BVH + closed-solid containment audits.

Reference docs (inside `.agents/skills/real2sim/`):
- [references/canonical_frame.md](references/canonical_frame.md) — `+Z`-up vs glTF `+Y`-up coordinate contract
- [references/joint_authoring_guide.md](references/joint_authoring_guide.md) — selecting `K` and authoring hinged/sliding/free/explosion joints from `seam_report.json`
- [references/qa_checklist.md](references/qa_checklist.md) — pass thresholds and fresh-eyes verification protocol

All commands below assume working directory = `tenon` repository root (`SKILL=.agents/skills/real2sim`).

---

## Setup & Configuration

1. **TENON environment & checkpoints:** Follow the root [README.md](../../../README.md) to install `tenon` and download checkpoints from [`weihan1/tenon_checkpoints`](https://huggingface.co/weihan1/tenon_checkpoints) into `./checkpoints/`.
2. **Simulation dependencies:** Install `mujoco`, `coacd`, `rtree`, `trimesh`, `scipy`, `pillow`, and `ffmpeg` either into your `tenon` environment or into a dedicated `sim` conda environment.
3. **Optional local overrides:** By default, scripts auto-resolve relative paths from `runtime_config.example.json` using the current Python interpreter. If you use separate `tenon` and `sim` Python environments, Blender, or optional `aha-3d` / `SAM3` paths, copy `runtime_config.example.json` to `runtime_config.json` (gitignored) and fill in your local paths:
   ```bash
   cp .agents/skills/real2sim/runtime_config.example.json \
      .agents/skills/real2sim/runtime_config.json
   ```
4. **Healthcheck (always run first):**
   ```bash
   SKILL=.agents/skills/real2sim
   python3 "$SKILL/scripts/00_check_env.py" --mode image       # or --mode pointcloud / --mode all
   ```

---

## Stage 1: Ingest into Canonical Workspace

- **Mode A — Single object image (RGB or RGBA, zero external dependencies):**
  ```bash
  python3 "$SKILL/scripts/01_ingest_scene.py" --mode object-image \
      --input examples/image/slimline_laptop.png --name slimline_laptop \
      --target-extent-m 0.35 --work-dir outputs/real2sim_laptop
  ```
  *(Writes `manifest.json` directly — skip Stage 2 and jump straight to Stage 3 Image Mode!)*

- **Mode B — Single-object partial point cloud (`.ply` / `.npz`):**
  ```bash
  python3 "$SKILL/scripts/01_ingest_scene.py" --mode object-pcd \
      --input /path/to/object_partial.ply --name cabinet \
      --up z --z-floor 0.0 --work-dir outputs/real2sim_cabinet
  # Add `--rgb-image /path/to/crop.png` if you plan to run Stage 3 with `--texture`.
  ```
  *(Writes `manifest.json` directly — skip Stage 2 and jump to Stage 3 Point-Cloud Mode!)*

- **Mode C — Dense scene point cloud (`.ply` / `.npz`, e.g., LiDAR / RGB-D / ScanNet):**
  ```bash
  python3 "$SKILL/scripts/01_ingest_scene.py" --mode scene-pcd \
      --input /path/to/scene.ply --transforms /path/to/transforms.json \
      --images-dir /path/to/images --yaw-deg auto --work-dir outputs/real2sim_room
  ```

- **Mode D (Optional) — Unposed RGB video or AHA-3D full-scene bridge:**
  - Unposed video via optional `aha-3d` Pi3X (`aha3d_repo` configured in `runtime_config.json`):
    ```bash
    python3 "$SKILL/scripts/01_ingest_scene.py" --mode video \
        --input /path/to/video.mp4 --yaw-deg auto --work-dir outputs/real2sim_video
    ```
  - Clean proxy meshes (`02b_rasterize_proxy_pcds.py`) or an existing `aha-3d` room `.blend` (`02c_ingest_aha3d.py`):
    ```bash
    python3 "$SKILL/scripts/02c_ingest_aha3d.py" --aha3d-run /path/to/aha-3d/runs/my_scene --list-roots
    python3 "$SKILL/scripts/02c_ingest_aha3d.py" --aha3d-run /path/to/aha-3d/runs/my_scene \
        --work-dir outputs/real2sim_room --targets-json /path/to/targets.json
    ```

---

## Stage 2 (Scene Point-Cloud Mode Only): Object Inventory & Extraction

1. Author `<work_dir>/objects_spec.json` listing foreground objects (`bbox_room`, `support_z`, `backed_walls`, `articulated`).
2. Extract per-object partial clouds and ray-occlusion-aware RGB crops:
   ```bash
   python3 "$SKILL/scripts/02_extract_objects.py" \
       --work-dir outputs/real2sim_room --objects-spec outputs/real2sim_room/objects_spec.json
   ```
3. **Visual Gate:** Inspect `<work_dir>/objects_partial_qa.jpg` and tighten boxes if any object includes wall or neighbor bleed.

---

## Stage 3: TENON Compositional 3D Generation (+ Optional PBR Texture)

Choose **Image Mode** (`03b_tenon_img2parts.py`) or **Point-Cloud Mode** (`03_tenon_pc2parts.py`):
```bash
# Option A: Single Image -> 3D Parts (+ optional 2048px UV PBR texture via stock TRELLIS.2-4B)
python3 "$SKILL/scripts/03b_tenon_img2parts.py" --work-dir outputs/real2sim_laptop --force-k 3 --texture

# Option B: Partial Point Cloud -> 3D Parts (add --texture if --rgb-image was supplied in Stage 1)
python3 "$SKILL/scripts/03_tenon_pc2parts.py" --work-dir outputs/real2sim_cabinet
```
Both scripts write the exact same `res512/` layout (`mesh.obj`, `face_labels_kXX.npy`, `parts_kXX/`, optional `textured.glb` & `textured_parts_kXX/`, `best_k.json`, `generation_info.json`, and `preview/k_candidates.jpg`), using TENON's 26-neighbor `512³` voxel-lattice Ward tree (`ward_vox26`), skin-preserving fragment cleanup, crease-preserving dihedral boundary smoothing, and 1D tangential seam fairing.

Useful flags:
- `--objects name1,name2` to run a subset
- `--force-k 5` to export a specific part count alongside auto top-3
- `--keep-skins 6.0` (`0.0` for standard cleanup; `-1` to disable), `--smooth-iters 16`, `--fair-iters 14`, `--decimation 250000`
- `--use-pretrained-ss` (image mode) to use stock `microsoft/TRELLIS.2-4B` sparse structure flow
- `--reuse-active-voxels` / `--skip-existing` to iterate quickly without re-running completed stages

**Visual Gate:** Open `objects/<name>/res512/preview/k_candidates.jpg` alongside `best_rgb_crop.png` and pick the semantically cleanest `K`.

---

## Stage 4: Registration & Deterministic Part-Seam Joint Authoring

1. Register each generated mesh (bounded Sim(3) ICP onto `partial_world.npz` when present, or metric `target_extent_m` placement for single-image objects) and compute exact mesh-snapped hinge/drawer/ray seam candidates (`seam_report.json`):
   ```bash
   python3 "$SKILL/scripts/04_inspect_and_register.py" --work-dir outputs/real2sim_laptop
   ```
   To choose a specific `K` or merge static sub-parts:
   ```bash
   python3 "$SKILL/scripts/04_inspect_and_register.py" --work-dir outputs/real2sim_laptop \
       --object slimline_laptop --k 3 --merge-groups "0+2,1" --overwrite-spec
   ```
2. **Author Joints (`objects/<name>/joint_spec.json`):** Upgrade movable links from `fixed` to `revolute` (doors/lids), `prismatic` (drawers or radial 3D disassembly rays), or `free` (lift-off lids) using `seam_report.json` and [references/joint_authoring_guide.md](references/joint_authoring_guide.md).

---

## Stage 5: Compile CoACD + MuJoCo MJCF + URDF (+ Optional Blender Scene)

```bash
python3 "$SKILL/scripts/05_compile_sim_scene.py" --work-dir outputs/real2sim_laptop
```
Useful flags:
- `--object slimline_laptop --reuse-hulls` for fast (<2 s) joint-spec iterations (auto-invalidates hulls if geometry/scale changes)
- `--skip-blender` to compile MuJoCo MJCF + URDF only (Blender is skipped automatically if not installed)
- `--room-shell-json /path/to/room_walls.json` to add static walls to `scene_room.xml`
- `--base-blend /path/to/aha3d_shell.blend` to insert articulated PBR assets directly into an existing room `.blend`

---

## Stage 6: Multi-Modal QA & Live Physics Verification

```bash
python3 "$SKILL/scripts/06_verify_sim.py" --work-dir outputs/real2sim_laptop
```
Exits `0` only when **every active gate passes**: manifest coverage, registration fit (`<= 3.5 cm` when partial PCD is present), support gap (`<= 2.5 cm`), MuJoCo 1.0 s gravity settling (`drift < 1.5 cm`, `tilt < 5°`), open & close joint tracking (`< 5°` revolute / `< 1.5 cm` prismatic) in both per-asset and unified room XMLs, and world-space BVH + solid-containment audit (`0` unintended overlaps when Blender is available; pass `--skip-bvh` to omit).

Inspect `qa/qa_report.json`, `qa/verify_joints_*.jpg`, `qa/verify_rollout_*.mp4`, and `qa/verify_room_mujoco.jpg`. If any joint opens inward or collides, update `joint_spec.json` → re-run Stage 5 (`--reuse-hulls`) → re-run Stage 6.
