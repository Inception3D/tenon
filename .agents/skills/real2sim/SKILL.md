---
name: real2sim
description: >-
  Image-only Real2Sim agent skill for TENON (Structured Co-Latents for Compositional 3D Generation).
  Turns single object photos OR full-scene videos/images (via AHA-3D layout/shell reconstruction) into
  articulated or disassemblable, collision-free MuJoCo (MJCF), URDF, and Blender/Cycles simulation
  scenes with automated physics-in-the-loop QA.
---

# TENON Image-to-Sim (`real2sim`) Skill

Turn **single-object photos** or **full-scene videos/images** into **metric, collision-free, articulated or disassemblable simulation scenes** (MuJoCo `scene.xml` / `scene_room.xml`, per-asset `.urdf`, Blender `scene_real2sim.blend`, and animated Cycles GPU `walkthrough.mp4`).

- **Single-Image Compositional Core:** Runs TENON's released image checkpoints (`checkpoints/ss_flow_image_stage2` + `checkpoints/shape_flow_image` + `checkpoints/vae_512`) to predict complete `512³` geometry and semantic parts at any granularity `K` in one forward pass, plus optional `2048px` UV PBR texturing via stock `microsoft/TRELLIS.2-4B`.
- **Out-of-the-Box Scene-Level Real2Sim (via `AHA-3D`):** `bash setup.sh --all` (or `--aha3d`) clones [`KevinXu02/aha-3d`](https://github.com/KevinXu02/aha-3d) into `./aha-3d` to reconstruct room layouts, walls, lighting, and calibrated cameras from a video or single scene photo; `01b_ingest_aha3d.py` bridges any `aha-3d` run directly into TENON's image-to-3D-parts pipeline (no point-cloud models required).
- **Articulation & 3D Disassembly:** Authors deterministic mesh-snapped revolute hinges, prismatic drawers, loose free lids, or radial 3D disassembly rays (`joint_spec.json`), compiled via CoACD + `parts_to_sim.py` into MuJoCo MJCF and URDF.
- **Physics-in-the-Loop QA & Rendering:** Verifies every asset and room via live MuJoCo 1.0 s gravity settling, open/close joint actuation tracking, Blender world-space BVH + closed-solid containment audits, and optional Cycles GPU animated walkthroughs.

Reference docs (inside `.agents/skills/real2sim/`):
- [references/canonical_frame.md](references/canonical_frame.md) — `+Z`-up sim/room frame vs glTF `+Y`-up OBJ coordinate contract
- [references/joint_authoring_guide.md](references/joint_authoring_guide.md) — selecting `K` and authoring hinged/sliding/free/explosion joints from `seam_report.json`
- [references/qa_checklist.md](references/qa_checklist.md) — pass thresholds and fresh-eyes verification protocol

All commands below assume working directory = `tenon` repository root (`SKILL=.agents/skills/real2sim`).

---

## Setup & Configuration

1. **TENON environment, `./aha-3d`, & checkpoints:** Follow the root [README.md](../../../README.md) to run `bash setup.sh --all` (which also clones `./aha-3d`), authenticate with Hugging Face (`hf auth login`, accepting `facebook/dinov3-vitl16-pretrain-lvd1689m` and `briaai/RMBG-2.0`), and download TENON's image checkpoints:
   ```bash
   hf download weihan1/tenon_checkpoints \
       --include "vae_512/*" \
       --include "ss_flow_image_stage2/*" \
       --include "shape_flow_image/*" \
       --local-dir checkpoints
   ```
2. **Simulation dependencies:** Install `mujoco`, `coacd`, `rtree`, `trimesh`, `scipy`, `pillow`, and `ffmpeg` (plus Blender for scene-level `01b`, BVH audits, and Cycles walkthroughs).
3. **Optional local overrides:** By default, scripts auto-resolve relative paths from `runtime_config.example.json` using the current Python interpreter. If you use separate `tenon` and `sim` Python environments or a custom Blender binary, copy `runtime_config.example.json` to `runtime_config.json` (gitignored) and fill in your paths:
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

## Stage 1: Ingest Single Image(s) OR Full Scene (`AHA-3D`)

Choose **Track A** (single/multi-object photos) or **Track B** (full-scene video or photo via `./aha-3d`):

### Track A — Single Object Image (or Multi-Object JSON)
```bash
python3 "$SKILL/scripts/01_ingest_image.py" \
    --input examples/image/slimline_laptop.png \
    --name slimline_laptop \
    --target-extent-m 0.35 \
    --work-dir outputs/real2sim_laptop
```
*(Pass `--objects-json scene_objects.json` to ingest multiple positioned object photos in one workspace.)*

### Track B — Full-Scene Video or Scene Image (via `./aha-3d`)
1. Run `AHA-3D` (following `./aha-3d/README.md`: e.g., `aha3d prep --video <video.mp4> --out <prep_dir>` and `aha3d run --config <run.json> --stage minimum`) on your room video or scene photo to produce `./aha-3d/runs/<scene>/`.
2. Inspect the reconstructed object roots inside the `aha-3d` scene:
   ```bash
   python3 "$SKILL/scripts/01b_ingest_aha3d.py" \
       --aha3d-run aha-3d/runs/my_scene --list-roots
   ```
3. Bridge target objects into a TENON Real2Sim workspace (preserves `aha3d_shell.blend`, extracts `room_walls.json`, selects cleanest real-photo or studio RGBA crops, and writes `objects_crop_qa.jpg` + metric `proxy_surface.npz` for Stage 3 alignment):
   ```bash
   python3 "$SKILL/scripts/01b_ingest_aha3d.py" \
       --aha3d-run aha-3d/runs/my_scene \
       --work-dir outputs/real2sim_my_scene \
       --auto-targets            # or --all-foreground / --targets-json targets.json
   ```
   Use `--crop-source studio` (default: clean isolated transparent-RGBA render of each AHA-3D object, avoiding surrounding room clutter/occlusion), `photo` (raw calibrated video/image frame crop), or `auto`. Inspect `<work_dir>/objects_crop_qa.jpg` before Stage 2.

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

## Stage 3: Metric Placement / Scene Alignment & Part-Seam Joint Authoring

1. Place each object (scales to `target_extent_m` in `object-image` mode, or runs 360°-yaw symmetric-Chamfer Sim(3) alignment onto `proxy_surface.npz` + writes `fit_overlay.png` in `aha3d-scene` mode) and compute mesh-snapped hinge/drawer/ray seam candidates (`seam_report.json`):
   ```bash
   python3 "$SKILL/scripts/03_inspect_and_seams.py" --work-dir outputs/real2sim_laptop
   ```
   Useful overrides:
   ```bash
   python3 "$SKILL/scripts/03_inspect_and_seams.py" --work-dir outputs/real2sim_laptop \
       --object slimline_laptop --k 3 --merge-groups "0+2,1" --overwrite-spec
   # In aha3d-scene mode, pass `--yaw-deg 180` if a symmetric object needs a manual yaw prior.
   ```
2. **Author Joints (`objects/<name>/joint_spec.json`):** Upgrade movable links from `fixed` to `revolute` (doors/lids), `prismatic` (drawers or radial 3D disassembly rays), or `free` (lift-off lids) using `seam_report.json` and [references/joint_authoring_guide.md](references/joint_authoring_guide.md).

---

## Stage 4: Compile CoACD + MuJoCo MJCF + URDF (+ Blender Scene)

```bash
python3 "$SKILL/scripts/04_compile_sim.py" --work-dir outputs/real2sim_laptop
```
*(For `aha3d-scene` workspaces, Stage 4 automatically picks up `aha3d_shell.blend` and `room_walls.json` via `_compile_state.json`, placing all articulated PBR TENON assets directly inside the reconstructed room!)*

Useful flags:
- `--object <name> --reuse-hulls` for fast (<2 s) joint-spec iterations (auto-invalidates hulls if geometry/scale changes)
- `--skip-blender` to compile MuJoCo MJCF + URDF only (Blender is skipped automatically if not installed)
- `--room-shell-json /path/to/room_walls.json` / `--base-blend /path/to/room.blend` to attach custom static walls or a base `.blend` scene

---

## Stage 5: Multi-Modal QA & Live Physics Verification

```bash
python3 "$SKILL/scripts/05_verify_sim.py" --work-dir outputs/real2sim_laptop
```
Exits `0` only when **every active gate passes**: manifest coverage, support gap (`<= 2.5 cm`), floor clearance (`>= -0.5 cm`), live proxy alignment fit (`<= 5.0 cm` in `aha3d-scene` mode), MuJoCo 1.0 s (500-step) gravity settling (`drift < 1.5 cm`, `tilt < 5°`), open & close joint tracking (`< 5°` revolute / `< 1.5 cm` prismatic) in both per-asset and unified room XMLs (individual + simultaneous), and world-space BVH + solid-containment audit (`0` unintended overlaps when Blender is available; pass `--skip-bvh` to omit).

Inspect `qa/qa_report.json`, `qa/verify_joints_*.jpg`, `qa/verify_rollout_*.mp4`, and `qa/verify_room_mujoco.jpg`. If any joint opens inward or collides, update `joint_spec.json` → re-run Stage 4 (`--reuse-hulls`) → re-run Stage 5.

---

## Stage 6 (Optional): Render Animated Cycles GPU Walkthrough

```bash
python3 "$SKILL/scripts/06_render_walkthrough.py" --work-dir outputs/real2sim_my_scene
```
Animates every articulated / disassembly `Pivot_*` empty (`0% → 100% → 0%`) and renders `<work_dir>/walkthrough.mp4` in Cycles GPU — automatically replaying AHA-3D's calibrated camera trajectory when present, or orbiting smoothly around single-object / single-frame scenes (`--orbit` / `--static-camera`, `--frames`, `--width`, `--height`, `--samples`).
