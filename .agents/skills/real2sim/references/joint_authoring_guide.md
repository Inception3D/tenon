# Agentic Part-K Selection & Joint Authoring Guide

**TENON** predicts high-resolution geometry and semantic parts at any granularity `K`, while **joint kinematics** (fixed vs. hinged vs. sliding vs. free vs. 3D disassembly ray, pivot point, axis, range, and mass) are authored into a `joint_spec.json` compiled by `scripts/parts_to_sim.py`.

Never guess 3D joint coordinates by eyeballing an image alone. Always combine **visual semantic judgment** (`preview/k_candidates.jpg` + `best_rgb_crop.png`) with **deterministic seam geometry** (`04_inspect_and_register.py`'s `seam_report.json`).

---

## Step 1: Selecting Part Count `K` (and Merging Static Sub-Parts)
1. Stage 3 (`03b_tenon_img2parts.py` or `03_tenon_pc2parts.py`) automatically runs `inference/select_parts_k.py` over `K = 2..12` (Ward merge-cost gap + nested-shell rejection) and renders `preview/k_candidates.jpg` (top-3 candidate `K`s, assembled + exploded with numbered color badges `0, 1, ..., K-1`).
2. Inspect `preview/k_candidates.jpg` alongside `best_rgb_crop.png`:
   - For **functional articulation** (cabinets, appliances, laptops), choose the smallest `K` where every independently movable door, drawer, or lid is its own clean part.
   - For **3D disassembly / exploded views** (vehicles, characters, chairs, toys, sculptures), choose the `K` that produces the cleanest semantic sub-assemblies.
   - Do **not** pick a `K` that splits a single door in half or creates nested inner/outer shells.
   - If the best `K` splits the static body into multiple pieces (e.g. `part_000` body + `part_003` leg), either keep them welded with `"type": "fixed"` joints or pass `--merge-groups "0+3,1,2"` to `04_inspect_and_register.py`.

## Step 2: Reading `seam_report.json` to Author `joint_spec.json`
For every adjacent pair of parts `(A, B)`, `04_inspect_and_register.py` computes (in the **exact Y-up OBJ mesh frame** expected by `parts_to_sim.py`):
- `contact_points`, `seam_centroid_yup`, `seam_pca_axis_yup`
- `edge_candidates_yup` (all pivots snapped onto real child mesh vertices with `pivot_to_mesh_dist_mm` reported):
  - `left_vertical_edge`, `right_vertical_edge` (vertical cabinet/wardrobe/fridge door hinges)
  - `top_horizontal_edge`, `bottom_horizontal_edge` (oven/drop-down/upward-flip hinges)
  - `seam_pca_hinge` (general arbitrary-angle hinge axis along the contact seam, e.g., laptop screen hinge)
  - `prismatic_outward` (horizontal outward drawer slide vector + pre-computed `example_0p25m_range_mesh_units`)

### Kinematic Pattern Cheat Sheet
| Mechanism | `type` | `pivot` (OBJ Y-up frame) | `axis` (OBJ Y-up frame) | Typical `range` | Notes |
|---|---|---|---|---|---|
| **Cabinet / Fridge Door** | `revolute` | `left_vertical_edge.pivot` or `right_vertical_edge.pivot` | `[0, 1, 0]` or `[0, -1, 0]` (check right-hand rule opens **outward**) | `[0, 95]` deg (or `[-95, 0]`) | Add `"exclude_collisions": [["base", "door"]]` |
| **Drawer** | `prismatic` | `prismatic_outward.pivot` | `prismatic_outward.axis` (`Y = 0`) | `[0.0, metres / spec.scale]` *(note: `parts_to_sim.py` multiplies prismatic range by `spec.scale`)* | Verify positive pull moves **away** from base |
| **Flip-Top Lid / Laptop Screen** | `revolute` | `top_horizontal_edge.pivot` or `seam_pca_hinge.pivot` | `seam_pca_hinge.axis` | `[0, 90]` deg | Check right-hand rule opens **upward/outward** |
| **3D Disassembly / Explosion Ray** | `prismatic` | Child part centroid (`centroid_yup`) | Unit outward ray `(centroid_child - centroid_base)` (optionally nudged `+Y` upward to clear floor!) | `[0.0, stroke_mesh_units]` | Exclude sibling collisions between moving parts so rays separate cleanly |
| **Lift-Off Lid / Loose Prop** | `free` | *(omit)* | *(omit)* | *(omit)* | Do **NOT** add to `exclude_collisions` — it must rest on parent via gravity. Use `"hull_clip"` if a skirt dips inside parent. |
| **Static Sub-Part** | `fixed` | *(omit)* | *(omit)* | *(omit)* | Welded rigidly to parent; zero DoF overhead. |

### Right-Hand Rule Sanity Check (Mandatory)
Never leave a door opening *inward* through the body. After compiling with `05_compile_sim_scene.py`, `06_verify_sim.py` sweeps every non-fixed joint from `range[0]` to `range[1]` in MuJoCo and renders a 4-frame strip (`0% → 33% → 66% → 100%`). If a door swings inward instead of outward, negate `axis` (or flip `range` to `[-95, 0]`) and re-run `05_compile_sim_scene.py --reuse-hulls` (< 2 s).
