# Multi-Modal QA & Fresh-Eyes Verification Checklist (`real2sim`)

Every reconstructed object or full scene must pass **three independent verification gates** before finishing. Whenever possible, hand the diagnostic images and `qa/qa_report.json` to a **fresh-eyes read-only reviewer** to catch alignment or kinematic mistakes without builder bias.

## Gate 1: Geometric & Collision Hygiene (Hard Gate)
- **Partial-to-Full Fit (`04_inspect_and_register.py`, when partial PCD is present):**
  - Median point-to-triangle distance from clean partial PCD to registered completed mesh must pass the hard gate (`--max-fit-cm`, default **<= 3.5 cm**; target **<= 2.5 cm** for furniture or **<= 1.0 cm** for tabletop objects).
  - Verify `fit_overlay.png` shows red partial points hugging the cyan generated mesh (not shifted, mirrored, or rotated 180°).
- **World-Space BVH Collision Audit (`06_verify_sim.py`, when Blender is available):**
  - **0 unintended cross-collection overlaps** (`>= 1` overlapping face pair or solid containment in true world coordinates).
  - Every floor-standing or tabletop object rests cleanly within `+1..3 mm` above its support datum (no floating `> 5 mm`, no sinking into floor/table).

## Gate 2: Visual Alignment & Appearance
- Verify part boundaries in `res512/preview/k_candidates.jpg` match real semantic components (no split doors or nested inner/outer shells).
- When PBR texturing (`--texture`) is enabled, verify `textured.glb` and per-link textured GLBs preserve alignment with zero stretch or UV seams cutting across moving doors.

## Gate 3: Live MuJoCo Physics & Articulation Rollout (Hard Gate)
- **Gravity Settling Test (`06_verify_sim.py` — 1.0 s rollout, `timestep = 0.002`):**
  - Welded static bases stay rigid; free bodies / loose lids / props settle within `< 1.5 cm` max drift and `< 5°` tilt (zero explosions, zero tipping, zero NaN velocities).
- **Articulation / Disassembly Joint Sweep (`06_verify_sim.py`):**
  - Actuate every `revolute` and `prismatic` joint smoothly across `[lo, hi]` and back to rest while checking tracking error (`|q_cmd - q_actual|`).
  - Visually inspect the 4-frame joint-sweep strip (`qa/verify_joints_<obj>.jpg`) and rollout video (`qa/verify_rollout_<obj>.mp4`):
    - Hinged doors/lids swing **outward** cleanly without colliding into adjacent doors, walls, or frames (`tracking_err < 5°`).
    - Prismatic drawers and 3D disassembly rays slide smoothly without floor friction or neighbor jams (`tracking_err < 1.5 cm`).
    - If a joint jams or swings inward: update `axis` / `pivot` / `exclude_collisions` in `joint_spec.json`, re-run `05_compile_sim_scene.py --reuse-hulls` (< 2 s), and re-run `06_verify_sim.py`.
