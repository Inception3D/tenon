# Multi-Modal QA & Fresh-Eyes Verification Checklist (`real2sim`)

Every reconstructed object or multi-object scene must pass **three independent verification gates** before finishing. Whenever possible, hand the diagnostic images and `qa/qa_report.json` to a **fresh-eyes read-only reviewer** to catch kinematic or visual mistakes without builder bias.

## Gate 1: Manifest, Support & Collision Hygiene (Hard Gate)
- **Manifest & Support Clearance (`05_verify_sim.py`):**
  - Every requested object has compiled `sim/scene.xml` and `registration.json`, with `|signed_support_gap_cm| <= 2.5 cm` (resting `+1..3 mm` above support datum, no floating `> 5 mm` or sinking into floor).
  - Every object marked `articulated: true` has `>= 1` non-fixed MuJoCo actuator.
- **World-Space BVH Collision Audit (`05_verify_sim.py`, when Blender is available):**
  - **0 unintended overlaps** (`>= 1` overlapping face pair or solid containment in true world coordinates across 0%, 5%, 25%, 50%, 75%, and 100% joint travel).

## Gate 2: Visual Part Quality & Appearance
- Verify part boundaries in `res512/preview/k_candidates.jpg` match real semantic components in `best_rgb_crop.png` (no split doors or nested inner/outer shells).
- When PBR texturing (`--texture`) is enabled, verify `textured.glb` and per-link textured GLBs preserve alignment with zero stretch or UV seams cutting across moving doors.

## Gate 3: Live MuJoCo Physics & Articulation Rollout (Hard Gate)
- **Gravity Settling Test (`05_verify_sim.py` — 1.0 s / 500-step rollout, `timestep = 0.002`):**
  - Welded static bases stay rigid; free bodies / loose lids / props settle within `< 1.5 cm` max drift and `< 5°` tilt (zero explosions, zero tipping, zero NaN velocities).
- **Articulation / Disassembly Joint Sweep (`05_verify_sim.py`):**
  - Actuate every `revolute` and `prismatic` joint smoothly across `[lo, hi]` and back to rest while checking tracking error (`|q_cmd - q_actual|`), both individually and simultaneously in `scene_room.xml` (`0` penetrations > 5 mm).
  - Visually inspect the 4-frame joint-sweep strip (`qa/verify_joints_<obj>.jpg`) and rollout video (`qa/verify_rollout_<obj>.mp4`):
    - Hinged doors/lids swing **outward** cleanly without colliding into adjacent doors, walls, or frames (`tracking_err < 5°`).
    - Prismatic drawers and 3D disassembly rays slide smoothly without floor friction or neighbor jams (`tracking_err < 1.5 cm`).
    - If a joint jams or swings inward: update `axis` / `pivot` / `exclude_collisions` in `joint_spec.json`, re-run `04_compile_sim.py --reuse-hulls` (< 2 s), and re-run `05_verify_sim.py`.
