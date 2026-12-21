# Canonical Coordinate Frame Contract (`real2sim`)

Every stage of the TENON `real2sim` skill obeys one strict right-handed coordinate convention so generated meshes, AHA-3D room shells, authored joints, MuJoCo scenes, URDFs, and Blender scenes never silently rotate or mirror.

## 1. World / Simulation Frame (`+Z` Up, Metres)
- **Simulation frame (`scene_room.xml`, `sim/scene.xml`, `scene_real2sim.blend`, `aha3d_shell.blend`):** Right-handed **+Z up**, metric **metres**.
- Support plane sits at `support_z` (default `0.0` m for standalone images, or the AHA-3D floor/table datum in `aha3d-scene` mode); `03_inspect_and_seams.py` seats every object's `min_z` cleanly at `support_z + 2 mm` so it settles cleanly under gravity without initial floor penetration.

## 2. Internal (`+Z` Up) vs. Exported OBJ / glTF (`+Y` Up) Coordinates
- `FlexiDualGridVaeDecoder` outputs vertices in **internal `+Z` up** `[-0.5, 0.5]^3`.
- Remeshed OBJs (`res512/mesh.obj`, `parts_kXX/part_XXX.obj`) and `Trellis2TexturingPipeline` (`textured.glb`) store vertices in **glTF `+Y` up**:
  ```
  (x, y, z)_Zup  --->  (x, z, -y)_Yup
  (x, y, z)_Yup  --->  (x, -z, y)_Zup     (exact inverse)
  ```
- Bundled `scripts/parts_to_sim.py` uses `UP["y"] = [[1,0,0],[0,0,-1],[0,1,0]]`, implementing `(x, y, z)_Yup -> (x, -z, y)_Zup`.
- Therefore:
  - Any mesh stored in `res512/mesh.obj` or `parts_kXX/part_XXX.obj` is **`+Y` up** (`"up": "y"` in `joint_spec.json`).
  - All joint `pivot` and `axis` vectors written in `joint_spec.json` are in the **part OBJ frame (`+Y` up)**, matching the exact frame reported by `03_inspect_and_seams.py` in `seam_report.json`.

## 3. Metric Scaling, Scene Alignment & Rigid Attachment
- **Standalone image (`object-image`):** `03_inspect_and_seams.py` scales the `+Z`-up mesh uniformly so its largest bounding-box dimension equals `target_extent_m`, rotates by `yaw_deg` around `+Z`, centers XY at `pos_xy`, and seats `min_z = support_z + 0.002`.
- **Full scene (`aha3d-scene`):** `01b_ingest_aha3d.py` samples uniform metric surface points (`proxy_surface.npz`) from each replaced AHA-3D object root. Because single-image 3D generation outputs an arbitrary canonical yaw, `03_inspect_and_seams.py` runs a 360° coarse yaw search + symmetric-Chamfer Sim(3) refinement (`+Z` up locked) against `proxy_surface.npz` and snaps `min_z` to `support_z + 0.002`.
- `04_compile_sim.py` attaches each compiled MuJoCo asset (`p_sim = p_zup * s + t_compile`) into `scene_room.xml` and `scene_real2sim.blend` at `attach_room = translation_room - R_yaw @ t_compile` with yaw `yaw_deg`, guaranteeing exact `0.0 mm` agreement between per-asset and full-room scenes.
