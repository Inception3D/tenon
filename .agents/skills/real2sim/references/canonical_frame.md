# Canonical Coordinate Frame Contract (`real2sim`)

Every stage of the TENON `real2sim` skill obeys one strict right-handed coordinate convention so generated meshes, authored joints, MuJoCo scenes, URDFs, and optional Blender scenes never silently rotate or mirror.

## 1. World / Simulation Frame (`+Z` Up, Metres)
- **Simulation frame (`scene_room.xml`, `sim/scene.xml`, `scene_real2sim.blend`):** Right-handed **+Z up**, metric **metres**.
- Support plane sits at `support_z` (default `0.0` m); `03_inspect_and_seams.py` seats every object's `min_z` cleanly at `support_z + 2 mm` so it settles cleanly under gravity without initial floor penetration.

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

## 3. Metric Scaling & Rigid Attachment
- `03_inspect_and_seams.py` scales the `+Z`-up mesh uniformly so its largest bounding-box dimension equals `target_extent_m`, rotates by `yaw_deg` around `+Z`, centers XY at `pos_xy`, and sets `min_z = support_z + 0.002`.
- `04_compile_sim.py` attaches each compiled MuJoCo asset (`p_sim = p_zup * s + t_compile`) into `scene_room.xml` and `scene_real2sim.blend` at `attach_room = translation_room - R_yaw @ t_compile` with yaw `yaw_deg`, guaranteeing exact `0.0 mm` agreement between per-asset and multi-object scenes.
