# Canonical Coordinate Frame Contract (`real2sim`)

Every stage of the TENON `real2sim` skill obeys one strict right-handed coordinate convention so partial point clouds, TENON meshes, articulated joints, Blender rooms, and MuJoCo scenes never silently rotate or mirror.

## 1. Scene / World Frame (`+Z` Up, Metres)
- **Scene frame (`scene_room`):** Right-handed **+Z up**, metric **metres**, room walls aligned to `±X` and `±Y` via a single scalar `room_yaw_deg` (`world_pt = R_z(+room_yaw_deg) @ room_pt`).
- Floor datum sits at `Z_FLOOR` (metres in world/room frame; shifted to `z = 0` inside per-asset MuJoCo `scene.xml`).

## 2. TENON Object Canonical Frame (`+Z` Up, `[-0.5, 0.5]^3`)
- **Input to point-cloud flow models (`partial_norm.npz`):**
  - **Object up = `+Z`**, pure XYZ geometry (`use_rgb = false`, voxel sampled at `grid_size = 0.01`).
  - Normalized to `[-0.5, 0.5]^3` using an **amodal support-constrained bounding box** (`bbox_center`, `bbox_scale = 0.99999 / max_extent`):
    ```
    p_norm = (p_room - bbox_center) * bbox_scale
    ```
  - Always save `transform.json = {"amodal_center": [...], "norm_scale": s, ...}` so the completed mesh maps straight back to metric room space.
- **Internal vs. Exported Mesh Coordinates:**
  - `FlexiDualGridVaeDecoder` outputs vertices in **internal `+Z` up** `[-0.5, 0.5]^3`.
  - Remeshed OBJs (`res512/mesh.obj`, `parts_kXX/part_XXX.obj`) and `Trellis2TexturingPipeline` (`textured.glb`) store vertices in **glTF `+Y` up**:
    ```
    (x, y, z)_Zup  --->  (x, z, -y)_Yup
    (x, y, z)_Yup  --->  (x, -z, y)_Zup     (exact inverse)
    ```
  - Bundled `scripts/parts_to_sim.py` uses `UP["y"] = [[1,0,0],[0,0,-1],[0,1,0]]`, implementing `(x, y, z)_Yup -> (x, -z, y)_Zup`.
  - Therefore:
    - Any mesh stored in `res512/mesh.obj` or `parts_kXX/part_XXX.obj` is **+Y up** (`"up": "y"` in `joint_spec.json`).
    - All joint `pivot` and `axis` vectors written in `joint_spec.json` are in the **part OBJ frame (`+Y` up)** (reported directly by `04_inspect_and_register.py` in BOTH `+Y`-up mesh frame and `+Z`-up sim frame).

## 3. Canonical Front Direction (`-Y` in Z-up / `+Z` in glTF Y-up)
Synthetic training assets predominantly orient object fronts toward **`-Y`** in TENON's internal `+Z`-up frame (which maps to **`+Z_yup`** in exported glTF/OBJ meshes).
- **Why it matters:** Symmetric-footprint furniture (nightstands, desks, cabinets) facing `+Y` in a room may otherwise have drawers/doors generated on `-Y` (`+Z_yup`), facing 180° backward into the wall if not canonicalized.
- **Rule:** When using Stage 2B (`02b_rasterize_proxy_pcds.py`), specify `"front_dir"` per object in `proxy_spec.json` and pass `--canonicalize-front`. Stage 2B rotates the normalized input cloud so `front_dir -> -Y`, records `"init_yaw_deg"` in `transform.json`, and Stage 4 (`04_inspect_and_register.py`) centers its bounded Sim(3) yaw search around `init_yaw_deg ± 20°`.

## 4. Partial-to-Full Registration Rule
Because a real partial scan may miss the back or bottom of an object:
1. Before running Stage 3, extend the partial bbox down to the known support plane (`Z_FLOOR` / `Z_TABLE`) and, if backed against a wall, back to the wall plane (amodal bbox).
2. After running Stage 3, run `04_inspect_and_register.py` to refine `(scale, translation, bounded yaw)` via **partial-to-full constrained ICP (`+Z` up locked)** against the raw metric partial point cloud, then snap `min_z` cleanly to the support plane (`+2 mm` clearance). For single-image standalone objects (`--mode object-image`), Stage 4 scales to `target_extent_m` and seats `min_z` at `support_z + 2 mm`.
