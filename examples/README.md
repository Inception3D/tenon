# 📦 TENON Assembly Book Examples

All 13 interactive examples from the [TENON Assembly Book](https://weihanluo.ca/tenon/), organized by input modality:

- [`image/`](image/) — 4 single-image compositional generation examples
- [`mesh/`](mesh/) — 5 co-latent VAE mesh segmentation examples
- [`point_cloud/`](point_cloud/) — 4 partial point-cloud compositional generation examples

All commands below assume the released checkpoints from [`weihan1/tenon_checkpoints`](https://huggingface.co/weihan1/tenon_checkpoints) have been downloaded into `checkpoints/` (see the root [README](../README.md)).

---

## 🖼️ Single-Image Generation (`examples/image/`)

```bash
# 1. Industrial Robot Arm (K = 2, 4, 8, 12)
python inference/generate_from_image.py \
    --image examples/image/industrial_robot_arm.png \
    --out outputs/industrial_robot_arm \
    --ks 2,4,8,12

# 2. Slimline Laptop — standard global cuts (K = 2, 3, 8)
python inference/generate_from_image.py \
    --image examples/image/slimline_laptop.png \
    --out outputs/slimline_laptop \
    --ks 2,3,8 \
    --min-fragment-faces 300

# 2b. Slimline Laptop — website individual-keycap reproduction (K = 2, 3, 8 + fine keys)
python examples/reproduce_website_laptop.py \
    --out outputs/slimline_laptop_website

# 3. Vintage Race Car (K = 5, 7, 12)
python inference/generate_from_image.py \
    --image examples/image/vintage_racecar.jpg \
    --out outputs/vintage_racecar \
    --ks 5,7,12

# 4. Vintage Camera (K = 2, 3, 16; --no-clean retains paired inner/outer shell skins)
python inference/generate_from_image.py \
    --image examples/image/vintage_camera.png \
    --out outputs/vintage_camera \
    --ks 2,3,16 \
    --no-clean
```

*(Note: `examples/reproduce_website_laptop.py` isolates the website-only fine-keyboard post-processing—mixed-depth `K=2`/`K=150` readout, overlapping keycap-skin regrouping, and bounded per-key fairing—while keeping `inference/generate_from_image.py` completely general; pass `--texture` to also run stock TRELLIS.2 PBR texturing. Any generated `mesh.obj` can also be textured with `python texture_mesh.py --mesh outputs/<name>/mesh.obj --image examples/image/<file> --out outputs/<name>/textured.glb`.)*

---

## 🧩 3D Mesh Segmentation (`examples/mesh/`)

The TENON co-latent VAE was trained in canonical **Z-up** coordinates, while exported meshes and labels are always saved in the original source mesh frame with original materials and UVs preserved. Pass `--input-frame` to match the input mesh's vertical axis:
- `canonical_zup` *(default)*: standard Y-up `.glb`/`.gltf` meshes
- `canonical_zup_from_zdown`: artist meshes whose vertical axis is `-Z`
- `source`: no rotation (already canonical Z-up, or matching the `PartObjaverse-Tiny` benchmark protocol)

```bash
# 5. Centurion Mech (-Z-up source mesh; K = 6, 11, 20)
python inference/segment_mesh.py \
    --mesh examples/mesh/centurion_mech.glb \
    --out outputs/centurion_mech \
    --input-frame canonical_zup_from_zdown \
    --ks 6,11,20 \
    --export-ks 512:11

# 6. Crystal Chandelier (Y-up GLB; K = 9, 18, 35)
python inference/segment_mesh.py \
    --mesh examples/mesh/crystal_chandelier.glb \
    --out outputs/crystal_chandelier \
    --input-frame canonical_zup \
    --ks 9,18,35 \
    --export-ks 512:35

# 7. Rocket Engine (Y-up GLB; K = 6, 8, 12, 24)
python inference/segment_mesh.py \
    --mesh examples/mesh/rocket_engine.glb \
    --out outputs/rocket_engine \
    --input-frame canonical_zup \
    --ks 6,8,12,24 \
    --export-ks 512:12

# 8. Vintage Tractor (PartObjaverse-Tiny benchmark frame; K = 2, 9, 15, 18)
python inference/segment_mesh.py \
    --mesh examples/mesh/vintage_tractor.glb \
    --out outputs/vintage_tractor \
    --input-frame source \
    --ks 2,9,15,18 \
    --export-ks 512:18

# 9. Tow Truck (PartObjaverse-Tiny benchmark frame; K = 2, 6, 12, 20)
python inference/segment_mesh.py \
    --mesh examples/mesh/tow_truck.glb \
    --out outputs/tow_truck \
    --input-frame source \
    --ks 2,6,12,20 \
    --export-ks 512:20
```

---

## ☁️ Partial Point-Cloud Generation (`examples/point_cloud/`)

Requires `bash setup.sh --utonia` and the point-cloud checkpoints (`ss_flow_pointcloud` + `shape_flow_pointcloud`).

```bash
# 10. Wraparound Chair (K = 2, 4, 8, 9)
python inference/generate_from_pointcloud.py \
    --point-cloud examples/point_cloud/wraparound_chair.npz \
    --out outputs/wraparound_chair \
    --ks 2,4,8,9

# 11. Workshop Cabinet (K = 2, 3, 5; --no-clean keeps both thin shelf skins together)
python inference/generate_from_pointcloud.py \
    --point-cloud examples/point_cloud/workshop_cabinet.npz \
    --out outputs/workshop_cabinet \
    --ks 2,3,5 \
    --no-clean

# 12. B-29 Aircraft (K = 3, 5, 9)
python inference/generate_from_pointcloud.py \
    --point-cloud examples/point_cloud/b29_aircraft.npz \
    --out outputs/b29_aircraft \
    --ks 3,5,9

# 13. Stacked Pallets (K = 2, 3, 4)
python inference/generate_from_pointcloud.py \
    --point-cloud examples/point_cloud/stacked_pallets.npz \
    --out outputs/stacked_pallets \
    --ks 2,3,4
```

---

## 📜 Asset Credits

- **`crystal_chandelier.glb`**: *701081 Fiocco Osgona chandelier* by LIGHTSTAR GROUP ([Sketchfab](https://sketchfab.com/3d-models/701081-fiocco-osgona-chandelier-ddc1116838e34bb2b595de79ffcfc12a)), licensed under [CC Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
- **`rocket_engine.glb`**: *Rocket engine* by Savinien B. ([Sketchfab](https://sketchfab.com/3d-models/rocket-engine-bd651759844241ec9448c96aa44b4bfb)), licensed under [CC Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
- **`centurion_mech.glb`**: *Centurion Heavy Assault Mech* by Lagst ([Sketchfab](https://sketchfab.com/3d-models/centurion-heavy-assault-mech-f5536df4400d408096973799d200f797)), Sketchfab Free Standard license (evaluation/demo use only; not used for training).
- **`vintage_tractor.glb`**, **`tow_truck.glb`**: from `PartObjaverse-Tiny`.
- **`slimline_laptop.png`**, **`workshop_cabinet.npz`**: from `PhysX-Mobility`.
- **`stacked_pallets.npz`**: from `PhysicalAI-SimReady-Warehouse`.
