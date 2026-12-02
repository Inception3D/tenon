# TENON Data Preparation Toolkit

Minimal preprocessing utilities to convert part-annotated 3D meshes into the format consumed by TENON's training stages (`configs/*.json`).

## Expected Dataset Directory Layout

Each training dataset root (e.g., `datasets/<name>/`) contains:

```text
datasets/<name>/
├── metadata.csv                 # SHA-256 asset index
├── mesh_dumps/<sha>.pickle      # Per-part triangulated mesh dumps ({objects: [{vertices, faces}, ...]})
├── dual_grid_512/<sha>.vxz      # 512^3 flexible dual grids (VAE training)
├── part_labels_new_512/<sha>.npz # Per-voxel exact nearest-triangle part IDs (VAE training)
├── shape_latent_512/<sha>.npz   # 32-ch co-latent features from trained TENON VAE (Shape flow)
├── ss_latents_32/<sha>.npz      # 32^3 sparse-structure latents (SS flow)
├── renders_cond/<sha>/          # Conditioning RGB renders + transforms.json (Image flows)
└── partial_pcd_cond/<sha>/      # Partial depth-projected point clouds (Point-cloud flows)
```

## Preprocessing Steps

1. **Register local GLBs & dump per-part meshes** (using the generic `LocalGLB` adapter):
   ```bash
   python data_toolkit/build_metadata.py LocalGLB --root datasets/<name> --glb_root /path/to/glbs
   python data_toolkit/dump_mesh.py LocalGLB --root datasets/<name>
   python data_toolkit/build_metadata.py LocalGLB --root datasets/<name>
   ```

2. **Flexible dual grids (`512^3`)**:
   ```bash
   python data_toolkit/dual_grid.py LocalGLB --root datasets/<name> --resolution 512
   ```
   (See `o_voxel_minimal.py` for standalone mesh-to-dual-grid conversion utilities.)

3. **Per-voxel part labels (exact nearest-triangle assignment via `cumesh.cuBVH`)**:
   - Batch surface-sampling fallback: `python data_toolkit/assign_part_labels.py --root datasets/<name> --resolution 512`
   - Exact nearest-triangle helper (`assign_parts_exact`): `data_toolkit/assign_part_labels_new.py`

4. **Encode shape co-latents (`shape_latent_512`)** using the trained TENON VAE encoder:
   ```bash
   python data_toolkit/encode_shape_latent.py \
       --root datasets/<name> --resolution 512 \
       --model_root checkpoints --enc_model vae_512 --ckpt ema0.9999_step0100000
   ```
   Compute per-channel normalization statistics (`mean` / `std` for `configs/shape_flow_*.json`):
   ```bash
   python data_toolkit/compute_latent_stats.py --root datasets/<name>/shape_latent_512
   ```

5. **Encode sparse-structure latents (`ss_latents_32`)**:
   ```bash
   python data_toolkit/encode_ss_latent.py \
       --root datasets/<name> --shape_latent_name shape_latent_512 --resolution 32
   ```

6. **Conditioning inputs**:
   - **Multi-view RGB renders** (requires Blender 3.0.1):
     ```bash
     python data_toolkit/render_cond.py LocalGLB --root datasets/<name> --num_cond_views 24
     ```
   - **Partial point clouds** (depth back-projection from rendered views):
     ```bash
     python data_toolkit/build_partial_pcd_cond.py --root datasets/<name>
     ```
