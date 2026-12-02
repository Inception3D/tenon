# 📊 Reproducing TENON Main-Paper Results

This directory contains everything needed to reproduce every TENON result reported in the main paper (**Tables 1, 2, 3, and Figure 7**). Make sure you have completed the base installation and checkpoint setup in the root [`README.md`](../README.md) first.

Run all commands below from the **repository root** (`tenon/`).

---

## 📦 1. Benchmark Dataset Preparation

All main-paper evaluations use two public part-annotated 3D benchmarks:
1. **PhysX-Mobility** (438 decontaminated assets; UID list in `reprod/splits/physx_mobility_438_uids.txt`)
2. **PhysicalAI-SimReady-Warehouse-01** (86 assembly assets; UID list in `reprod/splits/simready_86_uids.txt`)

### Step A: Prepare Evaluation Meshes and Part Ground Truth (Tables 1, 2, 3)

Download the raw datasets from their official sources, then run:

```bash
# 1. PhysX-Mobility (438 assets)
python reprod/prepare_physx_mobility.py \
    --source /path/to/PhysX_mobility \
    --uids-file reprod/splits/physx_mobility_438_uids.txt \
    --output reprod/datasets/PhysX-Mobility \
    --workers 8

# 2. SimReady-Warehouse (86 assembly assets; requires `bash setup.sh --simready`)
python reprod/prepare_simready_warehouse.py \
    --source /path/to/PhysicalAI-SimReady-Warehouse-01 \
    --output reprod/datasets/PhysicalAI-SimReady-Warehouse-01
```

### Step B: Render Single-View Conditioning Images (Table 2 & Figure 7)

Single-image generation evaluates the **406 decontaminated assets** in `reprod/splits/generation_406_ids.txt` (370 PhysX-Mobility + 36 SimReady-Warehouse, all with $K_{\text{GT}} \le 16$). To reproduce the exact 1024×1024 RGBA Cycles conditioning images using the canonical camera views stored in `reprod/splits/` (requires Blender 3.0.1):

```bash
# Install Blender 3.0.1 if not already installed
mkdir -p ~/.cache
wget -q https://download.blender.org/release/Blender3.0/blender-3.0.1-linux-x64.tar.xz -O /tmp/blender-3.0.1.tar.xz
tar -xf /tmp/blender-3.0.1.tar.xz -C ~/.cache
export BLENDER_PATH="$HOME/.cache/blender-3.0.1-linux-x64/blender"

# 1. Stage material-preserving GLBs (verified against GT face count & bounding boxes)
python reprod/stage_rgb_render_sources.py \
    --physx-source /path/to/PhysX_mobility \
    --warehouse-source /path/to/PhysicalAI-SimReady-Warehouse-01 \
    --workers 8

# 2. Render exact single-view RGBA images
python reprod/render_singleview_cond.py \
    --dataset PhysX-Mobility \
    --source-directory rgb_render_sources \
    --output-directory renders_cond_singleview_rgb \
    --view-selection-file reprod/splits/physx_mobility_views.txt \
    --view-radius 2.6 --view-fov-degrees 40 --resolution 1024 \
    --blender "$BLENDER_PATH"

python reprod/render_singleview_cond.py \
    --dataset PhysicalAI-SimReady-Warehouse-01 \
    --source-directory rgb_render_sources \
    --output-directory renders_cond_singleview_rgb \
    --camera-pose-file reprod/splits/simready_camera_poses.txt \
    --resolution 1024 \
    --blender "$BLENDER_PATH"
```

---

## 🧩 2. Table 1: Class-Agnostic 3D Part Segmentation

Evaluates the 100K EMA co-latent VAE (`checkpoints/vae_512`) on original benchmark mesh faces with $k{=}3$ inverse-distance voxel-to-face projection and face-adjacency-constrained Ward clustering ($K \in [2, 19]$ on PhysX-Mobility, $K \in [2, 120]$ on SimReady-Warehouse), reporting category-macro Best-$K$ mIoU and one-to-one Hungarian GT-$K$ mIoU:

```bash
python reprod/run_table1_segmentation.py \
    --run checkpoints/vae_512 \
    --step 100000 \
    --weights ema \
    --gpus 0
```
*(Pass `--gpus 0,1,2,3` to shard across multiple GPUs.)*

**Expected TENON numbers (Table 1):**

| Benchmark | Assets | Best-$K$ mIoU (%) | GT-$K$ Hungarian mIoU (%) |
|---|---:|---:|---:|
| PhysX-Mobility | 438 | **77.17** | **65.48** |
| SimReady-Warehouse | 86 | **67.70** | **52.53** |

---

## 🖼️ 3. Table 2: Single-Image Compositional 3D Generation

Runs the exact 406-asset single-image pipeline (`reprod/splits/generation_406_ids.txt`): sparse-structure flow (12 steps, CFG 7.5, seed 0) $\to$ co-latent shape flow (12 steps, CFG 7.5, seed 0) $\to$ co-latent VAE decode $\to$ $512^3$ narrow-band DC remesh $\to$ 26-neighbor voxel Ward clustering $\to$ $k{=}3$ face vote $\to$ iterative fragment removal $\to$ full-object and Hungarian part-level CD / F1 scoring:

```bash
python reprod/run_table2_generation.py \
    --ss-checkpoint checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt \
    --partflow-run checkpoints/shape_flow_image \
    --partflow-step 250000 \
    --vae-run checkpoints/vae_512 \
    --gpus 0
```
*(Multi-GPU example: `--gpus 0,1,2,3 --workers 16`. Summary is saved to `outputs/table2_generation/table2_summary.json`.)*

**Expected TENON numbers (Table 2, 406 assets):**

| Scope | CD $\downarrow$ | F1@0.1 $\uparrow$ | F1@0.05 $\uparrow$ |
|---|---:|---:|---:|
| Full-Object | **0.0463** | **0.9654** | **0.8850** |
| Part-Level (Hungarian) | **0.2363** | **0.6327** | **0.5150** |

---

## ⏱️ 4. Figure 7: Cumulative Runtime Across Part-Count Requests ($K = 2, 4, \dots, 16$)

Measures GPU-synchronized wall-clock latency on the fixed 20-image split (`reprod/splits/timing_20_ids.json`: 1 warm-up image + 20 timed images, seed 0) over 3 repeats, then aggregates the per-asset median and generates `cumulative_cost.pdf` and `summary.md`:

```bash
for rep in 1 2 3; do
  CUDA_VISIBLE_DEVICES=0 python reprod/timing_sweep/time_ours.py \
      --selection reprod/splits/timing_20_ids.json \
      --ss-checkpoint checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt \
      --partflow-run checkpoints/shape_flow_image \
      --partflow-step 250000 \
      --vae-run checkpoints/vae_512 \
      --ks 2,4,6,8,10,12,14,16 \
      --no-save-outputs \
      --output outputs/fig7_timing/rep${rep}/units/ours.json
done

python reprod/timing_sweep/summarize.py \
    --repeats outputs/fig7_timing/rep1 outputs/fig7_timing/rep2 outputs/fig7_timing/rep3 \
    --output-root outputs/fig7_timing/median_3rep \
    --stat median
```

**Expected TENON numbers (Figure 7, 1× RTX 4090, median across 20 assets):**
- First request ($K{=}2$, includes generation + remesh + single Ward tree build + first cut): **~72 s**
- Each additional requested $K$ (reusing the cached Ward tree): **~3.6 s**
- Cumulative time across all 8 requests ($K = 2, 4, 6, 8, 10, 12, 14, 16$): **~97 s**

---

## 🔬 5. Table 3: Co-Latent VAE Ablations (10K Steps, Raw Weights)

Each ablation trains for 10,000 steps from the same TRELLIS.2-4B VAE initialization and is evaluated at step 10,000 using raw weights (see the root [`README.md`](../README.md#-training-from-scratch) for the `$VAE_DATA_DIR` format):

```bash
# 1. Train the three 10K variants
python train.py --config configs/vae_ablation_frozen.json  --data_dir "$VAE_DATA_DIR" --output_dir outputs/ablation_frozen  --max_steps 10000 --num_gpus 8
python train.py --config configs/vae_ablation_uniform.json --data_dir "$VAE_DATA_DIR" --output_dir outputs/ablation_uniform --max_steps 10000 --num_gpus 8
python train.py --config configs/vae_512.json              --data_dir "$VAE_DATA_DIR" --output_dir outputs/ablation_ours10k --max_steps 10000 --num_gpus 8

# 2. Evaluate each at step 10000 with raw weights
for run in ablation_frozen ablation_uniform ablation_ours10k; do
  python reprod/run_table1_segmentation.py \
      --run outputs/${run} --step 10000 --weights raw --gpus 0 --skip-prepare
done
```

**Expected TENON numbers (Table 3, 10K raw weights):**

| Variant | Config | PhysX Best-$K$ | PhysX GT-$K$ | SimReady Best-$K$ | SimReady GT-$K$ |
|---|---|---:|---:|---:|---:|
| Frozen VAE backbone | `configs/vae_ablation_frozen.json` | 69.83 | 57.40 | 50.15 | 32.66 |
| Uniform part sampling | `configs/vae_ablation_uniform.json` | 74.98 | 63.10 | 60.08 | 44.97 |
| **TENON (Ours, 10K)** | `configs/vae_512.json` | **76.02** | **62.48** | **64.12** | **46.39** |

---

## ✅ 6. CPU Self-Tests

```bash
python reprod/baseline_inference_vae/eval_parts.py self-test
python reprod/tests/test_evaluate_geometry.py
python reprod/tests/test_fast_obj_io.py
python agglo_cluster_custom/test_against_sklearn.py
```
