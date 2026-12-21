# TENON: Structured Co-Latents for Compositional 3D Generation

<p align="center">
  <a href="https://weihanluo.ca/tenon/">
    <img src="assets/demo.webp" alt="TENON Demo — The Assembly Book" width="100%"/>
  </a>
</p>

[Weihan Luo](https://weihanluo.ca/), [Xiaoqian Liang](https://yubel426.github.io/), [Sibo Wu](https://sibowu.com/), [Huachen Gao](https://gaohchen.github.io/), [Anpei Chen](https://apchenstu.github.io/)  
*Inception3D Lab, Westlake University*

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://weihanluo.ca/tenon/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.00147-b31b1b.svg)](https://arxiv.org/abs/2612.00147)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoints-weihan1%2Ftenon__checkpoints-yellow)](https://huggingface.co/weihan1/tenon_checkpoints)

Official PyTorch implementation of **TENON** (*Structured Co-Latents for Compositional 3D Generation*).

Given a **single image**, a **3D mesh**, or a **partial point cloud**, TENON predicts a complete 3D shape decomposed into parts at **any requested granularity $K$** in a single forward pass—cutting a cached connectivity-constrained Ward hierarchy in seconds without re-running generation.

---

## ⚙️ Installation

### Requirements
- **OS:** Linux (x86_64) with `gcc` / `g++` (OpenMP) and `git`
- **GPU:** NVIDIA GPU with CUDA 12.4 toolkit (`nvcc` in `PATH`) and $\ge 24\text{ GB}$ VRAM for inference (e.g., RTX 4090 / A100 / H100)

### Fresh Environment Setup

```bash
git clone https://github.com/weihan1/tenon.git
cd tenon

# 1. Create a Python 3.10 environment with PyTorch 2.6 + CUDA 12.4
conda create -n tenon python=3.10 -y
conda activate tenon
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 2. Install Python deps, CUDA extensions (flash-attn, nvdiffrast, nvdiffrec,
#    CuMesh, FlexGEMM, o-voxel), compile local C/C++ helpers, and clone ./aha-3d
bash setup.sh --all
```

#### Optional Add-ons
- **Point-cloud conditioning** (`inference/generate_from_pointcloud.py`):
  ```bash
  bash setup.sh --utonia
  ```
  Checks out `Pointcept/Utonia` at commit `da776a0bd3a48c6df83ac2ae0e27b26141cc7e31` under `./Utonia` and installs `addict` and `spconv-cu124` (`torch-scatter` is not needed; a PyTorch 2.6 shim is built in).
- **SimReady-Warehouse OpenUSD benchmark prep** (only for paper reproduction):
  ```bash
  bash setup.sh --simready
  ```

---

## 💾 Checkpoints

Download the released TENON checkpoints from [`weihan1/tenon_checkpoints`](https://huggingface.co/weihan1/tenon_checkpoints):

```bash
# Download all TENON checkpoints (mesh segmentation + image & point-cloud generation)
hf download weihan1/tenon_checkpoints --local-dir checkpoints

# Or download only mesh segmentation + single-image generation
hf download weihan1/tenon_checkpoints \
    --include "vae_512/*" \
    --include "ss_flow_image_stage2/*" \
    --include "shape_flow_image/*" \
    --local-dir checkpoints
```

Pretrained backbones (`microsoft/TRELLIS.2-4B` and `microsoft/TRELLIS-image-large`) are fetched automatically from Hugging Face on first use. For point-cloud models, `bash setup.sh --utonia` automatically downloads `utonia.pth` from [`Pointcept/utonia`](https://huggingface.co/Pointcept/utonia) into `checkpoints/pretrained/utonia.pth`.

> [!IMPORTANT]
> **Gated Hugging Face Models (Single-Image Generation & Texturing):** `microsoft/TRELLIS.2-4B` loads [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and [`briaai/RMBG-2.0`](https://huggingface.co/briaai/RMBG-2.0) at startup for single-image inference (`inference/generate_from_image.py`, `examples/reproduce_website_laptop.py`) and PBR texturing (`texture_mesh.py`). Accept the license terms on both Hugging Face pages and authenticate first via `hf auth login` (or set `HF_TOKEN`). Mesh segmentation (`inference/segment_mesh.py`) and point-cloud generation (`inference/generate_from_pointcloud.py`) do not require these gated models.

```text
checkpoints/
├── vae_512/                                  # Required for mesh segmentation & all generation
│   ├── config.json                           # (matches configs/vae_512.json)
│   └── ckpts/
│       ├── encoder_ema0.9999_step0100000.pt
│       └── decoder_ema0.9999_step0100000.pt
├── ss_flow_image_stage2/                     # Required for single-image generation
│   ├── config.json                           # (matches configs/ss_flow_image_stage2.json)
│   └── ckpts/
│       └── denoiser_ema0.9999_step0050000.pt
├── shape_flow_image/                         # Required for single-image generation
│   ├── config.json                           # (matches configs/shape_flow_image.json)
│   └── ckpts/
│       └── denoiser_ema0.9999_step0250000.pt
├── ss_flow_pointcloud/                       # Optional: partial point-cloud generation
│   ├── config.json
│   └── ckpts/
│       ├── denoiser_ema0.9999_step0040000.pt
│       └── condition_encoder_ema0.9999_step0040000.pt
├── shape_flow_pointcloud/                    # Optional: partial point-cloud generation
│   ├── config.json
│   └── ckpts/
│       ├── denoiser_ema0.9999_step0040000.pt
│       └── condition_encoder_ema0.9999_step0040000.pt
└── pretrained/                               # Optional: Utonia weights (PC models) & TRELLIS.2 init weights (training)
    └── utonia.pth
```

---

## 🚀 Quick Start: Predicting 3D Parts

All 13 interactive inputs from the [TENON Assembly Book](https://weihanluo.ca/tenon/) are bundled under [`examples/`](examples/) (`examples/image/`, `examples/mesh/`, `examples/point_cloud/`). See [`examples/README.md`](examples/README.md) for the exact command for every example.

### 🖼️ 1. From a Single Image $\to$ Compositional 3D Parts
Generates the 3D geometry and part co-latents once, builds a single voxel Ward hierarchy, and exports `assembled.glb`, `exploded.glb`, and individual `parts/part_###.ply` meshes for every requested $K$:

```bash
python inference/generate_from_image.py \
    --image examples/image/industrial_robot_arm.png \
    --out outputs/industrial_robot_arm \
    --ks 2,4,8,12
```
*(Accepts RGB or RGBA images; opaque RGB inputs are automatically background-removed via BiRefNet. Optional readout flags: `--no-clean` for raw voxel-Ward labels on thin paired shells, or `--min-fragment-faces 300` for sliver-only cleanup on fine multi-piece parts such as keyboard keys.)*

### 🧩 2. From an Existing 3D Mesh (`.glb` / `.obj` / `.ply`) $\to$ Segmented Parts
Segments the mesh's original faces using the co-latent Shape VAE while preserving its original materials and UVs:

```bash
python inference/segment_mesh.py \
    --mesh examples/mesh/crystal_chandelier.glb \
    --out outputs/crystal_chandelier \
    --resolutions 512 \
    --ks 9,18,35 \
    --export-ks 512:35
```
*(Outputs `res512/face_labels_kXX.npy`, cached `res512/ward_children.npy`, and textured `res512/textured_parts_k35/{assembled,exploded}.glb`. Use `--input-frame canonical_zup` [default] for Y-up GLBs, `canonical_zup_from_zdown` for `-Z`-up meshes like `centurion_mech.glb`, or `source` for already Z-up meshes.)*

### ☁️ 3. From a Partial Point Cloud (`.ply` / `.npy` / `.npz`) $\to$ Compositional 3D Parts
Completes the shape and extracts parts from a partial 3D scan in the canonical `[-0.5, 0.5]` object frame (requires `bash setup.sh --utonia` and the point-cloud checkpoints):

```bash
python inference/generate_from_pointcloud.py \
    --point-cloud examples/point_cloud/wraparound_chair.npz \
    --out outputs/wraparound_chair \
    --ks 2,4,8,9
```

### 🔍 Automatic Granularity Selection (In-the-Wild Assets)
Not sure what part count $K$ to request for a custom asset? Pass `--auto-k` to any of the three inference scripts (`generate_from_image.py`, `generate_from_pointcloud.py`, or `segment_mesh.py`):

```bash
python inference/generate_from_image.py \
    --image my_object.png \
    --out outputs/my_object \
    --auto-k
```

Every inference run saves the Ward dendrogram merge costs (`ward_merge_costs.npy`). With `--auto-k`, TENON sweeps $K \in [3, 16]$ on the cached Ward tree, scores each cut by its **Ward merge-cost gap** $\text{cost}(K \to K{-}1) / \text{cost}(K{+}1 \to K)$, rejects cuts that split thin inner/outer remesh skins into nested shells, writes the full per-$K$ table to `best_k.json`, and exports the top-ranked candidates (`--auto-k-top`, default `3`; tune the search range with `--auto-k-min` / `--auto-k-max`). You can also re-run the selector standalone on any existing output directory without re-running inference:

```bash
python inference/select_parts_k.py outputs/my_object --k-min 3 --k-max 16
```

*(Tip: `best_k.json` also saves the full per-$K$ table alongside `face_labels_kXX.npy`—or if you want semantic selection for a specific object, you can even render the candidate cuts and ask your coding agent to pick the cleanest granularity by eye!)*

### 🎨 Optional: PBR Texturing with Pretrained TRELLIS.2
Any generated mesh (`outputs/industrial_robot_arm/mesh.obj`) can be textured directly using the stock TRELLIS.2 texturing pipeline without fine-tuning:

```bash
python texture_mesh.py \
    --mesh outputs/industrial_robot_arm/mesh.obj \
    --image examples/image/industrial_robot_arm.png \
    --out outputs/industrial_robot_arm/textured.glb
```

---

## 📁 Repository Structure

```text
tenon/
├── examples/                        # All 13 Assembly Book inputs (image/, mesh/, point_cloud/) — see examples/README.md
├── inference/                       # Prediction entrypoints (image, mesh, point cloud) & readout/remesh
│   ├── generate_from_image.py       # Single image -> 3D parts
│   ├── segment_mesh.py              # Existing 3D mesh -> segmented parts (materials preserved)
│   ├── generate_from_pointcloud.py  # Partial point cloud -> 3D parts
│   ├── select_parts_k.py            # Auto-select natural part count K from Ward merge costs
│   ├── readout.py                   # Voxel Ward hierarchy, fragment removal, VAE feature readout
│   └── remesh.py                    # Narrow-band dual-contouring remeshing & fast OBJ I/O
├── texture_mesh.py                  # Optional stock TRELLIS.2 PBR texturing
├── train.py                         # Multi-GPU / multi-node training entrypoint
├── configs/                         # Model & training configs (VAE, image flows, point-cloud flows, ablations)
├── trellis2/                        # Core Python package (models, datasets, trainers, pipelines)
├── o-voxel/                         # Flexible dual-grid / O-Voxel C++ & CUDA extension
├── agglo_cluster_custom/            # Fast OpenMP C++ connectivity-constrained Ward clustering
├── data_toolkit/                    # Minimal preprocessing scripts for training datasets
├── reprod/                          # Paper benchmark reproduction (Tables 1–3 & Fig. 7) — see reprod/README.md
├── .agents/skills/real2sim/         # Real2Sim agent skill (single-image & AHA-3D scene -> MuJoCo MJCF, URDF & Cycles)
└── setup.sh                         # Fresh environment installer
```

---

## 🤖 Real2Sim Agent Skill

This repository ships an image-only Agent Skill under [`.agents/skills/real2sim/`](.agents/skills/real2sim/SKILL.md) (symlinked at `.codex/skills/real2sim` for Codex CLI discovery) that connects TENON's single-image compositional 3D part generation to **CoACD + MuJoCo (MJCF) + URDF + Blender/Cycles** physics simulation and verification—supporting both **single-object photos** and **full-scene videos/images** via [`AHA-3D`](https://github.com/KevinXu02/aha-3d) (cloned into `./aha-3d` by `bash setup.sh --all` or `bash setup.sh --aha3d`). See **[`.agents/skills/real2sim/SKILL.md`](.agents/skills/real2sim/SKILL.md)** for end-to-end instructions.

---

## 📊 Reproducing Paper Numbers

All benchmark preparation scripts, canonical splits/camera views, and one-command runners for **Table 1** (part segmentation), **Table 2** (single-image generation on 406 assets), **Table 3** (VAE ablations), and **Figure 7** (cumulative runtime vs. $K$) are isolated under [`reprod/`](reprod/).

See **[`reprod/README.md`](reprod/README.md)** for full reproduction instructions and expected numbers.

---

## 🏋️ Training from Scratch

See [`data_toolkit/README.md`](data_toolkit/README.md) for converting part-annotated meshes into $512^3$ dual grids, per-voxel part labels, encoded co-latents, sparse-structure latents, RGB renders, and partial point clouds.

`train.py` accepts `--data_dir` as a JSON dictionary mapping each dataset name to its directories:
- **VAE (Stage 1):** `{"ds": {"base": "...", "mesh_dump": "...", "dual_grid": "...", "part_labels": "..."}}`
- **Image SS Flow (Stages 2–3):** `{"ds": {"base": "...", "ss_latent": "...", "render_cond": "..."}}`
- **Image Shape Flow (Stage 4):** `{"ds": {"base": "...", "shape_latent": "...", "render_cond": "..."}}`
- **Point-Cloud SS Flow (Stage 5):** `{"ds": {"base": "...", "ss_latent": "...", "partial_pcd": "..."}}`
- **Point-Cloud Shape Flow (Stage 6):** `{"ds": {"base": "...", "shape_latent": "...", "partial_pcd": "..."}}`

```bash
# Stage 1: Co-latent Shape VAE (512^3, 100K steps)
python train.py --config configs/vae_512.json --data_dir "$VAE_DATA_DIR" --output_dir outputs/vae_512 --num_gpus 8

# Stage 2 & 3: Image -> Sparse-Structure Flow (150K + 50K fine-tuning)
python train.py --config configs/ss_flow_image_stage1.json --data_dir "$IMG_SS_DATA_DIR" --output_dir outputs/ss_flow_image_stage1 --num_gpus 8
python train.py --config configs/ss_flow_image_stage2.json --data_dir "$IMG_SS_DATA_DIR" --output_dir outputs/ss_flow_image_stage2 --num_gpus 8

# Stage 4: Image -> Co-Latent Shape Flow (250K steps)
python train.py --config configs/shape_flow_image.json --data_dir "$IMG_SHAPE_DATA_DIR" --output_dir outputs/shape_flow_image --num_gpus 8

# Stage 5 & 6 (optional): Partial Point Cloud -> SS & Shape Flows (40K steps each; requires --utonia)
python train.py --config configs/ss_flow_pointcloud.json --data_dir "$PC_SS_DATA_DIR" --output_dir outputs/ss_flow_pointcloud --num_gpus 8
python train.py --config configs/shape_flow_pointcloud.json --data_dir "$PC_SHAPE_DATA_DIR" --output_dir outputs/shape_flow_pointcloud --num_gpus 8
```

---

## 🙏 Acknowledgements

This codebase builds on [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (Microsoft), uses [Utonia](https://github.com/Pointcept/Utonia) for point-cloud conditioning, and pairs with [AHA-3D](https://github.com/KevinXu02/aha-3d) (Apache-2.0) for scene-level Real2Sim layout and shell reconstruction.

## 📖 Citation

```bibtex
@article{luo2026tenon,
  title   = {TENON: Structured Co-Latents for Compositional 3D Generation},
  author  = {Luo, Weihan and Liang, Xiaoqian and Wu, Sibo and Gao, Huachen and Chen, Anpei},
  journal = {arXiv preprint arXiv:2612.00147},
  year    = {2026}
}
```
