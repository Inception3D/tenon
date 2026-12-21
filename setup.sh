#!/usr/bin/env bash
set -euo pipefail

# TENON environment installer (tested on Linux, Python 3.10, PyTorch 2.6.0 + CUDA 12.4)
# Activate your Python 3.10 + PyTorch 2.6/CUDA 12.4 environment first, then run:
#   bash setup.sh --all
# Optional add-ons:
#   bash setup.sh --utonia     # Point-cloud conditioning (Sec. 4.4 / Fig. 6)
#   bash setup.sh --simready   # OpenUSD support for SimReady-Warehouse benchmark prep

HELP=false
BASIC=false
FLASHATTN=false
NVDIFFRAST=false
NVDIFFREC=false
CUMESH=false
FLEXGEMM=false
OVOXEL=false
UTONIA=false
SIMREADY=false
AHA3D=false
COMPILE_CPP=false

if [ "$#" -eq 0 ]; then
    HELP=true
fi

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help) HELP=true ;;
        --all)
            BASIC=true
            FLASHATTN=true
            NVDIFFRAST=true
            NVDIFFREC=true
            CUMESH=true
            FLEXGEMM=true
            OVOXEL=true
            COMPILE_CPP=true
            AHA3D=true
            ;;
        --basic) BASIC=true ;;
        --flash-attn) FLASHATTN=true ;;
        --nvdiffrast) NVDIFFRAST=true ;;
        --nvdiffrec) NVDIFFREC=true ;;
        --cumesh) CUMESH=true ;;
        --flexgemm) FLEXGEMM=true ;;
        --o-voxel) OVOXEL=true ;;
        --utonia) UTONIA=true ;;
        --simready) SIMREADY=true ;;
        --aha3d) AHA3D=true ;;
        --compile-cpp) COMPILE_CPP=true ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            HELP=true
            ;;
    esac
    shift
done

if [ "$HELP" = true ]; then
    cat <<'EOF'
Usage: bash setup.sh [OPTIONS]

Run this inside an activated Python 3.10 + PyTorch 2.6.0 (CUDA 12.4) environment:
  conda create -n tenon python=3.10 -y
  conda activate tenon
  pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  bash setup.sh --all

Options:
  -h, --help       Show this help message
  --all            Install all core dependencies (--basic, --flash-attn, --nvdiffrast,
                   --nvdiffrec, --cumesh, --flexgemm, --o-voxel, --compile-cpp, --aha3d)
  --basic          Install Python packages (scipy, scikit-learn, trimesh, transformers, utils3d, ...)
  --flash-attn     Install flash-attn==2.7.3
  --nvdiffrast     Build and install nvdiffrast (v0.4.0)
  --nvdiffrec      Build and install nvdiffrec (renderutils branch)
  --cumesh         Build and install CuMesh
  --flexgemm       Build and install FlexGEMM
  --o-voxel        Build and install local ./o-voxel extension
  --utonia         Clone Pointcept/Utonia (pinned commit) + install addict & spconv-cu124
                   (required only for point-cloud-conditioned generation)
  --simready       Install usd-core (required only to prepare SimReady-Warehouse from raw USD)
  --aha3d          Clone KevinXu02/aha-3d (pinned commit) under ./aha-3d for scene-level Real2Sim
  --compile-cpp    Pre-compile agglo_cluster_custom (OpenMP C++ Ward) & inference/fast_obj_io (C)
EOF
    exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXT_DIR="${TMPDIR:-/tmp}/tenon_extensions"
mkdir -p "$EXT_DIR"

require_torch_cuda() {
    python -c "import torch; assert torch.version.cuda is not None, 'CUDA-enabled PyTorch is required'"
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "Warning: 'nvcc' not found in PATH. Set CUDA_HOME=/usr/local/cuda-12.4 and add \$CUDA_HOME/bin to PATH if CUDA extension builds fail." >&2
    fi
}

if [ "$BASIC" = true ]; then
    echo "=== [1/8] Installing core Python dependencies ==="
    pip install --upgrade pip wheel setuptools
    pip install \
        numpy scipy scikit-learn threadpoolctl \
        einops easydict tqdm pandas matplotlib requests \
        trimesh plyfile zstandard \
        pillow imageio imageio-ffmpeg opencv-python-headless \
        transformers timm kornia lpips safetensors huggingface_hub \
        ninja tensorboard
    pip install "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
fi

if [ "$FLASHATTN" = true ]; then
    echo "=== [2/8] Installing flash-attn==2.7.3 ==="
    require_torch_cuda
    pip install flash-attn==2.7.3 --no-build-isolation
fi

if [ "$NVDIFFRAST" = true ]; then
    echo "=== [3/8] Installing nvdiffrast (v0.4.0) ==="
    require_torch_cuda
    rm -rf "$EXT_DIR/nvdiffrast"
    git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$EXT_DIR/nvdiffrast"
    pip install "$EXT_DIR/nvdiffrast" --no-build-isolation
fi

if [ "$NVDIFFREC" = true ]; then
    echo "=== [4/8] Installing nvdiffrec (renderutils) ==="
    require_torch_cuda
    rm -rf "$EXT_DIR/nvdiffrec"
    git clone --depth 1 -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git "$EXT_DIR/nvdiffrec"
    pip install "$EXT_DIR/nvdiffrec" --no-build-isolation
fi

if [ "$CUMESH" = true ]; then
    echo "=== [5/8] Installing CuMesh ==="
    require_torch_cuda
    rm -rf "$EXT_DIR/CuMesh"
    git clone --recursive https://github.com/JeffreyXiang/CuMesh.git "$EXT_DIR/CuMesh"
    pip install "$EXT_DIR/CuMesh" --no-build-isolation
fi

if [ "$FLEXGEMM" = true ]; then
    echo "=== [6/8] Installing FlexGEMM ==="
    require_torch_cuda
    rm -rf "$EXT_DIR/FlexGEMM"
    git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git "$EXT_DIR/FlexGEMM"
    pip install "$EXT_DIR/FlexGEMM" --no-build-isolation
fi

if [ "$OVOXEL" = true ]; then
    echo "=== [7/8] Installing local o-voxel ==="
    require_torch_cuda
    if [ ! -d "$REPO_ROOT/o-voxel/third_party/eigen/Eigen" ]; then
        echo "Eigen headers missing under o-voxel/third_party/eigen; fetching Eigen 3.4.0..."
        rm -rf "$REPO_ROOT/o-voxel/third_party/eigen"
        git clone --depth 1 -b 3.4.0 https://gitlab.com/libeigen/eigen.git "$REPO_ROOT/o-voxel/third_party/eigen"
    fi
    rm -rf "$EXT_DIR/o-voxel"
    cp -r "$REPO_ROOT/o-voxel" "$EXT_DIR/o-voxel"
    pip install "$EXT_DIR/o-voxel" --no-build-isolation
fi

if [ "$COMPILE_CPP" = true ]; then
    echo "=== [8/8] Pre-compiling local C/C++ helpers ==="
    (
        cd "$REPO_ROOT"
        python -c "import agglo_cluster_custom; assert agglo_cluster_custom._load() is not None; print('agglo_cluster_custom compiled OK')"
        python -c "from inference import fast_obj_io; assert fast_obj_io._load() is not None; print('fast_obj_io compiled OK')"
    )
fi

if [ "$UTONIA" = true ]; then
    echo "=== Installing Utonia (point-cloud encoder) ==="
    UTONIA_COMMIT="da776a0bd3a48c6df83ac2ae0e27b26141cc7e31"
    if [ ! -d "$REPO_ROOT/Utonia/.git" ]; then
        git clone https://github.com/Pointcept/Utonia.git "$REPO_ROOT/Utonia"
    fi
    git -C "$REPO_ROOT/Utonia" checkout "$UTONIA_COMMIT"
    # Note: torch-scatter is NOT required; trellis2/models/utonia_condition.py provides a PyTorch 2.6 shim.
    pip install addict spconv-cu124
    mkdir -p "$REPO_ROOT/checkpoints/pretrained"
    if [ ! -f "$REPO_ROOT/checkpoints/pretrained/utonia.pth" ]; then
        echo "Downloading pretrained Utonia weights from Pointcept/utonia..."
        python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Pointcept/utonia', filename='utonia.pth', repo_type='model', local_dir='$REPO_ROOT/checkpoints/pretrained')"
    fi
    echo "Utonia ready at $REPO_ROOT/Utonia ($UTONIA_COMMIT)"
fi

if [ "$SIMREADY" = true ]; then
    echo "=== Installing usd-core (SimReady-Warehouse benchmark prep) ==="
    pip install usd-core
fi

if [ "$AHA3D" = true ]; then
    echo "=== Cloning AHA-3D (scene-level Real2Sim layout/shell upstream) ==="
    AHA3D_URL="https://github.com/KevinXu02/aha-3d.git"
    AHA3D_COMMIT="624319a2f43230bc6b29e98d96fbea7a751d8af8"
    AHA3D_DIR="$REPO_ROOT/aha-3d"
    if [ -L "$AHA3D_DIR" ]; then
        echo "Error: $AHA3D_DIR is a symlink; refusing to modify symlinked checkout." >&2
        exit 1
    fi
    if [ ! -e "$AHA3D_DIR/.git" ]; then
        if [ -e "$AHA3D_DIR" ]; then
            echo "Error: $AHA3D_DIR exists and is not a git repository." >&2
            exit 1
        fi
        git clone --branch 1.0 "$AHA3D_URL" "$AHA3D_DIR"
    else
        ORIGIN_URL="$(git -C "$AHA3D_DIR" remote get-url origin 2>/dev/null || true)"
        case "$ORIGIN_URL" in
            https://github.com/KevinXu02/aha-3d|https://github.com/KevinXu02/aha-3d.git|git@github.com:KevinXu02/aha-3d|git@github.com:KevinXu02/aha-3d.git) ;;
            *)
                echo "Error: existing $AHA3D_DIR has unexpected origin '$ORIGIN_URL' (expected $AHA3D_URL)." >&2
                exit 1
                ;;
        esac
        STATUS_OUT="$(git -C "$AHA3D_DIR" status --porcelain)"
        if [ -n "$STATUS_OUT" ]; then
            echo "Error: $AHA3D_DIR has local or untracked changes; clean, commit, or stash them before running setup.sh --aha3d." >&2
            exit 1
        fi
    fi
    if ! git -C "$AHA3D_DIR" cat-file -e "${AHA3D_COMMIT}^{commit}" 2>/dev/null; then
        git -C "$AHA3D_DIR" fetch origin 1.0
    fi
    git -C "$AHA3D_DIR" checkout "$AHA3D_COMMIT"
    echo "AHA-3D ready at $AHA3D_DIR ($AHA3D_COMMIT)"
    echo "  (For scene-level Real2Sim video/image layout reconstruction, see ./aha-3d/README.md)"
fi

echo "Setup finished successfully."
