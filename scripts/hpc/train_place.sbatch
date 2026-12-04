#!/bin/bash
# Fine-tune DinoPlace (DINOv2 ViT-S/14 + SALAD) on one GPU, then benchmark it.
#   mkdir -p logs && sbatch scripts/hpc/train_place.sbatch
# Extra arguments go to train_place.py, e.g.  sbatch scripts/hpc/train_place.sbatch --places 32
# Full walkthrough: scripts/hpc/PLACE_TRAINING.md
#
# ---- EDIT THESE: your cluster's partition and account (delete a line your cluster doesn't use)
#SBATCH --partition=CHANGE_ME_GPU_PARTITION
#SBATCH --account=CHANGE_ME_ACCOUNT
# ------------------------------------------------------------------------------------------
#SBATCH --job-name=place-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p models

DATA_DIR=${DATA_DIR:-${SCRATCH:-$PWD}/vis_nav/place}
NAME=${NAME:-salad}
# learned-cuda: torch built for CUDA 12.8 (NVIDIA driver >= 570). With a driver >= 580 the
# plain `learned` group (CUDA 13) works too. Use the same group as in the one-time setup.
GROUP=${GROUP:-learned-cuda}
# DINOv2 weights come from the Hugging Face cache, prefetched on the login node.
export HF_HOME=${HF_HOME:-${SCRATCH:-$HOME}/.cache/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_PREFERENCE=only-managed
export PYTHONUNBUFFERED=1

uv sync --group "$GROUP" --frozen
nvidia-smi || true
# Stop here, loudly, if torch cannot see the GPU (instead of training for days on the CPU).
uv run --group "$GROUP" --frozen python -c \
    "import torch; assert torch.cuda.is_available(), 'torch sees no GPU (driver too old for this build?)'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)"

uv run --group "$GROUP" --frozen source/train/train_place.py \
    --data "$DATA_DIR" --out models --name "$NAME" --device cuda \
    --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"

uv run --group "$GROUP" --frozen source/train/benchmark_place.py \
    --data "$DATA_DIR" --checkpoint "models/place_${NAME}_best.pt" --device cuda \
    --save-anyloc models/place_anyloc.pt --cache "${SCRATCH:-/tmp}/vis_nav/vlad_cache"
