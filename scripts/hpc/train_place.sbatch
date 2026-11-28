#!/bin/bash
# Fine-tune DinoPlace (DINOv2 ViT-S/14 + SALAD) on one GPU, then benchmark it.
#   sbatch scripts/hpc/train_place.sbatch
# Extra arguments go to train_place.py, e.g.  sbatch scripts/hpc/train_place.sbatch --steps 10000
#
# ---- EDIT THESE: your cluster's partition and account -----------------------------------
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
mkdir -p logs models

DATA_DIR=${DATA_DIR:-${SCRATCH:-$PWD}/vis_nav/place}
NAME=${NAME:-salad}
# DINOv2 weights come from the Hugging Face cache (prefetched on the login node, see README).
export HF_HOME=${HF_HOME:-${SCRATCH:-$HOME}/.cache/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

uv sync --group learned --frozen
nvidia-smi || true

uv run --group learned --frozen source/train/train_place.py \
    --data "$DATA_DIR" --out models --name "$NAME" --workers "$SLURM_CPUS_PER_TASK" "$@"

uv run --group learned --frozen source/train/benchmark_place.py \
    --data "$DATA_DIR" --checkpoint "models/place_${NAME}_best.pt" \
    --save-anyloc models/place_anyloc.pt --cache "${SCRATCH:-/tmp}/vis_nav/vlad_cache"
