#!/bin/bash
# Place-recognition dataset: 200 training mazes (seeds 100-299) split over 20 CPU array tasks.
#   sbatch scripts/hpc/make_dataset.sbatch
# Seeds 7-30 are evaluation mazes; make_dataset.py refuses them.
#
# ---- EDIT THESE: your cluster's partition and account -----------------------------------
#SBATCH --partition=CHANGE_ME_CPU_PARTITION
#SBATCH --account=CHANGE_ME_ACCOUNT
# ------------------------------------------------------------------------------------------
#SBATCH --job-name=place-data
#SBATCH --array=0-19
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs

DATA_DIR=${DATA_DIR:-${SCRATCH:-$PWD}/vis_nav/place}
SEEDS=${SEEDS:-100-299}
FRAMES=${FRAMES:-3000}

uv sync --group learned --frozen
# Texture pack: fetched once into ~/.cache/vis-nav by `Textures.find()`. Do that on the login
# node first (see README) so 20 tasks don't race to download it; or export VIS_NAV_TEXTURES.
uv run --group learned --frozen source/train/make_dataset.py \
    --seeds "$SEEDS" --out "$DATA_DIR" --frames-per-seed "$FRAMES" \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SLURM_ARRAY_TASK_COUNT"
