#!/bin/bash
# Place-recognition dataset: 200 training mazes (seeds 100-299) split over 20 CPU array tasks.
#   mkdir -p logs && sbatch scripts/hpc/make_dataset.sbatch
# Run the one-time setup first (scripts/hpc/PLACE_TRAINING.md, step 3): it builds .venv and
# downloads the texture pack, which these 20 tasks then share without racing each other.
# Seeds 7-30 are evaluation mazes; make_dataset.py refuses them.
#
# ---- EDIT THESE: your cluster's partition and account (delete a line your cluster doesn't use)
#SBATCH --partition=CHANGE_ME_CPU_PARTITION
#SBATCH --account=CHANGE_ME_ACCOUNT
# ------------------------------------------------------------------------------------------
#SBATCH --job-name=place-data
#SBATCH --array=0-19
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

DATA_DIR=${DATA_DIR:-${SCRATCH:-$PWD}/vis_nav/place}
SEEDS=${SEEDS:-100-299}
FRAMES=${FRAMES:-3000}
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_PREFERENCE=only-managed
export PYTHONUNBUFFERED=1

[ -x .venv/bin/python ] || { echo "no .venv: run the one-time setup on the login node first" >&2; exit 1; }
# --no-sync: 20 tasks must not rebuild the shared .venv at the same time.
uv run --no-sync --frozen python -c "import vis_nav_sim as s; print(s.Textures.find(download=False))"
uv run --no-sync --frozen source/train/make_dataset.py \
    --seeds "$SEEDS" --out "$DATA_DIR" --frames-per-seed "$FRAMES" \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SLURM_ARRAY_TASK_COUNT"
