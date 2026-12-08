#!/bin/bash
# Train the target-driven RL policy (Zhu et al., ICRA 2017; source/rl/) with PPO on one GPU, then
# score it on the 14 evaluation mazes (seeds 7, 8, 11, 20-30).
#   sbatch scripts/hpc/train_target.sbatch
# Extra arguments go to train_target.py, e.g.
#   sbatch scripts/hpc/train_target.sbatch --env-steps 40000000 --envs 48
#   sbatch scripts/hpc/train_target.sbatch --resume          # continue models/target_policy.pt
#   VARIANT=guided sbatch scripts/hpc/train_target.sbatch    # the guided variant: LSTM, goal
#                                                            # vector, curriculum (guided_policy.pt)
# Setup, run time and memory: scripts/hpc/README.md, "Target-driven RL policy".
#
# ---- EDIT THESE: your cluster's partition and account -----------------------------------
#SBATCH --partition=CHANGE_ME_GPU_PARTITION
#SBATCH --account=CHANGE_ME_ACCOUNT
# ------------------------------------------------------------------------------------------
#SBATCH --job-name=rl-target
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs models runs

VARIANT=${VARIANT:-zhu}           # zhu: the paper's policy; guided: + LSTM, goal vector, curriculum
if [ "$VARIANT" = guided ]; then OUT=${OUT:-models/guided_policy.pt}; else OUT=${OUT:-models/target_policy.pt}; fi
ENVS=${ENVS:-32}                  # mazes stepped together; 4 simulators per worker process
ENV_STEPS=${ENV_STEPS:-20000000}  # decisions in all
MINUTES=${MINUTES:-1350}          # stop training here (22.5 h) to leave time for the evaluation
# ResNet-50 weights come from the torch cache, prefetched on the login node (see README).
export TORCH_HOME=${TORCH_HOME:-${SCRATCH:-$HOME}/.cache/torch}
export PYTHONUNBUFFERED=1
# uv from ~/.local/bin (installed once if missing), and uv's own portable Python rather than
# the system one: an environment built inside an Open OnDemand container then still works here.
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_PREFERENCE=only-managed
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

uv sync --group rl-cuda --frozen
nvidia-smi || true
# Which adapter renders the simulator: the GPU by name, or llvmpipe (the CPU, slower but works).
uv run --group rl-cuda --frozen python -c "import vis_nav_sim as s; print(s.Textures.find(download=False))"

uv run --group rl-cuda --frozen source/rl/train_target.py --variant "$VARIANT" \
    --device cuda --envs "$ENVS" --sims-per-worker 4 --env-steps "$ENV_STEPS" \
    --minutes "$MINUTES" --out "$OUT" --runs runs "$@"

JOB=${SLURM_JOB_ID:-local}
if [ "$VARIANT" = guided ]; then
    # Goal vector from the true pose (the upper bound), then from the classical tracker, as a
    # real run gets it: that builds each maze's map from its exploration data (a few minutes
    # each, cached in cache/).
    uv run --group rl-cuda --frozen source/rl/evaluate_rl.py --policy "$OUT" --device cuda \
        --repeats 3 --goal-source truth --csv "logs/guided_eval_truth_${JOB}.csv"
    uv run --group rl-cuda --frozen source/rl/evaluate_rl.py --policy "$OUT" --device cuda \
        --repeats 3 --goal-source nav --csv "logs/guided_eval_nav_${JOB}.csv"
else
    uv run --group rl-cuda --frozen source/rl/evaluate_rl.py \
        --policy "$OUT" --device cuda --repeats 3 --csv "logs/rl_eval_${JOB}.csv"
fi
