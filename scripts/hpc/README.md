# Learned place recognition on the cluster

(The RL policy's job is further down: [Target-driven RL policy on the cluster](#target-driven-rl-policy-on-the-cluster).)

Trains the `DinoPlace` descriptor (DINOv2 ViT-S/14 + SALAD, `source/train/`) on simulator frames
with true poses. Seeds 100-299 are for training; 7-30 are the evaluation mazes and are refused.

Submit everything **from the repository root**. Both scripts start with placeholder
`#SBATCH --partition=CHANGE_ME_...` / `--account=CHANGE_ME_ACCOUNT` lines: edit those first.

## Once, on the login node (internet access)

```bash
uv sync --group learned
uv run --group learned python -c "import vis_nav_sim as s; print(s.Textures.find())"   # texture pack, 123 MB, into ~/.cache/vis-nav
export HF_HOME=$SCRATCH/.cache/huggingface
uv run --group learned python -c "import timm; timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True)"   # DINOv2-S weights, ~90 MB
```

Always use `uv run --group learned ...`: a bare `uv run` syncs back to the default groups and
uninstalls torch.

## 1. Dataset (CPU array job)

```bash
sbatch scripts/hpc/make_dataset.sbatch
```

20 tasks x 10 mazes. Each maze: 3000 frames (explore sweeps, random routes, random-pose renders)
plus 40 goal-style 4-view sets, about 3.2k JPEGs / ~60 MB. Total ~640k files, ~12 GB under
`$SCRATCH/vis_nav/place` (override with `DATA_DIR=...`, `SEEDS=...`, `FRAMES=...`). Finished
mazes are skipped on resubmission. Rendering falls back to the CPU (`llvmpipe`) on nodes without a
GPU; it is still a few seconds to a minute per maze.

## 2. Train + benchmark (1 GPU)

```bash
sbatch --dependency=afterok:<array job id> scripts/hpc/train_place.sbatch
sbatch scripts/hpc/train_place.sbatch --steps 10000 --train-blocks 6    # extra args go to train_place.py
```

Holds out the last 10 seeds (290-299) for Recall@1/5, bf16 autocast on CUDA, logs to
`logs/place-train_<job>.out` and `models/place_salad_log.csv`. Writes:

- `models/place_salad_best.pt` best validation R@1, the model to deploy (~90 MB)
- `models/place_salad_last.pt` with optimizer state, for `--resume models/place_salad_last.pt`
- `models/place_anyloc.pt` the zero-training AnyLoc baseline with its fitted vocabulary

After training, `benchmark_place.py` prints the table: RootSIFT+VLAD vs AnyLoc vs fine-tuned.

## Using the model in the agent

```python
from train.place_model import DinoPlace          # with source/ on sys.path
model = DinoPlace.load("models/place_salad_best.pt")   # cuda / mps / cpu, no download
vec = model.describe(frame_bgr)                   # (8448,) unit vector; a list gives (N, 8448)
```

## Local smoke test

```bash
uv sync --group learned
uv run --group learned source/train/make_dataset.py --seeds 100-101 --frames-per-seed 300 --goal-sets-per-seed 5 --out data/place_tiny
uv run --group learned source/train/train_place.py --data data/place_tiny --val-seeds 1 --steps 4 --places 8 --per-place 3 --no-pretrained --eval-every 2 --mine-every 2 --mine-pool 200 --out models/smoke
uv run --group learned source/train/benchmark_place.py --data data/place_tiny --checkpoint models/smoke/place_salad_best.pt --no-pretrained --vlad-k 32 --anyloc-vocab-images 100
```

`--no-pretrained` uses a random backbone so nothing is downloaded; drop it for real numbers.

# Target-driven RL policy on the cluster

Trains the Siamese actor-critic of Zhu et al. (ICRA 2017; `source/rl/`, see the main README)
with PPO on one GPU, then scores it on the 14 evaluation mazes. One job: `train_target.sbatch`.
Mazes 100-299 are for training; 7-30 are refused.

## 1. Copy the code to the cluster (on your laptop)

From a checkout of the branch with the RL code (`claude/rl-policy-8a1086`, or master once it is
merged), at the repository root. `CLUSTER:vis_nav_player/` is your login and target directory.

```bash
rsync -av --exclude /.venv --exclude /cache --exclude /data --exclude /models --exclude /logs \
    --exclude /runs --exclude /.git --exclude /source/rl/env.py --exclude /.env \
    --exclude __pycache__ ./ CLUSTER:vis_nav_player/
```

`source/rl/env.py` and `.env` stay home: your working copy of `env.py` holds your API key and
challenge id. Nothing in the target-driven pipeline imports `env.py`. Only the old demo
(`train.py`, `play.py`'s `RLAgent`) does, and that does not run on the cluster.

## 2. Once, on the login node (internet access)

```bash
cd ~/vis_nav_player
curl -LsSf https://astral.sh/uv/install.sh | sh     # only if `uv` is missing
uv sync --group rl-cuda                             # torch 2.11 + CUDA 12.8, torchvision, skrl, gymnasium, vis-nav-sim
uv run --group rl-cuda python -c "import vis_nav_sim as s; print(s.Textures.find())"   # texture pack, 123 MB, into ~/.cache/vis-nav
export TORCH_HOME=$SCRATCH/.cache/torch             # or leave unset: the job uses ${SCRATCH:-$HOME}/.cache/torch
uv run --group rl-cuda python -c "from torchvision.models import resnet50, ResNet50_Weights; resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)"   # ResNet-50, 98 MB
uv run --group rl-cuda pytest tests/test_rl.py -q   # ~1 min: env, network, agent, two PPO updates of a toy run
```

Always use `uv run --group rl-cuda ...`: a bare `uv run` syncs back to the default groups and
removes torch. The CUDA 12.8 build needs an NVIDIA driver of 570 or newer (`nvidia-smi` shows
it). On an older driver, use `--group rl` instead (PyPI's torch) in these commands and in the
job script.

## 3. Train (1 GPU)

Edit the two `#SBATCH --partition/--account` lines in `scripts/hpc/train_target.sbatch`, then:

```bash
sbatch scripts/hpc/train_target.sbatch
ENV_STEPS=40000000 sbatch scripts/hpc/train_target.sbatch          # a longer run
sbatch scripts/hpc/train_target.sbatch --reward sparse --goal-views 1   # the paper's reward and target input
```

Arguments after the script name go to `train_target.py`. The defaults:

| setting | default | meaning |
|---|---|---|
| `ENVS` / `--envs` | 32 | mazes stepped together (8 worker processes x 4 simulators) |
| `ENV_STEPS` / `--env-steps` | 20,000,000 | decisions in all |
| `MINUTES` / `--minutes` | 1350 | stop training at 22.5 h, leaving time for the evaluation in the 24 h job |
| `--rollouts` | 128 | decisions per env per PPO update (a batch of 4096) |
| `--epochs`, `--minibatches` | 4, 4 | PPO passes over each batch, in minibatches of 1024 |
| `--lr`, `--entropy`, `--gamma` | 2.5e-4, 0.01, 0.99 | Adam step, entropy bonus, discount (GAE lambda 0.95, clip 0.2) |
| `--reward` | geodesic | geodesic-progress shaping + 10 on success; `sparse` is the paper's |
| `--goal-views` | 4 | the four goal photos; 1 = view 0 in all four slots |
| `--easy-fraction` | 0.5 | share of envs whose goal is 1-4 m from the spawn |
| `--max-decisions` | 400 | episode length limit (one decision is 7 or 8 ticks) |
| `--seeds` | 100-299 | training mazes (`100-999` works too; 7-30 are refused) |

**Run time.** Not yet measured on a GPU. Each decision costs one ResNet-50 forward pass (fp16,
batched over the envs) plus one render in a worker. A rough guess for an A100-class card is
500-1500 decisions per second, so 20 M decisions in about 4-11 h. The `fps` column of the log
gives the real rate within a minute; set `ENV_STEPS` or `MINUTES` from it. If the job log's
adapter line says `llvmpipe`, the simulator is rendering on the CPU. That still works, but it is
slower, so ask for more `--cpus-per-task`.

**Memory (estimates).** GPU: ResNet-50 in fp16 with its batch about 1.5 GB, the rollout buffer
(128 x 32 x 16384 floats) about 0.3 GB, the network and Adam under 0.1 GB, and each worker's
copy of the texture pack and renderer about 0.3-0.4 GB (8 workers: about 3 GB). Total about
5-7 GB, so a 16 GB card is plenty. Host: about 1.5 GB per worker plus the main process, within
the 48 GB requested.

**Measured (first run, Dec 2026):** 925 decisions per second with 32 envs, so 20 M decisions
took 6 h.

### The guided variant

```bash
VARIANT=guided sbatch scripts/hpc/train_target.sbatch
```

That adds `--variant guided` (see the main README): an LSTM, the goal vector, fine moves, a cost
for a wrong check-in and the curriculum. The policy goes to `models/guided_policy.pt`, its log
to `models/guided_policy_log.csv`. The settings above apply, plus:

| setting | default | meaning |
|---|---|---|
| `--sequence-length` | 32 | LSTM training sequences; must divide `--rollouts` and fit the minibatches whole |
| `--easy-fraction` | 0.75 | share of envs on the curriculum; the rest always get standard 4-12 m goals |
| `--advance-at` | 0.6 | curriculum envs' success rate (over `--advance-episodes`) that moves them a level out |
| `--advance-episodes` | 300 | curriculum episodes at a level before it can move |
| `--max-decisions` | 500 | episode length limit |

The levels are goals at 0.3-1, 0.6-2, 1-3, 2-5, 3-8 and 4-12 m from the spawn. The log's
`level` column shows where the curriculum is, and a `curriculum: level ...` line marks each
move. Expect `success_easy` to climb to 0.6 within the first hour or two at level 0. If it
stays near 0 after 2-3 M decisions, the run is not learning; stop it and say so. Speed should
be close to the first variant's (the LSTM is small next to ResNet-50), so book 12 h with
`MINUTES=630` as before. After training, the job evaluates twice: with the goal vector from
the true pose (`logs/guided_eval_truth_<job>.csv`, the upper bound), then from the classical
tracker (`logs/guided_eval_nav_<job>.csv`, what a real run gets). The second builds the 14
mazes' maps first, a few minutes each.

## 4. Outputs

| path | what |
|---|---|
| `models/target_policy.pt` | the policy (weights + task config + encoder name, ~20 MB), saved every 10 PPO updates and at the end |
| `models/target_policy_log.csv` | one row per PPO update: `return`, `success` (`_easy`, `_standard`), `checkin`, `decisions`, `spl`, `final_distance`, `fps` |
| `runs/target/` | skrl's TensorBoard logs (`tensorboard --logdir runs`) |
| `logs/rl-target_<job>.out` | the job log, ending with the evaluation summary beside the classical agent's numbers |
| `logs/rl_eval_<job>.csv` | per-maze evaluation: 14 mazes x 3 sampling seeds |

Watch it with `tail -f logs/rl-target_<job>.out`. Early on, `success_easy` should climb before
`success_standard`. A `checkin` near 1 with a small `decisions` means the policy is stopping
too early.

## 5. Resume

```bash
ENV_STEPS=10000000 sbatch scripts/hpc/train_target.sbatch --resume
```

`--resume` loads the weights from `models/target_policy.pt` (or `OUT=...`) and appends to its log.
Adam's moments start afresh and the step count starts at zero, so give `ENV_STEPS` as the
decisions still to run. Keep a copy first (`cp models/target_policy.pt models/target_policy_<job>.pt`)
if you want the earlier policy too.

For the guided variant: `VARIANT=guided ENV_STEPS=10000000 sbatch scripts/hpc/train_target.sbatch --resume`.
It continues from the curriculum level saved in the policy.

## 6. Bring it home and evaluate locally

```bash
mkdir -p models
rsync -av CLUSTER:vis_nav_player/models/target_policy.pt CLUSTER:vis_nav_player/models/target_policy_log.csv models/
uv sync --group rl
uv run --group rl source/rl/evaluate_rl.py --policy models/target_policy.pt --repeats 3 --csv models/rl_eval.csv
uv run --group rl source/rl/target_agent.py --local 11            # watch it drive one maze
```

The guided policy: copy `models/guided_policy.pt` and its log the same way, then

```bash
uv run --group rl source/rl/evaluate_rl.py --policy models/guided_policy.pt --goal-source truth
uv run --group rl source/rl/evaluate_rl.py --policy models/guided_policy.pt              # classical tracker
uv run --group rl source/rl/target_agent.py --policy models/guided_policy.pt --local 11  # watch it
```

The first local run downloads the ResNet-50 weights (98 MB) into `~/.cache/torch`. The encoder
runs on MPS on a Mac, the GPU elsewhere, or the CPU. `evaluate_rl.py --greedy` takes the argmax
action instead of sampling. The default is sampling, because deterministic policies tend to get
stuck in loops. On Apple Metal, the simulator's rendering sometimes stalls for seconds per frame
when the GPU is busy. A slow local evaluation is that, not the policy.
