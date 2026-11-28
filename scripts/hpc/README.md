# Learned place recognition on the cluster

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
