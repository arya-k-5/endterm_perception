# Training the place-recognition model on a Slurm cluster

A step-by-step guide for running the training on someone else's cluster account. You don't
need to know the project: follow the steps in order and send back the two files listed in
step 8.

## What this is

Our navigation robot has to recognise where it is from a camera image. This trains a
**place descriptor**, a network that turns a 320x240 image into a vector. Images of the same
spot give similar vectors. It is a DINOv2 ViT-S/14 backbone with a SALAD head, fine-tuned on
images rendered by the course's maze simulator, which knows the true position of every image.

There are two jobs:

| job | runs on | what it does | time (estimate) |
|---|---|---|---|
| `make_dataset.sbatch` | CPU, 20-task array | renders ~640k labelled images from 200 mazes, ~12 GB | 20-60 min |
| `train_place.sbatch` | 1 GPU | trains for 6000 steps, then prints a comparison table | 1-4 h on an A100/V100-class card |

The times have not been measured on a cluster yet. The limits in the scripts (3 h and 8 h)
leave headroom.

**You need:** a Slurm account with access to one NVIDIA GPU (16 GB or more is plenty), about
15 GB of free disk (scratch is best), and internet on the login node.

## 1. Get the code

**Option A: GitHub.** Arya adds you as a collaborator on the private repo `arya-k-5/Perc_end`.
Then, on the cluster's login node:

```bash
git clone -b place-recognition git@github.com:arya-k-5/Perc_end.git vis_nav_player
cd vis_nav_player
```

(That needs an SSH key on the cluster registered with your GitHub account. HTTPS with a
personal access token works too: `git clone -b place-recognition https://github.com/arya-k-5/Perc_end.git vis_nav_player`.)

**Option B: a zip from Arya.** Copy it to the cluster (`scp vis_nav_player.zip <you>@<login-host>:`),
then `unzip vis_nav_player.zip && cd vis_nav_player`.

Every command below runs **from inside this `vis_nav_player` folder**.

## 2. Tell the job scripts which partition and account to use

Find your account and the partitions you can use:

```bash
sacctmgr show assoc user=$USER format=account%30,partition%30
sinfo -s
```

Open both job scripts and replace the placeholders near the top:

- `scripts/hpc/make_dataset.sbatch`: `CHANGE_ME_CPU_PARTITION` (any CPU partition) and `CHANGE_ME_ACCOUNT`
- `scripts/hpc/train_place.sbatch`: `CHANGE_ME_GPU_PARTITION` (a GPU partition) and `CHANGE_ME_ACCOUNT`

If your cluster doesn't use `--partition` or `--account`, delete that line. If your cluster
asks for GPUs differently (e.g. `--gres=gpu:a100:1` or `--gpus=1`), change the `--gres=gpu:1`
line.

## 3. One-time setup on the login node (needs internet)

```bash
# uv, the Python package manager the project uses (skip if `uv --version` works)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_PREFERENCE=only-managed     # use uv's own Python, not the cluster's

# Python packages: torch (CUDA 12.8 build), timm, the maze simulator. ~3 GB, a few minutes.
uv sync --group learned-cuda

# The simulator's texture pack (123 MB, into ~/.cache/vis-nav)
uv run --group learned-cuda python -c "import vis_nav_sim as s; print(s.Textures.find())"

# The pretrained DINOv2 weights (~90 MB, into the Hugging Face cache)
export HF_HOME=${SCRATCH:-$HOME}/.cache/huggingface
uv run --group learned-cuda python -c "import timm; timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True); print('weights ok')"

# Slurm writes the logs here, and the folder must exist before you submit
mkdir -p logs
```

Every command should end without an error. The texture line prints `Textures(...)`, and the
last one prints `weights ok`.

> **Always** use `uv run --group learned-cuda ...`. A bare `uv run` or `uv sync` switches
> the environment back to the default packages and removes torch. If that happens, just run
> `uv sync --group learned-cuda` again.

**Where the data goes:** the dataset goes to `$SCRATCH/vis_nav/place`. If your cluster has no
`$SCRATCH` variable (`echo $SCRATCH` prints nothing), it goes inside this folder instead. To
choose the location yourself, run `export DATA_DIR=/some/path/with/15GB/free` before **both**
`sbatch` commands below.

## 4. Optional: a 2-minute check that everything works

This needs no GPU and can run on the login node. It renders 2 tiny mazes, trains 4 steps on
the CPU and prints a table. The numbers mean nothing, it only checks that nothing crashes.

```bash
uv run --group learned-cuda source/train/make_dataset.py --seeds 100-101 --frames-per-seed 300 --goal-sets-per-seed 5 --out data/place_tiny
uv run --group learned-cuda source/train/train_place.py --data data/place_tiny --val-seeds 1 --steps 4 --places 8 --per-place 3 --eval-every 2 --mine-every 2 --mine-pool 200 --device cpu --out models/smoke
uv run --group learned-cuda source/train/benchmark_place.py --data data/place_tiny --checkpoint models/smoke/place_salad_best.pt --vlad-k 32 --anyloc-vocab-images 100 --device cpu
rm -rf data/place_tiny models/smoke
```

The last command before `rm` ends with a small table of three rows. (If your cluster forbids
compute on login nodes, skip this step.)

## 5. Make the dataset

```bash
sbatch scripts/hpc/make_dataset.sbatch
```

It prints `Submitted batch job 1234567`. **Write that number down.** That's 20 tasks of 10
mazes each. Check on them with:

```bash
squeue -u $USER
tail logs/place-data_1234567_0.out
```

Each task's log has one line per maze, like
`seed 100: {'explore': 1260, 'random': 840, 'render': 900, 'goal': 160} in 45.2s`.
If a task fails or times out, resubmit the same command: mazes that are already done are skipped.

## 6. Train (you can submit this right away)

```bash
sbatch --dependency=afterok:1234567 scripts/hpc/train_place.sbatch
```

Replace `1234567` with the dataset job number from step 5. The training job waits until all
20 dataset tasks have finished successfully. (If the dataset is already done, drop the
`--dependency=...` part.)

Watch it:

```bash
squeue -u $USER
tail -f logs/place-train_<job number>.out        # Ctrl-C stops watching, not the job
```

What you should see:

1. a `GPU: <card name> | torch 2.11.0+cu128` line. If the job instead stops with
   `torch sees no GPU`, see Troubleshooting.
2. `step 10 loss ...` lines every 10 steps, and `mined N hard pairs` every 500 steps.
3. every 500 steps, a validation line ending in `| val R@1 0.xxx R@5 0.xxx (NNNN queries)`.
   R@1 should go up over time. That is the number we care about.
4. at the end, `done; best val R@1 ...`, then a table like:

```
method                                           R@1     R@5  queries    secs
-----------------------------------------------------------------------------
RootSIFT+VLAD (k=128)                          0.xxx   0.xxx     ....   ....
AnyLoc DINOv2-S                                0.xxx   0.xxx     ....   ....
DinoPlace place_salad_best.pt                  0.xxx   0.xxx     ....   ....
```

## 7. If it runs out of time or memory

- **Out of GPU memory** (`CUDA out of memory` in the log): resubmit with smaller batches:
  `sbatch scripts/hpc/train_place.sbatch --places 32` (default 48; try 24 next).
- **Hit the time limit:** continue from the last checkpoint, which is saved every 500 steps:
  `sbatch scripts/hpc/train_place.sbatch --resume models/place_salad_last.pt`
- **Want a longer run:** `sbatch scripts/hpc/train_place.sbatch --steps 10000`

## 8. Send back

From the `models/` folder, plus the log:

| file | size | what |
|---|---|---|
| `models/place_salad_best.pt` | ~90 MB | **the trained model**, the important one |
| `logs/place-train_<job>.out` | small | the log with the results table |
| `models/place_salad_log.csv` | small | the training curve (nice to have) |
| `models/place_anyloc.pt` | ~90 MB | the no-training comparison model (nice to have) |

Copy them to your laptop with, e.g., `scp <you>@<login-host>:vis_nav_player/models/place_salad_best.pt .`,
then share them by Google Drive or similar. The `.pt` files are too big for GitHub.
`models/place_salad_last.pt` (~150 MB) is only needed to continue training. After you've sent
everything, you can delete the dataset (`$SCRATCH/vis_nav/place`, ~12 GB).

## Troubleshooting

| symptom | fix |
|---|---|
| `sbatch: error: Invalid account or account/partition combination` | Fix the `CHANGE_ME` lines (step 2). |
| the job vanishes at once, with no log | The `logs/` folder is missing: `mkdir -p logs`, then resubmit. |
| `no .venv: run the one-time setup` | Run step 3 from this folder. |
| `FileNotFoundError: no texture pack found` | Run step 3's texture line on the login node. |
| `torch sees no GPU (driver too old ...)` | Run `nvidia-smi` on a GPU node: the driver version is in the top line. It needs 570+. If it's 580+, use the CUDA 13 build: `uv sync --group learned`, then `GROUP=learned sbatch scripts/hpc/train_place.sbatch`. Older than 570? Tell Arya. |
| `LocalEntryNotFoundError` / `HF_HUB_OFFLINE` | The weights aren't in the cache the job looks in. Redo step 3's weights line with the same `HF_HOME`. |
| `no seed_*/meta.csv under ...` | The dataset isn't where the training job looks: use the same `DATA_DIR` for both jobs, or wait for step 5 to finish. |
| `torch` disappeared / `ModuleNotFoundError: torch` | Someone ran a bare `uv sync`: run `uv sync --group learned-cuda`. |
| the dataset log says `adapter='llvmpipe'` | Fine. The simulator renders on the CPU, which is slower but correct. |

Anything else: send Arya the last ~30 lines of the log (`tail -30 logs/<file>.out`).
