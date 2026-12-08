# Visual Navigation Challenge — starter kit

NYU **ROB-UY 3203 Robot Vision** and **ROB-GY 6203 Robot Perception**, run by the
[AI4CE Lab](https://ai4ce.github.io/).

A robot sits in a maze on the course server. Your code receives its camera frames and four
photos of the goal, chooses each move, and checks in when it thinks it has arrived. This
repository is what you fork: a keyboard agent to drive the maze yourself, a place-recognition
baseline, and the skeleton your own agent goes in.

**The tutorial is on the course site:** <https://visual-navigation-challenge.ai4ce.dev/>
Environment setup, a first drive, the agent interface, how the baseline works, and how runs
are scored, step by step. Everything below is the short version.

## Install

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # Windows (PowerShell): irm https://astral.sh/uv/install.ps1 | iex
git clone https://github.com/ai4ce/vis_nav_player.git
cd vis_nav_player
uv sync
```

## Credentials

Copy `.env.example` to `.env` and fill in your API key (from the course site, under the
account menu) and the challenge id (the last part of a challenge page's URL). Every script
reads the file; git ignores it.

```
VIS_NAV_API_KEY=...
VIS_NAV_CHALLENGE=...
```

## Run

```bash
uv run source/keyboard_agent.py   # drive by hand: arrows move, space checks in, esc quits
uv run source/baseline_agent.py   # drive with the baseline's hints
uv run source/my_agent.py         # your agent (source/my_agent.py)
```

Every script accepts `--challenge` and `--api-key` in place of `.env`, plus `--yes`,
`--no-browser`, `--no-check` and, where relevant, `--data <dir>`. When a new SDK version is
out the scripts say so and offer to update.

## On your own machine

The server's simulator is also a Python package, and `uv sync` installs it. With it, any
script runs on a maze on your machine instead of a challenge: no attempt, no key, no
network, the same code. The first run downloads the texture pack (123 MB).

```bash
uv run source/keyboard_agent.py --local 7    # maze 7: the same maze on every machine
uv run source/my_agent.py --local 7
```

A seed is a maze; share one like a challenge id. The exploration data for a local maze is
recorded on first use into `data/local-<seed>/`, so the baseline works there too.

**Experimental:** `source/rl/` is a reinforcement learning demo on the simulator: a Gymnasium
environment with the robot's true position for the reward (which only exists locally),
skrl's PPO to train on a list of mazes, and the trained policy as an agent that sees only
frames. It shows the plumbing, not a way to score: out of the box it learns to move, not to
find the goal. The baseline in `source/baseline_agent.py` is the course's reference agent;
start there.

```bash
uv sync --group rl          # gymnasium, skrl, and PyPI's torch: CPU on macOS and Windows, CUDA on Linux
uv sync --group rl-cuda     # ...or the CUDA build, for an NVIDIA card on Windows or Linux
uv sync --group rl-cpu      # ...or the CPU build everywhere: the small download
uv run source/rl/env.py --mazes 7,8,9                         # a random policy, to see the environment
uv run source/rl/train.py --mazes 7,8,9,10 --timesteps 200000 # -> models/policy.pt
uv run source/rl/play.py --local 11                           # a maze it never saw
uv run source/rl/play.py --challenge <id>                     # one real attempt
```

### Target-driven RL policy (Zhu et al., ICRA 2017)

A second, learned approach to compare with the classical agent: the deep Siamese actor-critic of
Zhu, Mottaghi, Kolve, Lim, Gupta, Fei-Fei, Farhadi, *Target-driven Visual Navigation in Indoor
Scenes using Deep Reinforcement Learning*, ICRA 2017 ([arXiv:1609.05143](https://arxiv.org/abs/1609.05143)).
The policy sees the camera and the goal photos, nothing else: no map, no pose, no exploration data.

```
last 4 frames ─ ResNet-50 (frozen, ImageNet) ─ 4x2048 ─┐ fc 512, shared weights (Siamese)
4 goal photos ─ ResNet-50 (same)             ─ 4x2048 ─┘          │ concat 1024
                                                     fc 512 (fusion) ─ fc 512 ─┬─ policy: FORWARD, LEFT, RIGHT, CHECKIN
                                                                               └─ value
```

| file | what |
|---|---|
| `source/rl/encoder.py` | the frozen ImageNet ResNet-50 (2048-D pool features, fp16 on a GPU) |
| `source/rl/siamese.py` | the Siamese actor-critic, one skrl model for both roles |
| `source/rl/target_env.py` | the task: vectorized simulators in worker processes, batched encoding, reward, curriculum |
| `source/rl/train_target.py` | PPO training (skrl) on seeds 100-299; refuses the evaluation seeds 7-30 |
| `source/rl/target_agent.py` | the trained policy as an SDK agent (`play.py --policy models/target_policy.pt` uses it too) |
| `source/rl/evaluate_rl.py` | scores it on seeds 7, 8, 11, 20-30 exactly like `source/evaluate.py` |
| `scripts/hpc/train_target.sbatch` | the GPU training job; steps in `scripts/hpc/README.md` |

**Kept from the paper:** a frozen ImageNet ResNet-50 (torchvision's original IMAGENET1K_V1
weights) giving 2048-D features; a history of four frames; the target branch with the same 4 x 2048
input, through the same Siamese fc-512 layer; fusion and a further fc-512 layer feeding policy and
value heads; discrete movement actions; and the paper's reward (+10 at the goal, -0.01 per step),
available as `--reward sparse`.

**Changed, and why:**

1. **PPO instead of A3C.** Same actor-critic, but trained with skrl's PPO (clipped surrogate,
   GAE) rather than 100 asynchronous A3C threads, because synchronous batched rollouts let one GPU
   run the frozen encoder over all environments at once.
2. **One shared head, not per-scene layers.** The paper gave each training scene its own
   scene-specific layer. The evaluation mazes here are unseen, so there is no scene to pick a head for.
3. **A learned CHECKIN instead of BACKWARD.** In the paper the simulator ends the episode when the
   target is reached. The challenge server tells you nothing, so the agent must decide to stop
   itself, as image-goal agents do (ImageNav, DD-PPO). Its logit starts at -3 so that random early
   stops do not cut every episode short.
4. **Four goal photos in the four goal slots.** The challenge gives the goal at 0/90/180/270
   degrees, which fills the target branch's four slots. `--goal-views 1` repeats view 0 instead.
5. **Shaped reward** (the default, `--reward geodesic`): the decrease in geodesic distance to
   the goal, plus the heading error once within 0.3 m, in the potential-based style of DD-PPO
   (Wijmans et al., ICLR 2020). On top of that come -0.01 per step and +10 for a CHECKIN within
   0.2 m and 20 degrees. With unseen 31x31 mazes and around 100 decisions to the goal, the
   paper's sparse reward is unlikely to learn in a reasonable budget.
6. **A curriculum:** half the environments get a target 1-4 m from the spawn.
7. **Actions sized to the maze:** FORWARD is 7 ticks (0.21 m, about one cell); LEFT/RIGHT are
   8 ticks (27.5 degrees) rather than 90-degree turns, because the goal heading is arbitrary
   and must be met within 20 degrees.
8. **Generalisation is the test.** The paper trained and tested in the same scenes, with new
   targets, and reported that new scenes needed fine-tuning. Here it trains on 200 mazes with
   motion noise and is scored on 14 others, so expect a much weaker result than the classical agent.

**Results (first run):** 20 M decisions in 6 h on one GPU (925 decisions per second, 32 envs).
Scored on the evaluation mazes, 3 sampling seeds each:

| agent (seeds 7, 8, 11, 20-30) | successes | mean points | mean SPL | SPL, successes only |
|---|---|---|---|---|
| classical, `source/nav/` | 10/14 | 6.57 | 0.644 | – |
| target-driven RL (Zhu et al.) | 0/42 | 0.00 | 0.986 | 0.000 |

The SPL column is `source/evaluate.py`'s: it credits the SPL of every check-in, hit or miss, which
is why a policy that stops at once scores 0.986. `evaluate_rl.py` also prints SPL over successes
only.

**Why it failed.** The policy did learn something: the shaped return rose from 0.8 to 3.6 and the
distance left at the end of an episode fell from 3.8 m to 2.4 m (`models/target_policy_log.csv`).
But it reached only 3% of goals even on its training mazes (4% of the 1-4 m ones, almost none of
the standard ones), so this is a failure to learn, not to generalise. Three causes:

- **A wrong check-in cost nothing**, while every move cost 0.01. Once progress stalled, the
  cheapest move was to stop, so episodes ended after about 20 decisions, 2-4 m short.
- **The +10 that teaches the last metre and the final heading was almost never seen.** The goal
  must be met within 0.2 m and 20 degrees, and 1-4 m goals were still too far for a random start.
- **No memory and no idea where the goal is.** Four frames and four goal photos say nothing about
  a goal around a corner, and every maze is new with similar-looking walls. The paper trained and
  tested in the same rooms.

### Guided variant (Zhu et al. + goal vector, memory, curriculum)

`train_target.py --variant guided` keeps the network above (the frozen ResNet-50, the Siamese
layer, fusion) and changes what the first run lacked:

```
last 4 frames ─┐ Siamese fc 512 ─ fusion fc 512 ─┐
4 goal photos ─┘                                 ├─ LSTM 512 ─┬─ policy: FORWARD, LEFT, RIGHT, CHECKIN,
goal vector (6) ─ fc 64 ─────────────────────────┤            │          NUDGE, LEFT_FINE, RIGHT_FINE
previous action (one-hot) ───────────────────────┘            └─ value
```

1. **A cost for a wrong check-in:** 1 + 1 per metre off + 0.5 per radian off, so stopping short is
   no longer free.
2. **A curriculum from the goal outwards.** Three quarters of the environments start with goals
   0.3-1 m from the spawn and move out a level (0.6-2, 1-3, 2-5, 3-8, 4-12 m) each time they
   succeed 60% of the time. The rest always get standard goals, so the log shows real progress.
3. **The goal vector and memory.** The goal's distance, bearing and arrival heading relative to
   the robot, an LSTM (recurrent PPO, skrl's `PPO_RNN`) and the previous action. In training the
   vector comes from the true pose plus localization noise (5 cm and 3 degrees on the goal per
   episode; 3 cm and 2 degrees on the robot per step). On a real run it comes from the classical
   agent's tracker (`source/nav`, unchanged): the map built from the exploration data, the goal
   located from its photos, the robot tracked frame by frame. On maze 7 that vector is within a
   median 1 cm, 2 degrees in bearing and 3 degrees in goal heading of the true one. So this is a
   hybrid: classical localization, learned control.
4. **Fine moves for the finish:** NUDGE (2 ticks, 6 cm) and 10-degree turns, and a stronger
   heading term within 0.4 m of the goal.

| file | what |
|---|---|
| `source/rl/target_env.py` | `GUIDED` (the task), `CURRICULUM`, `goal_vector` |
| `source/rl/siamese.py` | `GuidedSiameseLSTM` |
| `source/rl/target_agent.py` | `GuidedTargetAgent`, with `NavTracker` (classical) or `TruthTracker` (upper bound) |
| `source/rl/evaluate_rl.py` | `--goal-source nav` (default) or `truth` |

The paper's policy is unchanged and still loads `models/target_policy.pt`. The guided policy goes
to `models/guided_policy.pt`. **Results:** not trained yet (`VARIANT=guided sbatch
scripts/hpc/train_target.sbatch`, steps in `scripts/hpc/README.md`).

## What is here

| file | what |
|---|---|
| `source/my_agent.py` | the skeleton: `__init__`, `setup`, `act`, `finish`, `hud`, `panel`, each with a comment saying when it runs |
| `source/keyboard_agent.py` | drive with the arrow keys |
| `source/baseline_agent.py`, `source/vlad.py` | RootSIFT + VLAD place recognition over the exploration frames, a graph of them, and the next move along the shortest path |
| `source/cli.py` | the shared command line, `.env` loading, `--local` |
| `source/rl/` | experimental RL demo: `env.py` the Gymnasium environment, `models.py` the networks, `train.py` PPO with skrl, `play.py` the policy as an agent |

The SDK's own documentation (`connect()`, `Session`, the REST client) is at
<https://visual-navigation-challenge.ai4ce.dev/sdk>.
