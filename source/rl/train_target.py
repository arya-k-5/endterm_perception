"""
Train the target-driven policy of Zhu et al. (ICRA 2017) with PPO on the local simulator.

    sbatch scripts/hpc/train_target.sbatch                      # the real run: one GPU, ~24 h
    uv run --group rl-cuda source/rl/train_target.py --device cuda --envs 32 --env-steps 20000000
    uv run --group rl source/rl/train_target.py --encoder pixels --envs 2 --env-steps 64  # wiring
    uv run --group rl-cuda source/rl/train_target.py --variant guided --device cuda --envs 32 ...

--variant zhu (default) is the paper's policy (models/target_policy.pt). --variant guided
(models/guided_policy.pt) adds an LSTM, the goal vector, fine moves, a cost for a wrong
check-in and a curriculum that starts with goals 0.3-1 m away and moves them out a level
each time the near-goal environments succeed --advance-at of the time (rl/target_env.py).

Step-by-step cluster instructions: scripts/hpc/README.md, "Target-driven RL policy".

Mazes are drawn from --seeds (default 100-299; 7-30 are refused, they are the evaluation set),
each episode with a fresh motion-noise seed. The networks are rl/siamese.py, the task and its
reward rl/target_env.py, the frozen ResNet-50 rl/encoder.py. Writes:

    models/target_policy.pt        the policy, with its task config (rl/target_agent.py loads it)
    models/target_policy_log.csv   one row per PPO update: return, success, check-ins, fps
    runs/target/                   skrl's TensorBoard logs

The paper trained with A3C (asynchronous advantage actor-critic, 100 threads). PPO is used here
instead: same actor-critic, a clipped surrogate in place of A3C's plain policy gradient, and
the batched synchronous rollouts suit one GPU running the frozen encoder.

Requires `uv sync --group rl` (or rl-cuda). Simulators run in worker processes, at most
--sims-per-worker each: on Apple Metal, rendering stalls with several in one process.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from encoder import make_encoder, pick_device
from siamese import GuidedSiameseLSTM, SiameseActorCritic
from skrl.agents.torch.base import ExperimentCfg
from skrl.agents.torch.ppo import PPO, PPO_CFG, PPO_RNN
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.trainers.torch import SequentialTrainerCfg
from target_agent import GUIDED_POLICY, POLICY, save_policy
from target_env import CURRICULUM, GUIDED, TargetNavVecEnv, TaskConfig, seeds_arg


def summary(window: deque) -> dict:
    eps = list(window)
    if not eps:
        return {}

    def rate(rows, key):
        return float(np.mean([r[key] for r in rows])) if rows else float("nan")

    easy = [r for r in eps if r["easy"]]
    hard = [r for r in eps if not r["easy"]]
    return {
        "return": rate(eps, "return"),
        "success": rate(eps, "success"),
        "checkin": rate(eps, "checkin"),
        "decisions": rate(eps, "decisions"),
        "spl": rate(eps, "spl"),
        "success_easy": rate(easy, "success"),
        "success_standard": rate(hard, "success"),
        "final_distance": rate(eps, "distance"),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seeds", type=seeds_arg, default=seeds_arg("100-299"), help="training mazes")
    p.add_argument("--envs", type=int, default=16, help="mazes stepped together")
    p.add_argument("--env-steps", type=int, default=10_000_000, help="decisions in all")
    p.add_argument("--minutes", type=float, default=None, help="stop after this long")
    p.add_argument("--rollouts", type=int, default=128, help="decisions per env per PPO update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--encoder", default="resnet50", help="resnet50 | resnet50-random | pixels")
    p.add_argument("--device", default="auto")
    p.add_argument("--goal-views", type=int, choices=(1, 4), default=4,
                   help="4: the four goal photos; 1: view 0 in all four slots")
    p.add_argument("--reward", choices=("geodesic", "sparse"), default="geodesic")
    p.add_argument("--max-decisions", type=int, default=None, help="400 (zhu), 500 (guided)")
    p.add_argument("--easy-fraction", type=float, default=None,
                   help="share of envs with a nearer target: 0.5 at 1-4 m (zhu); 0.75 on the "
                        "curriculum (guided)")
    p.add_argument("--variant", choices=("zhu", "guided"), default="zhu")
    p.add_argument("--sequence-length", type=int, default=32,
                   help="guided: LSTM training sequences (must divide --rollouts)")
    p.add_argument("--advance-at", type=float, default=0.6,
                   help="guided: success rate of the near-goal envs that moves the curriculum on")
    p.add_argument("--advance-episodes", type=int, default=300,
                   help="guided: near-goal episodes at a level before it can move on")
    p.add_argument("--sims-per-worker", type=int, default=4,
                   help="simulators per worker process; 0 keeps them all in this process")
    p.add_argument("--out", type=Path, default=None,
                   help="models/target_policy.pt (zhu), models/guided_policy.pt (guided)")
    p.add_argument("--resume", action="store_true", help="start from --out's weights")
    p.add_argument("--save-every", type=int, default=10, help="PPO updates between saves")
    p.add_argument("--runs", default="runs")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    guided = args.variant == "guided"
    args.out = args.out or (GUIDED_POLICY if guided else POLICY)
    if guided:
        assert args.rollouts % args.sequence_length == 0, "--sequence-length must divide --rollouts"
        assert (args.rollouts * args.envs // args.minibatches) % args.sequence_length == 0, (
            "a mini-batch must hold whole sequences: rollouts * envs / minibatches divisible "
            "by --sequence-length"
        )

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    encoder = make_encoder(args.encoder, device)
    base = GUIDED if guided else TaskConfig()
    cfg = dataclasses.replace(
        base, goal_views=args.goal_views, reward=args.reward,
        max_decisions=args.max_decisions or base.max_decisions,
    )
    blob = None
    if args.resume and args.out.exists():
        blob = torch.load(args.out, map_location="cpu", weights_only=False)
    level = int(blob.get("level", 0)) if (blob is not None and guided) else 0
    easy_fraction = args.easy_fraction if args.easy_fraction is not None else (
        0.75 if guided else 0.5)
    raw = TargetNavVecEnv(
        args.seeds, args.envs, encoder, cfg, easy_fraction=easy_fraction,
        easy_range=CURRICULUM[level] if guided else (1.0, 4.0),
        rng_seed=args.seed, sims_per_worker=max(args.sims_per_worker, 1),
        workers=args.sims_per_worker > 0,
    )
    env = wrap_env(raw, wrapper="gymnasium", verbose=False)
    if guided:
        model = GuidedSiameseLSTM(
            env.observation_space, env.action_space, device, num_envs=args.envs,
            feature_dim=encoder.feature_dim, sequence_length=args.sequence_length,
        )
    else:
        model = SiameseActorCritic(
            env.observation_space, env.action_space, device, feature_dim=encoder.feature_dim
        )
    if blob is not None:
        model.load_state_dict(blob["model"])
        print(f"resuming from {args.out}" + (f" at curriculum level {level}" if guided else ""))

    ppo_cfg = PPO_CFG(
        rollouts=args.rollouts,
        learning_epochs=args.epochs,
        mini_batches=args.minibatches,
        discount_factor=args.gamma,
        gae_lambda=0.95,
        learning_rate=args.lr,
        entropy_loss_scale=args.entropy,
        value_loss_scale=0.5,
        grad_norm_clip=0.5,
        ratio_clip=0.2,
        value_clip=0.2,
        experiment=ExperimentCfg(
            directory=args.runs,
            experiment_name="target",
            write_interval=args.rollouts,
            checkpoint_interval=0,
        ),
    )
    agent = (PPO_RNN if guided else PPO)(
        models={"policy": model, "value": model},
        memory=RandomMemory(memory_size=args.rollouts, num_envs=args.envs, device=device),
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
        cfg=ppo_cfg,
    )
    steps = args.env_steps // args.envs
    agent.init(trainer_cfg=SequentialTrainerCfg(timesteps=steps, headless=True))
    agent.enable_training_mode(True)

    log_path = args.out.with_name(args.out.stem + "_log.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["update", "env_steps", "minutes", "fps", "episodes", "return", "success",
              "success_easy", "success_standard", "checkin", "decisions", "spl", "final_distance",
              "level", "easy_range"]
    if not (args.resume and log_path.exists()):
        with open(log_path, "w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields).writeheader()

    print(f"{args.variant}: encoder {encoder.name} on {device}; {args.envs} envs over "
          f"{len(args.seeds)} mazes; PPO every {args.rollouts * args.envs} decisions")
    window: deque = deque(maxlen=400)
    at_level: list[dict] = []  # near-goal episodes since the curriculum last moved
    episodes = 0
    start = time.time()
    obs, _ = env.reset()
    update = 0
    for t in range(steps):
        agent.pre_interaction(timestep=t, timesteps=steps)
        with torch.no_grad():
            actions, _ = agent.act(obs, None, timestep=t, timesteps=steps)
            next_obs, rewards, terminated, truncated, infos = env.step(actions)
            agent.record_transition(
                observations=obs, states=None, actions=actions, rewards=rewards,
                next_observations=next_obs, next_states=None, terminated=terminated,
                truncated=truncated, infos=infos, timestep=t, timesteps=steps,
            )
        agent.post_interaction(timestep=t, timesteps=steps)
        obs = next_obs
        window.extend(raw.finished)
        episodes += len(raw.finished)
        at_level.extend(r for r in raw.finished if r["easy"])
        raw.finished.clear()
        if guided and level + 1 < len(CURRICULUM) and len(at_level) >= args.advance_episodes:
            rate = float(np.mean([r["success"] for r in at_level[-args.advance_episodes:]]))
            if rate >= args.advance_at:
                level += 1
                raw.set_easy_range(CURRICULUM[level])
                at_level.clear()
                print(f"curriculum: level {level}, goals {CURRICULUM[level]} m "
                      f"(near-goal success was {rate:.0%})", flush=True)

        if (t + 1) % args.rollouts == 0:  # a PPO update just ran
            update += 1
            minutes = (time.time() - start) / 60
            row = {"update": update, "env_steps": (t + 1) * args.envs,
                   "minutes": round(minutes, 2),
                   "fps": round((t + 1) * args.envs / (minutes * 60), 1), "episodes": episodes}
            row.update({k: round(v, 4) for k, v in summary(window).items()})
            row["level"] = level if guided else ""
            row["easy_range"] = "-".join(map(str, CURRICULUM[level] if guided else (1.0, 4.0)))
            with open(log_path, "a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=fields).writerow(row)
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            if update % args.save_every == 0:
                save_policy(args.out, model, cfg, encoder.name,
                            {"env_steps": row["env_steps"], "level": level})
            if args.minutes is not None and minutes >= args.minutes:
                break
    save_policy(args.out, model, cfg, encoder.name,
                {"env_steps": (t + 1) * args.envs, "level": level})
    print(f"saved {args.out}; log {log_path}")
    raw.close()


if __name__ == "__main__":
    main()
