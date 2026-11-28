"""
Score the target-driven RL policy on local mazes exactly as source/evaluate.py scores the
classical agent: same mazes, motion noise and motion seeds (1234 + seed), the same 6000-tick
budget, success only within 0.2 m and 20 degrees, points from the course's default rubric and
SPL from the oracle's steps.

    uv run --group rl source/rl/evaluate_rl.py                          # seeds 7,8,11,20-30
    uv run --group rl source/rl/evaluate_rl.py --repeats 3 --csv runs/rl_eval.csv
    uv run --group rl source/rl/evaluate_rl.py --greedy                 # argmax actions

The policy gets the four goal photos and frames, nothing else (no exploration data, no pose).
--repeats runs each maze again with another sampling seed; the summary averages over all runs.
One difference from the classical run: when the next move would overrun the budget, the policy
checks in where it stands (as it would on the server) instead of ending without a check-in.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import vis_nav_sim as sim
from target_agent import POLICY, TargetDrivenAgent
from target_env import SUCCESS_DISTANCE_M, SUCCESS_HEADING_DEG, seeds_arg
from vis_nav_sdk.local import score

EVAL_SEEDS = "7,8,11,20-30"
CLASSICAL = {"successes": "10/14", "success_rate": 10 / 14, "points": 6.57, "spl": 0.644}
"""source/evaluate.py's classical agent (branch nav-agent) on the same 14 mazes."""


def run_one(agent: TargetDrivenAgent, textures, seed: int, *, size: int, motion_seed: int,
            max_steps: int) -> dict:
    world = sim.Simulator(
        textures, seed, motion_noise=sim.DEFAULT_NOISE, motion_seed=motion_seed,
        rows=size, cols=size,
    )
    agent.max_ticks = max_steps
    agent.start(list(world.targets()))
    image = world.initial_frame()
    steps = 0
    outcome = "budget"
    t0 = time.time()
    while steps < max_steps:
        move = agent.decide(image)
        if move is None:
            outcome = "checkin"
            break
        action, ticks = move
        ticks = max(1, min(ticks, max_steps - steps))
        image = world.step(action, ticks)[-1]
        steps += ticks
    dist, head = world.distance_heading()
    oracle = world.shortest_path["oracle_steps"]
    checked = outcome == "checkin"
    spl = min(1.0, oracle / max(steps, 1)) if checked else 0.0
    tier, points, _ = score(dist, head, spl) if checked else ("miss", 0.0, {})
    if checked and (dist > SUCCESS_DISTANCE_M or head > SUCCESS_HEADING_DEG):
        tier, points = "miss", 0.0
    start = world.spawn
    return {
        "seed": seed,
        "outcome": outcome,
        "tier": tier,
        "points": points,
        "distance": round(dist, 3),
        "heading": round(head, 1),
        "steps": steps,
        "decisions": agent.decisions,
        "oracle": oracle,
        "spl": round(spl, 3),  # as source/evaluate.py: any check-in, even a miss
        "spl_strict": round(spl if tier != "miss" else 0.0, 3),  # SPL proper: successes only
        "start_distance": round(float(np.hypot(world.target[0] - start[0],
                                               world.target[1] - start[1])), 2),
        "run_s": round(time.time() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--policy", type=Path, default=POLICY)
    p.add_argument("--seeds", type=seeds_arg, default=seeds_arg(EVAL_SEEDS))
    p.add_argument("--size", type=int, default=31)
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--motion-seed", type=int, default=1234)
    p.add_argument("--repeats", type=int, default=1, help="sampling seeds per maze")
    p.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    p.add_argument("--device", default="auto")
    p.add_argument("--csv", type=Path, default=None)
    args = p.parse_args()

    textures = sim.Textures.find()
    agent = TargetDrivenAgent(args.policy, device=args.device, sample=not args.greedy)
    rows = []
    for rep in range(args.repeats):
        agent.generator.manual_seed(rep)
        for seed in args.seeds:
            r = run_one(agent, textures, seed, size=args.size,
                        motion_seed=args.motion_seed + seed, max_steps=args.max_steps)
            r["repeat"] = rep
            rows.append(r)
            print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)

    n = len(rows)
    wins = sum(r["tier"] != "miss" for r in rows)
    checkins = sum(r["outcome"] == "checkin" for r in rows)
    print(
        f"\ntarget-driven RL ({args.policy.name}, {'greedy' if args.greedy else 'sampled'}): "
        f"{wins}/{n} reached the goal ({wins / n:.0%}); mean points "
        f"{np.mean([r['points'] for r in rows]):.2f}; mean SPL "
        f"{np.mean([r['spl'] for r in rows]):.3f} (successes only: "
        f"{np.mean([r['spl_strict'] for r in rows]):.3f}); checked in {checkins}/{n}; mean final "
        f"distance {np.mean([r['distance'] for r in rows]):.2f} m"
    )
    print(
        f"classical (source/nav, same mazes): {CLASSICAL['successes']} "
        f"({CLASSICAL['success_rate']:.0%}); mean points {CLASSICAL['points']:.2f}; "
        f"mean SPL {CLASSICAL['spl']:.3f}"
    )
    print("(mean SPL is source/evaluate.py's: it counts the SPL of every check-in, hit or miss)")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
