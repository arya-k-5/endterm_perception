"""
Score the navigation agent headless on local mazes, against the simulator's ground truth.

    uv run source/evaluate.py --seeds 7,8,11            # the default 31 x 31 mazes
    uv run source/evaluate.py --seeds 21 --size 71      # bigger mazes (5x the area)
    uv run source/evaluate.py --seeds 20-30 --csv runs.csv

For each seed: record the exploration data the way a challenge hands it out (three drives, a
frame every five ticks) if it is not there yet, build the map, then run the agent from the
spawn with motion noise on and score its check-in with the course's default rubric. The true
pose is only read for the report (localization error), never by the agent.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import vis_nav_sim as sim  # noqa: E402
from nav import sfm  # noqa: E402
from nav.navigator import Navigator  # noqa: E402
from vis_nav_sdk import Action  # noqa: E402
from vis_nav_sdk.local import score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def seeds_arg(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def exploration(textures, seed: int, size: int, root: Path) -> Path:
    path = root / (f"local-{seed}" if size == 31 else f"local-{seed}-{size}")
    if not (path / "target.jpg").exists():
        world = sim.Simulator(
            textures, seed, motion_noise=sim.DEFAULT_NOISE, motion_seed=seed, rows=size, cols=size
        )
        world.record(path, routes=3, seed=seed, capture_every=5)
    return path


def run_one(
    textures,
    seed: int,
    size: int,
    *,
    data_root: Path,
    cache_root: Path,
    motion_seed: int,
    max_steps: int,
    verbose: bool,
) -> dict:
    data = exploration(textures, seed, size, data_root)
    t0 = time.time()
    emap = sfm.build(data, cache_root / data.name, progress=verbose)
    nav = Navigator(emap)
    build_s = time.time() - t0

    world = sim.Simulator(
        textures,
        seed,
        motion_noise=sim.DEFAULT_NOISE,
        motion_seed=motion_seed,
        rows=size,
        cols=size,
    )
    sx, sy, _ = world.spawn
    tx, ty, tyaw = world.target
    t1 = time.time()
    nav.start(list(world.targets()))
    goal_err = None
    if nav.goal is not None:
        goal_err = float(np.hypot(nav.goal.pose[0] - (tx - sx), nav.goal.pose[1] - (ty - sy)))
    image = world.initial_frame()
    steps = 0
    loc_err = []
    outcome = "budget"
    while steps < max_steps:
        action, ticks = nav.act(image)
        x, y, yaw = world.pose()
        loc_err.append(float(np.hypot(nav.pose.x - (x - sx), nav.pose.y - (y - sy))))
        if action & int(Action.CHECKIN):
            outcome = "checkin"
            break
        if action & int(Action.QUIT):
            outcome = nav.status.mode
            break
        ticks = max(1, min(ticks, max_steps - steps))
        image = world.step(action, ticks)[-1]
        steps += ticks
    dist, head = world.distance_heading()
    oracle = world.shortest_path["oracle_steps"]
    spl = min(1.0, oracle / max(steps, 1)) if outcome == "checkin" else 0.0
    tier, points, _ = score(dist, head, spl) if outcome == "checkin" else ("miss", 0.0, {})
    if outcome == "checkin" and (dist > 0.2 or head > 20):
        tier, points = "miss", 0.0
    return {
        "seed": seed,
        "size": size,
        "outcome": outcome,
        "tier": tier,
        "points": points,
        "distance": round(dist, 3),
        "heading": round(head, 1),
        "steps": steps,
        "oracle": oracle,
        "spl": round(spl, 3),
        "goal_err": None if goal_err is None else round(goal_err, 3),
        "loc_err_median": round(float(np.median(loc_err)), 3) if loc_err else None,
        "loc_err_max": round(float(np.max(loc_err)), 3) if loc_err else None,
        "bumps": nav.status.bumps,
        "replans": nav.status.replans,
        "build_s": round(build_s, 1),
        "run_s": round(time.time() - t1, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seeds", type=seeds_arg, default=seeds_arg("7,8,11"))
    p.add_argument("--size", type=int, default=31, help="maze rows = cols (31 is the default maze)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--cache-root", type=Path, default=ROOT / "cache")
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--motion-seed", type=int, default=1234)
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    textures = sim.Textures.find()
    rows = []
    for seed in args.seeds:
        r = run_one(
            textures,
            seed,
            args.size,
            data_root=args.data_root,
            cache_root=args.cache_root,
            motion_seed=args.motion_seed + seed,
            max_steps=args.max_steps,
            verbose=args.verbose,
        )
        rows.append(r)
        print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    scored = [r for r in rows if r["tier"] != "miss"]
    print(
        f"\n{len(scored)}/{len(rows)} reached the goal; mean points "
        f"{np.mean([r['points'] for r in rows]):.2f}; "
        f"mean SPL {np.mean([r['spl'] for r in rows]):.3f}"
    )
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
