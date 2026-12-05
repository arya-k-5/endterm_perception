"""
Plans on the wall map against the oracle: ticks to the true goal and to the estimated one.

    uv run tools/plan_check.py --maze local-7

Reads the truth (evaluation only).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

import mazes  # noqa: E402
from goal_check import true_goal  # noqa: E402
from sptm import goal, planner, wallmap  # noqa: E402
from sptm.features import cache_name  # noqa: E402
from sptm.mapping import build_map  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", default="local-7")
    args = p.parse_args()
    import vis_nav_sim as sim

    parts = args.maze.split("-")
    seed, size = int(parts[1]), int(parts[2]) if len(parts) > 2 else 31
    oracle = mazes.simulator(sim.Textures.find(), seed, size).oracle_steps
    cache = ROOT / "cache" / args.maze / cache_name()
    m = build_map(ROOT / "data" / args.maze, cache)
    wm = wallmap.build(m.poses, [wallmap.floor_rows_cached(d, cache) for d in m.drives])
    tg = true_goal(args.maze)
    poses = np.concatenate(m.poses)
    nodes = [(d, k) for d, pp in enumerate(m.poses) for k in range(len(pp))]
    est = goal.localise(
        goal.load_views(ROOT / "data" / args.maze),
        wm,
        poses,
        nodes,
        lambda d, k: m.drives[d].image(k),
    )
    for name, gp in (("true goal", tg), ("estimated goal", est.pose)):
        t0 = time.time()
        pl = planner.plan(wm, np.zeros(3), gp)
        dt = time.time() - t0
        if pl is None:
            print(f"{args.maze} {name}: no route")
            continue
        print(
            f"{args.maze} {name}: {pl.ticks:.0f} ticks vs oracle {oracle} ({pl.ticks / oracle:.3f}), "
            f"{len(pl.cells)} cells ({pl.narrow} narrow), planned in {dt * 1000:.0f} ms"
        )


if __name__ == "__main__":
    main()
