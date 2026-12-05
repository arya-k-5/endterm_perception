"""
The goal pose from its four views against the truth.

    uv run tools/goal_check.py --maze local-7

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

import mazes  # noqa: E402
from sptm import goal, wallmap  # noqa: E402
from sptm.features import cache_name  # noqa: E402
from sptm.mapping import build_map  # noqa: E402
from sptm.trajectory import wrap  # noqa: E402


def true_goal(maze: str) -> np.ndarray:
    import vis_nav_sim as sim

    parts = maze.split("-")
    seed, size = int(parts[1]), int(parts[2]) if len(parts) > 2 else 31
    w = mazes.simulator(sim.Textures.find(), seed, size)
    sx, sy, syaw = w.spawn
    tx, ty, tyaw = w.target
    c, s = np.cos(-syaw), np.sin(-syaw)
    dx, dy = tx - sx, ty - sy
    return np.array([c * dx - s * dy, s * dx + c * dy, float(wrap(tyaw - syaw))])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", default="local-7")
    args = p.parse_args()
    cache = ROOT / "cache" / args.maze / cache_name()
    m = build_map(ROOT / "data" / args.maze, cache)
    wm = wallmap.build(m.poses, [wallmap.floor_rows_cached(d, cache) for d in m.drives])
    poses = np.concatenate(m.poses)
    nodes = [(d, k) for d, p in enumerate(m.poses) for k in range(len(p))]
    t1 = time.time()
    est = goal.localise(
        goal.load_views(ROOT / "data" / args.maze),
        wm,
        poses,
        nodes,
        lambda d, k: m.drives[d].image(k),
    )
    t2 = time.time()
    truth = true_goal(args.maze)
    if est.pose is None:
        print(f"{args.maze}: no goal found")
        return
    e = np.hypot(*(est.pose[:2] - truth[:2]))
    eh = np.degrees(abs(wrap(est.pose[2] - truth[2])))
    print(
        f"{args.maze}: goal error {e:.3f} m, {eh:.1f} deg; appearance margin {est.margin:.2f}; "
        f"localised in {t2 - t1:.0f} s"
    )
    for c in est.candidates[:6]:
        ce = np.hypot(*(c.pose[:2] - truth[:2]))
        print(
            f"   candidate geo {c.geometric:.3f} app {c.appearance:.0f} views {c.views_matched} "
            f"err {ce:.2f} m {np.degrees(abs(wrap(c.pose[2] - truth[2]))):.0f} deg"
        )


if __name__ == "__main__":
    main()
