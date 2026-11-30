"""
Facts about local mazes that decide the design: exploration size, goal distance, oracle ticks,
and how much of the maze (and of the oracle's route) the three drives pass through.

    uv run tools/maze_facts.py --seeds 1-4 --size 99

Reads the truth (evaluation only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

import mazes  # noqa: E402
import vis_nav_sim as sim  # noqa: E402
from evaluate import seeds_arg  # noqa: E402


def bfs_route(occ: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list:
    """A shortest 4-connected route of (row, col) cells through open cells."""
    prev = {start: None}
    frontier = [start]
    while frontier and goal not in prev:
        nxt = []
        for r, c in frontier:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (r + dr, c + dc)
                inside = 0 <= n[0] < occ.shape[0] and 0 <= n[1] < occ.shape[1]
                if inside and not occ[n] and n not in prev:
                    prev[n] = (r, c)
                    nxt.append(n)
        frontier = nxt
    route, at = [], goal if goal in prev else None
    while at is not None:
        route.append(at)
        at = prev[at]
    return route[::-1]


def facts(textures, seed: int, size: int) -> dict:
    t0 = time.time()
    _, truth = mazes.record(textures, seed, size)
    record_s = time.time() - t0
    world = mazes.simulator(textures, seed, size)
    cell = world.cell_size
    occ = world.occupancy
    open_cells = int((~occ).sum())
    driven: set[tuple[int, int]] = set()
    frames = 0
    for traj in sorted(truth.glob("traj_*")):
        poses = json.loads((traj / "poses.json").read_text())
        frames += len(poses)
        driven.update((round(y / cell), round(x / cell)) for x, y, _ in poses)
    route = bfs_route(occ, tuple(world.spawn_cell), tuple(world.target_cell))
    sx, sy, _ = world.spawn
    tx, ty, _ = world.target
    return {
        "maze": mazes.name(seed, size),
        "frames": frames,
        "record_s": round(record_s, 1),
        "open_cells": open_cells,
        "driven_cells": len(driven),
        "driven_share": round(len(driven) / open_cells, 3),
        "goal_m": round(math.hypot(tx - sx, ty - sy), 2),
        "route_cells": len(route),
        "route_driven_share": round(sum(c in driven for c in route) / max(len(route), 1), 3),
        "oracle_ticks": world.oracle_steps,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=seeds_arg, default=seeds_arg("1-4"))
    p.add_argument("--size", type=int, default=99)
    args = p.parse_args()
    textures = sim.Textures.find()
    rows = []
    for seed in args.seeds:
        r = facts(textures, seed, args.size)
        rows.append(r)
        print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    for k in ("frames", "driven_share", "goal_m", "route_driven_share", "oracle_ticks"):
        print(f"{k}: median {np.median([r[k] for r in rows])}")


if __name__ == "__main__":
    main()
