"""
The wall map against the true maze: per lattice edge near the drives, wall / open / unknown.

    uv run tools/wallmap_check.py --maze local-7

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
from sptm import wallmap  # noqa: E402
from sptm.features import cache_name  # noqa: E402
from sptm.mapping import build_map  # noqa: E402


def true_edges(maze: str, wm: wallmap.WallMap):
    """True state (+1 open, -1 wall) of every edge in the wall map's extent, and whether the
    edge's two nodes are inside the maze."""
    import vis_nav_sim as sim

    parts = maze.split("-")
    seed, size = int(parts[1]), int(parts[2]) if len(parts) > 2 else 31
    w = mazes.simulator(sim.Textures.find(), seed, size)
    grid = w.grid
    sx, sy, syaw = w.spawn
    c, s = np.cos(syaw), np.sin(syaw)

    def cell_of(mx, my):
        x, y = sx + c * mx - s * my, sy + s * mx + c * my
        return int(round(y / w.cell_size)), int(round(x / w.cell_size))

    out = {}
    for name, arr, d in (("ex", wm.ex_wall, (1, 0)), ("ey", wm.ey_wall, (0, 1))):
        t = np.zeros(arr.shape, int)
        for ii in range(arr.shape[0]):
            for jj in range(arr.shape[1]):
                i, j = ii + wm.lo[0], jj + wm.lo[1]
                r, col = cell_of(0.4 * i + 0.2 * d[0], 0.4 * j + 0.2 * d[1])
                inside = 0 <= r < len(grid) and 0 <= col < len(grid[0])
                t[ii, jj] = (1 if grid[r][col] == "." else -1) if inside else -1
        out[name] = t
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", default="local-7")
    args = p.parse_args()
    cache = ROOT / "cache" / args.maze / cache_name()
    m = build_map(ROOT / "data" / args.maze, cache)
    t0 = time.time()
    rows = [wallmap.floor_rows_cached(d, cache) for d in m.drives]
    wm = wallmap.build(m.poses, rows)
    print(f"wall map built in {time.time() - t0:.0f} s")
    truth = true_edges(args.maze, wm)
    tot = {"open->open": 0, "open->wall": 0, "open->unknown": 0, "wall->wall": 0, "wall->open": 0}
    states = dict(zip(("ex", "ey"), wm.states(), strict=True))
    for name, (w_, o_) in (("ex", (wm.ex_wall, wm.ex_open)), ("ey", (wm.ey_wall, wm.ey_open))):
        est = states[name]
        t = truth[name]
        seen = (w_ + o_) > 0
        tot["open->open"] += int(((t == 1) & (est == 1)).sum())
        tot["open->wall"] += int(((t == 1) & (est == -1)).sum())
        tot["open->unknown"] += int(((t == 1) & (est == 0)).sum())
        tot["wall->wall"] += int(((t == -1) & (est == -1)).sum())
        tot["wall->open"] += int(((t == -1) & (est == 1) & seen).sum())
    print(
        f"{args.maze}: true open edges -> open {tot['open->open']}, wall {tot['open->wall']}, "
        f"unknown {tot['open->unknown']}; true walls -> wall {tot['wall->wall']}, open {tot['wall->open']}"
    )


if __name__ == "__main__":
    main()
