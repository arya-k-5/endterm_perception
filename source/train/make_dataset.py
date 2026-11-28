"""
Labelled place-recognition data from the local simulator.

    uv run source/train/make_dataset.py --seeds 100-299 --out data/place
    uv run source/train/make_dataset.py --seeds 100-101 --frames-per-seed 200 --out data/place_tiny

For every training maze seed this drives the robot (with the challenge's motion noise) along
two kinds of routes, closing the loop on the true pose so it never hits a wall:

    explore   a depth-first sweep over free cells with backtracking, like the exploration
              drives the server hands out (long corridors, revisits from the other direction)
    random    shortest paths between random free cells

and adds two kinds of rendered views (``Simulator.render`` at any pose):

    render    random free poses, uniform yaw: fills headings the drives rarely see
    goal      goal-style sets: one pose, four views at yaw + 0/90/180/270 degrees

Layout (one directory per seed, so array-job shards never write the same file):

    <out>/seed_<s>/<kind>_<n>.jpg
    <out>/seed_<s>/meta.csv      seed,path,x,y,yaw,kind,route,step,goal_id,view

``path`` is relative to ``<out>``. ``yaw`` is radians CCW from +x, as ``Simulator.pose()``.
Seeds 7-30 are the evaluation mazes and are refused.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import vis_nav_sim as sim

EVAL_SEEDS = range(7, 31)
FIELDS = ["seed", "path", "x", "y", "yaw", "kind", "route", "step", "goal_id", "view"]
NEIGHBOURS = ((0, 1), (1, 0), (0, -1), (-1, 0))
TURN_TICK = sim.ANGULAR_SPEED * sim.TICK_SECONDS  # 0.06 rad per tick
MOVE_TICK = sim.LINEAR_SPEED * sim.TICK_SECONDS  # 0.03 m per tick


def parse_seeds(spec: str) -> list[int]:
    """``"100-299"``, ``"100,105,110"`` or a mix like ``"100-120,150"``."""
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(part))
    bad = sorted(s for s in seeds if s in EVAL_SEEDS)
    if bad:
        raise SystemExit(f"seeds {bad} are reserved for evaluation (7-30); pick others")
    return seeds


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Driver:
    """One maze: drives routes with a pose-feedback controller and writes frames."""

    def __init__(self, textures: sim.Textures, seed: int, out: Path, args: argparse.Namespace):
        self.seed = seed
        self.args = args
        self.rng = np.random.default_rng(seed * 7919 + 17)
        self.world = sim.Simulator(
            textures,
            seed,
            motion_noise=sim.DEFAULT_NOISE,
            motion_seed=int(self.rng.integers(0, 2**31)),
        )
        self.cs = self.world.cell_size
        self.free = ~self.world.occupancy
        self.free_cells = [tuple(c) for c in np.argwhere(self.free)]
        self.dir = out / f"seed_{seed}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.out = out
        self.rows: list[dict] = []
        self.count: dict[str, int] = {}
        self.decisions = 0

    # -- grid helpers (cell = (row, col); x = col * cs, y = row * cs)

    def centre(self, cell: tuple[int, int]) -> tuple[float, float]:
        return cell[1] * self.cs, cell[0] * self.cs

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return int(round(y / self.cs)), int(round(x / self.cs))

    def neighbours(self, cell: tuple[int, int]):
        r, c = cell
        for dr, dc in NEIGHBOURS:
            n = (r + dr, c + dc)
            if 0 <= n[0] < self.free.shape[0] and 0 <= n[1] < self.free.shape[1] and self.free[n]:
                yield n

    def bfs(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
        prev = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            if cell == goal:
                break
            for n in self.neighbours(cell):
                if n not in prev:
                    prev[n] = cell
                    queue.append(n)
        if goal not in prev:
            return []
        path = [goal]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        return path[::-1]

    def dfs_route(self, start: tuple[int, int]) -> list[tuple[int, int]]:
        """Visit every reachable cell depth first, neighbours in random order; the route
        includes the backtracking moves, so corridors are seen in both directions."""
        route, stack, seen = [start], [start], {start}
        while stack:
            options = [n for n in self.neighbours(stack[-1]) if n not in seen]
            if options:
                n = options[self.rng.integers(len(options))]
                seen.add(n)
                stack.append(n)
                route.append(n)
            else:
                stack.pop()
                if stack:
                    route.append(stack[-1])
        return route

    # -- writing

    def save(self, frame: np.ndarray, pose, kind: str, **extra) -> None:
        n = self.count.get(kind, 0)
        self.count[kind] = n + 1
        name = f"{kind}_{n:06d}.jpg"
        (self.dir / name).write_bytes(self.world.jpeg(frame, quality=self.args.jpeg_quality))
        x, y, yaw = pose
        row = dict.fromkeys(FIELDS, "")
        row.update(seed=self.seed, path=f"{self.dir.name}/{name}", x=f"{x:.4f}", y=f"{y:.4f}",
                   yaw=f"{wrap(yaw):.4f}", kind=kind)
        row.update({k: v for k, v in extra.items()})
        self.rows.append(row)

    # -- driving

    def follow(self, cells: list[tuple[int, int]], route_id: int, kind: str, budget: int) -> int:
        """Drive through cell centres; save every ``capture_every``-th decision's frame.
        Returns how many frames were saved (stops at ``budget``)."""
        ticks, every = self.args.ticks, self.args.capture_every
        saved = 0
        step = 0
        for cell in cells[1:]:
            wx, wy = self.centre(cell)
            stuck = 0
            for _ in range(60):  # decisions per waypoint, generous
                x, y, yaw = self.world.pose()
                dx, dy = wx - x, wy - y
                dist = math.hypot(dx, dy)
                if dist < 0.04:
                    break
                err = wrap(math.atan2(dy, dx) - yaw)
                # turn in place until roughly facing the waypoint, then drive
                if abs(err) > math.radians(12) or (dist < 0.08 and abs(err) > math.radians(45)):
                    action = sim.LEFT if err > 0 else sim.RIGHT
                    repeat = max(1, min(ticks, round(abs(err) / TURN_TICK)))
                else:
                    action = sim.FORWARD
                    repeat = max(1, min(ticks, round(dist / MOVE_TICK)))
                frame = self.world.step(action, repeat)[-1]
                self.decisions += 1
                step += 1
                pose = self.world.pose()
                if math.hypot(pose[0] - x, pose[1] - y) < 1e-4 and action == sim.FORWARD:
                    stuck += 1
                    if stuck > 3:  # pinned against something: back off and drop this waypoint
                        self.world.step(sim.BACKWARD, ticks)
                        break
                if step % every == 0:
                    self.save(frame, pose, kind, route=route_id, step=step)
                    saved += 1
                    if saved >= budget:
                        return saved
            else:
                return saved  # could not reach a waypoint; give up this route
        return saved

    def run(self) -> None:
        args = self.args
        n_render = int(round(args.frames_per_seed * args.render_frac))
        n_drive = args.frames_per_seed - n_render
        route_id = 0
        explore_budget = int(n_drive * args.explore_frac)
        # exploration-like sweeps, each from a fresh spawn of the robot
        while sum(self.count.get(k, 0) for k in ("explore",)) < explore_budget:
            start = self.cell_of(*self.world.pose()[:2])
            left = explore_budget - self.count.get("explore", 0)
            got = self.follow(self.dfs_route(start), route_id, "explore", left)
            route_id += 1
            if got == 0:
                break
        # random point-to-point routes
        failures = 0
        while self.count.get("random", 0) < n_drive - self.count.get("explore", 0):
            start = self.cell_of(*self.world.pose()[:2])
            goal = self.free_cells[self.rng.integers(len(self.free_cells))]
            path = self.bfs(start, goal) if self.free[start] else []
            if len(path) < 2:
                failures += 1
                if failures > 50:
                    break
                self.world.reset(motion_seed=int(self.rng.integers(0, 2**31)))
                continue
            left = n_drive - self.count.get("explore", 0) - self.count.get("random", 0)
            self.follow(path, route_id, "random", left)
            route_id += 1
        # rendered views at random free poses
        for _ in range(n_render):
            x, y, yaw = self.random_pose()
            self.save(self.world.render(x, y, yaw), (x, y, yaw), "render")
        # goal-style four-view sets
        for g in range(args.goal_sets_per_seed):
            x, y, yaw = self.random_pose()
            for v in range(4):
                a = yaw + v * math.pi / 2
                self.save(self.world.render(x, y, a), (x, y, a), "goal", goal_id=g, view=v)

    def random_pose(self) -> tuple[float, float, float]:
        cell = self.free_cells[self.rng.integers(len(self.free_cells))]
        cx, cy = self.centre(cell)
        j = self.args.pose_jitter
        return (cx + self.rng.uniform(-j, j), cy + self.rng.uniform(-j, j),
                self.rng.uniform(-math.pi, math.pi))

    def write_meta(self) -> None:
        with (self.dir / "meta.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1] if __doc__ else None,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="100-299", help="e.g. 100-299 or 100,101 (never 7-30)")
    p.add_argument("--out", type=Path, default=Path("data/place"))
    p.add_argument("--frames-per-seed", type=int, default=3000,
                   help="driven + rendered frames per maze (goal sets come on top)")
    p.add_argument("--render-frac", type=float, default=0.3,
                   help="share of frames rendered at random free poses")
    p.add_argument("--explore-frac", type=float, default=0.6,
                   help="share of the driven frames from exploration sweeps (rest: random routes)")
    p.add_argument("--goal-sets-per-seed", type=int, default=40)
    p.add_argument("--ticks", type=int, default=4, help="max ticks per decision")
    p.add_argument("--capture-every", type=int, default=3, help="save every k-th decision")
    p.add_argument("--pose-jitter", type=float, default=0.07,
                   help="metres of random offset from a cell centre for rendered poses")
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true", help="redo seeds that already have meta.csv")
    args = p.parse_args(argv)

    seeds = parse_seeds(args.seeds)[args.shard :: args.num_shards]
    textures = sim.Textures.find()
    print(f"shard {args.shard}/{args.num_shards}: {len(seeds)} seeds, {textures}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        if (args.out / f"seed_{seed}" / "meta.csv").exists() and not args.overwrite:
            print(f"seed {seed}: already done, skipping", flush=True)
            continue
        t0 = time.time()
        driver = Driver(textures, seed, args.out, args)
        driver.run()
        driver.write_meta()
        print(f"seed {seed}: {dict(driver.count)} in {time.time() - t0:.1f}s "
              f"({driver.decisions} decisions)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
