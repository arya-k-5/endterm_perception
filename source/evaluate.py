"""
Score an agent headless on local mazes against the simulator's truth, and count the ways it
wastes ticks.

    uv run source/evaluate.py --agent source/my_agent.py --seeds 7,8,11 --size 31
    uv run source/evaluate.py --agent source/my_agent.py --seeds 1-6 --size 99 --jobs 3

The agent script defines ``make_agent(data_dir, cache_dir)`` returning a ``vis_nav_sdk.Agent``;
it is driven through ``setup``/``act`` the way ``run()`` drives it. Per run:

    outcome      checkin / quit / budget
    points, spl  the course's default rubric; a check-in counts only within 0.2 m and 20 deg
    ticks/oracle ticks used over the oracle's shortest route (turns included)
    bumps        FORWARD/BACKWARD moves that covered under a third of the commanded distance
    reversals    moves that undo the previous one (LEFT after RIGHT, BACKWARD after FORWARD)
    rev_ticks    ticks spent on those reversals
    revisits     re-entries into a 0.2 m cell the robot had left earlier (loops)
    closest      closest approach to the goal during the run
    last_metre   ticks spent within 0.5 m of the goal before the run ended

If the agent has ``pose()`` returning (x, y, yaw) in its map frame (origin at the first frame
of drive 0, which is the spawn, x along its heading), the median and max tracking error are
reported too. The truth is read only here, never by the agent.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mazes  # noqa: E402
import vis_nav_sim as sim  # noqa: E402
from vis_nav_sdk import Action  # noqa: E402
from vis_nav_sdk.agent import decide  # noqa: E402
from vis_nav_sdk.local import score  # noqa: E402
from vis_nav_sdk.session import Camera, Limits, Observation, SessionInfo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OPPOSITE = {
    int(Action.FORWARD): int(Action.BACKWARD),
    int(Action.BACKWARD): int(Action.FORWARD),
    int(Action.LEFT): int(Action.RIGHT),
    int(Action.RIGHT): int(Action.LEFT),
}


def seeds_arg(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def load_agent_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"agent_{path.stem}", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "make_agent"):
        raise SystemExit(f"{path} has no make_agent(data_dir, cache_dir)")
    return module


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def run_one(
    textures,
    seed: int,
    size: int,
    agent_path: Path,
    *,
    max_steps: int,
    motion_seed: int,
    root: Path = ROOT,
    capture_every: int = mazes.CAPTURE_EVERY,
) -> dict:
    data, _ = mazes.record(textures, seed, size, root, capture_every)
    t0 = time.time()
    agent = load_agent_module(agent_path).make_agent(data, root / "cache" / data.name)
    build_s = time.time() - t0

    world = mazes.simulator(textures, seed, size, motion_seed)
    sx, sy, syaw = world.spawn
    tx, ty, _ = world.target
    cell = world.cell_size
    info = SessionInfo(
        session_id=f"eval-{seed}",
        challenge={"id": f"local:{seed}", "name": data.name, "local": True},
        camera=Camera(world.width, world.height, "bgr", "raw", world.intrinsic_matrix),
        limits=Limits(max_steps, sim.MAX_REPEAT, 0, None, 120, 300, 3600),
        targets=world.targets(),
    )

    def to_map(x: float, y: float, yaw: float) -> tuple[float, float, float]:
        dx, dy = x - sx, y - sy
        c, s = math.cos(-syaw), math.sin(-syaw)
        return c * dx - s * dy, s * dx + c * dy, _wrap(yaw - syaw)

    t1 = time.time()
    agent.setup(info)
    image = world.initial_frame()
    steps = waits = bumps = reversals = rev_ticks = revisits = last_metre = 0
    closest = float(world.distance_heading()[0])
    track_err: list[float] = []
    visited: set[tuple[int, int]] = set()
    here = (round(sx / cell), round(sy / cell))
    prev_action = 0
    outcome = "budget"
    while steps < max_steps:
        action, repeat = decide(agent.act(Observation(image, steps, max_steps - steps)), 1)
        if callable(getattr(agent, "pose", None)):
            px, py, _ = agent.pose()
            mx, my, _ = to_map(*world.pose())
            track_err.append(math.hypot(px - mx, py - my))
        if action & int(Action.CHECKIN):
            outcome = "checkin"
            break
        if action & int(Action.QUIT):
            outcome = "quit"
            break
        if repeat == 0 or action == 0:
            waits += 1
            if waits > 1000:
                outcome = "stuck"
                break
            continue
        repeat = max(1, min(repeat, sim.MAX_REPEAT, max_steps - steps))
        before = world.pose()
        image = world.step(action, repeat)[-1]
        after = world.pose()
        steps += repeat
        if action in (int(Action.FORWARD), int(Action.BACKWARD)):
            moved = math.hypot(after[0] - before[0], after[1] - before[1])
            if moved < sim.LINEAR_SPEED * sim.TICK_SECONDS * repeat / 3:
                bumps += 1
        if OPPOSITE.get(action) == prev_action:
            reversals += 1
            rev_ticks += repeat
        prev_action = action
        new = (round(after[0] / cell), round(after[1] / cell))
        if new != here:
            visited.add(here)
            if new in visited:
                revisits += 1
            here = new
        d = float(world.distance_heading()[0])
        closest = min(closest, d)
        if d < 0.5:
            last_metre += repeat
    dist, head = world.distance_heading()
    oracle = world.oracle_steps
    reached = outcome == "checkin" and dist <= 0.2 and head <= 20
    spl = min(1.0, oracle / max(steps, 1)) if reached else 0.0
    points = score(dist, head, spl)[1] if reached else 0.0
    row = {
        "maze": data.name,
        "outcome": outcome,
        "reached": int(reached),
        "points": round(points, 2),
        "spl": round(spl, 3),
        "distance": round(dist, 3),
        "heading": round(head, 1),
        "ticks": steps,
        "oracle": oracle,
        "ticks_over_oracle": round(steps / oracle, 2),
        "bumps": bumps,
        "reversals": reversals,
        "rev_ticks": rev_ticks,
        "revisits": revisits,
        "closest": round(closest, 3),
        "last_metre": last_metre,
        "track_med": round(float(np.median(track_err)), 3) if track_err else "",
        "track_max": round(float(np.max(track_err)), 3) if track_err else "",
        "build_s": round(build_s, 1),
        "run_s": round(time.time() - t1, 1),
    }
    report = getattr(agent, "report", None)
    if callable(report):
        row.update(report())
    return row


_TEXTURES = None


def _job(kwargs: dict) -> dict:
    global _TEXTURES
    if _TEXTURES is None:
        _TEXTURES = sim.Textures.find()
    return run_one(_TEXTURES, **kwargs)


def summarise(rows: list[dict]) -> str:
    def mean(k):
        return float(np.mean([r[k] for r in rows]))

    return (
        f"{sum(r['reached'] for r in rows)}/{len(rows)} reached; mean points {mean('points'):.2f}; "
        f"mean SPL {mean('spl'):.3f}; ticks/oracle {mean('ticks_over_oracle'):.2f}; "
        f"bumps {sum(r['bumps'] for r in rows)}; reversals {sum(r['reversals'] for r in rows)} "
        f"({sum(r['rev_ticks'] for r in rows)} ticks); revisits {sum(r['revisits'] for r in rows)}"
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--agent", type=Path, default=ROOT / "source" / "my_agent.py")
    p.add_argument("--seeds", type=seeds_arg, default=seeds_arg("7,8,11"))
    p.add_argument("--size", type=int, default=31, help="maze rows = cols (31 is the default)")
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--motion-seed", type=int, default=1234, help="plus the maze seed")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--capture-every",
        type=int,
        default=mazes.CAPTURE_EVERY,
        help="ticks between exploration frames (local default 5; server practice mazes 1)",
    )
    p.add_argument("--csv", type=Path, default=None)
    args = p.parse_args()

    jobs = [
        {
            "seed": s,
            "size": args.size,
            "agent_path": args.agent.resolve(),
            "max_steps": args.max_steps,
            "motion_seed": args.motion_seed + s,
            "capture_every": args.capture_every,
        }
        for s in args.seeds
    ]
    rows: list[dict] = []
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            for r in pool.map(_job, jobs):
                rows.append(r)
                print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    else:
        for job in jobs:
            r = _job(job)
            rows.append(r)
            print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    print("\n" + summarise(rows))
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
