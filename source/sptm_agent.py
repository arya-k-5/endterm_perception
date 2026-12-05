"""
The SfM agent: map the maze from the exploration drives, find the goal, plan by ticks, drive.

    uv run source/sptm_agent.py --local 7
    uv run source/evaluate.py --agent source/sptm_agent.py --seeds 7,8,11

Before the session (in ``make_agent``, nothing touches the server):
1. the map: every exploration frame's pose (drive tracks, loop closures, pose graph), and the
   maze's walls on its 0.4 m lattice (sptm/mapping.py, sptm/wallmap.py);
2. the goal's pose from ``target.jpg``, its four views (sptm/goal.py);
3. the cheapest route in ticks from the spawn (sptm/planner.py).

During the session: after each short command the localiser tracks the pose (odometry, then a
fit to the wall map: sptm/localiser.py) and the controller decides the next command
(sptm/controller.py), up to the check-in at the goal.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sptm import goal as goal_mod  # noqa: E402
from sptm import planner, wallmap  # noqa: E402
from sptm.controller import Controller  # noqa: E402
from sptm.features import backend, cache_name  # noqa: E402
from sptm.localiser import Localiser  # noqa: E402
from sptm.mapping import build_map  # noqa: E402
from vis_nav_sdk import Action, Agent, Observation, Result, SessionInfo, run  # noqa: E402

ACTIONS = {
    "FORWARD": Action.FORWARD,
    "LEFT": Action.LEFT,
    "RIGHT": Action.RIGHT,
    "CHECKIN": Action.CHECKIN,
}
TARGETS_MATCH = 15.0
"""Mean absolute grey difference under which the session's goal views are target.jpg's."""


class SfmAgent(Agent):
    def __init__(self, data_dir: Path, cache_dir: Path | None = None) -> None:
        t0 = time.time()
        self.data_dir = Path(data_dir)
        cache = (
            Path(cache_dir) / cache_name()
            if cache_dir
            else self.data_dir.parent.parent / "cache" / self.data_dir.name / cache_name()
        )
        self.map = build_map(self.data_dir, cache)
        self.walls = wallmap.build(
            self.map.poses, [wallmap.floor_rows_cached(d, cache) for d in self.map.drives]
        )
        self.field = goal_mod.WallField(self.walls)
        self.poses = np.concatenate(self.map.poses)
        self.nodes = [(d, k) for d, p in enumerate(self.map.poses) for k in range(len(p))]
        self.views = goal_mod.load_views(self.data_dir)
        self.goal = self._localise(self.views)
        self.plan = (
            planner.plan(self.walls, np.zeros(3), self.goal) if self.goal is not None else None
        )
        self.build_s = time.time() - t0
        self.stats: dict = {}

    def _localise(self, views):
        est = goal_mod.localise(
            views, self.walls, self.poses, self.nodes, lambda d, k: self.map.drives[d].image(k)
        )
        return est.pose

    def setup(self, info: SessionInfo) -> None:
        # the session's goal views should be target.jpg's; localise again only if not
        same = all(
            float(np.abs(t.astype(float) - v.astype(float)).mean()) < TARGETS_MATCH
            for t, v in zip(info.targets, self.views, strict=True)
        )
        if not same and info.session_id != "preflight":
            self.views = [np.asarray(t) for t in info.targets]
            self.goal = self._localise(self.views)
            self.plan = (
                planner.plan(self.walls, np.zeros(3), self.goal) if self.goal is not None else None
            )
        self.localiser = Localiser(self.field)
        self.controller = (
            Controller(self.plan.waypoints(), self.goal, np.zeros(3)) if self.plan else None
        )
        self.last: str | None = None
        self.last_ticks = 0
        self.stats = {
            "fixes": 0,
            "frames": 0,
            "planned_ticks": round(self.plan.ticks) if self.plan else -1,
        }

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        if self.controller is None:
            return Action.QUIT
        if self.last is None:
            self.localiser.reset(obs.image)
        else:
            self.localiser.update(obs.image, self.last, self.last_ticks)
        self.stats["frames"] += 1
        self.stats["fixes"] += int(bool(self.localiser.last_fix and self.localiser.last_fix.used))
        cmd = self.controller.decide(self.localiser.pose)
        if cmd.label == "CHECKIN":
            return Action.CHECKIN
        self.last = cmd.label
        self.last_ticks = cmd.ticks
        return ACTIONS[cmd.label], min(cmd.ticks, max(1, obs.steps_left))

    def pose(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.localiser.pose)

    def report(self) -> dict:
        s = dict(self.stats)
        s["fix_rate"] = round(s["fixes"] / max(1, s["frames"]), 2)
        s["features"] = backend()
        s.pop("fixes")
        return s

    def finish(self, result: Result | None) -> None:
        pass

    def hud(self) -> list[str]:
        x, y, th = self.localiser.pose
        return [f"pose {x:+.2f} {y:+.2f} {np.degrees(th):+.0f} deg"]


def make_agent(data_dir: Path, cache_dir: Path | None = None) -> SfmAgent:
    return SfmAgent(data_dir, cache_dir)


if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(SfmAgent(data), cli.challenge(args), **cli.run_options(args))
