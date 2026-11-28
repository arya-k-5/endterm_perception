"""
Autonomous agent: map the maze from the exploration drives, find the goal from its photos,
and drive there.

    uv run source/my_agent.py --challenge <id>      # on the server, one attempt
    uv run source/my_agent.py --local 7             # on your machine, maze 7, free
    uv run source/evaluate.py --seeds 7,8,11        # headless, scored against ground truth

How it works (source/nav/):
  scan.py       a range scan from each frame: the floor is flat, so the row where a wall meets
                the floor gives its distance (single-view geometry)
  geometry.py   RootSIFT matching, metric visual odometry on keypoints lifted with that depth
  manhattan.py  walls are axis-aligned on a 0.2 m lattice: absolute heading (mod 90 deg) and
                position (mod 0.2 m) from each scan, without drift
  sfm.py        the exploration frames as a pose graph: sequential odometry, verified loop
  submaps.py    closures, segment clustering, robust least squares, then snapped to the lattice
  goal.py       the four goal photos voted onto the map
  lattice.py    the maze's cell graph and the cheapest route in ticks (what SPL counts)
  navigator.py  online tracking, planning and control

Everything the agent uses is on the kit's list: exploration data, the goal photos, the camera
frames and the step counts. The simulator's ground truth is only read by evaluate.py.
"""

from __future__ import annotations

from pathlib import Path

import cli
import cv2
import numpy as np
from nav import sfm
from nav.navigator import Navigator
from vis_nav_sdk import Action, Agent, Observation, Result, SessionInfo, run

ROOT = Path(__file__).resolve().parents[1]


class MyAgent(Agent):
    def __init__(self, data_dir: Path) -> None:
        # Before anything touches the server: build (or load) the map. A crash here costs no
        # attempt. The first build of a maze takes a few minutes; it is cached in cache/.
        self.data_dir = data_dir
        self.emap = sfm.build(data_dir, ROOT / "cache" / f"map-{data_dir.name}")
        self.nav = Navigator(self.emap)
        print(f"map: {len(self.emap.poses)} frames, {int(self.nav.lattice.free.sum())} open cells")

    def setup(self, info: SessionInfo) -> None:
        # Once per session (and once with random frames for the pre-flight check).
        self.nav.start(list(info.targets))
        g = self.nav.goal
        if g is not None:
            print(
                f"goal: ({g.pose[0]:.2f}, {g.pose[1]:.2f}) m, {np.degrees(g.pose[2]):.0f} deg; "
                f"{g.votes} votes, runner-up {g.runner_up:.0f}"
            )

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        action, ticks = self.nav.act(obs.image)
        if action & int(Action.QUIT):
            # Nothing better to do than score where we stand: a quit scores nothing anyway.
            return Action.CHECKIN
        if action & int(Action.CHECKIN):
            return Action.CHECKIN
        ticks = max(1, min(ticks, obs.steps_left))
        return Action(action), ticks

    def finish(self, result: Result | None) -> None:
        s = self.nav.status
        print(f"finished: mode {s.mode}, bumps {s.bumps}, replans {s.replans}")

    def hud(self) -> list[str]:
        p, s, g = self.nav.pose, self.nav.status, self.nav.goal
        lines = [
            f"{s.mode}   pose ({p.x:.2f}, {p.y:.2f}) {np.degrees(p.th):.0f} deg   fit {s.fit:.2f}"
        ]
        if g is not None:
            d = np.hypot(g.pose[0] - p.x, g.pose[1] - p.y)
            lines.append(f"goal {d:.2f} m away   route {len(s.route)} cells   bumps {s.bumps}")
        return lines

    def panel(self) -> list:
        return [(self._map_tile(), "map · route · goal")]

    def _map_tile(self, size: int = 240) -> np.ndarray:
        grid, lat = self.emap.grid, self.nav.lattice
        img = np.full((grid.n, grid.n, 3), 90, np.uint8)
        img[grid.free] = (235, 235, 235)
        img[grid.occupied] = (30, 30, 30)

        def px(xy):
            c = grid.to_cell(np.asarray(xy, float)[None])[0]
            return int(c[0]), int(c[1])

        route = self.nav.status.route
        for a, b in zip(route[:-1], route[1:], strict=True):
            cv2.line(img, px(lat.centre(a)), px(lat.centre(b)), (255, 160, 60), 3)
        if self.nav.goal is not None:
            cv2.circle(img, px(self.nav.goal.pose[:2]), 7, (60, 200, 60), -1)
        p = self.nav.pose
        cv2.circle(img, px((p.x, p.y)), 6, (60, 60, 230), -1)
        tip = (p.x + 0.25 * np.cos(p.th), p.y + 0.25 * np.sin(p.th))
        cv2.line(img, px((p.x, p.y)), px(tip), (60, 60, 230), 3)
        img = img[::-1]  # +y up
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(MyAgent(data), cli.challenge(args), **cli.run_options(args))
