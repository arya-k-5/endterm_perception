"""
The online part: where the robot is, where to go next, and when it has arrived.

Tracking (every call):
  predict  from the command just sent -- 0.03 m per FORWARD tick, 3.44 deg per turn tick
           (measured noise: a few percent forward, a fraction of a degree per turn); a forward
           command that leaves the view unchanged ran into a wall and moved nothing;
  heading  the Manhattan wall-yaw fold nearest the prediction (`manhattan.track_yaw`), with
           the keypoint shifts against the previous frame to catch a bump that spun the robot;
  position scan-to-map matching with the heading held, fused with the prediction.

Planning: the cell lattice of the map (`lattice.py`), cost in ticks (forward + turning, what
SPL counts), re-planned when the robot is off its route or a passage turned out blocked.

Control: turn in place to face the next corner, then drive straight in bursts of at most
``BURST`` ticks; at the goal cell, turn to the goal's heading and check in.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from vis_nav_sdk import Action

from . import geometry as geom
from . import lattice as L
from .goal import FrameCache, GoalEstimate, locate_goal
from .manhattan import CELL, lattice_offsets, track_yaw, unfold
from .matcher import match, refine
from .scan import MIN_DEPTH, depth_per_column, scan

FORWARD_TICK = 0.03
TURN_TICK = np.radians(3.44)
BURST = 8
TURN_BURST = 12
HEADING_DEADBAND = np.radians(4.0)
ARRIVE_XY = 0.04
ARRIVE_TH = np.radians(2.0)
MIN_FIT = 0.45


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    th: float = 0.0
    sxy: float = 0.005

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass
class Status:
    mode: str = "start"
    fit: float = 0.0
    bumps: int = 0
    replans: int = 0
    route: list = field(default_factory=list)


class Navigator:
    def __init__(self, emap) -> None:
        self.emap = emap
        self.lattice = L.build_lattice(emap.grid)
        self.frames = FrameCache(emap.paths)
        self.goal: GoalEstimate | None = None
        self.reset()

    def reset(self) -> None:
        self.pose = Pose()
        self.status = Status()
        self.pending: tuple[float, float] | None = None  # (forward ticks, turn ticks) just sent
        self.last_image: np.ndarray | None = None
        self.last_features: geom.Features | None = None
        self.last_depth: np.ndarray | None = None
        self.last_scan = None
        # passages a bump blocked, oldest first
        self.blocked: dict[tuple[tuple[int, int], tuple[int, int]], None] = {}
        self.route: list[tuple[int, int]] = []
        self._yaw_doubt: float | None = None
        self._low_fit = 0

    # -- session

    def start(self, targets: list[np.ndarray]) -> None:
        self.reset()
        self.goal = locate_goal(targets, self.emap, self.frames)
        if self.goal is not None:
            self.goal = self._snap_to_open_cell(self.goal)

    def _snap_to_open_cell(self, g: GoalEstimate) -> GoalEstimate:
        """The goal is in an open cell. When the estimate's cell is not open on the lattice
        (a wall cell next to the goal, or a cell the drives never confirmed), take the open
        cell nearest to it instead."""
        lat = self.lattice
        xy = np.array(g.pose[:2])
        base = lat.cell_of(xy)
        if self._open(base):
            return g
        best, best_d = None, np.inf
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rc = (base[0] + dr, base[1] + dc)
                if not self._open(rc):
                    continue
                d = float(np.hypot(*(lat.centre(rc) - xy)))
                if d < best_d:
                    best, best_d = rc, d
        if best is None or best_d > 0.2:
            return g
        x, y = lat.centre(best)
        return replace(g, pose=(float(x), float(y), g.pose[2]))

    def _open(self, rc) -> bool:
        lat = self.lattice
        inside = 0 <= rc[0] < lat.free.shape[0] and 0 <= rc[1] < lat.free.shape[1]
        return bool(inside and lat.free[rc[0], rc[1]])

    # -- every step

    def act(self, image: np.ndarray) -> tuple[int, int]:
        """The next (action bits, ticks)."""
        self._track(image)
        if self.goal is None:
            self.status.mode = "no goal"
            return int(Action.QUIT), 0
        gx, gy, gth = self.goal.pose
        to_goal = np.hypot(gx - self.pose.x, gy - self.pose.y)
        if to_goal < ARRIVE_XY:
            err = wrap(gth - self.pose.th)
            if abs(err) < ARRIVE_TH:
                self.status.mode = "check in"
                return int(Action.CHECKIN), 0
            self.status.mode = "align"
            return self._turn(err)
        target = self._next_waypoint()
        if target is None:
            self.status.mode = "no route"
            return int(Action.QUIT), 0
        return self._drive_to(target)

    # -- tracking

    def _track(self, image: np.ndarray) -> None:
        s = scan(image)
        f = geom.features(image)
        depth = depth_per_column(image)
        p = self.pose
        prev_th = p.th
        pa = pb = None
        if self.last_features is not None:
            pa, pb = geom.match(self.last_features, f)
        if self.pending is not None:
            fwd, turn = self.pending
            dth = turn * TURN_TICK
            dist = fwd * FORWARD_TICK
            if turn != 0 and pa is not None:
                # turns vary in rate over the maze and stall on walls: measure from the
                # keypoints' bearing shift
                seen, agree = geom.yaw_from_bearings(pa, pb)
                if agree >= 8 and abs(seen) < np.pi / 2:
                    dth = seen
            if fwd > 0:
                # so do moves (a wall stops the robot without saying so): measure them with
                # metric visual odometry when it has enough wall points
                moved = None
                if pa is not None and self.last_depth is not None:
                    m = geom.metric_motion(
                        pa, pb, self.last_depth, depth, iterations=100, tol=0.025
                    )
                    if m is not None and m.inliers >= 6:
                        moved = float(m.dx)
                        dth = float(m.dth)  # a wall can spin the robot while it drives
                if moved is None and pa is not None:
                    seen, agree = geom.yaw_from_bearings(pa, pb)
                    if agree >= 8 and abs(seen) > np.radians(5):
                        dth = seen
                if moved is None and (
                    _blocked_ahead(s)
                    or (self.last_image is not None and _unchanged(self.last_image, image))
                ):
                    moved = 0.0
                if moved is not None:
                    if moved < 0.3 * dist:
                        self.status.bumps += 1
                        self._block_ahead()
                    dist = float(np.clip(moved, 0.0, 1.2 * dist))
            p.th += dth
            p.x += dist * np.cos(p.th)
            p.y += dist * np.sin(p.th)
            p.sxy = float(np.hypot(p.sxy, 0.05 * dist + 0.002))
        new_th, used = track_yaw(prev_th, p.th, s, pa, pb)
        if used:
            innovation = wrap(new_th - p.th)
            if abs(innovation) < np.radians(8):
                p.th = new_th
                self._yaw_doubt = None
            elif abs(innovation) < np.radians(40):
                # a big correction (a turn that stalled on a wall, a slide along one) is taken
                # once two frames in a row agree on it, so one bad scan cannot swing the heading
                if self._yaw_doubt is not None and abs(
                    wrap(innovation - self._yaw_doubt)
                ) < np.radians(3):
                    p.th = new_th
                    self._yaw_doubt = None
                else:
                    self._yaw_doubt = innovation
        # position: scan against the map with the heading held
        pts = s.points()
        if len(pts) >= 8:
            sxy = max(p.sxy, 0.01)
            m = match(
                self.emap.grid,
                pts,
                (p.x, p.y, p.th),
                window_xy=float(np.clip(3 * sxy, 0.03, 0.12)),
                window_th=np.radians(1.0),
                step_xy=0.005,
                step_th=np.radians(0.5),
                sigma_xy=sxy,
                sigma_th=np.radians(1),
            )
            if m is not None:
                m = refine(self.emap.grid, pts, m)
            score = m.score if m is not None else 0.0
            self._low_fit = self._low_fit + 1 if score < MIN_FIT else 0
            if self._low_fit >= 2:
                # a collision can spin the robot by more than the frames can follow, and the
                # wall fold only knows the heading modulo a quarter turn: the scan then fits
                # nowhere. Try the other three quarter turns against the map
                q = self._quarter_turn(pts, score)
                if q is not None:
                    m = q
                    p.th = m.pose[2]
                    p.x, p.y = m.pose[0], m.pose[1]
                    self._low_fit = 0
            if m is not None:
                self.status.fit = m.score
                if m.score >= MIN_FIT:
                    mx, my = max(m.spread[0], 0.004), max(m.spread[1], 0.004)
                    p.x = _fuse(p.x, sxy, m.pose[0], mx)
                    p.y = _fuse(p.y, sxy, m.pose[1], my)
                    p.sxy = float(max(0.004, np.sqrt(1 / (1 / sxy**2 + 1 / max(mx, my) ** 2))))
        # the lattice: walls sit on multiples of 0.2 m, which pins x and y modulo 0.2 to a
        # few millimetres; the map only has to be within 0.1 m to say which multiple
        fx, fy = lattice_offsets(s, p.th)
        for axis, fold in ((0, fx), (1, fy)):
            if fold is None or fold.strength < 0.5:
                continue
            cur = p.x if axis == 0 else p.y
            meas = unfold(fold.value, CELL, cur)
            if abs(meas - cur) < 0.08:
                val = _fuse(cur, max(p.sxy, 0.01), meas, 0.006)
                if axis == 0:
                    p.x = val
                else:
                    p.y = val
        self.last_image = image
        self.last_features = f
        self.last_depth = depth
        self.last_scan = s

    def _quarter_turn(self, pts: np.ndarray, current: float):
        """The best scan-to-map match with the heading turned by 90, 180 or 270 degrees, if it
        fits well and clearly better than the current heading does."""
        p, best = self.pose, None
        for k in (1, 2, 3):
            m = match(
                self.emap.grid,
                pts,
                (p.x, p.y, p.th + k * np.pi / 2),
                window_xy=0.08,
                window_th=np.radians(2.0),
                step_xy=0.01,
                step_th=np.radians(1.0),
                sigma_xy=0.1,
                sigma_th=np.radians(3),
            )
            if m is not None:
                m = refine(self.emap.grid, pts, m)
                if best is None or m.score > best.score:
                    best = m
        if best is not None and best.score >= 0.6 and best.score > current + 0.2:
            return best
        return None

    def _block_ahead(self) -> None:
        here = self.lattice.cell_of(self.pose.xy)
        h = L.heading_index(self.pose.th)
        dr, dc = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}[h]
        nxt = (here[0] + dr, here[1] + dc)
        self.blocked[(here, nxt)] = None
        self.blocked[(nxt, here)] = None
        self.route = []

    # -- planning

    def _next_waypoint(self) -> np.ndarray | None:
        lat = self.lattice
        here = lat.cell_of(self.pose.xy)
        goal_cell = lat.cell_of(np.array(self.goal.pose[:2]))
        if here not in self.route:
            self.route = self._plan(here, goal_cell)
            self.status.replans += 1
            if not self.route:
                return None
        k = self.route.index(here)
        rest = self.route[k:]
        self.status.route = rest
        if len(rest) == 1:
            return np.array(self.goal.pose[:2])
        # the farthest cell reachable in a straight line along the route
        d0 = (rest[1][0] - rest[0][0], rest[1][1] - rest[0][1])
        j = 1
        while (
            j + 1 < len(rest) and (rest[j + 1][0] - rest[j][0], rest[j + 1][1] - rest[j][1]) == d0
        ):
            j += 1
        if rest[j] == goal_cell:
            return np.array(self.goal.pose[:2])
        return lat.centre(rest[j])

    def _plan(self, start, goal_cell) -> list[tuple[int, int]]:
        """The cheapest route, avoiding passages a bump blocked. When there is none, rather
        than give up: forget all but the latest block (a bump can come from clipping a corner,
        or from a pose a cell off), and failing that, allow any step between two open cells (a
        seam in the map can cut a passage that is there; the wall check and bumps still stop
        the robot where it is not)."""
        lat = self.lattice
        if not (0 <= start[0] < lat.free.shape[0] and 0 <= start[1] < lat.free.shape[1]):
            return []
        latest = set(list(self.blocked)[-2:]) if self.blocked else set()
        route: list[tuple[int, int]] = []
        for blocked, relaxed in ((self.blocked, False), (latest, False), (latest, True)):
            route = self._plan_with(start, goal_cell, blocked, relaxed)
            if route:
                break
        return route

    def _plan_with(self, start, goal_cell, blocked, relaxed: bool) -> list[tuple[int, int]]:
        lat = self.lattice
        saved = (lat.free[start], lat.free[goal_cell])
        ox, oy = lat.open_x.copy(), lat.open_y.copy()
        lat.free[start] = lat.free[goal_cell] = True  # wherever the estimate is, start there
        if relaxed:
            lat.open_x[:, :-1] |= lat.free[:, :-1] & lat.free[:, 1:]
            lat.open_y[:-1, :] |= lat.free[:-1, :] & lat.free[1:, :]
        for a, b in blocked:
            if a[0] == b[0]:
                lat.open_x[a[0], min(a[1], b[1])] = False
            else:
                lat.open_y[min(a[0], b[0]), a[1]] = False
        try:
            return L.plan(lat, start, self.pose.th, goal_cell, self.goal.pose[2]) or []
        finally:
            lat.open_x, lat.open_y = ox, oy
            lat.free[start], lat.free[goal_cell] = saved

    # -- control

    def _turn(self, err: float) -> tuple[int, int]:
        # at most ~41 deg at a time: enough overlap between frames to measure the turn, which
        # matters because the turn rate varies over the maze
        n = int(np.clip(round(abs(err) / TURN_TICK), 1, TURN_BURST))
        self.pending = (0.0, n if err > 0 else -n)
        return int(Action.LEFT if err > 0 else Action.RIGHT), n

    def _drive_to(self, target: np.ndarray) -> tuple[int, int]:
        d = target - self.pose.xy
        dist = float(np.hypot(*d))
        err = wrap(np.arctan2(d[1], d[0]) - self.pose.th)
        if abs(err) > HEADING_DEADBAND and dist > 0.06:
            self.status.mode = "turn"
            return self._turn(err)
        n = int(np.clip(round(dist / FORWARD_TICK), 1, BURST))
        if self.last_scan is not None:
            # the camera sees what the map may have missed: do not drive into a wall
            room = _free_ahead(self.last_scan)
            if room < n * FORWARD_TICK + 0.06:
                if room < 0.12:
                    self.status.bumps += 1
                    self._block_ahead()
                    self.status.mode = "wall ahead"
                    target = self._next_waypoint()
                    if target is None:
                        return int(Action.QUIT), 0
                    d = target - self.pose.xy
                    err = wrap(np.arctan2(d[1], d[0]) - self.pose.th)
                    return self._turn(err) if abs(err) > HEADING_DEADBAND else (int(Action.IDLE), 0)
                n = max(1, int((room - 0.06) / FORWARD_TICK))
        self.status.mode = "drive"
        self.pending = (float(n), 0.0)
        return int(Action.FORWARD), n


def _fuse(a: float, sa: float, b: float, sb: float) -> float:
    wa, wb = 1 / sa**2, 1 / sb**2
    return float((wa * a + wb * b) / (wa + wb))


def _free_ahead(s, half_width: float = 0.06) -> float:
    """Distance to the nearest wall within the robot's width straight ahead (inf if none)."""
    r = np.where(np.isfinite(s.range), s.range, np.inf)
    x = r * np.cos(s.bearing)
    y = r * np.sin(s.bearing)
    ahead = np.abs(y) < half_width
    return float(x[ahead].min()) if ahead.any() else float("inf")


def _blocked_ahead(s) -> bool:
    """A wall right in front: nearer than the camera can see the floor."""
    return _free_ahead(s) <= MIN_DEPTH * 1.05


def _unchanged(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))) < 1.5
