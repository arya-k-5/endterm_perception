"""
The robot's pose in the map frame while it drives.

The run starts at the spawn, which is the map's origin (the drives start there too). After each
action the new frame is compared with the previous one, as the drives were tracked
(trajectory.frame_candidates: direct alignment over the walls' dense depth, checked against the
features' turn), with the command as the label. Then the frame's range scan is fitted to the wall
map nearby (the scan points onto the walls, goal.WallField), which pins the pose to millimetres
wherever walls are in view; the fit only searches a few centimetres and degrees around the
odometry, so it cannot jump to a look-alike place.

Commands are kept short (up to 5 ticks), like the drives' frame interval, so the odometry works
in the regime it was built for and the fit never has far to look.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import direct
from . import geometry as g
from .features import make_odometry
from .goal import WallField
from .interval import DEFAULT as DEFAULT_INTERVAL
from .interval import Interval
from .odometry import Odometry
from .trajectory import compose, frame_candidates, wrap

SCAN_MAX_M = 1.5
MAX_FIX_M = 0.08
MAX_FIX_RAD = np.radians(6)
MIN_FIT = 0.5
"""A wall-map fit is used if this share of the scan points lies on walls (Gaussian, 3 cm) and the
correction it asks for is plausible odometry error..."""
BIG_FIX_M = 0.15
BIG_FIT = 0.6
BIG_GAIN = 0.1
"""... or, up to BIG_FIX_M (still far from the lattice's 0.4 m ambiguity), when the fit is good
and much better than at the odometry's pose: once one move near a corner went 9 cm wrong, a
limit of 8 cm kept the pose 15 cm off for the rest of the run."""


@dataclass
class Fix:
    score: float
    dx: float
    dth: float
    used: bool


class Localiser:
    def __init__(self, field: WallField, odo: Odometry | None = None) -> None:
        self.field = field
        self.odo = odo or make_odometry()
        self.pose = np.zeros(3)
        self.prev = None
        self.last_fix: Fix | None = None
        self.last_step: tuple | None = None

    def reset(self, image: np.ndarray, pose=(0.0, 0.0, 0.0)) -> np.ndarray:
        self.pose = np.array(pose, float)
        self.prev = (self.odo.features(image), direct.prepare(image))
        self._fix(image)
        return self.pose

    def update(self, image: np.ndarray, label: str, ticks: int | None = None) -> np.ndarray:
        """The pose after a command (``label``: FORWARD, LEFT, RIGHT, BACKWARD, held for
        ``ticks``) and its frame."""
        f, d = self.odo.features(image), direct.prepare(image)
        iv = Interval(ticks) if ticks else DEFAULT_INTERVAL
        cands = frame_candidates(self.odo, self.prev[0], f, self.prev[1], d, label, iv)
        step = cands[0][0]
        self.last_step = step
        self.pose = compose(self.pose, step)
        self.prev = (f, d)
        self._fix(image)
        return self.pose

    def _fix(self, image: np.ndarray) -> None:
        pts, valid = g.range_scan(image)
        keep = valid & (pts[:, 0] < SCAN_MAX_M)
        pts = pts[keep]
        if len(pts) < 20:
            self.last_fix = Fix(0.0, 0.0, 0.0, False)
            return
        pts = pts[:: max(1, len(pts) // 150)]
        x0 = self.pose.copy()
        s0 = self._score(x0, pts)
        best = (s0, x0)
        for step, hstep in ((0.02, 1.0), (0.01, 0.5), (0.005, 0.25)):
            for _ in range(6):
                moved = False
                c0 = best[1]
                for dx in (-step, 0, step):
                    for dy in (-step, 0, step):
                        for dh in (-np.radians(hstep), 0, np.radians(hstep)):
                            if dx == dy == dh == 0:
                                continue
                            q = c0 + (dx, dy, dh)
                            sc = self._score(q, pts)
                            if sc > best[0] + 1e-6:
                                best, moved = (sc, q), True
                if not moved:
                    break
        sc, q = best
        dxy = float(np.hypot(*(q[:2] - x0[:2])))
        dth = float(wrap(q[2] - x0[2]))
        used = sc >= MIN_FIT and dxy <= MAX_FIX_M and abs(dth) <= MAX_FIX_RAD
        used |= (
            sc >= BIG_FIT and sc - s0 >= BIG_GAIN and dxy <= BIG_FIX_M and abs(dth) <= MAX_FIX_RAD
        )
        if used:
            self.pose = np.array([q[0], q[1], float(wrap(q[2]))])
        self.last_fix = Fix(sc, dxy, dth, used)

    def _score(self, pose: np.ndarray, pts: np.ndarray) -> float:
        c, s = np.cos(pose[2]), np.sin(pose[2])
        return self.field.score(pts @ np.array([[c, s], [-s, c]]) + pose[:2])
