"""
Occupancy grid in the spawn frame: log-odds from scans and a likelihood field for scan
matching. (Routes are planned on the cell lattice built from it: lattice.py.)
"""

from __future__ import annotations

import cv2
import numpy as np

from .scan import MAX_RANGE, Scan

RESOLUTION = 0.02
EXTENT = 8.0
"""Half-width of the grid around the spawn, in metres (the default maze is 6.2 m across)."""

L_FREE = -0.4
L_OCC = 0.9
L_MIN, L_MAX = -4.0, 6.0


def se2(x: float, y: float, th: float, pts: np.ndarray) -> np.ndarray:
    c, s = np.cos(th), np.sin(th)
    return np.c_[x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]]


class GridMap:
    """Square grid. ``bounds`` (xmin, ymin, xmax, ymax) sizes it to fit, so a maze of any
    size works; without it, +-``extent`` around the spawn."""

    def __init__(
        self,
        resolution: float = RESOLUTION,
        extent: float = EXTENT,
        bounds: tuple[float, float, float, float] | None = None,
    ) -> None:
        self.res = resolution
        if bounds is None:
            bounds = (-extent, -extent, extent, extent)
        xmin, ymin, xmax, ymax = bounds
        span = max(xmax - xmin, ymax - ymin)
        self.origin = np.array([xmin, ymin], float)
        self.n = int(np.ceil(span / resolution)) + 1
        self.extent = span / 2
        self.logodds = np.zeros((self.n, self.n), np.float32)
        self.visits = np.zeros((self.n, self.n), np.uint16)
        self._field: np.ndarray | None = None

    @classmethod
    def fitting(
        cls, xy: np.ndarray, margin: float = 1.5, resolution: float = RESOLUTION
    ) -> GridMap:
        lo = xy.min(axis=0) - margin
        hi = xy.max(axis=0) + margin
        return cls(resolution, bounds=(lo[0], lo[1], hi[0], hi[1]))

    # -- coordinates: row = y, col = x

    def to_cell(self, xy: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(xy) - self.origin) / self.res).astype(np.int32)

    def to_world(self, cells: np.ndarray) -> np.ndarray:
        return (np.asarray(cells) + 0.5) * self.res + self.origin

    def inside(self, cells: np.ndarray) -> np.ndarray:
        return (cells >= 0).all(axis=-1) & (cells < self.n).all(axis=-1)

    # -- mapping

    def integrate(self, pose: tuple[float, float, float], scan: Scan, weight: float = 1.0) -> None:
        """Free space inside the scan's footprint, occupied at its wall hits."""
        x, y, th = pose
        r = np.minimum(np.where(np.isfinite(scan.range), scan.range, MAX_RANGE), MAX_RANGE)
        ends = se2(x, y, th, np.c_[r * np.cos(scan.bearing), r * np.sin(scan.bearing)])
        origin = self.to_cell(np.array([[x, y]]))[0]
        poly = np.vstack([origin, self.to_cell(ends)]).astype(np.int32)
        # draw in a window around the footprint only: the grid can be large
        lo = np.maximum(poly.min(axis=0) - 1, 0)
        hi = np.minimum(poly.max(axis=0) + 2, self.n)
        if (hi > lo).all():
            free = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
            cv2.fillPoly(free, [poly - lo], 1)
            self.logodds[lo[1] : hi[1], lo[0] : hi[0]] += weight * L_FREE * free
        hits = self.to_cell(se2(x, y, th, scan.points()))
        hits = hits[self.inside(hits)]
        np.add.at(self.logodds, (hits[:, 1], hits[:, 0]), weight * (L_OCC - L_FREE))
        np.clip(self.logodds, L_MIN, L_MAX, out=self.logodds)
        self.mark_visited(x, y)
        self._field = None

    def mark_visited(self, x: float, y: float, radius: float = 0.04) -> None:
        c = self.to_cell(np.array([[x, y]]))[0]
        cv2.circle(self.visits, (int(c[0]), int(c[1])), max(1, int(radius / self.res)), 1, -1)

    @property
    def occupied(self) -> np.ndarray:
        return self.logodds > 0.5

    @property
    def free(self) -> np.ndarray:
        return self.logodds < -0.5

    # -- scan matching

    def field(self, sigma: float = 0.03) -> np.ndarray:
        """Likelihood field: exp(-d^2 / 2 sigma^2), d = distance to the nearest wall."""
        if self._field is None:
            occ = (~self.occupied).astype(np.uint8)
            dist = cv2.distanceTransform(occ, cv2.DIST_L2, 5) * self.res
            self._field = np.exp(-0.5 * (dist / sigma) ** 2).astype(np.float32)
        return self._field

    def score(self, world_pts: np.ndarray) -> np.ndarray:
        """Field value at each point (0 outside the grid). ``world_pts`` (..., 2)."""
        cells = self.to_cell(world_pts)
        ok = self.inside(cells)
        cells = np.clip(cells, 0, self.n - 1)
        return np.where(ok, self.field()[cells[..., 1], cells[..., 0]], 0.0)
