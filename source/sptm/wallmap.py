"""
The maze's walls on its lattice, from the frames' range scans placed at their map poses.

Lattice nodes are corridor centres, 0.4 m apart, at (0.4 i, 0.4 j) in the map frame (the spawn
is one). Between two neighbouring nodes is an edge: a wall panel or open floor. Edge
``ex[i, j]`` lies between nodes (i, j) and (i + 1, j), on the line x = 0.4 i + 0.2; edge
``ey[i, j]`` between (i, j) and (i, j + 1), on y = 0.4 j + 0.2.

Every frame votes. Each floor-line point of its range scan is where a ray hits a wall: a wall
vote for the edge it lands on. Each edge a ray crosses before it hits is open: an open vote.
Points near a segment's ends (where edges meet) are skipped, as they could be either edge.

Stubs. A '#' between two corridor nodes with no '#' beside it is drawn as a short panel lying
*along* the corridor, on its centre line, and blocks like a 0.2 m box. From the corridor it is
seen edge-on (a 1 px line), so rays pass it and vote the edge open; from oblique views its face
is hit. Free floor at an edge's midpoint is never hit, so hits there (``post``) mark a stub.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry as g

CELL = g.CELL
MAX_RANGE_M = 1.6
"""Floor-line points beyond this are too coarse to place on an edge (1 px ~ 8% of depth)."""
COLUMN_STEP = 4
END_MARGIN_M = 0.05
"""A point this close to a segment's end could belong to the crossing edge."""
LINE_TOL_M = 0.05
"""A wall point must be this close to a lattice line."""
POST_RADIUS_M = 0.07
MIN_POST_HITS = 10
CORNER_BLOCK_HITS = 40
"""A corner is occupied at this many hits. Mazes 7, 8, 11: occupied corners 56-957 hits (posts
in open rooms 218-446); free corners next to a panel's end 0-24, in open rooms 0-1."""
POST_SHARE = 0.1
"""Hits this close to an edge's midpoint, at least MIN_POST_HITS and POST_SHARE of the edge's
open votes, mark a stub there. Mazes 8 and 11: stubs 392-559 hits, 0.32-0.56 of the open votes;
open edges at most 28 hits, 0.032 (stray hits at grazing angles)."""


@dataclass
class WallMap:
    lo: np.ndarray
    """Node index of ex/ey[0, 0]: (i0, j0)."""
    ex_wall: np.ndarray
    ex_open: np.ndarray
    ey_wall: np.ndarray
    ey_open: np.ndarray
    ex_post: np.ndarray
    ey_post: np.ndarray
    corner_post: np.ndarray
    """Hits near corner (0.4 i + 0.2, 0.4 j + 0.2), where four edges meet. A panel through the
    corner, or a lone post there, is hit from many views; a free corner is not. A panel can
    also stop short of a corner, leaving a gap there (see CORNER_BLOCK_HITS)."""

    def states(self) -> tuple[np.ndarray, np.ndarray]:
        """Per edge (ex, ey arrays): +1 open, -1 blocked (a wall, or a stub at its midpoint),
        0 unknown (no evidence, or a tie)."""
        out = []
        for w, o, post in (
            (self.ex_wall, self.ex_open, self.ex_post),
            (self.ey_wall, self.ey_open, self.ey_post),
        ):
            st = np.where(o > w, 1, np.where(w > o, -1, 0))
            st[(post >= MIN_POST_HITS) & (post >= POST_SHARE * o)] = -1
            out.append(st)
        return out[0], out[1]

    def state(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        """+1 open, -1 blocked, 0 unknown, for the edge between neighbouring nodes a and b."""
        (i, j), (k, m) = sorted([a, b])
        if (k - i, m - j) not in ((1, 0), (0, 1)):
            raise ValueError("not neighbours")
        st = self.states()[0 if k == i + 1 else 1]
        ii, jj = i - self.lo[0], j - self.lo[1]
        if not (0 <= ii < st.shape[0] and 0 <= jj < st.shape[1]):
            return 0
        return int(st[ii, jj])

    def open_edges(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        out = []
        for st, d in zip(self.states(), ((1, 0), (0, 1)), strict=True):
            for ii, jj in zip(*np.nonzero(st == 1), strict=True):
                a = (int(ii + self.lo[0]), int(jj + self.lo[1]))
                out.append((a, (a[0] + d[0], a[1] + d[1])))
        return out


def _accumulate(arr: np.ndarray, lo: np.ndarray, i: np.ndarray, j: np.ndarray, w=1.0) -> None:
    ii, jj = i - lo[0], j - lo[1]
    ok = (ii >= 0) & (ii < arr.shape[0]) & (jj >= 0) & (jj < arr.shape[1])
    np.add.at(arr, (ii[ok], jj[ok]), w)


def build(poses: list[np.ndarray], floor_rows: list[np.ndarray]) -> WallMap:
    """``poses[d]`` (n, 3) map poses and ``floor_rows[d]`` (n, WIDTH) floor rows of drive d."""
    allp = np.concatenate([p[:, :2] for p in poses])
    lo = np.floor(allp.min(0) / CELL).astype(int) - 6
    hi = np.ceil(allp.max(0) / CELL).astype(int) + 6
    shape = tuple(hi - lo + 1)
    exw, exo, eyw, eyo, exp_, eyp, cp = (np.zeros(shape) for _ in range(7))
    cols = np.arange(0, g.WIDTH, COLUMN_STEP)
    ray_b = g.bearing(cols.astype(np.float32)).astype(float)
    for pose_d, rows_d in zip(poses, floor_rows, strict=True):
        for pose, rows in zip(pose_d, rows_d, strict=True):
            v = rows[cols].astype(float)
            hit = (v > g.HORIZON + g.MIN_ROWS_BELOW_HORIZON) & (v < g.HEIGHT)
            z = np.where(hit, g.FY_H / np.maximum(v - g.HORIZON, 1e-3), np.inf)
            rng = z / np.cos(ray_b)  # along the ray
            hit &= rng < MAX_RANGE_M
            # no floor at the image bottom: an obstacle right in front, nothing is known open
            reach = np.where(hit, rng, np.where(v >= g.HEIGHT, 0.0, MAX_RANGE_M))
            ang = pose[2] + ray_b
            dx, dy = np.cos(ang), np.sin(ang)
            x0, y0 = pose[0], pose[1]
            # wall votes
            hx, hy = x0 + reach * dx, y0 + reach * dy
            rx = (hx - 0.2 + CELL / 2) % CELL - CELL / 2  # to the nearest x-line
            ry = (hy - 0.2 + CELL / 2) % CELL - CELL / 2
            on_x = hit & (np.abs(rx) < LINE_TOL_M) & (np.abs(ry) > END_MARGIN_M)
            on_y = hit & (np.abs(ry) < LINE_TOL_M) & (np.abs(rx) > END_MARGIN_M)
            both = on_x & on_y
            on_x &= ~both
            on_y &= ~both
            _accumulate(
                exw,
                lo,
                np.round((hx[on_x] - 0.2) / CELL).astype(int),
                np.round(hy[on_x] / CELL).astype(int),
            )
            _accumulate(
                eyw,
                lo,
                np.round(hx[on_y] / CELL).astype(int),
                np.round((hy[on_y] - 0.2) / CELL).astype(int),
            )
            # stub votes: hits near an edge's midpoint, (0.4 i + 0.2, 0.4 j) or (0.4 i, 0.4 j + 0.2)
            for arr, ox, oy in ((exp_, 0.2, 0.0), (eyp, 0.0, 0.2), (cp, 0.2, 0.2)):
                mi, mj = np.round((hx - ox) / CELL), np.round((hy - oy) / CELL)
                near = hit & (
                    np.hypot(hx - (mi * CELL + ox), hy - (mj * CELL + oy)) < POST_RADIUS_M
                )
                _accumulate(arr, lo, mi[near].astype(int), mj[near].astype(int))
            # open votes: x-lines and y-lines crossed before the hit (with a margin)
            for line_dir, arr, start, d, other0, dother in (
                (0, exo, x0, dx, y0, dy),
                (1, eyo, y0, dy, x0, dx),
            ):
                with np.errstate(divide="ignore", invalid="ignore"):
                    first = np.where(
                        d > 0, np.ceil((start - 0.2) / CELL), np.floor((start - 0.2) / CELL)
                    )
                    for k in range(5):
                        line = first + np.sign(d) * k
                        t = (line * CELL + 0.2 - start) / d
                        ok = (t > 0) & (t < reach - LINE_TOL_M) & np.isfinite(t)
                        other = other0 + t * dother
                        ro = (other - 0.2 + CELL / 2) % CELL - CELL / 2
                        ok &= np.abs(ro) > END_MARGIN_M
                        if not ok.any():
                            continue
                        li = line[ok].astype(int)
                        oi = np.round(other[ok] / CELL).astype(int)
                        if line_dir == 0:
                            _accumulate(arr, lo, li, oi)
                        else:
                            _accumulate(arr, lo, oi, li)
    return WallMap(lo, exw, exo, eyw, eyo, exp_, eyp, cp)


def floor_rows_cached(drive, cache_dir: Path | None) -> np.ndarray:
    """(n, WIDTH) floor rows of every frame of a drive, as uint8."""
    f = Path(cache_dir) / f"floor_{drive.name}.npy" if cache_dir else None
    if f is not None and f.exists():
        return np.load(f)
    out = np.stack([g.floor_rows(drive.image(k)) for k in range(len(drive.images))])
    out = np.clip(out, 0, 255).astype(np.uint8)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, out)
    return out
