"""
Direct (photometric) planar motion between two frames, using the walls' known depth.

Walls are vertical panels, so every pixel of the nearest wall in a column has that column's
floor-line depth (geometry.py): frame A gives a dense depth map of its walls from one image.
For a candidate motion (forward dx, turn dth; sideways motion follows from the two for a
differential drive), A's wall pixels are projected into B and B's intensities sampled there;
the motion that makes the two agree best wins. Thousands of pixels vote at once, so one
repeated texture cannot fool it the way it fools a feature match.

Search: a coarse grid around the prior, then a finer grid around the best cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry as g

SCALE = 0.5
"""Work at half resolution (160 x 120)."""
WALL_TOP_RATIO = 0.40
MAX_DEPTH_M = 2.0
PIXEL_STEP = 2
MIN_PIXELS = 300
"""Textured wall pixels a frame needs to be aligned at all."""
MIN_VISIBLE = 80
"""Of those, how many must stay in view under a candidate motion: a long forward move pushes
near walls out of the frame, and a high bar would rule long moves out (a bias to short)."""
HUBER = 20.0
WIDE_TURN = 1.0
WIDE_TURN_STEP = 0.05
WIDE_DX = (0.0, 0.05, 0.10, 0.15)


@dataclass
class DirectFrame:
    gray: np.ndarray
    """Half-resolution grey image, float32."""
    pts: np.ndarray
    """(n, 3) wall pixels as (forward, left, up) metres in the camera frame."""
    vals: np.ndarray
    """Their intensities."""
    height: float = g.FY_H / g.FY
    """Camera height (m): the goal views' camera is lower."""


def prepare(image: np.ndarray, fy_h: float = g.FY_H) -> DirectFrame:
    """A frame's textured wall pixels with their 3-D points; ``fy_h`` = fy * camera height."""
    height = fy_h / g.FY
    top_ratio = (
        WALL_TOP_RATIO * (g.WALL_HEIGHT_M / height - 1) / (g.WALL_HEIGHT_M / (g.FY_H / g.FY) - 1)
    )
    gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.resize(gray_full, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    rows = g.floor_rows(image)
    below = rows - g.HORIZON
    valid = (below > g.MIN_ROWS_BELOW_HORIZON) & (rows < g.HEIGHT)
    z = np.where(valid, fy_h / np.maximum(below, 1e-3), np.inf)
    us, vs = [], []
    for u in range(0, g.WIDTH, PIXEL_STEP * 2):
        if not valid[u] or z[u] > MAX_DEPTH_M:
            continue
        top = g.HORIZON - top_ratio * below[u]
        v = np.arange(int(np.ceil(top)), int(rows[u]) - 1, PIXEL_STEP * 2)
        us.append(np.full(len(v), u))
        vs.append(v)
    if not us:
        return DirectFrame(gray, np.zeros((0, 3), np.float32), np.zeros(0, np.float32), height)
    u = np.concatenate(us).astype(np.float32)
    v = np.concatenate(vs).astype(np.float32)
    zz = z[u.astype(int)]
    pts = np.stack([zz, -(u - g.CX) / g.FX * zz, (g.HORIZON - v) / g.FY * zz], 1)
    vals = gray_full[v.astype(int), u.astype(int)]
    # keep textured pixels: flat panels carry no information about motion
    gx = cv2.Sobel(gray_full, cv2.CV_32F, 1, 0)[v.astype(int), u.astype(int)]
    keep = np.abs(gx) > 8
    return DirectFrame(gray, pts[keep].astype(np.float32), vals[keep].astype(np.float32), height)


def cost(a: DirectFrame, b: DirectFrame, dx: float, dth: float) -> float:
    """Mean robust photometric error of A's wall pixels seen from B at motion (dx, dth)."""
    return cost_pose(a, b, dx, dx * dth / 2, dth)  # a differential drive's arc


def cost_pose(
    a: DirectFrame, b: DirectFrame, dx: float, dy: float, dth: float, min_visible: int = MIN_VISIBLE
) -> float:
    """Mean robust photometric error of A's wall pixels seen from B at B's pose (dx, dy, dth)
    in A's frame."""
    if len(a.pts) < MIN_PIXELS:
        return np.inf
    c, s = np.cos(dth), np.sin(dth)
    qx, qy = a.pts[:, 0] - dx, a.pts[:, 1] - dy
    fwd, left = c * qx + s * qy, -s * qx + c * qy
    ok = fwd > 0.03
    u = (g.CX - g.FX * left[ok] / fwd[ok]) * SCALE
    up = a.pts[ok, 2] - (b.height - a.height)  # in B's camera, which may sit higher
    v = (g.HORIZON - g.FY * up / fwd[ok]) * SCALE
    inside = (u >= 0) & (u < b.gray.shape[1] - 1) & (v >= 0) & (v < b.gray.shape[0] - 1)
    if inside.sum() < min_visible:
        return np.inf
    mu = u[inside].astype(np.float32).reshape(1, -1)
    mv = v[inside].astype(np.float32).reshape(1, -1)
    sampled = cv2.remap(b.gray, mu, mv, cv2.INTER_LINEAR).ravel()
    r = np.abs(sampled - a.vals[ok][inside])
    huber = np.where(r < HUBER, 0.5 * r**2, HUBER * (r - 0.5 * HUBER))
    return float(huber.mean())


def align(
    a: DirectFrame,
    b: DirectFrame,
    turn: float,
    turn_tol: float = 0.15,
    dx_range: tuple[float, float] = (-0.02, 0.17),
    starts: list[tuple[float, float]] = (),
    all_seeds: bool = False,
    wide_dx: tuple[float, ...] = WIDE_DX,
    wide_turn: float = WIDE_TURN,
):
    """``(dx, dth, cost)`` minimising the photometric error, or None if A has no texture.
    A coarse grid around the prior, then finer grids around its best cell and around each of
    ``starts`` (other estimates); the lowest cost wins. With ``all_seeds``, every refined seed
    as a list of ``(dx, dth, cost)`` instead (prior window, wide search, then the starts)."""
    if len(a.pts) < MIN_PIXELS:
        return None
    best = (np.inf, 0.0, turn)
    for dx in np.linspace(*dx_range, 11):
        for dth in np.linspace(turn - turn_tol, turn + turn_tol, 15):
            e = cost(a, b, dx, dth)
            if e < best[0]:
                best = (e, dx, dth)
    # a coarse wide search too: collisions in the drives spin the robot by up to ~1 rad in
    # one frame interval, far outside any prior
    wide = (np.inf, 0.0, 0.0)
    for dx in wide_dx:
        for dth in np.arange(-wide_turn, wide_turn + 1e-9, WIDE_TURN_STEP):
            e = cost(a, b, dx, dth)
            if e < wide[0]:
                wide = (e, dx, dth)
    step_x0 = (dx_range[1] - dx_range[0]) / 10
    step_t0 = 2 * turn_tol / 14
    seeds = [best, wide] + [(cost(a, b, x, t), x, t) for x, t in starts]
    winner = (np.inf, 0.0, turn)
    refined = []
    for seed in seeds:
        cur, step_x, step_t = seed, step_x0, step_t0
        if not np.isfinite(cur[0]):
            continue
        for _ in range(3):  # finer grids around the best cell
            _, x0, t0 = cur
            for dx in np.linspace(x0 - step_x, x0 + step_x, 5):
                for dth in np.linspace(t0 - step_t, t0 + step_t, 5):
                    e = cost(a, b, dx, dth)
                    if e < cur[0]:
                        cur = (e, dx, dth)
            step_x /= 2
            step_t /= 2
        refined.append((cur[1], cur[2], cur[0]))
        if cur[0] < winner[0]:
            winner = cur
    if all_seeds:
        return refined
    if not np.isfinite(winner[0]):
        return None
    return winner[1], winner[2], winner[0]


def refine_pose(
    a: DirectFrame,
    b: DirectFrame,
    x0: tuple[float, float, float],
    step: tuple[float, float, float] = (0.04, 0.04, 0.06),
    levels: int = 4,
    min_visible: int = 150,
) -> tuple[np.ndarray, float]:
    """Pose (dx, dy, dth) of B in A near ``x0`` minimising the photometric error: a 3x3x3 grid,
    re-centred on its best cell until that is the centre, then halved, ``levels`` times."""
    x = np.array(x0, float)
    best = cost_pose(a, b, *x, min_visible=min_visible)
    st = np.array(step, float)
    for _ in range(levels):
        for _ in range(6):
            moved = False
            for d0 in (-1, 0, 1):
                for d1 in (-1, 0, 1):
                    for d2 in (-1, 0, 1):
                        if d0 == d1 == d2 == 0:
                            continue
                        cand = x + st * (d0, d1, d2)
                        e = cost_pose(a, b, *cand, min_visible=min_visible)
                        if e < best:
                            best, xb, moved = e, cand, True
            if not moved:
                break
            x = xb
        st /= 2
    return x, float(best)
