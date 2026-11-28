"""
The maze's structure as a drift-free reference.

Every wall is axis-aligned and lies on a multiple of 0.2 m in the spawn frame (the spawn is a
cell centre facing +x, and walls are thin slabs on wall-cell centre lines). So from one scan:

  yaw modulo 90 deg -- the wall segments' directions, folded by 4 (a Manhattan world);
  x and y modulo 0.2 m -- where walls perpendicular to each axis sit, folded by the lattice.

Odometry only has to be right to within 45 deg and 0.1 m to pick the right fold; then the
estimate cannot drift, whatever the maze's size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scan import Scan

CELL = 0.2
WALL_HALF_THICKNESS = 0.006


@dataclass(frozen=True)
class Fold:
    value: float
    strength: float
    """Resultant length of the folded circular mean, 0..1 (1 = every sample agrees)."""
    count: int


def _circular(angles: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    w = np.ones_like(angles) if weights is None else weights
    s, c = (w * np.sin(angles)).sum(), (w * np.cos(angles)).sum()
    return float(np.arctan2(s, c)), float(np.hypot(s, c) / max(w.sum(), 1e-9))


def segments(s: Scan, max_gap: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """Directions (robot frame) and midpoints of short segments between neighbouring wall
    points, skipping jumps between different walls."""
    pts = s.points()
    if len(pts) < 3:
        return np.zeros(0), np.zeros((0, 2))
    d = np.diff(pts, axis=0)
    length = np.linalg.norm(d, axis=1)
    ok = (length > 0.004) & (length < max_gap)
    return np.arctan2(d[ok, 1], d[ok, 0]), 0.5 * (pts[1:][ok] + pts[:-1][ok])


_PHIS = np.radians(np.arange(-45.0, 45.0, 0.5))


def wall_yaw(s: Scan, max_range: float = 0.7) -> Fold | None:
    """Robot yaw modulo 90 deg, in [-45, 45). Rotating the robot-frame wall points by the
    true yaw makes every wall a line of constant world x or y, so the rotation whose x and y
    histograms are sharpest is the yaw (mod 90). Uses every point at once, which averages
    out the one-pixel steps of the contact row. ``strength`` is the peak's margin over the
    median rotation, 0..1."""
    pts = s.points(max_range)
    if len(pts) < 10:
        return None
    c, sn = np.cos(_PHIS)[:, None], np.sin(_PHIS)[:, None]
    x = c * pts[:, 0] - sn * pts[:, 1]
    y = sn * pts[:, 0] + c * pts[:, 1]
    score = _sharpness(x) + _sharpness(y)
    i = int(np.argmax(score))
    # parabolic refinement on the circular score
    left, right = score[i - 1], score[(i + 1) % len(score)]
    denom = left - 2 * score[i] + right
    frac = 0.5 * (left - right) / denom if denom < 0 else 0.0
    phi = _PHIS[i] + frac * np.radians(0.5)
    med = np.median(score)
    strength = float((score[i] - med) / max(score[i], 1e-9))
    return Fold(float(((phi + np.pi / 4) % (np.pi / 2)) - np.pi / 4), strength, len(pts))


def _sharpness(v: np.ndarray, bin_size: float = 0.01) -> np.ndarray:
    """Per row of ``v``: sum of squared histogram counts (high when values pile up)."""
    b = np.floor(v / bin_size).astype(np.int64)
    b -= b.min(axis=1, keepdims=True)
    width = int(b.max()) + 2
    rows = np.repeat(np.arange(v.shape[0]), v.shape[1])
    h = np.bincount(rows * width + b.ravel(), minlength=v.shape[0] * width).reshape(
        v.shape[0], width
    )
    # light smoothing so neighbouring bins count together
    hs = h[:, :-1] + h[:, 1:]
    return (hs.astype(np.float64) ** 2).sum(axis=1)


def track_yaw(
    previous_yaw: float, predicted_yaw: float, s: Scan, pa=None, pb=None, min_strength: float = 0.5
) -> tuple[float, bool]:
    """The yaw for this frame: the wall-yaw fold nearest the prediction, unless the matched
    keypoints (``pa``, ``pb``: previous and current frame) clearly favour a fold a
    quarter-turn away (a bump that spun the robot, which odometry missed). Returns the yaw
    and whether a wall measurement was used."""
    from . import geometry as geom

    f = wall_yaw(s)
    if f is None or f.strength < min_strength:
        return predicted_yaw, False
    base = unfold(f.value, np.pi / 2, predicted_yaw)
    if pa is None or len(pa) < 6:
        return base, True
    cands = [base + k * np.pi / 2 for k in (-1, 0, 1)]
    support = [geom.fold_support(pa, pb, c - previous_yaw) for c in cands]
    best = int(np.argmax(support))
    ordered = sorted(support)
    if best != 1 and support[best] >= 8 and support[best] >= 2 * max(ordered[-2], 1):
        return cands[best], True
    return base, True


def unfold(fold: float, period: float, near: float) -> float:
    """The value congruent to ``fold`` modulo ``period`` that is closest to ``near``."""
    return near + ((fold - near + period / 2) % period - period / 2)


def lattice_offsets(s: Scan, yaw: float) -> tuple[Fold | None, Fold | None]:
    """With the robot's yaw known, where are walls relative to the robot along world x and
    world y? Walls perpendicular to x (running along y) sit at x = k * 0.2, so their points'
    world-x offsets from the robot fold to -robot_x mod 0.2; likewise for y.
    Returns folds of the robot's x and y modulo 0.2 (value in [-0.1, 0.1))."""
    ang, mid = segments(s)
    if len(ang) < 4:
        return None, None
    c, sn = np.cos(yaw), np.sin(yaw)
    world_dir = (ang + yaw) % np.pi  # 0 = along x, pi/2 = along y
    offs = np.c_[c * mid[:, 0] - sn * mid[:, 1], sn * mid[:, 0] + c * mid[:, 1]]
    out = []
    for axis, wall_dir in ((0, np.pi / 2), (1, 0.0)):
        # walls running along the other axis
        diff = np.abs((world_dir - wall_dir + np.pi / 2) % np.pi - np.pi / 2)
        sel = diff < np.radians(10)
        if sel.sum() < 4:
            out.append(None)
            continue
        # account for the side of the slab the robot sees: the face is half a thickness
        # nearer than the centre line
        o = offs[sel, axis]
        o = o + np.sign(o) * WALL_HALF_THICKNESS
        phase, strength = _circular(2 * np.pi * (-o) / CELL)
        out.append(Fold(phase * CELL / (2 * np.pi), strength, int(sel.sum())))
    return out[0], out[1]
