"""
Correlative scan matching: search a window of poses around a prediction and keep the one whose
scan points land best on the map's likelihood field, with a Gaussian prior toward the
prediction. Brute force, but vectorised and coarse-to-fine, so a 120-point scan over a
+-15 deg x +-0.1 m window takes a few milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gridmap import GridMap


@dataclass(frozen=True)
class Match:
    pose: tuple[float, float, float]
    score: float
    """Mean likelihood-field value of the scan points at ``pose`` (0..1)."""
    points: int
    spread: tuple[float, float, float]
    """Std of the pose over the near-best candidates: a rough uncertainty (m, m, rad)."""


def match(
    grid: GridMap,
    points: np.ndarray,
    prior: tuple[float, float, float],
    *,
    window_xy: float = 0.10,
    window_th: float = np.radians(15),
    step_xy: float = 0.01,
    step_th: float = np.radians(1.0),
    sigma_xy: float = 0.08,
    sigma_th: float = np.radians(10),
    forward_sigma: float | None = None,
) -> Match | None:
    """Best pose for robot-frame ``points`` near ``prior``. ``forward_sigma`` lets the prior be
    looser along the robot's heading than across it (odometry is unsure how far it went, sure
    of where it pointed)."""
    if len(points) < 8:
        return None
    px, py, pth = prior
    ths = pth + np.arange(-window_th, window_th + 1e-9, step_th)
    offs = np.arange(-window_xy, window_xy + 1e-9, step_xy)
    dx, dy = np.meshgrid(offs, offs, indexing="ij")
    dx, dy = dx.ravel(), dy.ravel()
    c0, s0 = np.cos(pth), np.sin(pth)
    along = dx * c0 + dy * s0
    across = -dx * s0 + dy * c0
    fs = forward_sigma if forward_sigma is not None else sigma_xy
    prior_xy = 0.5 * ((along / fs) ** 2 + (across / sigma_xy) ** 2)

    best = (-np.inf, None)
    scores = np.empty((len(ths), len(dx)))
    for i, th in enumerate(ths):
        c, s = np.cos(th), np.sin(th)
        rx = c * points[:, 0] - s * points[:, 1]
        ry = s * points[:, 0] + c * points[:, 1]
        wx = px + dx[:, None] + rx[None, :]
        wy = py + dy[:, None] + ry[None, :]
        fit = grid.score(np.stack([wx, wy], axis=-1)).mean(axis=1)
        total = fit - 0.02 * (prior_xy + 0.5 * ((th - pth) / sigma_th) ** 2)
        scores[i] = total
        j = int(np.argmax(total))
        if total[j] > best[0]:
            best = (total[j], (i, j, fit[j]))
    _, (i, j, fit) = best
    pose = (px + dx[j], py + dy[j], float(ths[i]))

    # near-best set -> spread
    top = scores >= scores.max() - 0.01
    ti, tj = np.nonzero(top)
    spread = (float(np.std(dx[tj])), float(np.std(dy[tj])), float(np.std(ths[ti])))
    return Match(pose, float(fit), len(points), spread)


def refine(grid: GridMap, points: np.ndarray, m: Match) -> Match:
    """A finer pass around a coarse match."""
    r = match(
        grid,
        points,
        m.pose,
        window_xy=0.012,
        window_th=np.radians(1.2),
        step_xy=0.003,
        step_th=np.radians(0.3),
        sigma_xy=1.0,
        sigma_th=1.0,
    )
    return r if r is not None and r.score >= m.score else m
