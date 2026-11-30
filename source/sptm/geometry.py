"""
Single-view geometry of the challenge camera, measured on the local simulator.

The floor and ceiling are untextured: the floor is flat grey (232, 232, 232) or light blue
(BGR 219, 179, 155). Walls are thin textured panels standing on the floor along the grid lines
through the maze's '#' cells, so the maze is a lattice of 0.4 m cells (corridors 0.4 m wide,
corridor centres at 0.2 + 0.4 m, walls on multiples of 0.4 m in the simulator's frame).

The camera looks horizontally (horizon at row 119.75) with fx = fy = 92 px. Where a wall
meets the floor at image row v, its depth along the optical axis is

    Z = FY_H / (v - HORIZON),      FY_H = fy * camera height = 19.72  (height ~0.214 m)

so each frame gives a metric range scan, one point per column, from a single image. Measured by
stepping the camera towards a wall in 2 cm steps (sub-pixel residuals) and checked at random
poses against ray-casting through the panels: median depth error 0.5 cm, 76% of columns
within 2 cm (the rest are detection misses: floor-coloured wall texture, grazing panels).
"""

from __future__ import annotations

import numpy as np

WIDTH, HEIGHT = 320, 240
FX = FY = 92.0
CX = 160.0
HORIZON = 119.75
FY_H = 19.72
FLOOR_COLOURS = np.array([[232, 232, 232], [219, 179, 155]], np.float32)
FLOOR_TOLERANCE = 14
CELL = 0.4
"""Maze lattice pitch: corridor width, wall spacing."""
MIN_ROWS_BELOW_HORIZON = 3
"""A floor line closer than this to the horizon is too far (> ~6.6 m) to trust."""


def floor_mask(image: np.ndarray) -> np.ndarray:
    """Pixels that have one of the floor colours."""
    img = image.astype(np.float32)
    dist = np.min(
        np.stack([np.abs(img - c).max(axis=2) for c in FLOOR_COLOURS]),
        axis=0,
    )
    return dist < FLOOR_TOLERANCE


def floor_rows(image: np.ndarray) -> np.ndarray:
    """Per column, the topmost row of the floor region that touches the image bottom (the
    row where the nearest obstacle meets the floor); HEIGHT if the bottom row is not floor."""
    m = floor_mask(image)
    not_floor = ~m[::-1]  # bottom row first
    has = not_floor.any(axis=0)
    first = np.where(has, not_floor.argmax(axis=0), HEIGHT)
    return (HEIGHT - first).astype(np.float32)


def range_scan(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(points, valid)``: per column, the floor-line point in the camera's ground frame as
    (x forward, y left) metres, and whether it can be trusted."""
    v = floor_rows(image)
    u = np.arange(WIDTH, dtype=np.float32)
    valid = (v > HORIZON + MIN_ROWS_BELOW_HORIZON) & (v < HEIGHT)
    z = np.where(valid, FY_H / np.maximum(v - HORIZON, 1e-3), np.inf)
    forward = z
    left = -(u - CX) / FX * z
    return np.stack([forward, left], axis=1), valid


def bearing(u: np.ndarray) -> np.ndarray:
    """Horizontal angle of image column ``u`` (radians, positive to the left)."""
    return -np.arctan((np.asarray(u, np.float32) - CX) / FX)


def depth_at(points: np.ndarray, valid: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Forward depth of the floor line under image columns ``u`` (inf where unknown)."""
    cols = np.clip(np.round(u).astype(int), 0, WIDTH - 1)
    return np.where(valid[cols], points[cols, 0], np.inf)
