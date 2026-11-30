"""
Single-view geometry of the challenge camera, measured on the local simulator.

The floor and ceiling are untextured: the floor is flat grey (232, 232, 232) or light blue
(BGR 219, 179, 155). Walls are thin textured panels standing on the floor along the grid lines
through the maze's '#' cells, so the maze is a lattice of 0.4 m cells (corridors 0.4 m wide,
corridor centres at 0.2 + 0.4 m, walls on multiples of 0.4 m in the simulator's frame).

The camera looks horizontally (horizon at row 119.75) with fx = fy = 92 px. Where a wall
meets the floor at image row v, its depth along the optical axis is

    Z = FY_H / (v - HORIZON),      FY_H = fy * camera height = 19.52  (height ~0.212 m)

so each frame gives a metric range scan, one point per column, from a single image. Measured by
stepping the camera towards a wall in 2 cm steps (19.72, sub-pixel residuals), then scaled by
1% so the median depth error at random poses (ray-cast through the panels) is zero; forward
steps from direct alignment were 0.9% long with 19.72.
"""

from __future__ import annotations

import cv2
import numpy as np

WIDTH, HEIGHT = 320, 240
FX = FY = 92.0
CX = 160.0
HORIZON = 119.75
FY_H = 19.52
TARGET_FY_H = 14.87
"""The goal views come from a lower camera: 0.162 m instead of 0.212 m, same horizon (fitted
against renders at the goal pose on 6 mazes: 0.36 px residual over 5836 columns). Their walls
look taller, and their floor-line depths need this scale."""
WALL_HEIGHT_M = 0.303
"""Wall panels' height: the top edge is 0.43x as far above the horizon as the floor line is
below it for the 0.212 m camera."""
FLOOR_COLOURS = np.array([[232, 232, 232], [219, 179, 155]], np.float32)
FLOOR_TOLERANCE = 14
CELL = 0.4
"""Maze lattice pitch: corridor width, wall spacing."""
MIN_ROWS_BELOW_HORIZON = 3
"""A floor line closer than this to the horizon is too far (> ~6.6 m) to trust."""


FLOOR_GAP_PX = 4
"""Gaps in the floor up to this tall are filled: JPEG blending where the grey and blue floor
meet gives colours that match neither, and would read as a phantom wall."""


def floor_mask(image: np.ndarray) -> np.ndarray:
    """Pixels that have one of the floor colours, with short vertical gaps filled."""
    img = image.astype(np.float32)
    dist = np.min(
        np.stack([np.abs(img - c).max(axis=2) for c in FLOOR_COLOURS]),
        axis=0,
    )
    m = (dist < FLOOR_TOLERANCE).astype(np.uint8)
    kernel = np.ones((FLOOR_GAP_PX + 1, 1), np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel).astype(bool)


def floor_rows(image: np.ndarray) -> np.ndarray:
    """Per column, the topmost row of the floor region that touches the image bottom (the
    row where the nearest obstacle meets the floor); HEIGHT if the bottom row is not floor."""
    m = floor_mask(image)
    not_floor = ~m[::-1]  # bottom row first
    has = not_floor.any(axis=0)
    first = np.where(has, not_floor.argmax(axis=0), HEIGHT)
    return (HEIGHT - first).astype(np.float32)


def range_scan(image: np.ndarray, fy_h: float = FY_H) -> tuple[np.ndarray, np.ndarray]:
    """``(points, valid)``: per column, the floor-line point in the camera's ground frame as
    (x forward, y left) metres, and whether it can be trusted. ``fy_h``: fy * camera height
    (TARGET_FY_H for the goal views)."""
    v = floor_rows(image)
    u = np.arange(WIDTH, dtype=np.float32)
    valid = (v > HORIZON + MIN_ROWS_BELOW_HORIZON) & (v < HEIGHT)
    z = np.where(valid, fy_h / np.maximum(v - HORIZON, 1e-3), np.inf)
    forward = z
    left = np.where(valid, -(u - CX) / FX * np.where(valid, z, 0.0), np.inf)
    return np.stack([forward, left], axis=1), valid


def bearing(u: np.ndarray) -> np.ndarray:
    """Horizontal angle of image column ``u`` (radians, positive to the left)."""
    return -np.arctan((np.asarray(u, np.float32) - CX) / FX)


def depth_at(points: np.ndarray, valid: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Forward depth of the floor line under image columns ``u`` (inf where unknown)."""
    cols = np.clip(np.round(u).astype(int), 0, WIDTH - 1)
    return np.where(valid[cols], points[cols, 0], np.inf)
