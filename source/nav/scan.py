"""
A laser scan from one camera frame, by single-view geometry.

The floor is flat and untextured (two flat colours) and the camera looks level, so in every
image column the first non-floor pixel above the bottom edge is where a wall meets the floor.
A floor point at image row v lies at depth

    Z = h * f / (v - cy)

in front of the camera, and the column gives its bearing. That turns each 320x240 frame into a
120-degree range scan in metres: scale for free, which monocular SfM cannot give.

`CAMERA_HEIGHT` is the effective height, calibrated on the local simulator (source/calibrate.py)
by rendering the camera at known distances from a wall: the contact row fits
``h * f / (v - cy)`` with h*f = 18.78 and cy = 120 to within 4 mm, i.e. h = 0.204 at f = 92,
not the 0.15 the camera dict reports. Walls are thin slabs on the wall cells' centre lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FX = 92.0
CX = 160.0
CY = 120.0
CAMERA_HEIGHT = 0.204
MAX_RANGE = 0.9
MIN_DEPTH = CAMERA_HEIGHT * FX / (240 - 1 - CY)
"""The nearest floor the camera sees (bottom image row), about 0.16 m."""
"""Beyond this a pixel of error in the contact row is more than ~0.1 m of range."""

FLOOR_COLOURS = np.array([[235, 235, 235], [219, 179, 155]], np.int16)
FLOOR_TOLERANCE = 16


@dataclass(frozen=True)
class Scan:
    bearing: np.ndarray
    """Radians, counter-clockwise from the camera axis (positive = image left)."""
    range: np.ndarray
    """Metres along the ray; ``inf`` where no wall was found below the horizon."""
    hit: np.ndarray
    """True where the ray ends on a wall within ``MAX_RANGE``."""

    def points(self, max_range: float = MAX_RANGE) -> np.ndarray:
        """Wall points ``(N, 2)`` in the robot frame (x forward, y left). A ``max_range``
        beyond ``MAX_RANGE`` includes farther (less precise) contacts too."""
        ok = (
            np.isfinite(self.range)
            & (self.range <= max_range)
            & (self.range * np.cos(self.bearing) > MIN_DEPTH * 1.01)
        )
        r, b = self.range[ok], self.bearing[ok]
        return np.c_[r * np.cos(b), r * np.sin(b)]


def floor_mask(image: np.ndarray) -> np.ndarray:
    """Pixels within ``FLOOR_TOLERANCE`` of the segment joining the two floor colours in BGR:
    the colours themselves and the anti-aliased blends along their boundaries, which would
    otherwise read as the foot of a wall."""
    a = FLOOR_COLOURS[0].astype(np.float32)
    d = (FLOOR_COLOURS[1] - FLOOR_COLOURS[0]).astype(np.float32)
    p = image.astype(np.float32) - a
    t = np.clip((p @ d) / float(d @ d), 0.0, 1.0)
    nearest = t[..., None] * d
    return np.abs(p - nearest).max(axis=2) < FLOOR_TOLERANCE


def contact_rows(image: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Per column, the image row of the wall's foot (``-1`` if the floor reaches the horizon).
    Scans upward from the bottom edge and stops at the first non-floor pixel, so a floor
    colour inside a wall texture higher up cannot fool it."""
    mask = floor_mask(image)
    height = image.shape[0]
    below = mask[int(CY) + 1 :, columns][::-1]  # bottom row first
    not_floor = ~below
    first = np.argmax(not_floor, axis=0)
    found = not_floor[first, np.arange(len(columns))]
    rows = height - 1 - first
    return np.where(found, rows, -1)


def depth_per_column(image: np.ndarray) -> np.ndarray:
    """Depth (along the optical axis) of the nearest wall in every image column; ``inf``
    where the floor reaches the horizon."""
    rows = contact_rows(image, np.arange(image.shape[1])).astype(float)
    valid = (rows > CY + 1.5) & (rows < image.shape[0] - 2)
    return np.where(valid, CAMERA_HEIGHT * FX / np.maximum(rows - CY, 1e-3), np.inf)


def scan(image: np.ndarray, step: int = 4) -> Scan:
    columns = np.arange(step // 2, image.shape[1], step)
    rows = contact_rows(image, columns).astype(float)
    bearing = np.arctan2(CX - columns, FX)
    # a wall covering the bottom edge is nearer than the camera can see the floor: no wall
    # point (its distance is unknown), but nothing beyond it is free either
    too_near = rows >= image.shape[0] - 2
    valid = (rows > CY + 1.5) & ~too_near
    depth = np.where(valid, CAMERA_HEIGHT * FX / np.maximum(rows - CY, 1e-3), np.inf)
    depth = np.where(too_near, MIN_DEPTH, depth)
    rng = depth / np.cos(bearing)
    hit = valid & (rng <= MAX_RANGE)
    return Scan(bearing, rng, hit)
