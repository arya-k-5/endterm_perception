"""
Which point features the SfM agent uses: SIFT (default) or SuperPoint + SuperGlue.

Chosen by the environment variable ``SPTM_FEATURES`` (``sift`` or ``superglue``), read when an
odometry is made, so worker processes inherit it. Point features serve two jobs:

1. the odometry's turn check (trajectory.frame_candidates: the bearing shift of matches, and a
   metric RANSAC fit), offline on the drives and online every step;
2. verifying loop closures (closures.Verifier: metric RANSAC).

Both call ``Odometry.match`` / ``guided_match``; the SuperGlue odometry answers those with
SuperGlue's matches, so everything downstream (RANSAC on ground points, bearing refinement)
is unchanged. Maps built with each backend are cached apart (``cache_name``).
"""

from __future__ import annotations

import os

import numpy as np

from .odometry import Features, Odometry


def backend() -> str:
    b = os.environ.get("SPTM_FEATURES", "sift").lower()
    if b not in ("sift", "superglue"):
        raise ValueError(f"SPTM_FEATURES must be sift or superglue, not {b!r}")
    return b


def cache_name() -> str:
    """The cache folder for maps built with the current backend (SIFT keeps the old name)."""
    return "sfm" if backend() == "sift" else f"sfm_{backend()}"


def make_odometry() -> Odometry:
    return SuperGlueOdometry() if backend() == "superglue" else Odometry()


class SuperGlueOdometry(Odometry):
    """Odometry whose point matches come from SuperPoint + SuperGlue."""

    def __init__(self) -> None:
        super().__init__()
        from .superglue import SuperGlueMatcher

        self.sg = SuperGlueMatcher()
        self._last: tuple | None = None  # (a, b, matches): rotation() and step() share a pair

    def features(self, image: np.ndarray) -> Features:
        from .superglue import as_features

        sp = self.sg.features(image)
        f = as_features(image, sp)
        f.sp = sp
        return f

    def match(self, a: Features, b: Features) -> np.ndarray:
        if a.sp is None or b.sp is None:
            return super().match(a, b)
        if self._last is not None and self._last[0] is a and self._last[1] is b:
            return self._last[2]
        ia, ib, _ = self.sg.match(a.sp, b.sp)
        m = np.stack([ia, ib], 1).astype(int).reshape(-1, 2)
        self._last = (a, b, m)
        return m

    def guided_match(
        self, a: Features, b: Features, turn: float, turn_tol: float, forward_range=None
    ) -> np.ndarray:
        # SuperGlue already judges each match in the context of all the others; the SIFT
        # path's prediction boxes exist to stop the ratio test being fooled by repeats
        return self.match(a, b)
