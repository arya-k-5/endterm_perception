"""
Where the goal is, from its four photos, in the map's frame.

Each photo (the goal seen facing view 0, then turned 90, 180, 270 degrees) is a query: a VLAD
shortlist of exploration frames, each verified by RANSAC on keypoints lifted to metric wall
points, gives the photo's pose as frame pose composed with the two-view motion. Subtracting
the photo's turn gives a goal-pose vote. Votes from all photos and frames are clustered and the
biggest cluster wins: a look-alike frame votes somewhere else.

Those votes lean on the photo's own depth, which is coarse for far walls (a pixel of floor
contact is centimetres at a metre). The pose is then refined by resection (PnP in the plane):
every keypoint of a photo matched to a shortlisted frame's near wall points gives a world point
(from the map, where depth is good) and a bearing (from the photo, good to a pixel). The goal
pose is the one whose bearings to those points agree, solved robustly over all four photos at
once. Only the photo's bearings are used, never its depth. Goals sit on cell centres, so the
position snaps to one when it is within a few centimetres of it (it is not where the map is
locally off the lattice).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import geometry as geom
from .manhattan import CELL, unfold, wall_yaw
from .scan import depth_per_column, scan

VIEW_TURNS = (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)


class FrameCache:
    """Features and depth of exploration frames, computed when first needed."""

    def __init__(self, paths, size: int = 512) -> None:
        self.paths = paths
        self.size = size
        self._cache: OrderedDict[int, tuple[geom.Features, np.ndarray]] = OrderedDict()

    def __getitem__(self, i: int) -> tuple[geom.Features, np.ndarray]:
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        image = cv2.imread(str(self.paths[i]))
        if image is None:  # a missing or unreadable file: no evidence from it, not a crash
            item = (
                geom.Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float16)),
                np.full(320, np.inf),
            )
        else:
            item = (geom.features(image), depth_per_column(image))
        self._cache[i] = item
        if len(self._cache) > self.size:
            self._cache.popitem(last=False)
        return item


@dataclass(frozen=True)
class GoalEstimate:
    pose: tuple[float, float, float]
    raw_xy: tuple[float, float]
    """Position before snapping to a cell centre."""
    votes: int
    """Votes in the winning cluster."""
    inliers: int
    """Keypoint inliers summed over those votes."""
    score: float
    """Bearings that agree with ``pose`` in the resection (0 if it did not run)."""
    runner_up: float
    """Score of the next best candidate: a measure of ambiguity."""


def locate_view(
    image: np.ndarray,
    emap,
    frames: FrameCache,
    *,
    top: int = 15,
    min_inliers: int = 10,
    weak: bool = True,
    rays: list | None = None,
) -> list[tuple[np.ndarray, int, int]]:
    """Pose votes for where ``image`` was taken: (pose, inliers, frame index). With ``rays``,
    also appends (world x, world y, bearing in ``image``) for its keypoints matched to near
    wall points of the shortlisted frames: the resection's data."""
    q = emap.describer.describe(image)
    sim = emap.vlad.astype(np.float32) @ q
    f = geom.features(image)
    d = depth_per_column(image)
    out = []
    for j in np.argsort(-sim)[:top]:
        fj, dj = frames[int(j)]
        pa, pb = geom.match(fj, f)
        x, y, th = emap.poses[j]
        c, s = np.cos(th), np.sin(th)
        if rays is not None and len(pa):
            pts, ok = geom.lift(pa, dj, max_depth=RAY_DEPTH)
            if ok.any():
                p = pts[ok]
                wx = x + c * p[:, 0] - s * p[:, 1]
                wy = y + s * p[:, 0] + c * p[:, 1]
                rays.append(np.c_[wx, wy, geom.bearing(pb[ok])])
        m = geom.metric_motion(
            pa, pb, dj, d, iterations=200, tol=0.025, depth_scaled=True, max_depth=2.5
        )
        if m is not None and m.inliers >= min_inliers:
            out.append(
                (
                    np.array([x + c * m.dx - s * m.dy, y + s * m.dx + c * m.dy, th + m.dth]),
                    m.inliers,
                    int(j),
                )
            )
            continue
        # too few keypoints with depth (a long corridor): a weak vote at the frame itself,
        # turned by the two-view rotation; the resection sorts out where exactly
        rp = geom.relative_pose(pa, pb, min_inliers=12)
        if rp is not None and weak:
            out.append((np.array([x, y, th + rp.yaw]), max(1, rp.inliers // 4), int(j)))
    return out


RAY_DEPTH = 1.2
"""Map wall points used in the resection: depth from floor contact is good up to about here."""

SNAP = 0.04
"""Snap the goal to a cell centre only when it is this close to one."""


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def resect(rays: np.ndarray, init: np.ndarray, min_range: float = 0.15) -> tuple[np.ndarray, int]:
    """Planar resection: the pose (x, y, th) from which world points ``rays[:, :2]`` are seen
    at bearings ``rays[:, 2]`` (relative to th). Iteratively re-gated robust least squares from
    ``init``; returns the pose and the number of agreeing rays."""
    W, b = rays[:, :2], rays[:, 2]

    def residual(p):
        return _wrap(p[2] + b - np.arctan2(W[:, 1] - p[1], W[:, 0] - p[0]))

    p, n = np.asarray(init, float).copy(), 0
    for gate in np.radians([6.0, 3.0, 2.0]):
        far = np.hypot(W[:, 0] - p[0], W[:, 1] - p[1]) > min_range
        ok = far & (np.abs(residual(p)) < gate)
        if ok.sum() < 8:
            break
        p = least_squares(
            lambda q, ok=ok: residual(q)[ok], p, loss="huber", f_scale=np.radians(1)
        ).x
        n = int(ok.sum())
    return p, n


def locate_goal(
    targets: list[np.ndarray],
    emap,
    frames: FrameCache,
    *,
    tol_xy: float = 0.25,
    tol_th: float = np.radians(10),
) -> GoalEstimate | None:
    votes, rays = [], []
    for v, (turn, image) in enumerate(zip(VIEW_TURNS, targets, strict=False)):
        view_rays: list = []
        for pose, inl, _ in locate_view(image, emap, frames, top=25, rays=view_rays):
            votes.append((np.array([pose[0], pose[1], pose[2] - turn]), inl, v))
        # view v looks ``turn`` to the left of the goal heading
        rays += [r + np.array([0.0, 0.0, turn]) for r in view_rays]
    if not votes:
        return None
    P = np.array([v[0] for v in votes])
    W = np.array([v[1] for v in votes], float)
    V = np.array([v[2] for v in votes])
    # a true goal is seen by several of its photos; a look-alike place usually by one
    best = None
    for k in range(len(P)):
        d_xy = np.hypot(P[:, 0] - P[k, 0], P[:, 1] - P[k, 1])
        d_th = np.abs((P[:, 2] - P[k, 2] + np.pi) % (2 * np.pi) - np.pi)
        inl = (d_xy < tol_xy) & (d_th < tol_th)
        score = len(set(V[inl])) * W[inl].sum()
        if best is None or score > best[0]:
            best = (score, inl)
    _, inl = best
    w = W[inl]
    xy = (P[inl, :2] * w[:, None]).sum(axis=0) / w.sum()
    th = float(np.arctan2((np.sin(P[inl, 2]) * w).sum(), (np.cos(P[inl, 2]) * w).sum()))
    pose, agree = np.array([xy[0], xy[1], th]), 0
    if rays:
        # several starts around the cluster: with few votes it can be a cell off, and the
        # bearings alone have local minima; the pose most rays agree with wins
        R = np.vstack(rays)
        found = []
        for dx in (-0.2, -0.1, 0.0, 0.1, 0.2):
            for dy in (-0.2, -0.1, 0.0, 0.1, 0.2):
                p, n = resect(R, pose + np.array([dx, dy, 0.0]))
                if np.hypot(*(p[:2] - pose[:2])) < tol_xy + 0.05:
                    found.append((n, -np.hypot(dx, dy), p))
        if found:
            n, _, p = max(found, key=lambda t: (t[0], t[1]))
            if n >= 20:
                pose, agree = p, n
    xy, th = pose[:2], float(_wrap(pose[2]))
    fold = wall_yaw(scan(targets[0]))
    if fold is not None and fold.strength >= 0.5:
        refined = unfold(fold.value, np.pi / 2, th)
        if abs(refined - th) < np.radians(3 if agree else 8):
            th = refined
    # goals sit on cell centres, which are multiples of 0.2 m from the spawn
    raw = xy.copy()
    centre = np.round(xy / CELL) * CELL
    if np.hypot(*(centre - xy)) < SNAP or not agree:
        xy = centre
    others = ~inl & (np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) > 0.3)
    runner = float(
        max(
            (
                len(set(V[others & (np.hypot(P[:, 0] - p[0], P[:, 1] - p[1]) < tol_xy)]))
                * W[others & (np.hypot(P[:, 0] - p[0], P[:, 1] - p[1]) < tol_xy)].sum()
                for p in P[others]
            ),
            default=0.0,
        )
    )
    return GoalEstimate(
        (float(xy[0]), float(xy[1]), th),
        (float(raw[0]), float(raw[1])),
        int(inl.sum()),
        int(w.sum()),
        float(agree),
        runner,
    )


def composite_scan(targets: list[np.ndarray], max_range: float = 1.2) -> np.ndarray:
    """Wall points of all four photos in the goal's frame (view k is turned by k * 90 deg)."""
    out = []
    for turn, image in zip(VIEW_TURNS, targets, strict=False):
        p = scan(image).points(max_range)
        c, s = np.cos(turn), np.sin(turn)
        out.append(np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]])
    return np.vstack(out)
