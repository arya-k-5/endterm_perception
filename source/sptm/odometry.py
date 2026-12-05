"""
Planar motion between two frames from wall features with metric depth.

Each RootSIFT keypoint that lies on the nearest wall in its column gets that column's floor-line
depth (geometry.py), which puts it at a metric point on the ground plane, (forward, left) in the
camera's frame. Matched points of two frames are related by one planar rigid motion
(rotation + 2-D translation): fitted with 2-point RANSAC, then least squares on the inliers.
Keypoints on farther walls (no depth) still fix the rotation through their bearings.

Convention: ``Motion(dx, dy, dth)`` is frame B's pose in frame A's ground frame: B sits dx
metres ahead of A, dy to its left, turned dth radians to the left (counter-clockwise).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry as g

WALL_TOP_RATIO = 0.40
"""A wall's top edge is ~0.43x as far above the horizon as its floor line is below it; a
keypoint above 0.40x is on a farther wall, whose depth this column does not give."""
RATIO_TEST = 0.8
RANSAC_ITERS = 200
INLIER_M = 0.03
MIN_INLIERS = 6
FORWARD_RANGE = (-0.02, 0.17)
"""Forward motion in one frame interval (5 ticks of at most 0.03 m, plus noise)."""
PRIOR_TURN_TOL = 0.08
GUIDE_MARGIN_PX = 5.0
FAR_MARGIN_PX = 14.0
GUIDED_RATIO = 0.85
MAX_DESC_DIST = 0.9
MAX_DEPTH_M = 1.0
"""Ground points farther than this are too coarse for translation (1 px of floor line is ~5%
of depth at 1 m); they still help the rotation through their bearings."""


@dataclass(frozen=True)
class Motion:
    dx: float
    dy: float
    dth: float
    inliers: int = 0

    def matrix(self) -> np.ndarray:
        c, s = np.cos(self.dth), np.sin(self.dth)
        return np.array([[c, -s, self.dx], [s, c, self.dy], [0, 0, 1]])


@dataclass
class Features:
    """A frame's keypoints, RootSIFT descriptors and ground points (nan where no depth)."""

    uv: np.ndarray
    desc: np.ndarray
    ground: np.ndarray
    point: np.ndarray
    """(forward, left, up) in metres for keypoints on the nearest wall, any depth (nan
    otherwise): used to predict where a keypoint reappears."""
    sp: object = None
    """SuperPoint output, when the features come from SuperGlue's odometry (features.py)."""


class Odometry:
    def __init__(self, n_features: int = 800) -> None:
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def features(self, image: np.ndarray) -> Features:
        kps, des = self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kps) == 0:
            return Features(
                np.zeros((0, 2), np.float32),
                np.zeros((0, 128), np.float32),
                np.zeros((0, 2), np.float32),
                np.zeros((0, 3), np.float32),
            )
        des = np.sqrt(des / np.maximum(des.sum(axis=1, keepdims=True), 1e-9)).astype(np.float32)
        uv = np.float32([k.pt for k in kps])
        rows = g.floor_rows(image)
        cols = np.clip(np.round(uv[:, 0]).astype(int), 0, g.WIDTH - 1)
        vb = rows[cols]
        below = vb - g.HORIZON
        on_near_wall = (
            (below > g.MIN_ROWS_BELOW_HORIZON)
            & (vb < g.HEIGHT)
            & (uv[:, 1] <= vb)
            & (uv[:, 1] >= g.HORIZON - WALL_TOP_RATIO * below)
        )
        z_any = np.where(on_near_wall, g.FY_H / np.maximum(below, 1e-3), np.nan)
        left = -(uv[:, 0] - g.CX) / g.FX * z_any
        up = (g.HORIZON - uv[:, 1]) / g.FY * z_any
        point = np.stack([z_any, left, up], axis=1).astype(np.float32)
        z = np.where(z_any <= MAX_DEPTH_M, z_any, np.nan)
        ground = np.stack([z, -(uv[:, 0] - g.CX) / g.FX * z], axis=1).astype(np.float32)
        return Features(uv, des, ground, point)

    def guided_match(
        self,
        a: Features,
        b: Features,
        turn: float,
        turn_tol: float,
        forward_range: tuple[float, float] = FORWARD_RANGE,
    ) -> np.ndarray:
        """Matches restricted to where each keypoint of A can reappear in B: for keypoints with
        depth, the box spanned by predicting them under turns of ``turn +- turn_tol`` and
        forward moves of FORWARD_RANGE; for the others, a band around a pure turn. The ratio
        test runs among the candidates in that box only, so a repeated texture elsewhere in
        the frame cannot win, and matches must be mutual."""
        na, nb = len(a.desc), len(b.desc)
        if na < 2 or nb < 2:
            return np.zeros((0, 2), int)
        lo = np.full((na, 2), -np.inf)
        hi = np.full((na, 2), np.inf)
        has = np.isfinite(a.point).all(axis=1)
        if has.any():
            P = a.point[has].astype(float)
            us, vs = [], []
            for th in (turn - turn_tol, turn, turn + turn_tol):
                for dx in np.linspace(*forward_range, 4):
                    c, s_ = np.cos(th), np.sin(th)
                    qx, qy = P[:, 0] - dx, P[:, 1]
                    fx_, ly = c * qx + s_ * qy, -s_ * qx + c * qy
                    fx_ = np.maximum(fx_, 0.02)
                    us.append(g.CX - g.FX * ly / fx_)
                    vs.append(g.HORIZON - g.FY * P[:, 2] / fx_)
            us, vs = np.array(us), np.array(vs)
            lo[has] = np.stack([us.min(0), vs.min(0)], 1) - GUIDE_MARGIN_PX
            hi[has] = np.stack([us.max(0), vs.max(0)], 1) + GUIDE_MARGIN_PX
        far = ~has
        if far.any():
            ba = g.bearing(a.uv[far, 0])
            u_hi = g.CX - g.FX * np.tan(ba - turn - turn_tol)
            u_lo = g.CX - g.FX * np.tan(ba - turn + turn_tol)
            lo[far] = np.stack([u_lo - FAR_MARGIN_PX, a.uv[far, 1] - FAR_MARGIN_PX], 1)
            hi[far] = np.stack([u_hi + FAR_MARGIN_PX, a.uv[far, 1] + FAR_MARGIN_PX], 1)
        inside = (
            (b.uv[None, :, 0] >= lo[:, None, 0])
            & (b.uv[None, :, 0] <= hi[:, None, 0])
            & (b.uv[None, :, 1] >= lo[:, None, 1])
            & (b.uv[None, :, 1] <= hi[:, None, 1])
        )
        d = np.sqrt(
            np.maximum(
                (a.desc**2).sum(1)[:, None] + (b.desc**2).sum(1)[None, :] - 2 * a.desc @ b.desc.T, 0
            )
        )
        d = np.where(inside, d, np.inf)
        best_b = np.argmin(d, axis=1)
        best = d[np.arange(na), best_b]
        d2 = d.copy()
        d2[np.arange(na), best_b] = np.inf
        second = d2.min(axis=1)
        ok = np.isfinite(best) & (best < GUIDED_RATIO * second) & (best < MAX_DESC_DIST)
        best_a = np.argmin(d, axis=0)
        ok &= best_a[best_b] == np.arange(na)
        idx = np.flatnonzero(ok)
        return np.stack([idx, best_b[idx]], 1)

    def step(
        self, a: Features, b: Features, label: str | None = None, interval=None
    ) -> Motion | None:
        """Frame B's pose in frame A: a turn prior (median bearing shift, or the label), then
        guided matching around it, then the metric fit. ``interval`` (interval.Interval) sets
        how far the robot can have moved; the default is the local recordings' 5 ticks."""
        from .interval import DEFAULT

        iv = interval or DEFAULT
        turn = self.rotation(a, b)
        tol = PRIOR_TURN_TOL
        if turn is None:
            g_ = iv.label_turn_guess
            turn = {"LEFT": g_, "RIGHT": -g_}.get(label or "", 0.0)
            tol = iv.label_turn_tol
        matches = self.guided_match(a, b, turn, tol, forward_range=iv.dx_range)
        return self.motion(a, b, matches=matches)

    def match(self, a: Features, b: Features) -> np.ndarray:
        """Ratio-test matches as an (n, 2) array of index pairs."""
        if len(a.desc) < 2 or len(b.desc) < 2:
            return np.zeros((0, 2), int)
        pairs = self.bf.knnMatch(a.desc, b.desc, k=2)
        good = [
            (m.queryIdx, m.trainIdx)
            for m, *n in pairs
            if n and m.distance < RATIO_TEST * n[0].distance
        ]
        return np.array(good, int).reshape(-1, 2)

    def rotation(self, a: Features, b: Features) -> float | None:
        """Turn from A to B from the median bearing shift of all matches (no depth needed;
        exact for a pure turn, biased by parallax when the robot also moved)."""
        m = self.match(a, b)
        if len(m) < MIN_INLIERS:
            return None
        shift = g.bearing(a.uv[m[:, 0], 0]) - g.bearing(b.uv[m[:, 1], 0])
        return float(np.median(shift))

    def motion(
        self,
        a: Features,
        b: Features,
        rng: np.random.Generator | None = None,
        matches: np.ndarray | None = None,
    ) -> Motion | None:
        """Frame B's pose in frame A, or None if too few metric matches agree."""
        rng = rng or np.random.default_rng(0)
        m = self.match(a, b) if matches is None else matches
        if len(m) < MIN_INLIERS:
            return None
        pa, pb = a.ground[m[:, 0]], b.ground[m[:, 1]]
        ok = np.isfinite(pa).all(axis=1) & np.isfinite(pb).all(axis=1)
        pa, pb = pa[ok], pb[ok]
        if len(pa) < MIN_INLIERS:
            return None
        best = None
        for _ in range(RANSAC_ITERS):
            i, j = rng.choice(len(pa), 2, replace=False)
            T = _rigid(pb[[i, j]], pa[[i, j]])
            if T is None:
                continue
            err = np.linalg.norm(_apply(T, pb) - pa, axis=1)
            inl = err < INLIER_M
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < MIN_INLIERS:
            return None
        T = _rigid(pb[best], pa[best])
        if T is None:
            return None
        x0 = np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])
        # refine on bearings (2-D PnP): frame A's metric points must appear in frame B at the
        # columns where B saw them; bearings are precise, far points pin the rotation
        ua = a.ground[m[:, 0]]
        ub_cols = b.uv[m[:, 1], 0]
        has = np.isfinite(ua).all(axis=1)
        x = _refine_bearings(x0, ua[has], g.bearing(ub_cols[has]))
        if x is None:
            x = x0
        return Motion(float(x[0]), float(x[1]), float(x[2]), int(best.sum()))


BEARING_INLIER = np.radians(1.5)


def _refine_bearings(x0: np.ndarray, pts_a: np.ndarray, bear_b: np.ndarray) -> np.ndarray | None:
    """Gauss-Newton on bearing residuals, then once more on the inliers."""
    x = x0.astype(float).copy()
    keep = np.ones(len(pts_a), bool)
    for it in range(8):
        dx, dy, th = x
        c, s = np.cos(th), np.sin(th)
        q = pts_a - np.array([dx, dy])
        bx, by = c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]  # in B's frame
        pred = np.arctan2(by, bx)
        r = (pred - bear_b + np.pi) % (2 * np.pi) - np.pi
        if it in (0, 3):  # inliers by the current (first: RANSAC's) solution
            keep = np.abs(r) < (2 * BEARING_INLIER if it == 0 else BEARING_INLIER)
            if keep.sum() < MIN_INLIERS:
                return None
        n2 = bx**2 + by**2
        # d(pred)/d(bx, by) = (-by, bx) / n2;  d(bx,by)/d(dx,dy,th)
        dbx = np.stack([-c * np.ones_like(bx), -s * np.ones_like(bx), by], 1)
        dby = np.stack([s * np.ones_like(bx), -c * np.ones_like(bx), -bx], 1)
        J = (-by[:, None] * dbx + bx[:, None] * dby) / n2[:, None]
        J, rr = J[keep], r[keep]
        step, *_ = np.linalg.lstsq(J, -rr, rcond=None)
        x += step
        if np.abs(step).max() < 1e-6:
            break
    return x


def _rigid(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """2-D rotation + translation taking ``src`` points onto ``dst`` (least squares)."""
    if len(src) < 2:
        return None
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    t = cd - R @ cs
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = R, t
    return T


def _apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:2, :2].T + T[:2, 2]
