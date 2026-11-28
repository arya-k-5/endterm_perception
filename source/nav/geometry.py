"""
Two-view geometry on RootSIFT keypoints: matching with Lowe's ratio test, the yaw between two
views, and RANSAC-verified relative pose.

The camera turns about a vertical axis through its centre and never pitches or rolls, so for a
pure turn every matched keypoint's bearing atan2(cx - u, f) shifts by the same angle: the yaw is
the median shift. When the camera also moved, parallax spreads the shifts; the essential matrix
(RANSAC, then cheirality in recoverPose) separates rotation from translation direction.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .scan import CAMERA_HEIGHT, CX, CY, FX

_HF = CAMERA_HEIGHT * FX
MAX_LIFT_DEPTH = 1e9
"""No cap by default (mapping: strict tolerance already rejects poor far points)."""
K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])
RATIO = 0.8

# one detector and matcher per thread: they are not safe to share across threads
_local = threading.local()


def _tools():
    if not hasattr(_local, "sift"):
        _local.sift = cv2.SIFT_create()
        _local.matcher = cv2.BFMatcher(cv2.NORM_L2)
    return _local.sift, _local.matcher


@dataclass
class Features:
    xy: np.ndarray
    """(N, 2) float32 pixel coordinates."""
    des: np.ndarray
    """(N, 128) float32 RootSIFT descriptors."""

    def __len__(self) -> int:
        return len(self.xy)


def features(image: np.ndarray) -> Features:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    kp, des = _tools()[0].detectAndCompute(gray, None)
    if des is None or len(kp) == 0:
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float16))
    des = des / np.maximum(des.sum(axis=1, keepdims=True), 1e-7)
    # float16 halves the memory of a big maze's tens of thousands of frames
    return Features(np.float32([k.pt for k in kp]), np.sqrt(des).astype(np.float16))


def match(a: Features, b: Features, ratio: float = RATIO) -> tuple[np.ndarray, np.ndarray]:
    """Matched pixel coordinates ``(pa, pb)`` after the ratio test."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    pairs = _tools()[1].knnMatch(a.des.astype(np.float32), b.des.astype(np.float32), k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    ia = np.array([g.queryIdx for g in good], int)
    ib = np.array([g.trainIdx for g in good], int)
    return a.xy[ia], b.xy[ib]


def bearing(xy: np.ndarray) -> np.ndarray:
    return np.arctan2(CX - xy[:, 0], FX)


def yaw_from_bearings(pa: np.ndarray, pb: np.ndarray) -> tuple[float, int]:
    """Yaw of view b relative to view a (CCW positive) from matched points, and the number of
    matches agreeing within 3 degrees of it. A point at bearing beta in a appears at
    beta - dyaw in b."""
    if len(pa) < 6:
        return float("nan"), 0
    shift = bearing(pa) - bearing(pb)
    med = float(np.median(shift))
    agree = np.abs(shift - med) < np.radians(3)
    if agree.sum() >= 4:
        med = float(np.median(shift[agree]))
    return med, int(agree.sum())


def lift(
    xy: np.ndarray, depth: np.ndarray, margin: float = 2.0, max_depth: float = 1e9
) -> tuple[np.ndarray, np.ndarray]:
    """Robot-frame 2D points (x forward, y left) for keypoints that sit on the nearest wall of
    their column: below the horizon and above that column's floor contact. ``depth`` is the
    per-column depth from :func:`scan.depth_per_column`. Returns ``(points, valid)``."""
    u = np.clip(np.round(xy[:, 0]).astype(int), 0, len(depth) - 1)
    z = depth[u]
    contact = CY + _HF / np.where(np.isfinite(z), z, np.inf)
    valid = (
        np.isfinite(z) & (z < max_depth) & (xy[:, 1] > CY + margin) & (xy[:, 1] < contact - margin)
    )
    pts = np.c_[z, -(xy[:, 0] - CX) * z / FX]
    return pts, valid


def rigid_2d(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Least-squares (dx, dy, dth) with b ~ R(dth) a + t (Kabsch in 2D)."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    th = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    c, s = np.cos(th), np.sin(th)
    t = cb - np.array([[c, -s], [s, c]]) @ ca
    return float(t[0]), float(t[1]), float(th)


@dataclass(frozen=True)
class Motion:
    dx: float
    dy: float
    dth: float
    """Pose of view b in view a's robot frame."""
    inliers: int


def metric_motion(
    pa: np.ndarray,
    pb: np.ndarray,
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    *,
    iterations: int = 100,
    tol: float = 0.03,
    rng: np.random.Generator | None = None,
    depth_scaled: bool = False,
    max_depth: float | None = None,
) -> Motion | None:
    """Metric relative pose from matched keypoints lifted to 2D wall points in both views
    (RGB-D style visual odometry, with the scan as the depth sensor). RANSAC on 2-point
    minimal samples, then a refit on the inliers."""
    qa, va = lift(pa, depth_a, max_depth=max_depth or MAX_LIFT_DEPTH)
    qb, vb = lift(pb, depth_b, max_depth=max_depth or MAX_LIFT_DEPTH)
    ok = va & vb
    qa, qb = qa[ok], qb[ok]
    if len(qa) < 4:
        return None
    rng = rng or np.random.default_rng(0)
    # a pixel of contact row is ~z^2 / (h f) metres of depth: with ``depth_scaled`` far
    # points get a looser test (more inliers, less precise -- for finding a place, not mapping)
    za, zb = qa[:, 0], qb[:, 0]
    point_tol = tol + (1.5 * (za**2 + zb**2) / (2 * _HF) if depth_scaled else 0.0)
    best = None
    for _ in range(iterations):
        i = rng.choice(len(qa), 2, replace=False)
        if np.linalg.norm(qa[i[0]] - qa[i[1]]) < 0.05:
            continue
        # transform mapping b's points onto a's: a = R b + t  => pose of b in a
        dx, dy, dth = rigid_2d(qb[i], qa[i])
        c, s = np.cos(dth), np.sin(dth)
        pred = qb @ np.array([[c, s], [-s, c]]) + np.array([dx, dy])
        inl = np.linalg.norm(pred - qa, axis=1) < point_tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 4:
        return None
    dx, dy, dth = rigid_2d(qb[best], qa[best])
    return Motion(dx, dy, dth, int(best.sum()))


def frame_motion(
    pa: np.ndarray,
    pb: np.ndarray,
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    hint: str | None = None,
    forward: float = 0.15,
    max_ticks: int = 5,
) -> tuple[Motion | None, str]:
    """The motion between two consecutive views, chosen among hypotheses by how many matched
    keypoints each explains: the metric RANSAC solution, a pure turn by the bearing shift, and
    a straight move of ``forward`` metres. A turn in place has no parallax, which a RANSAC on
    lifted points can mistake for a small translation with the wrong rotation, and distant
    points barely move when driving straight, which looks like no motion; scoring each in
    bearing space, with a bonus for agreeing with ``hint`` (the recorded action, or the
    command we sent), settles it."""
    if len(pa) < 6:
        return None, "none"
    yaw, agree = yaw_from_bearings(pa, pb)
    vo = metric_motion(pa, pb, depth_a, depth_b)
    candidates: list[tuple[Motion, str]] = []
    if agree >= 6:
        candidates.append((Motion(0.0, 0.0, yaw, agree), "turn"))
    if vo is not None and vo.inliers >= 4:
        candidates.append((vo, "vo"))
    if hint in ("FORWARD", "BACKWARD"):
        sign = 1.0 if hint == "FORWARD" else -1.0
        candidates.append((Motion(sign * forward, 0.0, 0.0, 0), "straight"))
    candidates = [c for c in candidates if feasible(c[0], max_ticks)]
    if not candidates:
        return None, "none"
    moving = hint in ("FORWARD", "BACKWARD")
    bonus = 0.25 * len(pa)
    qa, va = lift(pa, depth_a)
    qb, vb = lift(pb, depth_b)
    ba = bearing(pa)
    bb = bearing(pb)
    best, best_score = None, -1.0
    for m, name in candidates:
        c, s = np.cos(m.dth), np.sin(m.dth)
        # predicted bearing in b of a's lifted points (or of the direction, for unlifted ones)
        if va.any():
            p = qa[va] - np.array([m.dx, m.dy])
            pred = np.arctan2(-s * p[:, 0] + c * p[:, 1], c * p[:, 0] + s * p[:, 1])
            lifted = np.abs(_wrap(pred - bb[va])) < np.radians(1.5)
        else:
            lifted = np.zeros(0, bool)
        far = ~va
        unlifted = np.abs(_wrap(ba[far] - m.dth - bb[far])) < np.radians(
            1.5 + 30 * np.hypot(m.dx, m.dy)
        )
        score = float(lifted.sum() + 0.5 * unlifted.sum())
        # a turn label does not rule out translation: captures mix the 5 ticks between
        # them, so a "LEFT" frame often also moved forward. Only a move label is evidence.
        translates = np.hypot(m.dx, m.dy) > 0.04
        if moving and translates:
            score += bonus
        if score > best_score:
            best, best_score = (m, name), score
    assert best is not None
    return best


TICK_FORWARD = 0.03
TICK_TURN = np.radians(3.44)


def feasible(m: Motion, ticks: int, slack: float = 1.15) -> bool:
    """Whether a motion is something the robot can do in ``ticks`` ticks: at most 0.03 m and
    3.44 deg per tick, and no sideways motion beyond what an arc produces (a differential
    drive cannot strafe)."""
    dist = float(np.hypot(m.dx, m.dy))
    # No cap on rotation: a bump into a wall can spin the robot far more than its turn
    # rate. Translation it cannot exceed.
    if dist > slack * ticks * TICK_FORWARD + 0.01:
        return False
    return abs(m.dy) <= 0.02 + dist * abs(np.sin(m.dth))


def fold_support(
    pa: np.ndarray, pb: np.ndarray, rotation: float, tol: float = np.radians(4)
) -> int:
    """How many matched keypoints shift in bearing by ``rotation`` (what a turn by that much
    predicts). Candidate yaws a quarter-turn apart give very different counts."""
    if len(pa) == 0:
        return 0
    return int((np.abs(_wrap(bearing(pa) - bearing(pb) - rotation)) < tol).sum())


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class RelativePose:
    yaw: float
    """Rotation of view b relative to view a, radians CCW."""
    direction: float
    """Direction of b's centre from a's, in a's frame (radians, 0 = ahead); nan if no parallax."""
    inliers: int
    parallax: float
    """Median residual bearing shift after removing the rotation, radians."""


def relative_pose(pa: np.ndarray, pb: np.ndarray, min_inliers: int = 12) -> RelativePose | None:
    """RANSAC two-view geometry. Falls back to pure rotation when parallax is too small for an
    essential matrix to be meaningful."""
    if len(pa) < min_inliers:
        return None
    yaw, agree = yaw_from_bearings(pa, pb)
    shift = bearing(pa) - bearing(pb)
    parallax = float(np.median(np.abs(shift - yaw)))
    if parallax < np.radians(0.8):
        return RelativePose(yaw, float("nan"), agree, parallax) if agree >= min_inliers else None
    E, mask = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    n, R, t, mask = cv2.recoverPose(E, pa, pb, K, mask=mask)
    if n < min_inliers:
        return None
    # camera frame: x right, y down, z forward. Robot frame: x forward, y left.
    yaw_e = float(np.arctan2(R[0, 2], R[2, 2]))
    # t is a's origin in b's frame up to scale; b's centre in a's frame is -R^T t
    c = (-R.T @ t).ravel()
    direction = float(np.arctan2(-c[0], c[2]))
    return RelativePose(yaw_e, direction, int(n), parallax)
