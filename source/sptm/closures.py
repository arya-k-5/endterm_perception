"""
Loop closures: pairs of frames that see the same place, with their relative pose.

The tracks drift slowly (heading is held on the lattice; position slips by at most a cell or
so), so two frames whose tracked poses are close probably see the same walls. For each such
pair of keyframes:

1. RootSIFT matches with the ratio test, then 2-point RANSAC on the walls' metric ground points
   and a bearing refinement (odometry.py), as for consecutive frames but with no motion prior.
2. Direct alignment over the walls' dense depth (direct.py), with sideways motion free, from the
   feature estimate and from the tracks' own estimate; the lower photometric error wins.

A closure is kept when enough features agree and the photometric error is low. Repeated wall
textures can still fool both; the pose graph's robust weights deal with the rest.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from . import direct
from .features import make_odometry
from .odometry import Odometry
from .trajectory import wrap

KEYFRAME_M = 0.10
KEYFRAME_RAD = 0.3
SEARCH_M = 0.7
"""Tracked positions this close may be the same place (slips are about a cell, 0.4 m)."""
SEARCH_RAD = np.radians(50)
MIN_PATH_M = 1.5
"""Within one drive, frames this close along the path are linked by odometry already."""
MAX_PER_KEYFRAME = 4
MIN_INLIERS = 12
SUPERGLUE_MIN_INLIERS = 30
"""SuperGlue finds about twice SIFT's matches per pair, so its bar is higher: on maze 25, 12
inliers let 7 closures more than 10 cm wrong through and they bent the map; 30 admitted 529,
none wrong, median error 5 mm (same cost and gap gates)."""
MAX_COST = 250.0
"""Photometric error (mean Huber, grey levels) above which a closure is rejected. Across a wide
baseline even a correct alignment costs 120-360 (resampling, occlusion edges); on maze 7, with
the other two gates, cost < 250 kept 361 closures and none off by more than 10 cm (median 6 mm),
while cost < 350 let 4 through."""
MAX_FEATURE_GAP_M = 0.06
"""Feature and photometric estimates must agree this well (wrong closures: median 0.14 m)."""


@dataclass
class Closure:
    a: tuple[int, int]
    """(drive, frame) of the first frame."""
    b: tuple[int, int]
    rel: np.ndarray
    """B's pose (dx, dy, dth) in A's frame."""
    inliers: int
    cost: float


def keyframes(poses: np.ndarray) -> np.ndarray:
    """Frame indices: the first, then each frame that moved KEYFRAME_M or turned KEYFRAME_RAD
    since the last keyframe."""
    keep = [0]
    for k in range(1, len(poses)):
        p, q = poses[keep[-1]], poses[k]
        if np.hypot(*(q[:2] - p[:2])) >= KEYFRAME_M or abs(wrap(q[2] - p[2])) >= KEYFRAME_RAD:
            keep.append(k)
    return np.array(keep)


def path_length(poses: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(np.hypot(*np.diff(poses[:, :2], axis=0).T))]


def relative(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """B's pose in A's frame."""
    c, s = np.cos(pa[2]), np.sin(pa[2])
    d = pb[:2] - pa[:2]
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], float(wrap(pb[2] - pa[2]))])


def candidates(tracks: list[np.ndarray]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Keyframe pairs whose tracked poses are close: ``[((drive, frame), (drive, frame))]``."""
    nodes, pos, head, along = [], [], [], []
    for d, poses in enumerate(tracks):
        kf = keyframes(poses)
        s = path_length(poses)
        for k in kf:
            nodes.append((d, int(k)))
            pos.append(poses[k, :2])
            head.append(poses[k, 2])
            along.append(s[k])
    pos, head, along = np.array(pos), np.array(head), np.array(along)
    tree = cKDTree(pos)
    out = set()
    for i, nbrs in enumerate(tree.query_ball_point(pos, SEARCH_M)):
        scored = []
        for j in nbrs:
            if j <= i:
                continue
            same = nodes[i][0] == nodes[j][0]
            if same and abs(along[i] - along[j]) < MIN_PATH_M:
                continue
            dth = abs(float(wrap(head[i] - head[j])))
            if dth > SEARCH_RAD:
                continue
            scored.append((np.hypot(*(pos[i] - pos[j])) + 0.3 * dth, j))
        for _, j in sorted(scored)[:MAX_PER_KEYFRAME]:
            out.add((nodes[i], nodes[j]))
    return sorted(out)


CACHE_FRAMES = 3000
"""Keyframes whose features are kept in memory (~0.3 MB each)."""


class Verifier:
    def __init__(self, image_of, odo: Odometry | None = None, cache: int = CACHE_FRAMES) -> None:
        """``image_of(drive, frame)`` returns the BGR image."""
        self.image_of = image_of
        self.odo = odo or make_odometry()
        self.cache = cache
        self._store: OrderedDict = OrderedDict()

    def _get(self, node):
        if node in self._store:
            self._store.move_to_end(node)
            f, d = self._store[node]
        else:
            img = self.image_of(*node)
            f, d = self.odo.features(img), direct.prepare(img)
            self._store[node] = (replace(f, desc=f.desc.astype(np.float16)), d)
            if len(self._store) > self.cache:
                self._store.popitem(last=False)
            return f, d
        return replace(f, desc=f.desc.astype(np.float32)), d

    def verify(self, a, b, prior: np.ndarray) -> Closure | None:
        fa, da = self._get(a)
        fb, db = self._get(b)
        m = self.odo.motion(fa, fb)
        bar = SUPERGLUE_MIN_INLIERS if getattr(self.odo, "sg", None) is not None else MIN_INLIERS
        if m is None or m.inliers < bar:
            return None
        feat = np.array([m.dx, m.dy, m.dth])
        best = None
        for x0 in (feat, prior):
            x, e = direct.refine_pose(da, db, x0)
            if best is None or e < best[1]:
                best = (x, e)
        x, e = best
        if not np.isfinite(e) or e > MAX_COST:
            return None
        if np.hypot(*(x[:2] - feat[:2])) > MAX_FEATURE_GAP_M:
            return None
        return Closure(a, b, x, m.inliers, e)
