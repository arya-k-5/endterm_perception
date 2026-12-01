"""
The goal's pose in the map frame, from its four views.

The challenge gives four views from the goal pose, at yaw 0, 90, 180 and 270 deg from the goal
heading (front, left, back, right); view 0 is the way to arrive facing. The same four views come
as ``target.jpg`` (side by side) with the exploration data, so this runs offline.

Feature matching is too weak here (repeated textures, wide baselines: keyframes near the goal
gave as few RANSAC inliers as far ones), so the map's geometry does the search and appearance
decides:

1. The four views' floor lines give a 360 deg range scan around the goal (geometry.py).
2. Its wall lines fix the goal heading mod 90 deg and its position mod 0.4 m (the lattice),
   which leaves one candidate per lattice cell and quarter turn.
3. Each candidate is scored with a beam model: along each of the views' rays, the range the
   floor line measured against the range to the wall map's nearest wall from that pose (sphere
   tracing a distance field). Free space is what tells places apart: near walls are everywhere,
   but a ray that runs 2 m where the map has a wall at 0.5 m rules a place out. The best few
   are refined on the distance field (scan points on walls), which is precise to millimetres.
4. Mazes repeat, so geometry alone can tie. Each surviving candidate predicts where each view
   was taken; the map frames nearest that pose are aligned to the view photometrically
   (direct.py, free sideways motion), and the candidate whose views agree best with what the
   map saw there wins. The alignments also refine the pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from . import direct
from . import geometry as g
from .closures import relative
from .trajectory import compose, scan_lines, wrap
from .wallmap import MIN_POST_HITS, WallMap

SCAN_MAX_M = 3.0
RASTER_M = 0.01
FIELD_SIGMA_M = 0.03
TOP_GEOMETRIC = 30
BEAM_COLUMN_STEP = 10
BEAM_MAX_M = 3.0
BEAM_SIGMA_M = 0.03
BEAM_SIGMA_REL = 0.06
TRACE_STEPS = 40
FRAME_SEARCH_M = 0.3
FRAME_SEARCH_RAD = np.radians(35)
FRAMES_PER_VIEW = 6
MAX_ALIGN_COST = 400.0
MAX_SHIFT_M = 0.05
MAX_SHIFT_RAD = np.radians(3)
"""How far the photometric check may move a view from where the candidate predicts it. Free to
wander (up to ~20 cm), a view of a wrong place found a look-alike texture in a frame 0.6 m away
and won (maze 27)."""
TIE_RATIO = 1.3
"""Appearance chooses among the geometric candidates; within this ratio of the best appearance
cost the better geometric fit wins. The pose itself is the geometric fit: scan-to-wall matching
is precise (mm), photometric alignment across the goal camera's lower height is not."""


def split_targets(image: np.ndarray) -> list[np.ndarray]:
    """The four views from ``target.jpg`` (side by side)."""
    w = image.shape[1] // 4
    return [image[:, i * w : (i + 1) * w] for i in range(4)]


def load_views(data_dir: Path) -> list[np.ndarray]:
    return split_targets(cv2.imread(str(Path(data_dir) / "target.jpg")))


@dataclass
class Scan:
    points: np.ndarray
    """(n, 2) wall points in the goal's frame (x along view 0)."""
    lattice_heading: float | None
    """Goal heading (mod 90 deg) that puts the scan's lines on the axes."""
    lines: list = field(default_factory=list)
    """(centre (2,), direction, length) in the goal's frame."""
    ray_angle: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Beam model rays: angle in the goal's frame..."""
    ray_range: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """... and measured range along it (capped at BEAM_MAX_M; floor line below the image: the
    nearest the camera can see)."""


def goal_scan(views: list[np.ndarray]) -> Scan:
    pts, lines, ra, rr = [], [], [], []
    cols = np.arange(BEAM_COLUMN_STEP // 2, g.WIDTH, BEAM_COLUMN_STEP)
    nearest = g.TARGET_FY_H / (g.HEIGHT - g.HORIZON)
    for i, v in enumerate(views):
        rows = g.floor_rows(v)[cols]
        b = g.bearing(cols.astype(np.float32)).astype(float)
        z = np.where(
            rows >= g.HEIGHT,
            nearest,
            np.where(
                rows > g.HORIZON + g.MIN_ROWS_BELOW_HORIZON,
                g.TARGET_FY_H / np.maximum(rows - g.HORIZON, 1e-3),
                np.inf,
            ),
        )
        ra.append(i * np.pi / 2 + b)
        rr.append(np.minimum(z / np.cos(b), BEAM_MAX_M))
        p, ok = g.range_scan(v, g.TARGET_FY_H)
        c, s = np.cos(i * np.pi / 2), np.sin(i * np.pi / 2)
        R = np.array([[c, -s], [s, c]])
        near = ok & (p[:, 0] < SCAN_MAX_M)
        pts.append(p[near] @ R.T)
        for ln in scan_lines(p, ok):
            lines.append((R @ ln.centre, ln.direction + i * np.pi / 2, ln.length))
    heading = None
    if lines:
        w = np.array([ln[2] for ln in lines])
        z = np.sum(w * np.exp(4j * np.array([ln[1] for ln in lines])))
        heading = -float(np.angle(z)) / 4
    return Scan(
        np.concatenate(pts) if pts else np.zeros((0, 2)),
        heading,
        lines,
        np.concatenate(ra),
        np.concatenate(rr),
    )


class WallField:
    """Distance from any map point to the nearest wall panel or stub, on a raster."""

    def __init__(self, wm: WallMap) -> None:
        ex, ey = wm.states()
        lo = wm.lo
        segs = []
        for st, post, op, wl, axis in (
            (ex, wm.ex_post, wm.ex_open, wm.ex_wall, 0),
            (ey, wm.ey_post, wm.ey_open, wm.ey_wall, 1),
        ):
            for ii, jj in zip(*np.nonzero(st == -1), strict=True):
                i, j = ii + lo[0], jj + lo[1]
                stub = post[ii, jj] >= MIN_POST_HITS and op[ii, jj] > wl[ii, jj]
                if axis == 0:
                    if stub:  # a short panel along the corridor, on its centre line
                        segs.append(((0.4 * i + 0.1, 0.4 * j), (0.4 * i + 0.3, 0.4 * j)))
                    else:
                        x = 0.4 * i + 0.2
                        segs.append(((x, 0.4 * j - 0.2), (x, 0.4 * j + 0.2)))
                elif stub:
                    segs.append(((0.4 * i, 0.4 * j + 0.1), (0.4 * i, 0.4 * j + 0.3)))
                else:
                    y = 0.4 * j + 0.2
                    segs.append(((0.4 * i - 0.2, y), (0.4 * i + 0.2, y)))
        s = np.array(segs, float).reshape(-1, 2, 2)
        self.segments = s
        self.origin = s.reshape(-1, 2).min(0) - 1.0
        top = s.reshape(-1, 2).max(0) + 1.0
        shape = np.ceil((top - self.origin) / RASTER_M).astype(int) + 1
        wall = np.zeros(shape, bool)
        for a, b in s:
            n = int(np.ceil(np.hypot(*(b - a)) / (RASTER_M / 2))) + 1
            t = np.linspace(0, 1, n)[:, None]
            q = np.round((a + t * (b - a) - self.origin) / RASTER_M).astype(int)
            wall[q[:, 0], q[:, 1]] = True
        self.dist = (distance_transform_edt(~wall) * RASTER_M).astype(np.float32)

    def lookup(self, pts: np.ndarray) -> np.ndarray:
        q = (pts - self.origin) / RASTER_M
        flat = q.reshape(-1, 2).T
        d = map_coordinates(self.dist, flat, order=1, mode="constant", cval=0.0)
        return d.reshape(pts.shape[:-1])

    def trace(self, poses: np.ndarray, angles: np.ndarray, max_m: float) -> np.ndarray:
        """Range to the nearest wall along each ray (C poses x R angles), by sphere tracing."""
        ang = poses[:, 2:3] + angles[None, :]
        d = np.stack([np.cos(ang), np.sin(ang)], -1)
        t = np.zeros(ang.shape)
        done = np.zeros(ang.shape, bool)
        for _ in range(TRACE_STEPS):
            p = poses[:, None, :2] + t[..., None] * d
            r = self.lookup(p)
            done |= r < 0.004
            t = np.where(done, t, np.minimum(t + np.maximum(r, 0.004), max_m))
        return t

    def score(self, points_map: np.ndarray) -> float:
        """Mean Gaussian closeness of the points to walls (1: all on walls)."""
        q = (points_map - self.origin) / RASTER_M
        d = map_coordinates(self.dist, q.T, order=1, mode="constant", cval=1.0)
        return float(np.mean(np.exp(-0.5 * (d / FIELD_SIGMA_M) ** 2)))


def _to_map(pose: np.ndarray, pts: np.ndarray) -> np.ndarray:
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pts @ np.array([[c, s], [-s, c]]) + pose[:2]


def lattice_offset(scan: Scan, heading: float) -> np.ndarray | None:
    """Goal position mod 0.4 m, from the scan's axis-aligned lines at this heading."""
    acc: dict[int, list] = {0: [], 1: []}
    c, s = np.cos(heading), np.sin(heading)
    for centre, direction, length in scan.lines:
        world_dir = float(wrap(heading + direction))
        wc = np.array([c * centre[0] - s * centre[1], s * centre[0] + c * centre[1]])
        if abs(np.sin(world_dir)) > 0.97:  # runs along y: lies on an x-line
            acc[0].append((wc[0], length))
        elif abs(np.cos(world_dir)) > 0.97:
            acc[1].append((wc[1], length))
    out = []
    for axis in (0, 1):
        if not acc[axis]:
            return None
        o, w = np.array(acc[axis]).T
        ang = 2 * np.pi * (0.2 - o) / g.CELL  # the goal coordinate + o sits on 0.2 (mod 0.4)
        out.append(float(np.angle(np.sum(w * np.exp(1j * ang)))) * g.CELL / (2 * np.pi))
    return np.array(out)


@dataclass
class Candidate:
    pose: np.ndarray
    geometric: float
    beam: float = 0.0
    appearance: float = np.inf
    refined: np.ndarray | None = None
    views_matched: int = 0


@dataclass
class GoalEstimate:
    pose: np.ndarray | None
    candidates: list[Candidate] = field(default_factory=list)
    margin: float = 0.0
    """Appearance cost of the runner-up over the winner's; near 1 is ambiguous."""


def geometric_candidates(scan: Scan, wf: WallField, map_poses: np.ndarray) -> list[Candidate]:
    if scan.lattice_heading is None or len(scan.points) < 30:
        return []
    lo = map_poses[:, :2].min(0) - 0.4
    hi = map_poses[:, :2].max(0) + 0.4
    tree = cKDTree(map_poses[:, :2])
    pts = scan.points[:: max(1, len(scan.points) // 400)]
    cands = []
    for k in range(4):
        h = float(wrap(scan.lattice_heading + k * np.pi / 2))
        off = lattice_offset(scan, h)
        if off is None:
            continue
        axes = [
            off[a]
            + g.CELL
            * np.arange(np.floor((lo[a] - off[a]) / g.CELL), np.ceil((hi[a] - off[a]) / g.CELL) + 1)
            for a in (0, 1)
        ]
        X, Y = np.meshgrid(*axes, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel()], 1)
        d, _ = tree.query(P, distance_upper_bound=0.5)
        P = P[np.isfinite(d)]  # only where the drives went
        poses = np.column_stack([P, np.full(len(P), h)])
        for chunk in np.array_split(poses, max(1, len(poses) // 500)):
            expected = wf.trace(chunk, scan.ray_angle, BEAM_MAX_M)
            sig = BEAM_SIGMA_M + BEAM_SIGMA_REL * scan.ray_range
            sc = np.mean(np.exp(-0.5 * ((expected - scan.ray_range[None]) / sig) ** 2), axis=1)
            cands += [Candidate(q.copy(), float(v)) for q, v in zip(chunk, sc, strict=True)]
    cands.sort(key=lambda c_: -c_.geometric)
    top = cands[:TOP_GEOMETRIC]
    for cd in top:  # refine on the field (scan points on walls)
        cd.beam = cd.geometric
        best = (wf.score(_to_map(cd.pose, pts)), cd.pose)
        for step, hstep in ((0.02, 1.0), (0.01, 1.0), (0.005, 0.5), (0.0025, 0.25)):
            for _ in range(6):  # re-centre until the grid's centre is best
                x0, moved = best[1], False
                for dx in (-step, 0, step):
                    for dy in (-step, 0, step):
                        for dh in (-np.radians(hstep), 0, np.radians(hstep)):
                            q = x0 + (dx, dy, dh)
                            sc = wf.score(_to_map(q, pts))
                            if sc > best[0] + 1e-9:
                                best, moved = (sc, q), True
                if not moved:
                    break
        cd.geometric, cd.pose = best
    return top


def appearance_check(
    cands: list[Candidate], views: list[np.ndarray], map_poses: np.ndarray, nodes, image_of
) -> None:
    """Each candidate's appearance cost (its best view's photometric alignment to the map frames
    within FRAME_SEARCH_M of the view's predicted pose) and its refined pose."""
    dv = [direct.prepare(v, g.TARGET_FY_H) for v in views]
    tree = cKDTree(map_poses[:, :2])
    cache: dict = {}
    for cd in cands:
        costs, refined = [], []
        for i in range(4):
            vp = np.array([cd.pose[0], cd.pose[1], float(wrap(cd.pose[2] + i * np.pi / 2))])
            idx = [
                j
                for j in tree.query_ball_point(vp[:2], FRAME_SEARCH_M)
                if abs(wrap(map_poses[j, 2] - vp[2])) < FRAME_SEARCH_RAD
            ]
            idx.sort(
                key=lambda j: (
                    np.hypot(*(map_poses[j, :2] - vp[:2]))
                    + 0.3 * abs(wrap(map_poses[j, 2] - vp[2]))
                )
            )
            best = None
            for j in idx[:FRAMES_PER_VIEW]:
                if j not in cache:
                    cache[j] = direct.prepare(image_of(*nodes[j]))
                rel = relative(vp, map_poses[j])  # the frame's pose in the view's frame
                x, c = direct.refine_pose(
                    dv[i], cache[j], rel, step=(0.01, 0.01, 0.02), levels=3, min_visible=150
                )
                # the candidate's pose is already precise (mm, from the walls): an alignment
                # that has to wander to match is another place's look-alike texture
                if (
                    np.hypot(*(x[:2] - rel[:2])) > MAX_SHIFT_M
                    or abs(wrap(x[2] - rel[2])) > MAX_SHIFT_RAD
                ):
                    continue
                if np.isfinite(c) and (best is None or c < best[0]):
                    best = (c, x, j)
            if best is None:
                continue
            c, x, j = best
            costs.append(c)
            if c < MAX_ALIGN_COST:
                vpose = compose(map_poses[j], relative(x, np.zeros(3)))  # frame pose + x^-1
                refined.append(
                    np.array([vpose[0], vpose[1], float(wrap(vpose[2] - i * np.pi / 2))])
                )
        cd.views_matched = len(costs)
        # the best view: photometric cost only compares like with like when the map frame is
        # close to the view (FRAME_SEARCH_M); the true place's views with only farther frames
        # cost 750-1100 (maze 27), more than a wrong place's look-alikes, so views without a
        # close frame are left out rather than averaged in
        cd.appearance = float(min(costs)) if costs else np.inf
        if refined:
            R = np.array(refined)
            cd.refined = np.array(
                [
                    np.median(R[:, 0]),
                    np.median(R[:, 1]),
                    float(np.angle(np.exp(1j * R[:, 2]).sum())),
                ]
            )


def localise(
    views: list[np.ndarray], wm: WallMap, map_poses: np.ndarray, nodes, image_of
) -> GoalEstimate:
    """``map_poses`` (n, 3) and ``nodes`` [(drive, frame)] of map frames (all, or a subset);
    ``image_of(drive, frame)`` loads one."""
    scan = goal_scan(views)
    wf = WallField(wm)
    cands = geometric_candidates(scan, wf, map_poses)
    if not cands:
        return GoalEstimate(None)
    appearance_check(cands, views, map_poses, nodes, image_of)
    cands.sort(key=lambda c: c.appearance)
    first = cands[0].appearance
    margin = cands[1].appearance / first if len(cands) > 1 and first > 0 else np.inf
    close = [c for c in cands if c.appearance <= TIE_RATIO * first]
    best = max(close, key=lambda c: c.geometric)
    return GoalEstimate(best.pose.copy(), cands, float(margin))
