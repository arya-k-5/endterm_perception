"""
A drive's poses in the map frame: odometry chained frame to frame, held on the maze lattice.

Map frame: origin at the spawn, x along the spawn heading, y to its left. Every spawn is at a
corridor centre facing along an axis (checked on 80 local mazes of both sizes), so in this
frame every wall panel lies on a line x = 0.2 (mod 0.4) or y = 0.2 (mod 0.4).

Per frame:
1. Odometry (odometry.py) gives the motion from the previous frame. A motion beyond what 5
   ticks can do (0.2 m, 0.4 rad), or none, falls back to the label's typical motion. (A frame's
   label is the action that produced it, and only roughly: actions change between captures.)
2. The range scan's wall segments, put in the map frame, should run along the axes and sit on
   the lattice lines; the median misfit corrects heading (mod 90 deg) and position (mod 0.4 m).
   This removes drift as long as the error stays under 45 deg and 0.2 m between frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import direct
from . import geometry as g
from .odometry import Features, Motion, Odometry

PURE_TURN_M = 0.01
"""A step that moves less than this is a turn on the spot."""
TURN_AGREE_RAD = np.radians(2)
MAX_STEP_M = 0.2
MAX_STEP_RAD = 1.0
"""Turns of 5 ticks are at most 0.3 rad, but collisions in the drives spin the robot further."""
LABEL_PRIOR = {
    "FORWARD": (0.135, 0.0, 0.0),
    "BACKWARD": (-0.135, 0.0, 0.0),
    "LEFT": (0.0, 0.0, 0.24),
    "RIGHT": (0.0, 0.0, -0.24),
    "IDLE": (0.0, 0.0, 0.0),
}
MAX_SCAN_M = 1.5
"""Scan points farther than this are too coarse (1 px of floor line ~ 7% of depth) to snap by."""


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def compose(pose: np.ndarray, m: Motion | tuple) -> np.ndarray:
    dx, dy, dth = (m.dx, m.dy, m.dth) if isinstance(m, Motion) else m
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    return np.array([x + c * dx - s * dy, y + s * dx + c * dy, float(wrap(th + dth))])


@dataclass
class Snap:
    dth: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    n_heading: int = 0
    heading_ok: bool = False
    n_x: int = 0
    n_y: int = 0


RUN_GAP_PX = 2.0
"""Neighbouring columns whose floor rows differ by more than this start a new run (an
occlusion edge)."""
LINE_TOL_PX = 1.0
"""Floor rows are whole pixels, so a sloped wall edge is a staircase of flat runs; each run on
its own would look like a short wall facing the camera. Lines are found in the image, where a
straight wall edge is straight too, with a tolerance that swallows the staircase."""
MIN_LINE_POINTS = 8
MIN_LINE_M = 0.05


@dataclass
class Line:
    centre: np.ndarray
    direction: float
    """Angle of the line in the camera's ground frame (mod pi)."""
    length: float
    points: np.ndarray


def scan_lines(points: np.ndarray, valid: np.ndarray) -> list[Line]:
    """Straight wall lines in a range scan: runs of neighbouring columns split recursively at
    the column farthest from the chord in the image (split-and-merge on (column, floor row)),
    then fitted in the ground frame, kept if long enough."""
    idx = np.flatnonzero(valid & (points[:, 0] < MAX_SCAN_M))
    lines: list[Line] = []
    if len(idx) < MIN_LINE_POINTS:
        return lines
    pts = points[idx]
    img = np.stack([idx.astype(float), g.HORIZON + g.FY_H / pts[:, 0]], 1)  # (u, v)
    breaks = np.flatnonzero((np.diff(idx) > 2) | (np.abs(np.diff(img[:, 1])) > RUN_GAP_PX))
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, len(pts)]
    stack = [(a_, b_) for a_, b_ in zip(starts, ends, strict=True) if b_ - a_ >= MIN_LINE_POINTS]
    while stack:
        a_, b_ = stack.pop()
        seg = img[a_:b_]
        chord = seg[-1] - seg[0]
        n = np.linalg.norm(chord)
        if n < 1e-6:
            continue
        normal = np.array([-chord[1], chord[0]]) / n
        dev = np.abs((seg - seg[0]) @ normal)
        k = int(np.argmax(dev))
        if dev[k] > LINE_TOL_PX and 0 < k < len(seg) - 1:
            if k + 1 >= MIN_LINE_POINTS:
                stack.append((a_, a_ + k + 1))
            if len(seg) - k >= MIN_LINE_POINTS:
                stack.append((a_ + k, b_))
            continue
        # least-squares image line through the staircase, its ends lifted to the ground
        A = np.column_stack([seg[:, 0], np.ones(len(seg))])
        (slope, icpt), *_ = np.linalg.lstsq(A, seg[:, 1], rcond=None)
        u0, u1 = seg[0, 0], seg[-1, 0]
        ends_g = []
        for u in (u0, u1):
            v = slope * u + icpt
            if v <= g.HORIZON + 0.5:
                break
            z = g.FY_H / (v - g.HORIZON)
            ends_g.append((z, -(u - g.CX) / g.FX * z))
        if len(ends_g) < 2:
            continue
        e0, e1 = np.array(ends_g)
        d = e1 - e0
        length = float(np.linalg.norm(d))
        if length >= MIN_LINE_M:
            gp = pts[a_:b_]
            lines.append(Line(gp.mean(axis=0), float(np.arctan2(d[1], d[0])), length, gp))
    return lines


def lattice_snap(pose: np.ndarray, points: np.ndarray, valid: np.ndarray) -> Snap:
    """How far the pose should move so the frame's wall lines sit on the lattice."""
    lines = scan_lines(points, valid)
    if not lines:
        return Snap()
    w = np.array([ln.length for ln in lines])
    ang = np.array([ln.direction for ln in lines])
    z = np.sum(w * np.exp(4j * (pose[2] + ang)))
    dth = -float(np.angle(z)) / 4
    th = pose[2] + dth
    # the lines agree on the axes: weighted resultant length of 4*angle near 1, enough wall
    agree = abs(z) / w.sum()
    c, s = np.cos(th), np.sin(th)

    def resid(v):
        return (v - 0.2 + g.CELL / 2) % g.CELL - g.CELL / 2

    snap = Snap(dth=dth, n_heading=len(lines), heading_ok=bool(agree > 0.97 and w.sum() >= 0.12))
    rx, wx, ry, wy = [], [], [], []
    for ln in lines:
        world_dir = float(wrap(4 * (th + ln.direction))) / 4
        if abs(world_dir) > np.radians(8):
            continue  # not along an axis: not a wall face, or a bad fit
        p = ln.points
        wxs = pose[0] + c * p[:, 0] - s * p[:, 1]
        wys = pose[1] + s * p[:, 0] + c * p[:, 1]
        if abs(np.cos(th + ln.direction)) < 0.5:  # runs along y: its x is a lattice line
            rx.append(float(np.median(resid(wxs))))
            wx.append(ln.length)
        else:
            ry.append(float(np.median(resid(wys))))
            wy.append(ln.length)
    if rx:
        snap.dx, snap.n_x = -float(np.average(rx, weights=wx)), len(rx)
    if ry:
        snap.dy, snap.n_y = -float(np.average(ry, weights=wy)), len(ry)
    return snap


SNAP_SMALL_RAD = np.radians(5)
"""Odometry drifts a fraction of a degree a frame: a heading correction this small is drift
and is applied at once."""
SNAP_PERSIST = 3
SNAP_PERSIST_FRAMES = 5
SNAP_PERSIST_RAD = np.radians(2)
"""A bigger correction is either a misread scene (lines that are not wall faces: one frame) or
a real error, say from an under-read collision spin (it persists, and consecutive frames agree
on it because odometry between them is good). It is applied once SNAP_PERSIST frames within
SNAP_PERSIST_FRAMES agree on it this well."""
SNAP_MAX_M = 0.12
SNAP_GAIN_M = 0.5


def plausible(m: Motion) -> bool:
    """What 5 ticks of a differential drive can do: at most ~0.2 m and 0.4 rad, and almost
    no sideways motion (it only drives forward/back and turns)."""
    return (
        np.hypot(m.dx, m.dy) <= MAX_STEP_M
        and abs(m.dth) <= MAX_STEP_RAD
        and abs(m.dy) <= 0.015 + 0.6 * abs(m.dx * m.dth)
    )


def apply_snap(pose: np.ndarray, s: Snap, big_heading_ok: bool = False) -> np.ndarray:
    """Heading: fully onto the nearest axis when the frame's wall lines agree and the correction
    is drift-sized (or a bigger one has persisted). Position: half way, ignoring corrections
    near the 0.2 m aliasing distance (a wrong line or the neighbouring lattice line)."""
    x, y, th = pose
    if s.n_heading and s.heading_ok and (abs(s.dth) < SNAP_SMALL_RAD or big_heading_ok):
        th = float(wrap(th + s.dth))
    if s.n_x and abs(s.dx) < SNAP_MAX_M:
        x += SNAP_GAIN_M * s.dx
    if s.n_y and abs(s.dy) < SNAP_MAX_M:
        y += SNAP_GAIN_M * s.dy
    return np.array([x, y, th])


@dataclass
class DriveTrack:
    poses: np.ndarray
    source: list[str] = field(default_factory=list)
    """Per frame: which estimate gave the motion that reached it ('direct', 'turn',
    'odometry', 'bearing' or 'label')."""
    steps: np.ndarray | None = None
    """(n, 3) per frame: the raw motion (dx, dy, dth) from the previous frame, before the
    lattice snap (frame 0: from the spawn)."""
    lattice: np.ndarray | None = None
    """(n, 5) per frame, measured at the pose before its snap: the wall lines' misfit from the
    lattice in position (dx, dy) and heading (dth), flags (bit 1: x measured, bit 2: y
    measured, bit 4: heading measured with lines that agree), and the heading correction that
    was applied."""


def frame_motion(odo: Odometry, fa: Features, fb: Features, da, db, label: str) -> tuple:
    """Motion from frame A to B: ``((dx, dy, dth), source)``. Direct alignment over the walls'
    dense depth (direct.py) decides, seeded by the bearing-shift turn, the feature estimate and
    the label; a pure turn takes the bearing-shift angle, which is the most precise there."""
    turn = odo.rotation(fa, fb)
    m = odo.step(fa, fb, label)
    if m is not None and not plausible(m):
        m = None
    prior_turn = turn if turn is not None else (m.dth if m is not None else 0.0)
    starts = [(m.dx, m.dth)] if m is not None else []
    if label == "FORWARD":
        starts.append((LABEL_PRIOR["FORWARD"][0], prior_turn))
    res = direct.align(da, db, prior_turn, starts=starts)
    if res is not None:
        dx, dth, _ = res
        if abs(dx) < PURE_TURN_M:
            # a turn on the spot: the bearing shift is the more precise angle, but a repeated
            # texture can fool its median, so it must agree with the photometric one
            if turn is not None and abs(turn - dth) < TURN_AGREE_RAD:
                return (0.0, 0.0, turn), "turn"
            return (0.0, 0.0, dth), "direct"
        return (dx, dx * dth / 2, dth), "direct"
    if m is not None:
        return (m.dx, m.dy, m.dth), "odometry"
    prior = LABEL_PRIOR.get(label, (0.0, 0.0, 0.0))
    if turn is not None and abs(turn) <= MAX_STEP_RAD:
        return (prior[0], 0.0, turn), "bearing"
    return prior, "label"


def track_drive(
    images,
    labels: list[str],
    odo: Odometry | None = None,
    snap: bool = True,
    features_out: list | None = None,
) -> DriveTrack:
    """Poses of one drive's frames in the map frame (drives start at the spawn)."""
    odo = odo or Odometry()
    poses, source, steps, lattice = [], [], [], []
    big: list[tuple[int, float]] = []  # recent drift-exceeding heading corrections
    pose = np.zeros(3)
    prev = None
    for k, image in enumerate(images):
        f, d = odo.features(image), direct.prepare(image)
        if features_out is not None:
            features_out.append(f)
        if prev is None:
            step, src = LABEL_PRIOR.get(labels[k], (0.0, 0.0, 0.0)), "label"
        else:
            step, src = frame_motion(odo, prev[0], f, prev[1], d, labels[k])
        pose = compose(pose, step)
        source.append(src)
        steps.append(step)
        if snap:
            pts, valid = g.range_scan(image)
            sn = lattice_snap(pose, pts, valid)
            big_ok = False
            if sn.heading_ok and abs(sn.dth) >= SNAP_SMALL_RAD:
                big = [b for b in big if k - b[0] < SNAP_PERSIST_FRAMES] + [(k, sn.dth)]
                agree = [b for b in big if abs(b[1] - sn.dth) < SNAP_PERSIST_RAD]
                if len(agree) >= SNAP_PERSIST:
                    big_ok, big = True, []
            before = pose[2]
            pose = apply_snap(pose, sn, big_ok)
            flags = (sn.n_x > 0) + 2 * (sn.n_y > 0) + 4 * bool(sn.n_heading and sn.heading_ok)
            lattice.append((sn.dx, sn.dy, flags, sn.dth, float(wrap(pose[2] - before))))
        poses.append(pose.copy())
        prev = (f, d)
    return DriveTrack(
        np.array(poses),
        source,
        np.array(steps, float),
        np.array(lattice, float).reshape(-1, 5),
    )
