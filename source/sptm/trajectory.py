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
from .features import make_odometry
from .interval import DEFAULT as DEFAULT_INTERVAL
from .interval import Interval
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
FLAT_MIN_COLUMNS = 30
"""A line within one or two pixel rows has no measurable slope unless it is wide: gaps in the
floor line break a sloped wall's staircase into flat pieces 8-15 columns wide, each of which
would read as a wall facing the camera (on maze 22's goal views they outweighed the real walls).
A real head-on wall spans 37 px at 1 m, more when nearer."""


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
        if np.ptp(seg[:, 1]) <= 1.0 and np.ptp(seg[:, 0]) < FLAT_MIN_COLUMNS:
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
SNAP_PERSIST_RAD = np.radians(4)
"""A bigger correction is either a misread scene (lines that are not wall faces: one frame) or
a real error, say from an under-read collision spin (it persists, and consecutive frames agree
on it because odometry between them is good). It is applied once SNAP_PERSIST frames within
SNAP_PERSIST_FRAMES agree on it this well."""
SNAP_MAX_M = 0.12
SNAP_GAIN_M = 0.5


def plausible(m: Motion, interval: Interval = DEFAULT_INTERVAL) -> bool:
    """What 5 ticks of a differential drive can do: at most ~0.2 m and 0.4 rad, and almost
    no sideways motion (it only drives forward/back and turns)."""
    return (
        np.hypot(m.dx, m.dy) <= interval.max_step_m
        and abs(m.dth) <= interval.max_step_rad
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


COLLISION_RAD = 0.25
"""Candidate turns larger than this get a free sideways refinement: collisions spin and slide
the robot, which a differential drive's arc cannot express."""
CANDIDATE_COST_RATIO = 2.0
CANDIDATE_AGREE_RAD = np.radians(3)
LATTICE_FIT_RAD = np.radians(6)
LATTICE_MISFIT_RAD = np.radians(12)
"""A candidate is judged wrong only when its lines clearly misfit (more than this); turns that
differ by a multiple of 90 deg give the same misfit, so rivals within this of one are dropped."""
"""On the 99x99 maze single steps went 50-80 deg wrong where a repeated texture or a
collision's slide made a wrong turn photometrically cheaper than the true one (301 vs 494).
The heading before a step is held on the lattice, so the frame's own wall lines tell which
candidate turn is right: among candidates within CANDIDATE_COST_RATIO of the cheapest, those
whose lines then sit within LATTICE_FIT_RAD of an axis win."""


def frame_candidates(
    odo: Odometry,
    fa: Features,
    fb: Features,
    da,
    db,
    label: str,
    interval: Interval = DEFAULT_INTERVAL,
) -> list:
    """Candidate motions from frame A to B: ``[((dx, dy, dth), source, cost)]``, cheapest
    first. Direct alignment over the walls' dense depth (direct.py), seeded by the bearing-shift
    turn, the feature estimate and the label; a pure turn takes the bearing-shift angle when it
    agrees (the most precise there). Falls back to features, bearing or label (cost inf)."""
    turn = odo.rotation(fa, fb)
    m = odo.step(fa, fb, label, interval)
    # the features' turn, even from a motion too slid to be plausible (collisions): it is the
    # independent check on the photometric candidates' turns
    support = m.dth if m is not None else turn
    if m is not None and not plausible(m, interval):
        m = None
    prior_turn = turn if turn is not None else (m.dth if m is not None else 0.0)
    starts = [(m.dx, m.dth)] if m is not None else []
    if label == "FORWARD":
        starts.append((interval.forward_prior, prior_turn))
    seeds = direct.align(
        da,
        db,
        prior_turn,
        dx_range=interval.dx_range,
        starts=starts,
        all_seeds=True,
        wide_dx=interval.wide_dx,
        wide_turn=interval.wide_turn,
    )
    out = []
    for dx, dth, c in seeds or []:
        if not np.isfinite(c):
            continue
        if abs(dth) > COLLISION_RAD:
            x, c2 = direct.refine_pose(
                da,
                db,
                (dx, dx * dth / 2, dth),
                step=(0.01, 0.01, 0.02),
                min_visible=direct.MIN_VISIBLE,
            )
            if c2 < c and abs(x[1]) <= 0.06:
                out.append(((float(x[0]), float(x[1]), float(x[2])), "direct", c2))
                continue
        if abs(dx) < PURE_TURN_M:
            if turn is not None and abs(turn - dth) < TURN_AGREE_RAD:
                out.append(((0.0, 0.0, turn), "turn", c))
            else:
                out.append(((0.0, 0.0, dth), "direct", c))
        else:
            out.append(((dx, dx * dth / 2, dth), "direct", c))
    # a frame labelled LEFT or RIGHT turned that way: only the up to 4 other ticks of a mixed
    # frame interval can turn back (and turning on the spot cannot collide)
    bound = interval.wrong_way_rad
    if label == "LEFT":
        out = [c for c in out if c[0][2] >= -bound] or out
    elif label == "RIGHT":
        out = [c for c in out if c[0][2] <= bound] or out
    if out:
        out.sort(key=lambda t: t[2])
        if support is not None and abs(float(wrap(out[0][0][2] - support))) > FEATURE_AGREE_RAD:
            backed = [
                c
                for c in out
                if abs(float(wrap(c[0][2] - support))) <= FEATURE_AGREE_RAD
                and c[2] <= CANDIDATE_COST_RATIO * out[0][2]
            ]
            if backed:
                c = backed[0]
                out.remove(c)
                out.insert(0, (c[0], c[1] + "+features", c[2]))
        return out
    if m is not None:
        return [((m.dx, m.dy, m.dth), "odometry", np.inf)]
    prior = interval.label_prior(label)
    if turn is not None and abs(turn) <= interval.max_step_rad:
        return [((prior[0], 0.0, turn), "bearing", np.inf)]
    return [(prior, "label", np.inf)]


LABEL_WRONG_WAY_RAD = 0.25
"""A LEFT or RIGHT frame's turn may go the other way by at most this (4 ticks of 0.06 rad): on
maze 29 a RIGHT turn of -17 deg was read as +56 deg."""
FEATURE_AGREE_RAD = np.radians(5)
"""When the photometrically cheapest turn disagrees with the features' turn by more than this
and a candidate within CANDIDATE_COST_RATIO agrees, that one is the default. On the 99x99
maze's three lost steps the features' turn was within 1.3 deg of the truth each time, while
the cheapest photometric turn was 50-99 deg off."""
MAX_PENDING_FRAMES = 40
"""How long an ambiguous step may wait for a frame with good wall lines to settle it; then
the hypothesis whose lines (even weak ones) sat nearest the axes over the wait wins. On the
99x99 maze one collision spin waited 16 frames for good lines, while weak lines read the wrong
hypothesis 8-17 deg off axis throughout."""


def rivals(cands: list) -> list:
    """Candidates that compete with the cheapest: within CANDIDATE_COST_RATIO of its cost and
    turning differently."""
    best = cands[0]
    q = np.pi / 2
    out = []
    for c in cands[1:]:
        diff = float(wrap(c[0][2] - best[0][2]))
        mod = abs((diff + q / 2) % q - q / 2)
        if (
            c[2] <= CANDIDATE_COST_RATIO * best[2]
            and abs(diff) > CANDIDATE_AGREE_RAD
            and mod > LATTICE_MISFIT_RAD
        ):
            out.append(c)
    return out


def lattice_fit(pose: np.ndarray, points, valid) -> tuple[int, float | None]:
    """+1 if the frame's wall lines, seen from ``pose``, agree and sit near an axis, -1 if
    they agree and clearly do not, 0 if they cannot tell; and their heading misfit, if there
    are lines at all."""
    sn = lattice_snap(pose, points, valid)
    verdict = 0
    if sn.n_heading and sn.heading_ok:
        if abs(sn.dth) < LATTICE_FIT_RAD:
            verdict = 1
        elif abs(sn.dth) > LATTICE_MISFIT_RAD:
            verdict = -1
    return verdict, (abs(sn.dth) if sn.n_heading else None)


def _decide(verdicts: list[int], alts: list) -> int | None:
    """Which hypothesis the lines settle on, or None: the cheapest (0) unless its lines clearly
    misfit while another's fit, then the cheapest that fits."""
    if verdicts[0] == 1 or (len(verdicts) > 1 and all(v == -1 for v in verdicts[1:])):
        return 0
    good = [i for i, v in enumerate(verdicts) if v == 1]
    if verdicts[0] == -1 and good:
        return min(good, key=lambda i: alts[i][2])
    return None


def frame_motion(odo: Odometry, fa: Features, fb: Features, da, db, label: str) -> tuple:
    """The cheapest candidate motion from A to B: ``((dx, dy, dth), source)``."""
    step, src, _ = frame_candidates(odo, fa, fb, da, db, label)[0]
    return step, src


def _least_misfit(mis: list[list[float]]) -> int:
    """The hypothesis whose lines sat nearest the axes (median misfit); the cheapest (0) if
    there were no lines, or it is as good."""
    med = [float(np.median(m)) if len(m) >= 3 else np.inf for m in mis]
    if not np.isfinite(min(med)) or med[0] <= min(med) + np.radians(4):
        return 0
    return int(np.argmin(med))


class _Chain:
    """Poses of one drive, frame by frame: compose a step, then hold it on the lattice."""

    def __init__(self, snap: bool) -> None:
        self.snap = snap
        self.pose = np.zeros(3)
        self.big: list[tuple[int, float]] = []  # recent drift-exceeding heading corrections
        self.poses, self.source, self.steps, self.lattice = [], [], [], []

    def advance(self, k: int, step, src: str, pts, valid) -> None:
        pose = compose(self.pose, step)
        self.source.append(src)
        self.steps.append(step)
        if self.snap:
            sn = lattice_snap(pose, pts, valid)
            big_ok = False
            if sn.heading_ok and abs(sn.dth) >= SNAP_SMALL_RAD:
                self.big = [b for b in self.big if k - b[0] < SNAP_PERSIST_FRAMES] + [(k, sn.dth)]
                agree = [b for b in self.big if abs(b[1] - sn.dth) < SNAP_PERSIST_RAD]
                if len(agree) >= SNAP_PERSIST:
                    big_ok, self.big = True, []
            before = pose[2]
            pose = apply_snap(pose, sn, big_ok)
            flags = (sn.n_x > 0) + 2 * (sn.n_y > 0) + 4 * bool(sn.n_heading and sn.heading_ok)
            self.lattice.append((sn.dx, sn.dy, flags, sn.dth, float(wrap(pose[2] - before))))
        self.pose = pose
        self.poses.append(pose.copy())


def track_drive(
    images,
    labels: list[str],
    odo: Odometry | None = None,
    snap: bool = True,
    features_out: list | None = None,
    interval: Interval = DEFAULT_INTERVAL,
) -> DriveTrack:
    """Poses of one drive's frames in the map frame (drives start at the spawn).

    An ambiguous step (rival candidate turns, see LATTICE_FIT_RAD) that its own frame's wall
    lines cannot settle is carried forward as one hypothesis per candidate, the later steps
    shared, until a frame's lines fit some hypotheses but not all (or MAX_PENDING_FRAMES pass:
    then the cheapest); the waiting frames are then replayed on the winner."""
    odo = odo or make_odometry()
    chain = _Chain(snap)
    prev = None
    pending = (
        None  # {"alts": [(step, src, cost)], "hyp": [pose], "frames": [(k, pts, valid, step, src)]}
    )

    def settle(i: int, how: str) -> None:
        nonlocal pending
        frames = pending["frames"]
        k0, p0, v0, _, _ = frames[0]
        step, src, _ = pending["alts"][i]
        chain.advance(k0, step, src + how, p0, v0)
        for k1, p1, v1, st1, src1 in frames[1:]:
            chain.advance(k1, st1, src1, p1, v1)
        pending = None

    for k, image in enumerate(images):
        f, d = odo.features(image), direct.prepare(image)
        if features_out is not None:
            features_out.append(f)
        pts = valid = None
        if snap:
            pts, valid = g.range_scan(image)
        if prev is None:
            cands = [(interval.label_prior(labels[k]), "label", np.inf)]
        else:
            cands = frame_candidates(odo, prev[0], f, prev[1], d, labels[k], interval)
        prev = (f, d)
        if pending is not None:
            step, src, _ = cands[0]
            pending["frames"].append((k, pts, valid, step, src))
            pending["hyp"] = [compose(h, step) for h in pending["hyp"]]
            res = [lattice_fit(h, pts, valid) for h in pending["hyp"]]
            for i, r in enumerate(res):
                if r[1] is not None:
                    pending["mis"][i].append(r[1])
            i = _decide([r[0] for r in res], pending["alts"])
            if i is not None:
                settle(i, "+lattice" if i else "")
            elif len(pending["frames"]) >= MAX_PENDING_FRAMES:
                settle(_least_misfit(pending["mis"]), "+weak")
            continue
        riv = rivals(cands) if snap and prev is not None else []
        if not riv:
            step, src, _ = cands[0]
            chain.advance(k, step, src, pts, valid)
            continue
        alts = [cands[0]] + riv
        hyp = [compose(chain.pose, a[0]) for a in alts]
        res = [lattice_fit(h, pts, valid) for h in hyp]
        i = _decide([r[0] for r in res], alts)
        if i is not None:
            chain.advance(k, alts[i][0], alts[i][1] + ("+lattice" if i else ""), pts, valid)
        else:
            pending = {
                "alts": alts,
                "hyp": hyp,
                "frames": [(k, pts, valid, None, None)],
                "mis": [[r[1]] if r[1] is not None else [] for r in res],
            }
    if pending is not None:
        settle(_least_misfit(pending["mis"]), "+weak")
    return DriveTrack(
        np.array(chain.poses),
        chain.source,
        np.array(chain.steps, float),
        np.array(chain.lattice, float).reshape(-1, 5),
    )
