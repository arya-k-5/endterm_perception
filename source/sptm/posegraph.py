"""
A pose graph over every frame's pose, solved in two linear stages: headings, then positions.

Headings. Turns add up, so every link is linear in the (unwrapped) headings:

    odometry   th[k] - th[k-1] = dth                     consecutive frames of a drive
    closure    th[b] - th[a]   = rel_th                  two frames that see the same place
    lattice    th[k] = th[k] + misfit (mod 90 deg)        the frame's wall lines on the axes

All robustly weighted: an under-read collision spin, a misread wall line or a wrong closure is
outvoted by the rest. This replaces the tracker's per-frame decisions, which cannot look ahead.

Positions. With headings known every link is linear in the positions too:

    odometry   p[k] - p[k-1] = R(th[k-1]) (dx, dy)       consecutive frames of a drive
    spawn      p[0] = R(0) (dx, dy)                      every drive starts at the spawn
    closure    p[b] - p[a]   = R(th[a]) rel              two frames that see the same place
    lattice    x[k] = x[k] + misfit                      the frame's wall lines on the lattice

x and y separate into two sparse least-squares problems. Robust Cauchy weights, refitted from
the residuals (IRLS), let a wrong closure or a misread wall line lose its pull.

The lattice links come in only after the closures have settled: they cannot tell a cell's
slip from no slip, and they would hold a slipped stretch back while it moves across half a cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from . import geometry as g
from .closures import Closure
from .trajectory import SNAP_GAIN_M, SNAP_MAX_M, DriveTrack, wrap

SIGMA_STEP = {"direct": 0.006, "turn": 0.004, "odometry": 0.02, "bearing": 0.05, "label": 0.06}
"""Per-step position error of each odometry source (direct alignment: ~3 mm measured)."""
SIGMA_CLOSURE = 0.01
SIGMA_LATTICE = 0.03
CAUCHY_CLOSURE = 0.05
CAUCHY_STEP = 0.02
"""Odometry links are robust too: a slip is a few badly read steps, and it should stay in them
rather than be smeared over a hundred good ones (which would then disagree with the closures
on either side)."""
CAUCHY_LATTICE = 0.05
LATTICE_GATE_M = 0.15
"""A lattice misfit near half a cell could be the neighbouring line: not used."""
CLOSURE_HEADING_RAD = np.radians(5)
"""After the heading stage, a closure whose turn disagrees with the headings by more is wrong."""
ITERATIONS = 12

SIGMA_TURN = {
    "direct": np.radians(0.5),
    "turn": np.radians(0.2),
    "odometry": np.radians(1.0),
    "bearing": np.radians(1.5),
    "label": np.radians(5.0),
}
"""Per-step turn error of each odometry source (arcs read ~0.5 deg short; pure turns ~0.1)."""
CAUCHY_TURN = np.radians(2.0)
SIGMA_LATTICE_TH = np.radians(1.5)
CAUCHY_LATTICE_TH = np.radians(2.0)
LATTICE_TH_GATE = np.radians(20)
SIGMA_CLOSURE_TH = np.radians(0.5)
CAUCHY_CLOSURE_TH = np.radians(2.0)
HEADING_ITERATIONS = 10


def cauchy(r: np.ndarray, c: float) -> np.ndarray:
    return 1.0 / (1.0 + (r / c) ** 2)


def annealed(final: float, start: float, it: int) -> float:
    """Graduated non-convexity: the robust scale starts wide and halves each iteration down to
    its final value. Weights from the tracks' own poses would reject exactly the closures that
    fix a slip (they disagree with the slipped track by the slip)."""
    return max(final, start * 0.5**it)


START_M = 0.6
START_RAD = np.radians(30)


def solve_headings(tracks: list[DriveTrack], closures: list[Closure]) -> np.ndarray:
    """Every frame's heading (all drives concatenated), robustly fitted to odometry turns,
    closure turns and the lattice."""
    offs = np.r_[0, np.cumsum([len(t.poses) for t in tracks])]
    n = int(offs[-1])
    th = np.concatenate([np.unwrap(t.poses[:, 2]) for t in tracks])
    oa = np.concatenate(
        [np.r_[-1, offs[d] + np.arange(len(t.poses) - 1)] for d, t in enumerate(tracks)]
    )
    ob = np.arange(n)
    om = np.concatenate([t.steps[:, 2] for t in tracks])
    osig = np.concatenate(
        [[SIGMA_TURN.get(s_.split("+")[0], np.radians(5)) for s_ in t.source] for t in tracks]
    )
    lat = np.concatenate([t.lattice for t in tracks])
    has_l = np.flatnonzero(lat[:, 2].astype(int) & 4)
    # heading where each frame's lines were measured: before its own snap
    pre = th - lat[:, 4]
    pre_unwrapped_offset = pre[has_l] + lat[has_l, 3]  # where the lines put the heading then
    ca = np.array([offs[c.a[0]] + c.a[1] for c in closures], int)
    cb = np.array([offs[c.b[0]] + c.b[1] for c in closures], int)
    crel = np.array([c.rel[2] for c in closures], float)
    q = np.pi / 2
    for it in range(HEADING_ITERATIONS):
        prev = np.r_[0.0, th][oa + 1]
        r_o = th - prev - om
        w_o = cauchy(r_o, annealed(CAUCHY_TURN, START_RAD, it)) / osig**2
        # lattice: the lines fix the heading mod 90 deg; misfit relative to the current value
        mis = (pre_unwrapped_offset - th[has_l] + q / 2) % q - q / 2
        keep = np.abs(mis) < LATTICE_TH_GATE
        hl, ml = has_l[keep], mis[keep]
        w_l = cauchy(ml, annealed(CAUCHY_LATTICE_TH, START_RAD, it)) / SIGMA_LATTICE_TH**2
        rows_a, rows_b, rhs, w = [oa, np.full(len(hl), -1)], [ob, hl], [om, th[hl] + ml], [w_o, w_l]
        if len(ca):
            cur = th[cb] - th[ca]
            target = cur + wrap(crel - cur)
            w_c = cauchy(target - cur, annealed(CAUCHY_CLOSURE_TH, START_RAD, it))
            w_c = w_c / SIGMA_CLOSURE_TH**2
            rows_a.append(ca)
            rows_b.append(cb)
            rhs.append(target)
            w.append(w_c)
        th = _lsq(
            n,
            np.concatenate(rows_a),
            np.concatenate(rows_b),
            np.concatenate(rhs),
            np.concatenate(w),
        )
    return wrap(th)


@dataclass
class GraphResult:
    poses: list[np.ndarray]
    closure_weight: np.ndarray
    """Final robust weight of each closure (near 1: agrees with the map, near 0: rejected)."""
    used: list[bool]
    """Whether each closure passed the heading check."""


def _presnap(track: DriveTrack) -> np.ndarray:
    """Positions before each frame's lattice snap (where its misfit was measured)."""
    p = track.poses[:, :2].copy()
    lat = track.lattice
    flags = lat[:, 2].astype(int)
    for axis, bit in ((0, 1), (1, 2)):
        d = lat[:, axis]
        applied = (flags & bit).astype(bool) & (np.abs(d) < SNAP_MAX_M)
        p[applied, axis] -= SNAP_GAIN_M * d[applied]
    return p


def solve(
    tracks: list[DriveTrack],
    closures: list[Closure],
    use_lattice: bool = True,
    iterations: int = ITERATIONS,
    solve_heading: bool = True,
) -> GraphResult:
    offs = np.r_[0, np.cumsum([len(t.poses) for t in tracks])]
    n = int(offs[-1])
    th = (
        solve_headings(tracks, closures)
        if solve_heading
        else np.concatenate([t.poses[:, 2] for t in tracks])
    )

    # odometry and spawn rows (fixed weights)
    rows_a, rows_b, meas, sig = [], [], [], []
    for d, t in enumerate(tracks):
        for k in range(len(t.poses)):
            h = th[offs[d] + k - 1] if k else 0.0
            c, s = np.cos(h), np.sin(h)
            dx, dy = t.steps[k, 0], t.steps[k, 1]
            rows_a.append(offs[d] + k - 1 if k else -1)
            rows_b.append(offs[d] + k)
            meas.append((c * dx - s * dy, s * dx + c * dy))
            sig.append(SIGMA_STEP.get(t.source[k].split("+")[0], 0.06))
    odo_a, odo_b = np.array(rows_a), np.array(rows_b)
    odo_m, odo_w = np.array(meas), 1.0 / np.array(sig) ** 2

    # closures
    used = []
    ca, cb, cm = [], [], []
    for cl in closures:
        ia, ib = offs[cl.a[0]] + cl.a[1], offs[cl.b[0]] + cl.b[1]
        ok = abs(float(wrap(th[ib] - th[ia] - cl.rel[2]))) < CLOSURE_HEADING_RAD
        used.append(ok)
        if not ok:
            continue
        c, s = np.cos(th[ia]), np.sin(th[ia])
        ca.append(ia)
        cb.append(ib)
        cm.append((c * cl.rel[0] - s * cl.rel[1], s * cl.rel[0] + c * cl.rel[1]))
    ca, cb = np.array(ca, int), np.array(cb, int)
    cm = np.array(cm, float).reshape(-1, 2)
    cw = np.ones(len(ca))

    # lattice: wall offsets from each frame, at the pose where they were measured
    pre = np.concatenate([_presnap(t) for t in tracks])
    lat = np.concatenate([t.lattice for t in tracks])
    flags = lat[:, 2].astype(int)

    p = np.concatenate([t.poses[:, :2] for t in tracks])
    for it in range(iterations):
        # robust closure weights from the current residuals
        if len(ca):
            r = np.linalg.norm(p[cb] - p[ca] - cm, axis=1)
            cw = cauchy(r, annealed(CAUCHY_CLOSURE, START_M, it))
        prev = np.vstack([np.zeros((1, 2)), p])[odo_a + 1]
        r_o = np.linalg.norm(p[odo_b] - prev - odo_m, axis=1)
        ow = odo_w * cauchy(r_o, annealed(CAUCHY_STEP, START_M, it))
        new = np.zeros_like(p)
        for axis in (0, 1):
            ra, rb, rhs, w = [odo_a], [odo_b], [odo_m[:, axis]], [ow]
            if len(ca):
                ra.append(ca)
                rb.append(cb)
                rhs.append(cm[:, axis])
                w.append(cw / SIGMA_CLOSURE**2)
            if use_lattice and it >= iterations // 2:
                bit = 1 if axis == 0 else 2
                has = np.flatnonzero(flags & bit)
                # misfit at the current position: the wall's camera offset is fixed
                mis = lat[has, axis] - (p[has, axis] - pre[has, axis])
                mis = (mis + g.CELL / 2) % g.CELL - g.CELL / 2
                keep = np.abs(mis) < LATTICE_GATE_M
                has, mis = has[keep], mis[keep]
                lw = cauchy(mis, CAUCHY_LATTICE) / SIGMA_LATTICE**2
                ra.append(np.full(len(has), -1))
                rb.append(has)
                rhs.append(p[has, axis] + mis)
                w.append(lw)
            new[:, axis] = _lsq(
                n, np.concatenate(ra), np.concatenate(rb), np.concatenate(rhs), np.concatenate(w)
            )
        p = new
    poses = [
        np.column_stack([p[offs[d] : offs[d + 1]], th[offs[d] : offs[d + 1]]])
        for d in range(len(tracks))
    ]
    full_w = np.zeros(len(closures))
    full_w[np.flatnonzero(used)] = cw
    return GraphResult(poses, full_w, used)


def _lsq(n: int, a: np.ndarray, b: np.ndarray, rhs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares for rows ``p[b] - p[a] = rhs`` (a = -1: ``p[b] = rhs``)."""
    m = len(b)
    rows = np.r_[np.arange(m), np.flatnonzero(a >= 0)]
    cols = np.r_[b, a[a >= 0]]
    vals = np.r_[np.ones(m), -np.ones(int((a >= 0).sum()))]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(m, n))
    W = sp.diags(w)
    return spsolve((A.T @ W @ A).tocsc(), A.T @ (w * rhs))
