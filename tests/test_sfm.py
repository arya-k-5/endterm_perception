"""SfM pieces on synthetic data: wall lines, keyframes, the pose graph."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from sptm import closures as C  # noqa: E402
from sptm import geometry as g  # noqa: E402
from sptm import posegraph  # noqa: E402
from sptm.trajectory import DriveTrack, compose, scan_lines, wrap  # noqa: E402


def _scan_of_wall(angle_deg: float, dist: float) -> tuple[np.ndarray, np.ndarray]:
    """Range scan of an infinite wall at ``dist`` ahead, turned by ``angle_deg``, with floor
    rows rounded to whole pixels as the real detector gives them."""
    u = np.arange(g.WIDTH, dtype=float)
    b = np.arctan(-(u - g.CX) / g.FX)  # bearing, left positive
    a = np.radians(angle_deg)
    # wall: points p with n.p = dist, n = (cos a, sin a); ray (cos b, sin b) * r
    r = dist / np.cos(b - a)
    fwd = r * np.cos(b)
    v = np.round(g.HORIZON + g.FY_H / fwd)
    valid = (v > g.HORIZON + g.MIN_ROWS_BELOW_HORIZON) & (v < g.HEIGHT) & (fwd > 0)
    z = g.FY_H / np.maximum(v - g.HORIZON, 1e-3)
    pts = np.stack([z, -(u - g.CX) / g.FX * z], 1)
    return pts, valid


def test_staircase_is_one_sloped_line():
    pts, valid = _scan_of_wall(20.0, 0.6)
    lines = scan_lines(pts, valid)
    assert lines, "no line found"
    longest = max(lines, key=lambda ln: ln.length)
    # the wall runs at 20 + 90 deg in the camera frame (mod 180)
    err = abs(wrap(2 * (longest.direction - np.radians(110))) / 2)
    assert np.degrees(err) < 3, np.degrees(longest.direction)
    assert longest.length > 0.3


def test_keyframes_and_relative():
    poses = np.array([[0.03 * k, 0.0, 0.0] for k in range(20)])
    kf = C.keyframes(poses)
    assert kf[0] == 0 and np.all(np.diff(poses[kf, 0]) >= C.KEYFRAME_M - 1e-9)
    rel = C.relative(np.array([1.0, 1.0, np.pi / 2]), np.array([1.0, 2.0, np.pi]))
    np.testing.assert_allclose(rel, [1.0, 0.0, np.pi / 2], atol=1e-9)


def _drive(steps):
    poses, p = [], np.zeros(3)
    for st in steps:
        p = compose(p, st)
        poses.append(p.copy())
    return np.array(poses)


def test_graph_fixes_a_slip_and_ignores_a_wrong_closure():
    rng = np.random.default_rng(0)
    # a square loop driven twice: 40 steps of 0.1 m, a 90 deg turn, ...
    side = [(0.1, 0.0, 0.0)] * 40 + [(0.0, 0.0, np.pi / 2)]
    true_steps = side * 8
    truth = _drive(true_steps)
    # measured: small noise, and a 0.4 m slip (four steps read 0.1 m short) on the second lap
    meas = [np.array(s) + [rng.normal(0, 0.002), 0, rng.normal(0, 0.002)] for s in true_steps]
    for k in (200, 201, 202, 203):
        meas[k][0] -= 0.1
    track_poses = _drive(meas)
    n = len(meas)
    # every frame's wall lines measure its heading error mod 90 deg (truth is on the axes)
    lattice = np.zeros((n, 5))
    lattice[:, 2] = 4
    lattice[:, 3] = (truth[:, 2] - track_poses[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    track = DriveTrack(track_poses, ["direct"] * n, np.array(meas), lattice)
    # closures: frame k of lap 1 and frame k + 164 of lap 2 see the same place
    closures = [
        C.Closure((0, k), (0, k + 164), C.relative(truth[k], truth[k + 164]), 30, 100.0)
        for k in range(2, 164, 4)
    ]
    # and one wrong closure, off by a cell
    bad = C.relative(truth[51], truth[51 + 164]) + [0.4, 0.0, 0.0]
    closures.append(C.Closure((0, 51), (0, 51 + 164), bad, 30, 100.0))
    before = np.hypot(*(track_poses[:, :2] - truth[:, :2]).T)
    res = posegraph.solve([track], closures, use_lattice=False)
    after = np.hypot(*(res.poses[0][:, :2] - truth[:, :2]).T)
    assert before.max() > 0.35
    # near the slip (steps 200-203) the fit can only spread it between the closures on either
    # side; elsewhere the slipped lap is pulled back onto the clean one
    assert np.r_[after[:188], after[218:]].max() < 0.06
    assert after[188:218].max() < 0.12
    assert np.median(after) < 0.04
    assert res.closure_weight[-1] < 0.1
    assert np.median(res.closure_weight[:-1]) > 0.8
