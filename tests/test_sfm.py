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


def _corridor_map():
    """Nodes (0, 0) - (1, 0) - (1, 1) joined by open edges; every other edge a wall."""
    from sptm.wallmap import WallMap

    shape = (5, 5)
    lo = np.array([-1, -1])
    z = [np.zeros(shape) for _ in range(7)]
    exw, exo, eyw, eyo, exp_, eyp, cp = z
    exw[:], eyw[:] = 100, 100  # walls everywhere ...
    for arr_w, arr_o, (i, j) in ((exw, exo, (0, 0)), (eyw, eyo, (1, 0))):  # ... but two edges
        arr_w[i - lo[0], j - lo[1]], arr_o[i - lo[0], j - lo[1]] = 0, 100
    cp[:] = 100  # every corner occupied
    return WallMap(lo, exw, exo, eyw, eyo, exp_, eyp, cp)


def test_planner_counts_ticks_like_the_oracle():
    from sptm import planner

    wm = _corridor_map()
    pl = planner.plan(wm, np.zeros(3), np.array([0.4, 0.4, np.pi / 2]))
    assert pl is not None
    # 0.4 m forward, a quarter turn left, 0.4 m forward: already facing the goal heading
    want = 0.4 / 0.03 + (np.pi / 2) / 0.06 + 0.4 / 0.03
    assert abs(pl.ticks - want) < 1e-6, pl.ticks
    assert pl.cells[0] == (0, 0) and pl.cells[-1] == (2, 2)
    assert planner.plan(wm, np.zeros(3), np.array([-0.4, 0.0, 0.0])) is None  # walled off


def test_split_targets():
    from sptm import goal

    img = np.concatenate([np.full((240, 320, 3), i, np.uint8) for i in range(4)], axis=1)
    views = goal.split_targets(img)
    assert [int(v[0, 0, 0]) for v in views] == [0, 1, 2, 3]


def test_controller_follows_route_without_reversals():
    from sptm.controller import Controller

    rng = np.random.default_rng(1)
    waypoints = np.array([[0.4, 0.0], [0.4, 0.8], [1.2, 0.8]])
    goal = np.array([1.2, 0.8, np.pi])
    pose = np.zeros(3)
    ctl = Controller(waypoints, goal, pose)
    ticks, labels = 0, []
    for _ in range(400):
        cmd = ctl.decide(pose)
        if cmd.label == "CHECKIN":
            break
        labels.append(cmd.label)
        for _ in range(cmd.ticks):  # the simulator's noise, per tick
            if cmd.label == "FORWARD":
                d = 0.03 * (1 + rng.normal(0, 0.3))
                pose = pose + [d * np.cos(pose[2]), d * np.sin(pose[2]), 0]
            else:
                pose[2] += (0.06 if cmd.label == "LEFT" else -0.06) * (1 + rng.normal(0, 0.1))
        ticks += cmd.ticks
    assert cmd.label == "CHECKIN"
    assert np.hypot(*(pose[:2] - goal[:2])) < 0.05
    assert abs(float(wrap(pose[2] - goal[2]))) < np.radians(6)
    pairs = list(zip(labels, labels[1:], strict=False))
    assert ("LEFT", "RIGHT") not in pairs and ("RIGHT", "LEFT") not in pairs
    assert "BACKWARD" not in labels
    # 2.0 m, then left 90, right 90 and a half turn to face the goal heading
    planned = (0.4 + 0.8 + 0.8) / 0.03 + (np.pi / 2 + np.pi / 2 + np.pi) / 0.06
    assert ticks <= 1.05 * planned, (ticks, planned)
