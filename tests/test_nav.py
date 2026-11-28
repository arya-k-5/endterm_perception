"""The navigation stack's geometry on synthetic data: no simulator, no textures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from nav import geometry as geom  # noqa: E402
from nav import lattice as L  # noqa: E402
from nav.gridmap import GridMap  # noqa: E402
from nav.manhattan import lattice_offsets, unfold, wall_yaw  # noqa: E402
from nav.scan import CAMERA_HEIGHT, CY, FLOOR_COLOURS, FX, Scan, scan  # noqa: E402


def _floor_image(contact_row: int) -> np.ndarray:
    """Floor (grey) below ``contact_row``, a dark wall above: a wall straight ahead."""
    img = np.zeros((240, 320, 3), np.uint8)
    img[:] = (40, 30, 20)
    img[contact_row:] = FLOOR_COLOURS[0]
    return img


def test_scan_depth_follows_single_view_geometry():
    row = 180
    s = scan(_floor_image(row))
    centre = np.argmin(np.abs(s.bearing))
    expected = CAMERA_HEIGHT * FX / (row - 1 - CY)  # the first non-floor row is row - 1
    assert abs(s.range[centre] - expected) < 0.01
    assert s.hit[centre]


def test_a_wall_at_the_bottom_edge_is_blocked_not_free():
    s = scan(_floor_image(240))  # no floor visible at all
    assert len(s.points()) == 0
    assert np.isfinite(s.range).all() and s.range.max() < 0.5


def _scan_of_walls(yaw: float, x: float = 0.07, y: float = -0.04) -> Scan:
    """Range scan of a robot at (x, y, yaw) in a corridor along world x, between walls on
    the lattice lines y = +-0.2, with a wall across it at x = 0.6."""
    bearings = np.radians(np.linspace(-55, 55, 80))
    walls = [((-1, 0.2), (1, 0.2)), ((-1, -0.2), (1, -0.2)), ((0.6, -1), (0.6, 1))]
    ranges = []
    for b in bearings:
        d = np.array([np.cos(yaw + b), np.sin(yaw + b)])
        best = np.inf
        for (x0, y0), (x1, y1) in walls:
            e = np.array([x1 - x0, y1 - y0])
            m = np.array([d, -e]).T
            if abs(np.linalg.det(m)) < 1e-9:
                continue
            t, u = np.linalg.solve(m, np.array([x0 - x, y0 - y]))
            if t > 0 and 0 <= u <= 1:
                best = min(best, t)
        ranges.append(best)
    r = np.array(ranges)
    return Scan(bearings, r, np.isfinite(r) & (r < 0.9))


def test_manhattan_yaw_and_lattice_offsets():
    for yaw in np.radians([0.0, 7.0, -12.0, 31.0]):
        s = _scan_of_walls(yaw)
        fold = wall_yaw(s)
        assert fold is not None
        assert abs(unfold(fold.value, np.pi / 2, yaw) - yaw) < np.radians(2.5)
        fx, fy = lattice_offsets(s, yaw)
        assert fy is not None and abs(unfold(fy.value, 0.2, -0.04) - (-0.04)) < 0.01


def test_metric_motion_rejects_infeasible_hypotheses():
    assert geom.feasible(geom.Motion(0.12, 0.0, 0.1, 10), 5)
    assert not geom.feasible(geom.Motion(0.4, 0.0, 0.0, 10), 5)  # 5 ticks cannot go 0.4 m
    assert not geom.feasible(geom.Motion(0.1, 0.08, 0.0, 10), 5)  # no strafing


def test_lattice_plans_in_ticks_around_walls():
    grid = GridMap(extent=1.0)
    grid.logodds[:] = -3.0  # all seen free
    grid.visits[:] = 1
    # a wall across x = 0.2 from y = -1 to y = 0.3: the route must go around it
    w0 = grid.to_cell(np.array([[0.2, -1.0]]))[0]
    w1 = grid.to_cell(np.array([[0.2, 0.3]]))[0]
    grid.logodds[w0[1] : w1[1] + 1, w0[0]] = 5.0
    lat = L.build_lattice(grid)
    start, goal = lat.cell_of((0.0, 0.0)), lat.cell_of((0.4, 0.0))
    route = L.plan(lat, start, 0.0, goal)
    assert route is not None and route[0] == start and route[-1] == goal
    ys = [lat.centre(c)[1] for c in route]
    assert max(ys) >= 0.4  # went around the end of the wall


def test_resection_recovers_the_pose_from_bearings_alone():
    from nav.goal import resect

    rng = np.random.default_rng(0)
    truth = np.array([1.3, -0.7, 0.6])
    world = truth[:2] + rng.uniform(-1.0, 1.0, (200, 2))
    d = world - truth[:2]
    b = np.arctan2(d[:, 1], d[:, 0]) - truth[2] + rng.normal(0, np.radians(0.3), 200)
    b[:30] = rng.uniform(-np.pi, np.pi, 30)  # mismatches
    pose, n = resect(np.c_[world, b], truth + np.array([0.08, -0.06, np.radians(3)]))
    assert np.hypot(*(pose[:2] - truth[:2])) < 0.01
    assert abs(pose[2] - truth[2]) < np.radians(0.5)
    assert n >= 150
