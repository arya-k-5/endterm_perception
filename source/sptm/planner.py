"""
Routes on the wall map, by ticks.

One tick drives 0.03 m or turns 0.06 rad, so a route costs its length / 0.03 plus its total
turning / 0.06: the same count as the oracle's (metres / 0.03 + turn / 3.44 deg, checked on
mazes 7, 8, 11 to within a tick).

The search runs on a 0.2 m grid, half the lattice pitch, as the oracle's does. In open rooms
the robot can travel along a wall line between two rows of corridor centres (no panels there),
which a corridor-centre graph cannot. Grid cell (a, b) is the map point (0.2 a, 0.2 b):

    a, b both even     a lattice node (corridor centre): free
    one of them odd    an edge midpoint: free if the edge is open
    both odd           a corner, where four edges meet: free if nothing stands there
                       (wallmap.CORNER_BLOCK_HITS); narrow if a wall panel ends next to it

A narrow corner is a gap between panel ends: the oracle uses them, but they leave the robot
(which stops 6.2 cm from a panel) only a few centimetres either side, so entering one costs
NARROW_PENALTY extra ticks and routes squeeze through only when it saves that much.

Unknown edges count as walls (no bumps). Dijkstra over (cell, heading in quarter turns): a step
to the next cell costs 0.2 / 0.03 ticks, a quarter turn (pi/2) / 0.06; at the goal cell, the turn
to the goal heading.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .trajectory import wrap
from .wallmap import CORNER_BLOCK_HITS, WallMap

FORWARD_M = 0.03
TURN_RAD = 0.06
STEP_M = 0.2
NARROW_PENALTY = 20.0
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
"""Heading k points along DIRS[k]: +x, +y, -x, -y in the map frame (k * 90 deg)."""


def turn_ticks(a: float) -> float:
    return abs(float(wrap(a))) / TURN_RAD


def free_cells(wm: WallMap) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(free, narrow, origin)``: bool grids of 0.2 m cells (free; free but a narrow gap) and
    the (a, b) index of their [0, 0]."""
    ex, ey = wm.states()
    n0, n1 = ex.shape
    free = np.zeros((2 * n0 + 1, 2 * n1 + 1), bool)
    free[0 : 2 * n0 : 2, 0 : 2 * n1 : 2] = True  # nodes
    free[1 : 2 * n0 : 2, 0 : 2 * n1 : 2] = ex == 1  # ex[i, j] between nodes (i, j) and (i + 1, j)
    free[0 : 2 * n0 : 2, 1 : 2 * n1 : 2] = ey == 1
    inc = [ex[:-1, :-1], ex[:-1, 1:], ey[:-1, :-1], ey[1:, :-1]]
    seen = np.all([e != 0 for e in inc], axis=0)
    open_all = np.all([e == 1 for e in inc], axis=0)
    empty = seen & (wm.corner_post[:-1, :-1] < CORNER_BLOCK_HITS)
    free[1 : 2 * n0 - 1 : 2, 1 : 2 * n1 - 1 : 2] = empty
    narrow = np.zeros_like(free)
    narrow[1 : 2 * n0 - 1 : 2, 1 : 2 * n1 - 1 : 2] = empty & ~open_all
    return free, narrow, 2 * np.asarray(wm.lo)


@dataclass
class Plan:
    cells: list[tuple[int, int]]
    """Grid cells (a, b), map point (0.2 a, 0.2 b), from the start to the goal cell."""
    ticks: float
    """Driving plus turning, including the turn to the goal heading."""
    goal: np.ndarray
    narrow: int = 0
    """Narrow corners the route passes through."""

    def waypoints(self) -> np.ndarray:
        """(n, 2) map positions of the cells where the route turns, then the goal."""
        c = np.array(self.cells, float) * STEP_M
        keep = [0]
        for k in range(1, len(c) - 1):
            a, b = c[k] - c[k - 1], c[k + 1] - c[k]
            if a[0] * b[1] - a[1] * b[0] != 0:  # the route turns here
                keep.append(k)
        pts = list(c[keep]) + [self.goal[:2]]
        return np.array(pts)


def plan(wm: WallMap, start: np.ndarray, goal: np.ndarray) -> Plan | None:
    """Cheapest route from ``start`` (x, y, heading) to ``goal`` (x, y, heading)."""
    free, narrow, origin = free_cells(wm)
    q = np.pi / 2
    step = STEP_M / FORWARD_M
    quarter = q / TURN_RAD

    def ok(a, b):
        i, j = a - origin[0], b - origin[1]
        return 0 <= i < free.shape[0] and 0 <= j < free.shape[1] and bool(free[i, j])

    def is_narrow(a, b):
        return bool(narrow[a - origin[0], b - origin[1]])

    sa, sb = int(round(start[0] / STEP_M)), int(round(start[1] / STEP_M))
    sk = int(round(start[2] / q)) % 4
    ga, gb = int(round(goal[0] / STEP_M)), int(round(goal[1] / STEP_M))
    if not ok(ga, gb):
        return None
    s0 = (sa, sb, sk)
    dist = {s0: turn_ticks(start[2] - sk * q)}
    prev: dict = {}
    heap = [(dist[s0], *s0)]
    best = None
    while heap:
        c, a, b, k = heapq.heappop(heap)
        if c > dist.get((a, b, k), np.inf):
            continue
        if best is not None and c >= best[0]:
            break
        if (a, b) == (ga, gb):
            total = c + turn_ticks(goal[2] - k * q)
            if best is None or total < best[0]:
                best = (total, (a, b, k))
        nbrs = [((a, b, (k + 1) % 4), quarter), ((a, b, (k - 1) % 4), quarter)]
        na, nb = a + DIRS[k][0], b + DIRS[k][1]
        if ok(na, nb):
            nbrs.append(((na, nb, k), step + NARROW_PENALTY * is_narrow(na, nb)))
        for s, w in nbrs:
            nc = c + w
            if nc < dist.get(s, np.inf):
                dist[s] = nc
                prev[s] = (a, b, k)
                heapq.heappush(heap, (nc, *s))
    if best is None:
        return None
    s = best[1]
    path = [s]
    while s in prev:
        s = prev[s]
        path.append(s)
    cells = []
    for a, b, _ in reversed(path):
        if not cells or cells[-1] != (a, b):
            cells.append((a, b))
    n_narrow = sum(is_narrow(a, b) for a, b in cells)
    ticks = float(best[0]) - NARROW_PENALTY * n_narrow  # the penalty is not a real cost
    return Plan(cells, ticks, np.asarray(goal, float), n_narrow)
