"""
The maze as a graph of 0.2 m cells, recovered from the occupancy map, and the cheapest route
through it in ticks.

Walls are thin slabs on the centre lines of wall cells, so free cells sit on a lattice whose
centres are 0.2 m apart; the spawn is the centre of a free cell, facing along an axis. A route
is a sequence of cell centres; its cost counts what SPL counts: forward ticks
(0.2 m / 0.03 m per tick) plus turning ticks (90 deg / 3.44 deg per tick). Planning over
(cell, heading) states makes turns cost what they really cost.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .gridmap import GridMap

CELL = 0.2
FORWARD_TICK = 0.03
TURN_TICK = np.radians(3.44)
HEADINGS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # +x, +y, -x, -y: yaw 0, 90, 180, 270
TICKS_PER_CELL = CELL / FORWARD_TICK
TICKS_PER_QUARTER = (np.pi / 2) / TURN_TICK


@dataclass
class Lattice:
    origin: np.ndarray
    """World position of cell (0, 0)'s centre."""
    free: np.ndarray
    """(rows, cols) bool: cell centre known free."""
    open_x: np.ndarray
    """(rows, cols) bool: passage from cell (r, c) to (r, c + 1)."""
    open_y: np.ndarray
    """(rows, cols) bool: passage from cell (r, c) to (r + 1, c)."""

    def cell_of(self, xy) -> tuple[int, int]:
        c = np.round((np.asarray(xy) - self.origin) / CELL).astype(int)
        return int(c[1]), int(c[0])  # (row, col)

    def centre(self, rc: tuple[int, int]) -> np.ndarray:
        return self.origin + CELL * np.array([rc[1], rc[0]], float)

    def neighbours(self, rc: tuple[int, int]):
        r, c = rc
        rows, cols = self.free.shape
        if c + 1 < cols and self.open_x[r, c]:
            yield 0, (r, c + 1)
        if r + 1 < rows and self.open_y[r, c]:
            yield 1, (r + 1, c)
        if c - 1 >= 0 and self.open_x[r, c - 1]:
            yield 2, (r, c - 1)
        if r - 1 >= 0 and self.open_y[r - 1, c]:
            yield 3, (r - 1, c)


def build_lattice(grid: GridMap) -> Lattice:
    """The maze's cell graph from the occupancy map, using the generator's structure.

    Relative to the spawn (a cell centre on the grid's odd-odd lattice), cells whose two
    offsets are both even are *nodes* (always open in a maze), both odd are *pillars* (wall,
    except inside an open room), and one odd are *passages* between two nodes 0.4 m apart.
    A passage is open when the whole node-to-node segment crosses no wall: a wall there is a
    slab across the segment's middle, which the test finds even where the map is off by
    0.1 m (a cell-centre test does not). A pillar is open only when all four passages around
    it are (a room)."""
    lo = grid.origin
    hi = grid.origin + grid.n * grid.res
    c0 = np.ceil(lo / CELL).astype(int)
    c0 += c0 % 2  # start on an even (node) index
    c1 = np.floor(hi / CELL).astype(int)
    size_x, size_y = c1 - c0 + 1
    base = c0 * CELL

    occ = grid.occupied
    seen = grid.free | (grid.visits > 0)
    sure = (grid.logodds < -1.0) | (grid.visits > 0)

    def at(mask, pts):
        cells = grid.to_cell(pts)
        ok = grid.inside(cells)
        cells = np.clip(cells, 0, grid.n - 1)
        return mask[cells[:, 1], cells[:, 0]] & ok

    def segment_open(p0, p1) -> bool:
        t = np.linspace(0, 1, 41)[:, None]
        pts = p0 + t * (p1 - p0)
        return (not at(occ, pts).any()) and at(seen, pts).mean() > 0.4

    centres = base + CELL * np.stack(np.meshgrid(np.arange(size_x), np.arange(size_y)), -1)
    free = np.zeros((size_y, size_x), bool)
    node = np.zeros_like(free)
    node[::2, ::2] = True
    nc = centres[node]
    free[node] = (
        at(sure, nc)
        & ~_near_wall(grid, grid.to_cell(nc), radius=0.04)
        & grid.inside(grid.to_cell(nc))
    )
    open_x = np.zeros_like(free)
    open_y = np.zeros_like(free)
    # passages between nodes
    for r in range(0, size_y, 2):
        for c in range(0, size_x, 2):
            if not free[r, c]:
                continue
            if c + 2 < size_x and free[r, c + 2] and segment_open(centres[r, c], centres[r, c + 2]):
                free[r, c + 1] = True
                open_x[r, c] = open_x[r, c + 1] = True
            if r + 2 < size_y and free[r + 2, c] and segment_open(centres[r, c], centres[r + 2, c]):
                free[r + 1, c] = True
                open_y[r, c] = open_y[r + 1, c] = True
    # pillar positions inside open rooms: clearly free on the map, joined to whichever
    # neighbouring passages they have an open segment to
    strong = grid.logodds < -2.0
    for r in range(1, size_y - 1, 2):
        for c in range(1, size_x - 1, 2):
            p = centres[r, c][None]
            if not (at(strong, p)[0] and not _near_wall(grid, grid.to_cell(p), radius=0.05)[0]):
                continue
            joined = False
            if free[r, c - 1] and segment_open(centres[r, c - 1], centres[r, c]):
                open_x[r, c - 1] = joined = True
            if free[r, c + 1] and segment_open(centres[r, c], centres[r, c + 1]):
                open_x[r, c] = joined = True
            if free[r - 1, c] and segment_open(centres[r - 1, c], centres[r, c]):
                open_y[r - 1, c] = joined = True
            if free[r + 1, c] and segment_open(centres[r, c], centres[r + 1, c]):
                open_y[r, c] = joined = True
            free[r, c] = free[r, c] or joined
    return Lattice(base, free, open_x, open_y)


def _near_wall(grid: GridMap, cells: np.ndarray, radius: float = 0.05) -> np.ndarray:
    import cv2

    walls = (~grid.occupied).astype(np.uint8)
    dist = cv2.distanceTransform(walls, cv2.DIST_L2, 5) * grid.res
    return dist[cells[:, 1], cells[:, 0]] < radius


def heading_index(yaw: float) -> int:
    return int(np.round(yaw / (np.pi / 2))) % 4


def plan(
    lat: Lattice,
    start: tuple[int, int],
    start_yaw: float,
    goal: tuple[int, int],
    goal_yaw: float | None = None,
) -> list[tuple[int, int]] | None:
    """Cheapest cell route in ticks from ``start`` facing ``start_yaw`` to ``goal``
    (and, if given, the final turn to ``goal_yaw``). Dijkstra over (cell, heading)."""
    if not (lat.free[start] and lat.free[goal]):
        return None

    def turn_cost(yaw_from: float, h_to: int) -> float:
        d = (h_to * np.pi / 2 - yaw_from + np.pi) % (2 * np.pi) - np.pi
        return abs(d) / TURN_TICK

    heap: list[tuple[float, tuple[int, int], int]] = []
    best: dict[tuple[tuple[int, int], int], float] = {}
    parent: dict[tuple[tuple[int, int], int], tuple[tuple[int, int], int] | None] = {}
    for h in range(4):
        cost = turn_cost(start_yaw, h)
        best[(start, h)] = cost
        parent[(start, h)] = None
        heapq.heappush(heap, (cost, start, h))
    end = None
    while heap:
        cost, cell, h = heapq.heappop(heap)
        if cost > best.get((cell, h), np.inf):
            continue
        if cell == goal:
            final = cost + (
                turn_cost(h * np.pi / 2, 0) * 0
                if goal_yaw is None
                else abs((goal_yaw - h * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi) / TURN_TICK
            )
            if end is None or final < end[0]:
                end = (final, (cell, h))
            continue
        for h2, nxt in lat.neighbours(cell):
            c2 = cost + turn_cost(h * np.pi / 2, h2) + TICKS_PER_CELL
            if c2 < best.get((nxt, h2), np.inf):
                best[(nxt, h2)] = c2
                parent[(nxt, h2)] = (cell, h)
                heapq.heappush(heap, (c2, nxt, h2))
    if end is None:
        return None
    state = end[1]
    route = []
    while state is not None:
        route.append(state[0])
        state = parent[state]
    route.reverse()
    out = [route[0]]
    for c in route[1:]:
        if c != out[-1]:
            out.append(c)
    return out
