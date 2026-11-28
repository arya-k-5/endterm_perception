"""
The exploration drives stitched into one map: structure from motion as a pose graph.

measure() -- the slow part, cached:
  - per frame: RootSIFT keypoints, per-column depth and a scan (`scan.py`);
  - sequential motion between consecutive frames of a drive (`geometry.frame_motion`, the
    recorded action only as a hint), and the matched keypoints of each such pair;
  - loop closures: any two frames of the same place, from any drive and any time -- a VLAD
    shortlist verified by RANSAC on keypoints lifted to metric wall points;
  - every drive's first frame related to drive 0's (all drives start at the spawn).

solve() -- fast, from the measurements:
  1. track each drive with the Manhattan wall yaw as a drift-free heading, splitting it into
     rigid segments wherever evidence fails and every 150 frames (`submaps.track`);
  2. link segments by clusters of agreeing closures and solve the segment transforms
     robustly, dropping links that contradict the rest (`submaps`);
  3. solve every frame at once (sequential edges, trusted closures, Manhattan yaw priors),
     then re-admit every closure consistent with that solution and solve again;
  4. integrate the scans at the solved poses into the occupancy grid.
"""

from __future__ import annotations

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from tqdm import tqdm

from . import geometry as geom
from . import submaps
from .gridmap import GridMap
from .manhattan import CELL, lattice_offsets, unfold, wall_yaw
from .scan import Scan, depth_per_column, scan

TICK_TURN = np.radians(3.44)
FORWARD_PER_FRAME = 0.15
SHORTLIST = 8
MIN_GAP = 15
MIN_CLOSURE_INLIERS = 10
WORKERS = 8
MEASURE_VERSION = 7
"""Bump when what is measured changes (features, edges, closures)."""
MAP_VERSION = 9
"""Bump when the solve changes: maps are re-solved from cached measurements."""


@dataclass
class Frame:
    path: Path
    trajectory: int
    index: int
    action: str
    scan: Scan
    features: geom.Features | None = None
    depth: np.ndarray | None = None


@dataclass
class Edge:
    i: int
    j: int
    dx: float
    dy: float
    dth: float
    sxy: float
    sth: float
    kind: str


@dataclass
class Measurements:
    frames: list[Frame]
    """Without features or depth (dropped after measuring, to keep the cache small)."""
    starts: list[int]
    edges: list[Edge]
    """Sequential edges and the spawn edges."""
    pairs: dict[int, tuple[np.ndarray, np.ndarray]]
    """Matched keypoints of frame j-1 and j, by j, for the tracker's fold check."""
    closures: list[Edge]
    vlad: np.ndarray
    describer: object


@dataclass
class ExplorationMap:
    grid: GridMap
    paths: list[Path]
    trajectory: np.ndarray
    poses: np.ndarray
    """(N, 3) solved poses in the spawn frame."""
    edges: list[Edge]
    vlad: np.ndarray | None = None
    """(N, D) global descriptors of the frames, for relocalization."""
    describer: object | None = None
    """Encodes a new image into the same space as ``vlad`` (``describe(image)``)."""


def trajectories(data_dir: Path) -> list[Path]:
    return sorted(
        (d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("traj_")),
        key=lambda d: int(d.name.split("_")[1]),
    )


# -- measuring


def load(data_dir: Path, progress: bool = True) -> list[Frame]:
    jobs = []
    for t, directory in enumerate(trajectories(data_dir)):
        records = json.loads((directory / "data_info.json").read_text())
        for k, rec in enumerate(records):
            action = rec["action"][0] if len(rec["action"]) == 1 else "IDLE"
            jobs.append((directory / rec["image"], t, k, action))

    def one(job):
        path, t, k, action = job
        image = cv2.imread(str(path))
        if image is None:
            return None
        return Frame(path, t, k, action, scan(image), geom.features(image), depth_per_column(image))

    with ThreadPoolExecutor(WORKERS) as pool:
        frames = list(
            tqdm(pool.map(one, jobs), total=len(jobs), desc="features", disable=not progress)
        )
    return [f for f in frames if f is not None]


def sequential_edges(frames: list[Frame]) -> tuple[list[Edge], dict]:
    def one(i):
        a, b = frames[i - 1], frames[i]
        if a.trajectory != b.trajectory:
            return None
        pa, pb = geom.match(a.features, b.features)
        m, kind = geom.frame_motion(
            pa, pb, a.depth, b.depth, hint=b.action, forward=FORWARD_PER_FRAME
        )
        if m is None:
            # vision has nothing: the label, loosely
            dth = {"LEFT": 1, "RIGHT": -1}.get(b.action, 0) * 4 * TICK_TURN
            dx = FORWARD_PER_FRAME * 0.8 if b.action == "FORWARD" else 0.0
            return Edge(i - 1, i, dx, 0.0, dth, 0.08, np.radians(10), "label"), (pa, pb)
        sxy = {"vo": 0.01, "turn": 0.008, "straight": 0.04}[kind]
        sth = {"vo": np.radians(1.0), "turn": np.radians(0.6), "straight": np.radians(3)}[kind]
        return Edge(i - 1, i, m.dx, m.dy, m.dth, sxy, sth, kind), (pa, pb)

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(one, range(1, len(frames))))
    edges, pairs = [], {}
    for i, r in zip(range(1, len(frames)), results, strict=True):
        if r is not None:
            edges.append(r[0])
            pairs[i] = r[1]
    return edges, pairs


def closure_edges(frames: list[Frame], vlad: np.ndarray, progress: bool = True) -> list[Edge]:
    n = len(frames)
    idx = np.arange(n)
    traj = np.array([f.trajectory for f in frames])
    # top-k per frame in row blocks: a big maze can have tens of thousands of frames
    shortlist = np.zeros((n, SHORTLIST), int)
    db = vlad.astype(np.float32)
    for lo in range(0, n, 1024):
        hi = min(n, lo + 1024)
        sim = db[lo:hi] @ db.T
        rows = np.arange(lo, hi)
        same = (traj[rows, None] == traj[None, :]) & (
            np.abs(rows[:, None] - idx[None, :]) < MIN_GAP
        )
        sim[same] = -np.inf
        shortlist[lo:hi] = np.argpartition(-sim, SHORTLIST, axis=1)[:, :SHORTLIST]
    pairs = set()
    for i in range(n):
        for j in shortlist[i]:
            j = int(j)
            if not (traj[i] == traj[j] and abs(i - j) < MIN_GAP):
                pairs.add((min(i, j), max(i, j)))

    def one(key):
        a, b = frames[key[0]], frames[key[1]]
        pa, pb = geom.match(a.features, b.features)
        if len(pa) < MIN_CLOSURE_INLIERS:
            return None
        m = geom.metric_motion(pa, pb, a.depth, b.depth, iterations=200, tol=0.025)
        if m is None or m.inliers < MIN_CLOSURE_INLIERS:
            return None
        return Edge(key[0], key[1], m.dx, m.dy, m.dth, 0.02, np.radians(1.5), "closure")

    with ThreadPoolExecutor(WORKERS) as pool:
        out = list(
            tqdm(
                pool.map(one, sorted(pairs)),
                total=len(pairs),
                desc="loop closures",
                disable=not progress,
            )
        )
    return [e for e in out if e is not None]


def measure(
    data_dir: Path, cache_dir: Path | None = None, *, describer=None, progress: bool = True
) -> Measurements:
    cache = cache_dir / f"measurements_v{MEASURE_VERSION}.pkl" if cache_dir is not None else None
    if cache is not None and cache.exists():
        return pickle.loads(cache.read_bytes())
    # our threads parallelise across frames; OpenCV's own pool on top only oversubscribes
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        return _measure(data_dir, cache, describer, progress)
    finally:
        cv2.setNumThreads(threads)


def _measure(data_dir: Path, cache: Path | None, describer, progress: bool) -> Measurements:
    cache_dir = cache.parent if cache is not None else None
    frames = load(data_dir, progress)
    n = len(frames)
    starts = [i for i in range(n) if i == 0 or frames[i].trajectory != frames[i - 1].trajectory]
    if describer is None:
        describer = SiftVLAD(cache_dir)
    if hasattr(describer, "fit_features"):
        vlad = describer.fit_features([f.features for f in frames])
    else:
        vlad = describer.fit([f.path for f in frames])
    edges, pairs = sequential_edges(frames)
    for s in starts[1:]:
        pa, pb = geom.match(frames[0].features, frames[s].features)
        dyaw, agree = geom.yaw_from_bearings(pa, pb)
        if agree >= 6:
            edges.append(Edge(0, s, 0.0, 0.0, dyaw, 0.005, np.radians(1), "spawn"))
    closures = closure_edges(frames, vlad, progress)
    for f in frames:
        f.features = None
        f.depth = None
    meas = Measurements(frames, starts, edges, pairs, closures, vlad, describer)
    if cache is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(meas))
    return meas


# -- solving


def _residuals(
    x: np.ndarray, ei, ej, meas, w, anchors, anchor_w, yi, yv, yw, qi, qa, qv, qw
) -> np.ndarray:
    p = x.reshape(-1, 3)
    pi, pj = p[ei], p[ej]
    c, s = np.cos(pi[:, 2]), np.sin(pi[:, 2])
    dx = pj[:, 0] - pi[:, 0]
    dy = pj[:, 1] - pi[:, 1]
    rx = c * dx + s * dy - meas[:, 0]
    ry = -s * dx + c * dy - meas[:, 1]
    rth = (pj[:, 2] - pi[:, 2] - meas[:, 2] + np.pi) % (2 * np.pi) - np.pi
    r = np.c_[rx * w[:, 0], ry * w[:, 0], rth * w[:, 1]].ravel()
    ra = (p[anchors, :2] * anchor_w).ravel()
    ry_abs = ((p[yi, 2] - yv + np.pi) % (2 * np.pi) - np.pi) * yw
    rq = (p[qi, qa] - qv) * qw
    return np.concatenate([r, ra, ry_abs, rq])


def _sparsity(n: int, ei, ej, anchors, yi, qi, qa):
    from scipy.sparse import coo_matrix

    m = len(ei) * 3 + len(anchors) * 2 + len(yi) + len(qi)
    rows, cols = [], []
    r = np.repeat(np.arange(len(ei) * 3), 6)
    node = np.stack([ei, ei, ei, ej, ej, ej], axis=1)  # each residual row touches both poses
    c = 3 * node + np.tile([0, 1, 2], 2)[None, :]
    c = np.repeat(c, 3, axis=0).ravel()
    rows.append(r)
    cols.append(c)
    base = len(ei) * 3
    rows.append(base + np.arange(2 * len(anchors)))
    cols.append((3 * np.repeat(anchors, 2) + np.tile([0, 1], len(anchors))).astype(int))
    base += 2 * len(anchors)
    rows.append(base + np.arange(len(yi)))
    cols.append(3 * yi + 2)
    base += len(yi)
    rows.append(base + np.arange(len(qi)))
    cols.append(3 * qi + qa)
    rows = np.concatenate(rows).astype(int)
    cols = np.concatenate(cols).astype(int)
    return coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(m, n * 3)).tocsr()


def optimise(
    n: int,
    edges: list[Edge],
    anchors: list[int],
    x0: np.ndarray,
    *,
    huber: float = 2.0,
    yaw_priors: dict[int, float] | None = None,
    yaw_sigma: float = np.radians(1.0),
    loss: str = "huber",
    pos_priors: list[tuple[int, int, float]] | None = None,
    pos_sigma: float = 0.01,
) -> np.ndarray:
    """Least squares over the poses: relative-pose edges, anchors held at the spawn, and
    absolute yaw priors (the Manhattan measurement), which keep headings from drifting
    however long the drives."""
    ei = np.array([e.i for e in edges], int)
    ej = np.array([e.j for e in edges], int)
    meas = np.array([[e.dx, e.dy, e.dth] for e in edges])
    w = np.array([[1 / e.sxy, 1 / e.sth] for e in edges])
    anchors = np.array(anchors, int)
    priors = {i: v for i, v in (yaw_priors or {}).items() if i < n}
    yi = np.array(sorted(priors), int)
    yv = np.array([priors[i] for i in yi])
    q = [t for t in (pos_priors or []) if t[0] < n]
    qi = np.array([t[0] for t in q], int)
    qa = np.array([t[1] for t in q], int)
    qv = np.array([t[2] for t in q], float)
    res = least_squares(
        _residuals,
        x0.ravel(),
        jac_sparsity=_sparsity(n, ei, ej, anchors, yi, qi, qa),
        args=(
            ei,
            ej,
            meas,
            w,
            anchors,
            1 / 0.005,
            yi,
            yv,
            1 / yaw_sigma,
            qi,
            qa,
            qv,
            1 / pos_sigma,
        ),
        loss=loss,
        f_scale=huber,
        method="trf",
        x_scale=1.0,
        xtol=1e-10,
        ftol=1e-10,
        max_nfev=300,
    )
    return res.x.reshape(-1, 3)


def regate(
    closures, poses: np.ndarray, gate_xy: float = 0.2, gate_th: float = np.radians(6)
) -> list[Edge]:
    """Closures consistent with the current poses. Once poses are good to ~0.1 m this admits
    the many true closures the segment clusters could not vouch for (including revisits
    within one drive), while look-alikes, metres or a quarter-turn off, stay out."""
    out = []
    for e in closures:
        a, b = poses[e.i], poses[e.j]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        c, s = np.cos(a[2]), np.sin(a[2])
        dx, dy = b[0] - a[0], b[1] - a[1]
        rx, ry = c * dx + s * dy, -s * dx + c * dy
        rth = (b[2] - a[2] - e.dth + np.pi) % (2 * np.pi) - np.pi
        if np.hypot(rx - e.dx, ry - e.dy) < gate_xy and abs(rth) < gate_th:
            out.append(e)
    return out


def lattice_priors(
    meas: Measurements, poses: np.ndarray, ok: np.ndarray, gate: float = 0.06
) -> list[tuple[int, int, float]]:
    """Absolute x / y of frames whose walls show where the lattice is: walls sit on
    multiples of 0.2 m, so a frame's lattice offset pins its x or y to a few millimetres,
    whenever the solution is already within ``gate`` of the right multiple."""
    out = []
    for i in np.nonzero(ok)[0]:
        fx, fy = lattice_offsets(meas.frames[i].scan, poses[i, 2])
        for axis, fold in ((0, fx), (1, fy)):
            if fold is None or fold.strength < 0.6:
                continue
            v = unfold(fold.value, CELL, poses[i, axis])
            if abs(v - poses[i, axis]) < gate:
                out.append((int(i), axis, float(v)))
    return out


def frame_solve(meas: Measurements, tr, closure_list, poses, ok, lattice=None) -> np.ndarray:
    """All placed frames at once: sequential edges (except across failed steps), the given
    closures, and the Manhattan yaw of each frame."""
    idx = np.nonzero(ok)[0]
    remap = {int(i): k for k, i in enumerate(idx)}
    soft_pairs = {(a, b) for a, b, _ in tr.soft}
    use = []
    for e in meas.edges:
        if e.i not in remap or e.j not in remap or e.kind == "spawn":
            continue
        sa, sb = tr.segment[e.i], tr.segment[e.j]
        if sa != sb and (sa, sb) not in soft_pairs:
            continue  # the step the tracker could not trust
        use.append(Edge(remap[e.i], remap[e.j], e.dx, e.dy, e.dth, e.sxy, e.sth, e.kind))
    for e in closure_list:
        if e.i in remap and e.j in remap:
            use.append(Edge(remap[e.i], remap[e.j], e.dx, e.dy, e.dth, e.sxy, e.sth, "closure"))
    priors = {}
    for i in idx:
        f = wall_yaw(meas.frames[i].scan)
        if f is not None and f.strength >= 0.6:
            priors[remap[int(i)]] = unfold(f.value, np.pi / 2, poses[i, 2])
    # each drive's first frame where it was taken: at the spawn, or just ahead of it
    pos = []
    for s in meas.starts:
        if s in remap:
            ahead = submaps.start_position(meas.frames[s].action)
            pos += [(remap[s], 0, ahead), (remap[s], 1, 0.0)]
    anchors: list[int] = []
    pos += [(remap[i], a, v) for i, a, v in (lattice or []) if i in remap]
    # a plain least squares pass converges from far away; a robust pass trims what is left
    x = optimise(
        len(idx), use, anchors, poses[idx], yaw_priors=priors, loss="linear", pos_priors=pos
    )
    x = optimise(len(idx), use, anchors, x, yaw_priors=priors, pos_priors=pos)
    out = poses.copy()
    out[idx] = x
    return out


def solve(meas: Measurements, *, progress: bool = True) -> ExplorationMap:
    frames, starts = meas.frames, meas.starts
    edges_by_j = {e.j: e for e in meas.edges if e.j == e.i + 1}
    spawn_yaw = {e.j: e.dth for e in meas.edges if e.kind == "spawn"}
    first_yaw = {"LEFT": 1, "RIGHT": -1}.get(frames[0].action, 0) * 5 * TICK_TURN
    tr = submaps.track(frames, edges_by_j, starts, spawn_yaw, first_yaw, pairs=meas.pairs)
    links = submaps.segment_links(tr, meas.closures)
    placed, links = submaps.solve_segments(tr, links)
    poses, ok = submaps.poses(tr, placed)
    poses = frame_solve(meas, tr, [e for *_, inl in links for e in inl], poses, ok)
    for gate in (0.2, 0.12):
        poses = frame_solve(meas, tr, regate(meas.closures, poses, gate_xy=gate), poses, ok)
    # onto the true lattice: the walls' own positions, wherever the map is close enough
    for _ in range(2):
        poses = frame_solve(
            meas,
            tr,
            regate(meas.closures, poses, gate_xy=0.12),
            poses,
            ok,
            lattice=lattice_priors(meas, poses, ok),
        )
    if progress:
        print(
            f"segments: {tr.segment.max() + 1}, linked {len(links)}, placed {len(placed)}, "
            f"frames placed {ok.mean():.0%}"
        )
    keep = np.nonzero(ok)[0]
    grid = GridMap.fitting(poses[keep, :2])
    for i in keep:
        grid.integrate(tuple(poses[i]), frames[i].scan)
    used = regate(meas.closures, poses, gate_xy=0.12)
    return ExplorationMap(
        grid,
        [frames[i].path for i in keep],
        np.array([frames[i].trajectory for i in keep]),
        poses[keep],
        meas.edges + used,
        meas.vlad[keep],
        meas.describer,
    )


def build(
    data_dir: Path, cache_dir: Path | None = None, *, progress: bool = True, describer=None
) -> ExplorationMap:
    """The exploration map, cached in ``cache_dir``. ``describer`` has ``fit(paths)`` and
    ``describe(image)`` returning unit global descriptors; defaults to RootSIFT+VLAD (a
    learned one plugs in here)."""
    cache = cache_dir / f"exploration_map_v{MAP_VERSION}.pkl" if cache_dir is not None else None
    if cache is not None and cache.exists():
        return pickle.loads(cache.read_bytes())
    emap = solve(
        measure(data_dir, cache_dir, describer=describer, progress=progress), progress=progress
    )
    if cache is not None:
        cache.write_bytes(pickle.dumps(emap))
    return emap


class SiftVLAD:
    """RootSIFT + VLAD over the features the map already computed: a k-means vocabulary
    (on a sample of descriptors), residuals summed per word, intra-normalised,
    signed square root, L2 (as the kit's `vlad.py`, without recomputing SIFT)."""

    def __init__(
        self, cache_dir: Path | None = None, n_clusters: int = 64, sample: int = 150_000
    ) -> None:
        self.n_clusters = n_clusters
        self.sample = sample
        self.centers: np.ndarray | None = None

    def fit_features(self, feats: list[geom.Features]) -> np.ndarray:
        from sklearn.cluster import KMeans

        allx = np.vstack([f.des for f in feats if len(f)]).astype(np.float32)
        rng = np.random.default_rng(0)
        pick = rng.choice(len(allx), min(self.sample, len(allx)), replace=False)
        km = KMeans(self.n_clusters, n_init=2, max_iter=100, random_state=0).fit(allx[pick])
        self.centers = km.cluster_centers_.astype(np.float32)
        return np.array([self.vlad(f.des) for f in feats], np.float16)

    def vlad(self, des: np.ndarray) -> np.ndarray:
        k, d = self.centers.shape
        if des is None or len(des) == 0:
            return np.zeros(k * d, np.float32)
        x = des.astype(np.float32)
        d2 = (x**2).sum(1)[:, None] - 2 * x @ self.centers.T + (self.centers**2).sum(1)[None]
        lab = np.argmin(d2, axis=1)
        v = np.zeros((k, d), np.float32)
        np.add.at(v, lab, x - self.centers[lab])
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        v = v.ravel()
        v = np.sign(v) * np.sqrt(np.abs(v))
        return v / max(np.linalg.norm(v), 1e-12)

    def describe(self, image: np.ndarray) -> np.ndarray:
        return self.vlad(geom.features(image).des)
