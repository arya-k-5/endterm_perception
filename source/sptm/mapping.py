"""
The exploration drives as one map: every frame's pose in the map frame.

1. Each drive is tracked on its own (trajectory.py): direct odometry, headings held on the
   lattice. Drives start at the spawn, so they share the map frame from frame 0.
2. Loop closures (closures.py): keyframes whose estimated poses are near each other, in the
   same drive or another, are matched image to image; verified matches give their relative pose.
3. A pose graph (posegraph.py) on positions, with the tracked headings held fixed: odometry
   links between consecutive frames, closure links, robustly weighted so a wrong closure cannot
   drag the map.

Tracks are cached per drive (they are the slow part: ~20 ms a frame).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import closures as C
from . import posegraph
from .interval import REFERENCE_TICKS, TICK_M, Interval
from .trajectory import DriveTrack, track_drive

TRACK_VERSION = 8
"""Bump when the tracker changes, to invalidate cached tracks."""


@dataclass
class Drive:
    name: str
    images: list[Path]
    labels: list[str]

    def image(self, k: int) -> np.ndarray:
        return cv2.imread(str(self.images[k]))


def load_drives(data_dir: Path) -> list[Drive]:
    drives = []
    for traj in sorted(Path(data_dir).glob("traj_*")):
        recs = json.loads((traj / "data_info.json").read_text())
        drives.append(
            Drive(traj.name, [traj / r["image"] for r in recs], [r["action"][0] for r in recs])
        )
    return drives


def _track(args) -> DriveTrack:
    drive, limit, ticks = args
    n = min(len(drive.images), limit)
    images = (drive.image(k) for k in range(n))
    return track_drive(images, drive.labels[:n], interval=Interval(ticks))


ESTIMATE_PAIRS = 120
ESTIMATE_PERCENTILE = 85
ESTIMATE_MAX_M = 0.65


def estimate_ticks(drives: list[Drive], pairs: int = ESTIMATE_PAIRS) -> int:
    """Ticks between consecutive frames, from the data: the 85th percentile of the forward
    motion of FORWARD-labelled frames (direct alignment over a wide range) over one tick's
    0.03 m. The limits must cover the largest motion between frames, not the typical one: with
    a frame every 9 ticks the action often changes within an interval, so the median read 4.3
    ticks while the true interval (the upper tail) is 9. The 85th percentile read 5.2, 1.1, 2.1
    and 9.1 on data recorded every 5, 1, 2 and 9 ticks."""
    from . import direct

    cand = [
        (d, k)
        for d in drives
        for k in range(1, len(d.labels))
        if d.labels[k] == "FORWARD" and d.labels[k - 1] == "FORWARD"
    ]
    if not cand:
        return REFERENCE_TICKS
    pick = [cand[i] for i in np.linspace(0, len(cand) - 1, min(pairs, len(cand))).astype(int)]
    dxs = []
    for d, k in pick:
        a, b = direct.prepare(d.image(k - 1)), direct.prepare(d.image(k))
        res = direct.align(a, b, 0.0, turn_tol=0.15, dx_range=(-0.02, ESTIMATE_MAX_M))
        if res is not None:
            dxs.append(res[0])
    if len(dxs) < 5:
        return REFERENCE_TICKS
    top = float(np.percentile(dxs, ESTIMATE_PERCENTILE))
    return int(np.clip(round(top / TICK_M), 1, 20))


def track_all(
    drives: list[Drive],
    cache_dir: Path | None,
    jobs: int = 3,
    limit: int = 10**9,
    ticks: int | None = None,
) -> list[DriveTrack]:
    """Every drive's track, from the cache when it is there. ``ticks`` between frames is
    estimated from the data when not given (and cached with the tracks)."""
    if ticks is None:
        ticks = _cached_ticks(drives, cache_dir)
    out: list[DriveTrack | None] = [None] * len(drives)
    todo = []
    tag = "" if ticks == REFERENCE_TICKS else f"_k{ticks}"
    for i, d in enumerate(drives):
        f = (
            Path(cache_dir) / f"track_{d.name}_v{TRACK_VERSION}{tag}_{limit}.npz"
            if cache_dir
            else None
        )
        if f is not None and f.exists():
            z = np.load(f, allow_pickle=False)
            out[i] = DriveTrack(z["poses"], list(z["source"]), z["steps"], z["lattice"])
        else:
            todo.append((i, f))
    if todo:
        args = [(drives[i], limit, ticks) for i, _ in todo]
        if jobs > 1 and len(todo) > 1:
            with ProcessPoolExecutor(min(jobs, len(todo))) as pool:
                results = list(pool.map(_track, args))
        else:
            results = [_track(a) for a in args]
        for (i, f), tr in zip(todo, results, strict=True):
            out[i] = tr
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    f,
                    poses=tr.poses,
                    source=np.array(tr.source),
                    steps=tr.steps,
                    lattice=tr.lattice,
                )
    return out  # type: ignore[return-value]


def _cached_ticks(drives: list[Drive], cache_dir: Path | None) -> int:
    f = Path(cache_dir) / "ticks_per_frame.json" if cache_dir else None
    if f is not None and f.exists():
        return int(json.loads(f.read_text())["ticks"])
    ticks = estimate_ticks(drives)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"ticks": ticks}))
    return ticks


@dataclass
class Map:
    drives: list[Drive]
    tracks: list[DriveTrack]
    closures: list[C.Closure]
    graph: posegraph.GraphResult

    @property
    def poses(self) -> list[np.ndarray]:
        return self.graph.poses


def build_map(data_dir: Path, cache_dir: Path | None, jobs: int = 3, rounds: int = 2) -> Map:
    """Track the drives, find closures near the tracked poses, solve the graph; then search
    for closures again near the solved poses (slips are gone, so more true pairs are near)."""
    drives = load_drives(data_dir)
    tracks = track_all(drives, cache_dir, jobs)
    cl_file = Path(cache_dir) / f"closures_v{TRACK_VERSION}_r{rounds}.npz" if cache_dir else None
    if cl_file is not None and cl_file.exists():
        z = np.load(cl_file)
        closures = [
            C.Closure((int(a0), int(a1)), (int(b0), int(b1)), rel, int(n), float(c))
            for (a0, a1, b0, b1), rel, n, c in zip(
                z["nodes"], z["rel"], z["inliers"], z["cost"], strict=True
            )
        ]
        return Map(drives, tracks, closures, posegraph.solve(tracks, closures))
    ver = C.Verifier(lambda d, k: drives[d].image(k))
    poses = [t.poses for t in tracks]
    found: dict = {}
    tried: set = set()
    graph = None
    for _ in range(rounds):
        for a, b in C.candidates(poses):
            if (a, b) in tried:
                continue
            tried.add((a, b))
            prior = C.relative(poses[a[0]][a[1]], poses[b[0]][b[1]])
            cl = ver.verify(a, b, prior)
            if cl is not None:
                found[(a, b)] = cl
        graph = posegraph.solve(tracks, list(found.values()))
        poses = graph.poses
    closures = list(found.values())
    if cl_file is not None:
        np.savez(
            cl_file,
            nodes=np.array([(*c.a, *c.b) for c in closures], int).reshape(-1, 4),
            rel=np.array([c.rel for c in closures], float).reshape(-1, 3),
            inliers=np.array([c.inliers for c in closures], int),
            cost=np.array([c.cost for c in closures], float),
        )
    return Map(drives, tracks, closures, graph)
