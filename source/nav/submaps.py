"""
Exploration poses by submap merging.

1. Track each drive frame by frame: metric visual odometry for translation, the Manhattan
   wall-yaw fold for heading (`manhattan.track_yaw`). Within a stretch with good evidence this
   is accurate to centimetres and fractions of a degree.
2. Split drives into segments wherever the evidence fails (a bump that spins the robot with
   too little overlap to see how far, no usable odometry, odometry and the wall yaw disagreeing
   by a lot). A segment is rigid: one unknown transform places it.
3. Every loop closure between frames of two segments proposes that transform. A true revisit
   produces many closures proposing the same transform; look-alike places (the maze repeats
   textures, and its symmetry makes quarter-turn aliases) scatter. Keep a segment pair only
   when a cluster of independent closures agrees.
4. Place segments outward from the ones anchored at the spawn (every drive starts there),
   strongest links first, then refine everything with least squares on the cluster inliers.
Segments that never link are left out of the map rather than placed wrongly.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from . import geometry as geom
from .manhattan import track_yaw

TICK_TURN = np.radians(3.44)


def compose(a, b) -> np.ndarray:
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


def inverse(a) -> np.ndarray:
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def start_position(action: str) -> float:
    """How far ahead of the spawn a drive's first frame is. Each frame is taken after the
    action it is labelled with (five ticks), so a drive that opens with a forward move has its
    first frame 0.15 m along the spawn heading (+x), not at the spawn."""
    return 5 * geom.TICK_FORWARD if action == "FORWARD" else 0.0


@dataclass
class Tracked:
    local: np.ndarray
    """(N, 3) pose of each frame in its segment's frame."""
    segment: np.ndarray
    """(N,) segment id per frame."""
    anchored: dict[int, np.ndarray] = field(default_factory=dict)
    """segment id -> its known transform (segments that start at the spawn)."""
    soft: list = field(default_factory=list)
    """(a, b, pose of b's origin in a's frame): chunks split only for length."""
    breaks: list = field(default_factory=list)
    """(a, b, rough pose of b's origin in a's frame) at failed steps: position good to
    ~0.15 m (the robot cannot jump), heading a guess."""


def track(
    frames,
    edges_by_j: dict,
    starts: list[int],
    spawn_yaw: dict[int, float],
    first_yaw: float,
    *,
    max_innovation: float = np.radians(20),
    accept: float = np.radians(8),
    max_len: int = 150,
    pairs: dict | None = None,
) -> Tracked:
    """Frame-by-frame poses, split into segments at unreliable steps."""
    n = len(frames)
    local = np.zeros((n, 3))
    segment = np.full(n, -1, int)
    anchored: dict[int, np.ndarray] = {}
    soft: list[tuple[int, int, np.ndarray]] = []
    breaks: list[tuple[int, int, np.ndarray]] = []
    seg = -1
    seg_len = 0
    pose = np.zeros(3)
    base_yaw = 0.0
    for i, f in enumerate(frames):
        if i in starts:
            seg += 1
            yaw0 = first_yaw if i == 0 else first_yaw + spawn_yaw.get(i, np.nan)
            if np.isfinite(yaw0):
                anchored[seg] = np.array([start_position(f.action), 0.0, yaw0])
            pose = np.zeros(3)
            seg_len = 1
            # yaw tracking needs the absolute heading: keep it in the segment's anchor
            yaw_abs = yaw0 if np.isfinite(yaw0) else 0.0
            base_yaw = yaw_abs
            yaw_abs, _ = track_yaw(yaw_abs, yaw_abs, f.scan)
            pose[2] = yaw_abs - base_yaw
            local[i] = pose
            segment[i] = seg
            continue
        e = edges_by_j.get(i)
        prev_abs = base_yaw + pose[2]
        broken = e is None or e.kind == "label"
        chunk_end = (not broken) and seg_len >= max_len
        if not broken:
            pred_abs = prev_abs + e.dth
            if pairs is not None:
                pa, pb = pairs.get(i, (None, None))
            else:
                pa, pb = geom.match(frames[i - 1].features, f.features)
            new_abs, used = track_yaw(prev_abs, pred_abs, f.scan, pa, pb)
            innovation = abs(wrap(new_abs - pred_abs))
            if used and innovation > max_innovation:
                broken = True
            elif used and innovation > accept:
                new_abs = pred_abs  # a one-off bad wall reading: ignore it
        if chunk_end and not broken:
            # a soft split: the next chunk continues by this sequential edge
            rel = prev_abs - base_yaw
            cr, sr = np.cos(rel), np.sin(rel)
            new_pose = np.array(
                [
                    pose[0] + cr * e.dx - sr * e.dy,
                    pose[1] + sr * e.dx + cr * e.dy,
                    new_abs - base_yaw,
                ]
            )
            seg += 1
            soft.append((seg - 1, seg, new_pose))
            base_yaw = new_abs
            seg_len = 1
            pose = np.zeros(3)
            local[i] = pose
            segment[i] = seg
            continue
        if broken:
            # start a new rigid segment here. Its heading is unsure (a bump can spin the robot)
            # but it cannot have jumped: the new frame is near where the last one was
            seg += 1
            yaw_guess, _ = track_yaw(prev_abs, prev_abs, f.scan)
            breaks.append((seg - 1, seg, np.array([pose[0], pose[1], yaw_guess - base_yaw])))
            base_yaw = yaw_guess
            seg_len = 1
            pose = np.zeros(3)
            local[i] = pose
            segment[i] = seg
            continue
        # translation in the segment frame (segment axes are rotated by base_yaw from world)
        rel = prev_abs - base_yaw
        cr, sr = np.cos(rel), np.sin(rel)
        pose = np.array(
            [pose[0] + cr * e.dx - sr * e.dy, pose[1] + sr * e.dx + cr * e.dy, new_abs - base_yaw]
        )
        local[i] = pose
        segment[i] = seg
        seg_len += 1
    return Tracked(local, segment, anchored, soft, breaks)


def segment_links(
    tr: Tracked,
    closures,
    *,
    tol_xy: float = 0.10,
    tol_th: float = np.radians(4),
    min_support: int = 3,
) -> list[tuple[int, int, np.ndarray, int, list]]:
    """For each pair of segments, the transform of b's frame in a's frame proposed by the
    largest cluster of agreeing closures, if it has at least ``min_support`` closures from
    distinct frames. Returns (a, b, T_ab, support, inlier closures)."""
    proposals: dict[tuple[int, int], list[tuple[np.ndarray, object]]] = {}
    for e in closures:
        sa, sb = tr.segment[e.i], tr.segment[e.j]
        if sa == sb:
            continue
        m = np.array([e.dx, e.dy, e.dth])
        # pose_j = T_a ∘ local_i ∘ m  and  pose_j = T_b ∘ local_j
        #   =>  T_ab = local_i ∘ m ∘ local_j^-1
        t_ab = compose(compose(tr.local[e.i], m), inverse(tr.local[e.j]))
        key = (sa, sb)
        if sa > sb:
            key, t_ab = (sb, sa), inverse(t_ab)
        proposals.setdefault(key, []).append((t_ab, e))
    links = []
    for (a, b), props in proposals.items():
        if len(props) < min_support:
            continue
        ts = np.array([p[0] for p in props])
        best_in = None
        for k in range(len(ts)):
            d_xy = np.hypot(ts[:, 0] - ts[k, 0], ts[:, 1] - ts[k, 1])
            d_th = np.abs(wrap(ts[:, 2] - ts[k, 2]))
            inl = (d_xy < tol_xy) & (d_th < tol_th)
            if best_in is None or inl.sum() > best_in.sum():
                best_in = inl
        frames_i = {props[k][1].i for k in np.nonzero(best_in)[0]}
        frames_j = {props[k][1].j for k in np.nonzero(best_in)[0]}
        support = min(len(frames_i), len(frames_j))
        if support < min_support:
            continue
        inl_ts = ts[best_in]
        t = np.array(
            [
                inl_ts[:, 0].mean(),
                inl_ts[:, 1].mean(),
                np.arctan2(np.sin(inl_ts[:, 2]).mean(), np.cos(inl_ts[:, 2]).mean()),
            ]
        )
        links.append((a, b, t, support, [props[k][1] for k in np.nonzero(best_in)[0]]))
    return links


def place(tr: Tracked, links) -> dict[int, np.ndarray]:
    """Segment transforms, grown from the anchored ones along the best-supported links
    (a maximum spanning tree, Prim's algorithm)."""
    placed = dict(tr.anchored)
    adj: dict[int, list] = {}
    for a, b, t, sup, _ in links:
        adj.setdefault(a, []).append((sup, b, t))
        adj.setdefault(b, []).append((sup, a, inverse(t)))
    for a, b, t in tr.soft:
        adj.setdefault(a, []).append((1000, b, t))
        adj.setdefault(b, []).append((1000, a, inverse(t)))
    for a, b, t in tr.breaks:
        # physically certain in position: above weak closure clusters, below strong ones
        adj.setdefault(a, []).append((9.5, b, t))
        adj.setdefault(b, []).append((9.5, a, inverse(t)))
    heap = []
    for s in placed:
        for sup, other, t in adj.get(s, []):
            heapq.heappush(heap, (-sup, s, other, tuple(t)))
    while heap:
        _, s, other, t = heapq.heappop(heap)
        if other in placed:
            continue
        placed[other] = compose(placed[s], np.array(t))
        for sup, nxt, t2 in adj.get(other, []):
            if nxt not in placed:
                heapq.heappush(heap, (-sup, other, nxt, tuple(t2)))
    return placed


def solve_segments(
    tr: Tracked,
    links,
    *,
    strong: int = 9,
    rounds: int = 4,
    gate_xy: float = 0.25,
    gate_th: float = np.radians(6),
    progress: bool = False,
):
    """Segment transforms by robust least squares over every link (weighted by its support)
    and every soft split, then iteratively drop links that the solution cannot explain:
    a look-alike cluster contradicts the cycles formed by the true ones. Starts from a
    placement through strong links only. Returns (transforms, kept links)."""
    strong_links = [link for link in links if link[3] >= strong]
    placed = place(tr, strong_links)
    placed = {**placed, **{k: v for k, v in place(tr, links).items() if k not in placed}}
    segs = sorted(placed)
    index = {s: k for k, s in enumerate(segs)}
    kept = [link for link in links if link[0] in index and link[1] in index]
    soft = [(a, b, t) for a, b, t in tr.soft if a in index and b in index]
    brk = [(a, b, t) for a, b, t in tr.breaks if a in index and b in index]
    x = np.concatenate([placed[s] for s in segs])
    for r in range(rounds):

        def residuals(v, kept=kept):
            p = v.reshape(-1, 3)
            out = []
            for a, b, t, sup, _ in kept:
                rel = compose(inverse(p[index[a]]), p[index[b]])
                w = np.sqrt(sup)
                out += [
                    w * (rel[0] - t[0]) / 0.03,
                    w * (rel[1] - t[1]) / 0.03,
                    w * wrap(rel[2] - t[2]) / np.radians(1),
                ]
            for a, b, t in soft:
                rel = compose(inverse(p[index[a]]), p[index[b]])
                # a soft split's drift grows with the chunk's length: loose in position
                out += [
                    (rel[0] - t[0]) / 0.15,
                    (rel[1] - t[1]) / 0.15,
                    wrap(rel[2] - t[2]) / np.radians(2),
                ]
            for a, b, t in brk:
                rel = compose(inverse(p[index[a]]), p[index[b]])
                out += [
                    3 * (rel[0] - t[0]) / 0.06,
                    3 * (rel[1] - t[1]) / 0.06,
                    wrap(rel[2] - t[2]) / np.radians(15),
                ]
            for s, t in tr.anchored.items():
                if s in index:
                    out += list((p[index[s]] - t) * 1000)
            return np.array(out)

        x = least_squares(residuals, x, loss="cauchy", f_scale=3.0, max_nfev=200).x
        p = x.reshape(-1, 3)
        survivors = []
        for link in kept:
            a, b, t = link[0], link[1], link[2]
            rel = compose(inverse(p[index[a]]), p[index[b]])
            if (
                np.hypot(rel[0] - t[0], rel[1] - t[1]) < gate_xy
                and abs(wrap(rel[2] - t[2])) < gate_th
            ):
                survivors.append(link)
        if progress:
            print(f"segment solve round {r}: kept {len(survivors)} of {len(kept)} links")
        if len(survivors) == len(kept):
            break
        kept = survivors
    p = x.reshape(-1, 3)
    return {s: p[index[s]] for s in segs}, kept


def poses(tr: Tracked, placed: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """World poses per frame and a mask of frames whose segment was placed."""
    out = np.full_like(tr.local, np.nan)
    ok = np.zeros(len(tr.local), bool)
    for i in range(len(tr.local)):
        t = placed.get(int(tr.segment[i]))
        if t is not None:
            out[i] = compose(t, tr.local[i])
            ok[i] = True
    return out, ok
