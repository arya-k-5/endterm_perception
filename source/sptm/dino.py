"""
DINOv2 + SALAD place recognition in the SfM agent (variant V3).

The SfM agent finds places by geometry: loop-closure candidates are keyframes whose *tracked
poses* are near each other, and goal candidates are lattice cells whose *range scan* fits the
wall map. Both can miss: a drive whose track has drifted or flipped never comes near the
frames it should close with, and a goal in a look-alike corner can fall outside the geometric
shortlist. A learned global descriptor (one 8448-number vector per image, trained to say "same
place" across views) adds the missing cue, appearance:

1. Loop closures: each keyframe also proposes its most similar keyframes (cosine similarity
   >= MIN_SIM, other drives or far along its own), whatever the tracked poses say. They are
   verified exactly as the pose-proximity ones (features + RANSAC + photometric check) and
   go into the same robust pose graph, which also takes their turn into the heading stage.
2. Goal: the goal photos retrieve the most similar keyframes; lattice cells near them join the
   geometric candidates, so the true goal cannot be missed by the shortlist. Each candidate
   gets a DINO support (the best similarity between a goal photo and a keyframe taken near
   where that photo would have been taken), which breaks ties the photometric check leaves.

The model (models/place_salad_best.pt, the team's checkpoint) is loaded once; keyframe
descriptors are computed once per maze and cached (float16).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import closures as C
from . import geometry as g
from . import goal as goal_mod
from . import posegraph
from .mapping import TRACK_VERSION, Drive, Map, load_drives, track_all
from .trajectory import wrap

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO / "models" / "place_salad_best.pt"
CLOSURE_TOP = 3
MIN_SIM = 0.55
"""Similarity a DINO closure candidate needs before it is verified (goal photos' true matches
scored 0.65-0.80 on mazes 7 and 27, look-alikes up to ~0.5)."""
GOAL_TOP = 10
GOAL_NEAR_M = 0.8
SUPPORT_M = 0.6
SUPPORT_RAD = np.radians(45)
EXTRA_GOAL_CANDIDATES = 15
BATCH = 64


def load_model(checkpoint: str | Path | None = None):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the checkpoint holds every weight
    from place.place_model import DinoPlace

    return DinoPlace.load(str(checkpoint or os.environ.get("SPTM_DINO_CKPT", DEFAULT_CHECKPOINT)))


@dataclass
class PlaceIndex:
    nodes: list[tuple[int, int]]
    """(drive, frame) of each keyframe."""
    desc: np.ndarray
    """(n, D) unit descriptors, float16."""

    def similar(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Indices and similarities of the k most similar keyframes to descriptor ``q``."""
        sim = self.desc.astype(np.float32) @ q.astype(np.float32)
        top = np.argsort(-sim)[:k]
        return top, sim[top]


def build_index(drives: list[Drive], poses: list[np.ndarray], model, cache_dir: Path | None):
    """Keyframe descriptors of every drive (keyframes as for closures), cached per drive (file
    prefix: the model's ``tag``, "dino" for SALAD)."""
    tag = getattr(model, "tag", "dino")
    nodes, descs = [], []
    for d, (drive, pd) in enumerate(zip(drives, poses, strict=True)):
        kf = C.keyframes(pd)
        f = Path(cache_dir) / f"{tag}_{drive.name}.npz" if cache_dir else None
        desc = None
        if f is not None and f.exists():
            z = np.load(f)
            if np.array_equal(z["frames"], kf):
                desc = z["desc"]
        if desc is None:
            out = []
            for i in range(0, len(kf), BATCH):
                out.append(model.describe([drive.image(int(k)) for k in kf[i : i + BATCH]]))
            desc = np.concatenate(out).astype(np.float16) if out else np.zeros((0, 1), np.float16)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, frames=kf, desc=desc)
        nodes += [(d, int(k)) for k in kf]
        descs.append(desc)
    return PlaceIndex(nodes, np.concatenate(descs))


def closure_candidates(
    index: PlaceIndex, poses: list[np.ndarray], min_sim: float = MIN_SIM
) -> list[tuple]:
    """Keyframe pairs that look alike: each keyframe's CLOSURE_TOP most similar keyframes with
    similarity >= MIN_SIM, in another drive or > MIN_PATH_M along its own."""
    along = {d: C.path_length(p) for d, p in enumerate(poses)}
    D = index.desc.astype(np.float32)
    out = set()
    for i in range(0, len(D), 512):
        sim = D[i : i + 512] @ D.T
        for r, row in enumerate(sim):
            a = index.nodes[i + r]
            order = np.argsort(-row)
            n = 0
            for j in order[:40]:
                if row[j] < min_sim or n >= CLOSURE_TOP:
                    break
                b = index.nodes[j]
                if b == a:
                    continue
                if b[0] == a[0] and abs(along[a[0]][a[1]] - along[b[0]][b[1]]) < C.MIN_PATH_M:
                    continue
                out.add((a, b) if a < b else (b, a))
                n += 1
    return sorted(out)


def build_map_dino(data_dir: Path, cache_dir: Path | None, model, jobs: int = 3, rounds: int = 2):
    """As mapping.build_map, with DINO closure candidates added to the pose-proximity ones in
    every round. Returns the map and its place index. ``model`` is SALAD (dino) or AnyLoc: its
    ``tag`` names the cache files, ``min_sim`` the closure threshold, and ``fit`` (if any) builds
    its vocabulary from this maze's keyframes first."""
    tag = getattr(model, "tag", "dino")
    drives = load_drives(data_dir)
    tracks = track_all(drives, cache_dir, jobs)
    if hasattr(model, "fit"):
        model.fit(drives, [t.poses for t in tracks], cache_dir)
    index = build_index(drives, [t.poses for t in tracks], model, cache_dir)
    cl_file = (
        Path(cache_dir) / f"closures_{tag}_v{TRACK_VERSION}_r{rounds}.npz" if cache_dir else None
    )
    if cl_file is not None and cl_file.exists():
        z = np.load(cl_file)
        closures = [
            C.Closure((int(a0), int(a1)), (int(b0), int(b1)), rel, int(n), float(c))
            for (a0, a1, b0, b1), rel, n, c in zip(
                z["nodes"], z["rel"], z["inliers"], z["cost"], strict=True
            )
        ]
        return Map(drives, tracks, closures, posegraph.solve(tracks, closures)), index
    ver = C.Verifier(lambda d, k: drives[d].image(k))
    poses = [t.poses for t in tracks]
    # independent of the poses: computed once
    appearance = closure_candidates(index, poses, getattr(model, "min_sim", MIN_SIM))
    found: dict = {}
    tried: set = set()
    graph = None
    for _ in range(rounds):
        for a, b in sorted(set(C.candidates(poses)) | set(appearance)):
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
    return Map(drives, tracks, closures, graph), index


def _refine(cd: goal_mod.Candidate, wf: goal_mod.WallField, pts: np.ndarray) -> None:
    """As goal.geometric_candidates refines its shortlist: scan points onto the walls."""
    cd.beam = cd.geometric
    best = (wf.score(goal_mod._to_map(cd.pose, pts)), cd.pose)
    for step, hstep in ((0.02, 1.0), (0.01, 1.0), (0.005, 0.5), (0.0025, 0.25)):
        for _ in range(6):
            x0, moved = best[1], False
            for dx in (-step, 0, step):
                for dy in (-step, 0, step):
                    for dh in (-np.radians(hstep), 0, np.radians(hstep)):
                        q = x0 + (dx, dy, dh)
                        sc = wf.score(goal_mod._to_map(q, pts))
                        if sc > best[0] + 1e-9:
                            best, moved = (sc, q), True
            if not moved:
                break
    cd.geometric, cd.pose = best


@dataclass
class DinoGoal:
    estimate: goal_mod.GoalEstimate
    support: dict
    """id(candidate) -> DINO support."""
    extra: int
    """Candidates DINO added to the geometric shortlist."""


def localise(
    views, wm, map_poses: np.ndarray, nodes, image_of, index: PlaceIndex, model, map_by_node
) -> DinoGoal:
    """Goal localisation with DINO: geometric shortlist + cells near the keyframes the goal
    photos retrieve, the photometric check, then DINO support among near-ties."""
    scan = goal_mod.goal_scan(views)
    wf = goal_mod.WallField(wm)
    cands = goal_mod.geometric_candidates(scan, wf, map_poses)
    q = model.describe(views)
    kpos = np.array([map_by_node[n] for n in index.nodes])
    extra = []
    if scan.lattice_heading is not None and len(scan.points) >= 30:
        pts = scan.points[:: max(1, len(scan.points) // 400)]
        proposals = []
        for i in range(4):
            top, _ = index.similar(q[i], GOAL_TOP)
            for j in top:
                fx, fy = kpos[j, :2]
                for k in range(4):
                    h = float(wrap(scan.lattice_heading + k * np.pi / 2))
                    off = goal_mod.lattice_offset(scan, h)
                    if off is None:
                        continue
                    r = int(np.ceil(GOAL_NEAR_M / g.CELL))
                    base = off + g.CELL * np.round((np.array([fx, fy]) - off) / g.CELL)
                    for a in range(-r, r + 1):
                        for b in range(-r, r + 1):
                            p = base + g.CELL * np.array([a, b])
                            if np.hypot(*(p - (fx, fy))) <= GOAL_NEAR_M:
                                proposals.append((p[0], p[1], h))
        if proposals:
            P = np.unique(np.round(np.array(proposals), 4), axis=0)
            have = np.array([c.pose for c in cands]) if cands else np.zeros((0, 3))
            keep = []
            for pr in P:
                if len(have) and np.any(
                    (np.hypot(*(have[:, :2] - pr[:2]).T) < 0.05)
                    & (np.abs(wrap(have[:, 2] - pr[2])) < np.radians(5))
                ):
                    continue
                keep.append(pr)
            if keep:
                K = np.array(keep)
                expected = wf.trace(K, scan.ray_angle, goal_mod.BEAM_MAX_M)
                sig = goal_mod.BEAM_SIGMA_M + goal_mod.BEAM_SIGMA_REL * scan.ray_range
                sc = np.mean(np.exp(-0.5 * ((expected - scan.ray_range[None]) / sig) ** 2), axis=1)
                for o in np.argsort(-sc)[:EXTRA_GOAL_CANDIDATES]:
                    cd = goal_mod.Candidate(K[o].copy(), float(sc[o]))
                    _refine(cd, wf, pts)
                    extra.append(cd)
    cands = cands + extra
    if not cands:
        return DinoGoal(goal_mod.GoalEstimate(None), {}, 0)
    goal_mod.appearance_check(cands, views, map_poses, nodes, image_of)
    tree = cKDTree(kpos[:, :2])
    support = {}
    for cd in cands:
        s = 0.0
        for i in range(4):
            vh = float(wrap(cd.pose[2] + i * np.pi / 2))
            near = [
                j
                for j in tree.query_ball_point(cd.pose[:2], SUPPORT_M)
                if abs(wrap(kpos[j, 2] - vh)) < SUPPORT_RAD
            ]
            if near:
                sims = index.desc[near].astype(np.float32) @ q[i].astype(np.float32)
                s = max(s, float(sims.max()))
        support[id(cd)] = s
    cands.sort(key=lambda c: c.appearance)
    first = cands[0].appearance
    margin = (
        cands[1].appearance / first
        if len(cands) > 1 and np.isfinite(first) and first > 0
        else np.inf
    )
    if np.isfinite(first):
        close = [c for c in cands if c.appearance <= goal_mod.TIE_RATIO * first]
    else:  # no view could be checked photometrically anywhere: geometry and DINO decide
        close = cands
    best = max(close, key=lambda c: (support[id(c)], c.geometric))
    est = goal_mod.GoalEstimate(best.pose.copy(), cands, float(margin))
    return DinoGoal(est, support, len(extra))
