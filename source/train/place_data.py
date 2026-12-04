"""
Shared data handling for place recognition: the ``meta.csv`` index written by
``make_dataset.py``, pose-based positive/negative rules, and Recall@N evaluation.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DB_KINDS = ("explore", "random")
"""Frames that play the exploration database at evaluation time."""
QUERY_KINDS = ("render", "goal")
"""Frames that play the query (the robot's live view or a goal photo) at evaluation time."""


@dataclass
class PlaceIndex:
    """Every frame under a dataset root, as parallel arrays."""

    root: Path
    paths: list[str]
    seed: np.ndarray  # (N,) int
    xy: np.ndarray  # (N, 2) float32, metres
    yaw: np.ndarray  # (N,) float32, radians
    kind: np.ndarray  # (N,) str

    def __len__(self) -> int:
        return len(self.paths)

    @classmethod
    def load(cls, root: Path, seeds: Sequence[int] | None = None) -> PlaceIndex:
        metas = sorted(root.glob("seed_*/meta.csv"), key=lambda p: int(p.parent.name[5:]))
        wanted = None if seeds is None else set(seeds)
        paths, seed, xy, yaw, kind = [], [], [], [], []
        for meta in metas:
            if wanted is not None and int(meta.parent.name[5:]) not in wanted:
                continue
            with meta.open() as f:
                for r in csv.DictReader(f):
                    paths.append(r["path"])
                    seed.append(int(r["seed"]))
                    xy.append((float(r["x"]), float(r["y"])))
                    yaw.append(float(r["yaw"]))
                    kind.append(r["kind"])
        if not paths:
            raise FileNotFoundError(f"no seed_*/meta.csv under {root} (seeds={seeds})")
        return cls(root, paths, np.array(seed), np.array(xy, np.float32),
                   np.array(yaw, np.float32), np.array(kind))

    @property
    def seeds(self) -> list[int]:
        return sorted(set(self.seed.tolist()))

    def subset(self, mask: np.ndarray) -> PlaceIndex:
        idx = np.flatnonzero(mask)
        return PlaceIndex(self.root, [self.paths[i] for i in idx], self.seed[idx], self.xy[idx],
                          self.yaw[idx], self.kind[idx])

    def image(self, i: int) -> np.ndarray:
        img = cv2.imread(str(self.root / self.paths[i]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.root / self.paths[i])
        return img


def yaw_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Absolute heading difference in radians, in [0, pi]."""
    d = np.abs(a - b) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def pair_masks(seed: np.ndarray, xy: np.ndarray, yaw: np.ndarray, pos_dist: float = 0.2,
               pos_yaw_deg: float = 30.0, neg_dist: float = 1.0,
               neg_yaw_deg: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(B, B)`` boolean positive and negative masks from true poses (diagonal excluded).

    Positive: same maze, within ``pos_dist`` metres and ``pos_yaw_deg`` degrees.
    Negative: another maze, or the same maze farther than ``neg_dist`` metres (or, with
    ``neg_yaw_deg``, facing more than that many degrees away). Everything else is ignored.
    """
    same = seed[:, None] == seed[None, :]
    d = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    dyaw = yaw_diff(yaw[:, None], yaw[None, :])
    eye = np.eye(len(seed), dtype=bool)
    pos = same & (d < pos_dist) & (dyaw < math.radians(pos_yaw_deg)) & ~eye
    far = d > neg_dist
    if neg_yaw_deg is not None:
        far |= dyaw > math.radians(neg_yaw_deg)
    neg = (~same | far) & ~eye
    return pos, neg


def recall_at_n(db_desc: np.ndarray, db_xy: np.ndarray, db_yaw: np.ndarray, q_desc: np.ndarray,
                q_xy: np.ndarray, q_yaw: np.ndarray, ns: Sequence[int] = (1, 5),
                pos_dist: float = 0.2, pos_yaw_deg: float = 30.0) -> tuple[dict[int, float], int]:
    """Recall@N within one maze. Queries with no true positive in the database are skipped;
    returns the recalls and how many queries counted."""
    d = np.linalg.norm(q_xy[:, None] - db_xy[None, :], axis=-1)
    dyaw = yaw_diff(q_yaw[:, None], db_yaw[None, :])
    truth = (d < pos_dist) & (dyaw < math.radians(pos_yaw_deg))
    valid = truth.any(1)
    if not valid.any():
        return {n: float("nan") for n in ns}, 0
    sims = q_desc[valid] @ db_desc.T
    truth = truth[valid]
    order = np.argsort(-sims, axis=1)[:, : max(ns)]
    hit = np.take_along_axis(truth, order, axis=1)
    return {n: float(hit[:, :n].any(1).mean()) for n in ns}, int(valid.sum())


def evaluate(index: PlaceIndex, describe: Callable[[list[np.ndarray]], np.ndarray],
             ns: Sequence[int] = (1, 5), max_db: int | None = None,
             max_queries: int | None = None, pos_dist: float = 0.2, pos_yaw_deg: float = 30.0,
             batch: int = 64, rng_seed: int = 0) -> dict[str, float]:
    """Per maze: database = driven frames, queries = rendered/goal frames; recalls are
    averaged over queries of all mazes. ``describe`` maps BGR images to unit vectors."""
    rng = np.random.default_rng(rng_seed)
    hits = {n: 0.0 for n in ns}
    total = 0
    for s in index.seeds:
        db = np.flatnonzero((index.seed == s) & np.isin(index.kind, DB_KINDS))
        qs = np.flatnonzero((index.seed == s) & np.isin(index.kind, QUERY_KINDS))
        if max_db and len(db) > max_db:
            db = np.sort(rng.choice(db, max_db, replace=False))
        if max_queries and len(qs) > max_queries:
            qs = np.sort(rng.choice(qs, max_queries, replace=False))
        if len(db) == 0 or len(qs) == 0:
            continue
        db_desc = _describe_all(index, db, describe, batch)
        q_desc = _describe_all(index, qs, describe, batch)
        rec, n_valid = recall_at_n(db_desc, index.xy[db], index.yaw[db], q_desc, index.xy[qs],
                                   index.yaw[qs], ns, pos_dist, pos_yaw_deg)
        for n in ns:
            if n_valid:
                hits[n] += rec[n] * n_valid
        total += n_valid
    out = {f"R@{n}": (hits[n] / total if total else float("nan")) for n in ns}
    out["queries"] = total
    return out


def _describe_all(index: PlaceIndex, idx: np.ndarray, describe, batch: int) -> np.ndarray:
    chunks = []
    for start in range(0, len(idx), batch):
        chunks.append(describe([index.image(i) for i in idx[start : start + batch]]))
    return np.concatenate(chunks).astype(np.float32)
