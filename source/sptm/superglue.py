"""
SuperPoint + SuperGlue (Magic Leap): learned keypoints, and matching by an attentional graph
neural network that looks at all keypoints of both images at once, so a repeated texture is
judged in context rather than by its descriptor alone (course: Robust Estimation, slides 46-50).

Magic Leap's code and weights are licensed for non-commercial research only and may not be
redistributed, so they are not in this repo. Point ``SUPERGLUE_DIR`` at a checkout of
https://github.com/magicleap/SuperGluePretrainedNetwork (with ``models/weights``), or link one
to ``third_party/SuperGlue`` (gitignored).

    sg = SuperGlueMatcher()                       # MPS / CUDA / CPU
    fa, fb = sg.features(img_a), sg.features(img_b)
    ia, ib, conf = sg.match(fa, fb)               # matched keypoint indices, confidence

``as_features`` turns SuperPoint keypoints into the SfM code's ``odometry.Features`` (metric
ground points from the floor line), so the existing RANSAC and pose code can use them.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import geometry as g
from .odometry import MAX_DEPTH_M, WALL_TOP_RATIO, Features

REPO = Path(__file__).resolve().parents[2]


def superglue_dir() -> Path:
    d = Path(os.environ.get("SUPERGLUE_DIR", REPO / "third_party" / "SuperGlue"))
    if not (d / "models" / "matching.py").exists():
        raise FileNotFoundError(
            f"SuperGlue not found at {d}: "
            "set SUPERGLUE_DIR to a SuperGluePretrainedNetwork checkout"
        )
    return d


@dataclass
class SPFeatures:
    """SuperPoint output for one image (torch tensors on the matcher's device)."""

    keypoints: object
    scores: object
    descriptors: object
    shape: tuple
    uv: np.ndarray
    """(n, 2) keypoint pixel positions, numpy."""


class SuperGlueMatcher:
    def __init__(
        self,
        weights: str = "indoor",
        max_keypoints: int = 1024,
        keypoint_threshold: float = 0.005,
        match_threshold: float = 0.2,
        device: str | None = None,
    ) -> None:
        import torch

        d = str(superglue_dir())
        if d not in sys.path:
            sys.path.insert(0, d)
        from models.matching import (
            Matching,  # noqa: PLC0415  (third-party, loaded from SUPERGLUE_DIR)
        )

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        self.torch = torch
        self.device = device
        config = {
            "superpoint": {
                "nms_radius": 4,
                "keypoint_threshold": keypoint_threshold,
                "max_keypoints": max_keypoints,
            },
            "superglue": {
                "weights": weights,
                "sinkhorn_iterations": 20,
                "match_threshold": match_threshold,
            },
        }
        self.model = Matching(config).eval().to(device)

    def _tensor(self, image: np.ndarray):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return self.torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None].to(self.device)

    def features(self, image: np.ndarray) -> SPFeatures:
        with self.torch.no_grad():
            t = self._tensor(image)
            p = self.model.superpoint({"image": t})
        # kept on the CPU: the closure verifier caches thousands of keyframes (~1 MB each)
        k = p["keypoints"][0].cpu()
        return SPFeatures(
            k, p["scores"][0].cpu(), p["descriptors"][0].cpu(), tuple(t.shape), k.numpy()
        )

    def match(self, a: SPFeatures, b: SPFeatures) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Indices of matched keypoints in A and B, and SuperGlue's confidence for each."""
        if len(a.uv) < 2 or len(b.uv) < 2:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        data = {
            "image0": self.torch.zeros(a.shape, device=self.device),
            "image1": self.torch.zeros(b.shape, device=self.device),
            "keypoints0": a.keypoints[None].to(self.device),
            "keypoints1": b.keypoints[None].to(self.device),
            "scores0": a.scores[None].to(self.device),
            "scores1": b.scores[None].to(self.device),
            "descriptors0": a.descriptors[None].to(self.device),
            "descriptors1": b.descriptors[None].to(self.device),
        }
        with self.torch.no_grad():
            p = self.model.superglue(data)
        m0 = p["matches0"][0].cpu().numpy()
        conf = p["matching_scores0"][0].cpu().numpy()
        ia = np.flatnonzero(m0 > -1)
        return ia, m0[ia], conf[ia]


def as_features(image: np.ndarray, sp: SPFeatures, fy_h: float = g.FY_H) -> Features:
    """SuperPoint keypoints as the SfM code's Features: each keypoint on the nearest wall in
    its column gets that column's floor-line depth (as odometry.Odometry.features does)."""
    uv = sp.uv.astype(np.float32)
    desc = sp.descriptors.T.numpy().astype(np.float32)  # (n, 256), unit length
    rows = g.floor_rows(image)
    cols = np.clip(np.round(uv[:, 0]).astype(int), 0, g.WIDTH - 1)
    vb = rows[cols]
    below = vb - g.HORIZON
    top_ratio = (
        WALL_TOP_RATIO
        * (g.WALL_HEIGHT_M / (fy_h / g.FY) - 1)
        / (g.WALL_HEIGHT_M / (g.FY_H / g.FY) - 1)
    )
    on_near_wall = (
        (below > g.MIN_ROWS_BELOW_HORIZON)
        & (vb < g.HEIGHT)
        & (uv[:, 1] <= vb)
        & (uv[:, 1] >= g.HORIZON - top_ratio * below)
    )
    z_any = np.where(on_near_wall, fy_h / np.maximum(below, 1e-3), np.nan)
    left = -(uv[:, 0] - g.CX) / g.FX * z_any
    up = (g.HORIZON - uv[:, 1]) / g.FY * z_any
    point = np.stack([z_any, left, up], axis=1).astype(np.float32)
    z = np.where(z_any <= MAX_DEPTH_M, z_any, np.nan)
    ground = np.stack([z, -(uv[:, 0] - g.CX) / g.FX * z], axis=1).astype(np.float32)
    return Features(uv, desc, ground, point)
