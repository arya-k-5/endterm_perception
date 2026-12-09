"""
AnyLoc place recognition in the SfM agent (variants SfM + SuperGlue + AnyLoc, SfM + SIFT + AnyLoc).

AnyLoc (Keetha et al., "AnyLoc: Towards Universal Visual Place Recognition", RA-L 2023) needs
no training at all, which is its point for us: the final maze is a new maze, and nothing
learned on other mazes has to transfer.

1. Dense features: every 14x14 patch of a frame gets the 384-number token of an
   *intermediate* layer of a frozen, self-supervised DINOv2 ViT-S/14 (layer LAYER of 12; the
   paper finds intermediate layers carry place information, the last layer more object
   semantics). Tokens are L2-normalised. Only the patch rows ROWS around the horizon are kept
   (image rows ~75-165 of 240): the floor and ceiling look the same everywhere in the maze, and
   VLAD's intra-normalisation would give their clusters as much weight as the walls'.
2. Vocabulary, per maze: k-means (K clusters) on the tokens of this maze's own exploration
   keyframes. This is AnyLoc's "domain-specific vocabulary": the clusters become this maze's
   visual words (a floor tile, a poster texture, a wall edge), built online from the
   exploration data only.
3. VLAD: each token is assigned to its nearest centre; per centre the residuals (token minus
   centre) are summed, each sum is normalised (intra-normalisation), and the K sums are
   concatenated and normalised: one 32 x 384 = 12288-number descriptor per image.

The descriptor is used exactly where the SALAD one is (sptm/dino.py): appearance loop-closure
candidates, verified by features + RANSAC + the photometric check, and goal candidates near
the keyframes the goal photos retrieve, with similarity support among near-ties. Only the
similarity threshold for closure candidates differs (VLAD similarities sit on another scale).

The backbone is the DINOv2 checkpoint in the torch hub cache (dinov2_vits14_pretrain.pth, or
SPTM_DINOV2_WEIGHTS); nothing is downloaded. The model code is the team's DinoPlace in its
``anyloc`` mode (source/place/place_model.py).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from . import closures as C

DEFAULT_WEIGHTS = (
    Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
)
LAYER = 6
"""Block whose output tokens are used (0-based, of 12). On local-7 (top-1 retrieval within
0.5 m, among keyframes that have a true match): layers 4/6/8/10/11 scored 0.29/0.35/0.34/
0.32/0.35 with the row mask; layer 6 also retrieved the goal for 3 of 4 goal photos in its
top 2."""
ROWS = (5, 10)
"""Patch rows kept (of 16, inclusive). All rows: top-1 0.25; rows 3-12: 0.27; rows 5-10: 0.35."""
K = 32
"""Vocabulary size (AnyLoc's default for indoor maps)."""
VOCAB_FRAMES = 400
"""Keyframes (spread over all drives) whose tokens build the vocabulary."""
MIN_SIM = 0.45
"""Similarity an AnyLoc closure candidate needs before it is verified. On local-7 the same
place seen from another drive scored 0.30/0.42/0.56 (10th/50th/90th percentile), keyframes
> 2 m apart 0.25/0.40/0.45 (50th/99th/99.9th); top-3 candidates were 68% correct at 0.5,
13% at 0.4. False candidates cost only verification time: RANSAC + the photometric check
reject them."""


class AnyLoc:
    """DINOv2 tokens + per-maze VLAD vocabulary, with the interface dino.py expects
    (``describe``, ``fit``, ``tag``, ``min_sim``)."""

    tag = f"anyloc_l{LAYER}_r{ROWS[0]}-{ROWS[1]}_k{K}"
    min_sim = MIN_SIM

    def __init__(self, weights: str | Path | None = None) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from place.place_model import DinoPlace, pick_device

        w = Path(weights or os.environ.get("SPTM_DINOV2_WEIGHTS", DEFAULT_WEIGHTS))
        if not w.exists():
            raise FileNotFoundError(
                f"DINOv2 ViT-S/14 weights not found at {w} (set SPTM_DINOV2_WEIGHTS)"
            )
        self.net = DinoPlace(mode="anyloc", weights=str(w), anyloc_layer=LAYER, anyloc_k=K)
        self.net = self.net.to(pick_device()).eval()
        # keep only the wall band: wrap the model's token extraction, which both the vocabulary
        # fit and VLAD use
        h, w = (s // 14 for s in self.net.image_size)
        keep = torch.zeros(h, w, dtype=torch.bool)
        keep[ROWS[0] : ROWS[1] + 1] = True
        keep = keep.flatten()
        tokens = self.net.tokens

        def wall_tokens(x):
            patches, cls = tokens(x)
            return patches[:, keep.to(patches.device)], cls

        self.net.tokens = wall_tokens

    def fit(self, drives, poses: list[np.ndarray], cache_dir: Path | None) -> None:
        """Vocabulary from this maze's exploration keyframes (cached beside the descriptors)."""
        f = Path(cache_dir) / f"{self.tag}_vocab.npz" if cache_dir else None
        if f is not None and f.exists():
            vocab = np.load(f)["vocab"]
        else:
            frames = [(d, int(k)) for d, p in enumerate(poses) for k in C.keyframes(p)]
            pick = np.linspace(0, len(frames) - 1, min(VOCAB_FRAMES, len(frames))).astype(int)
            images = [drives[frames[i][0]].image(frames[i][1]) for i in pick]
            self.net.fit_vocabulary(images)
            vocab = self.net.vocab.detach().cpu().numpy()
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, vocab=vocab)
        self.net.vocab.copy_(torch.from_numpy(vocab).to(self.net.vocab.device))
        self.net.vocab_fitted = True

    def describe(self, images) -> np.ndarray:
        return self.net.describe(images)


def load_model(weights: str | Path | None = None) -> AnyLoc:
    return AnyLoc(weights)
