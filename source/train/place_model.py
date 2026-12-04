"""
DinoPlace: a DINOv2 ViT-S/14 backbone with either

    salad    the SALAD head (Izquierdo & Civera, "Optimal Transport Aggregation for Visual
             Place Recognition", CVPR 2024): patch tokens are softly assigned to clusters by
             a Sinkhorn optimal-transport plan with a dustbin, aggregated per cluster, and
             concatenated with a projection of the class token. Trained by train_place.py.
    anyloc   zero training, after AnyLoc (Keetha et al. 2023): hard-assignment VLAD over
             L2-normalised patch tokens of one ViT layer with a k-means vocabulary.

    model = DinoPlace.load("models/place_salad_best.pt")       # cuda / mps / cpu
    vecs = model.describe([frame_bgr, ...])                     # (N, D) float32, unit rows
    vec = model.describe(frame_bgr)                             # (D,) for one image

Frames are the simulator's 320x240 BGR; they are resized to ``image_size`` (H, W), both
multiples of 14 (default 224x308: 16x22 patches). A checkpoint holds the whole model,
backbone included, so loading one never downloads anything.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def pick_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# -- SALAD ------------------------------------------------------------------------------


def log_otp_solver(log_a: torch.Tensor, log_b: torch.Tensor, M: torch.Tensor,
                   num_iters: int = 3, reg: float = 1.0) -> torch.Tensor:
    """Sinkhorn in log space: marginals ``log_a`` (B, m), ``log_b`` (B, n), scores M (B, m, n)."""
    M = M / reg
    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(num_iters):
        u = log_a - torch.logsumexp(M + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(M + u.unsqueeze(2), dim=1)
    return M + u.unsqueeze(2) + v.unsqueeze(1)


def matching_probs(S: torch.Tensor, dustbin: torch.Tensor, num_iters: int = 3,
                   reg: float = 1.0) -> torch.Tensor:
    """Assignment of n tokens to m clusters plus a dustbin row; returns log P (B, m+1, n)."""
    b, m, n = S.shape
    S_aug = torch.cat([S, dustbin.to(S.dtype).expand(b, 1, n)], dim=1)
    norm = -math.log(n + m)
    log_a = torch.full((m + 1,), norm, device=S.device, dtype=S.dtype)
    log_a[-1] = log_a[-1] + math.log(max(n - m, 1))
    log_b = torch.full((n,), norm, device=S.device, dtype=S.dtype)
    log_p = log_otp_solver(log_a.expand(b, -1), log_b.expand(b, -1), S_aug, num_iters, reg)
    return log_p - norm


class SALAD(nn.Module):
    def __init__(self, in_dim: int = 384, num_clusters: int = 64, cluster_dim: int = 128,
                 token_dim: int = 256, hidden: int = 512, dropout: float = 0.3) -> None:
        super().__init__()
        self.num_clusters, self.cluster_dim, self.token_dim = num_clusters, cluster_dim, token_dim

        def mlp(out: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(in_dim, hidden), nn.Dropout(dropout), nn.ReLU(),
                                 nn.Linear(hidden, out))

        self.token_features = mlp(token_dim)
        self.cluster_features = mlp(cluster_dim)
        self.score = mlp(num_clusters)
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    @property
    def dim(self) -> int:
        return self.num_clusters * self.cluster_dim + self.token_dim

    def forward(self, patches: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        """patches (B, n, C), cls (B, C) -> (B, dim), L2-normalised."""
        f = self.cluster_features(patches).float().transpose(1, 2)  # (B, l, n)
        s = self.score(patches).float().transpose(1, 2)  # (B, m, n)
        t = self.token_features(cls).float()  # (B, token_dim)
        p = matching_probs(s, self.dust_bin.float())[:, :-1].exp()  # (B, m, n)
        agg = torch.einsum("bln,bmn->blm", f, p)  # (B, l, m)
        agg = F.normalize(agg, dim=1).flatten(1)
        out = torch.cat([F.normalize(t, dim=-1), agg], dim=-1)
        return F.normalize(out, dim=-1)


# -- the model --------------------------------------------------------------------------


class DinoPlace(nn.Module):
    def __init__(self, mode: str = "salad", backbone: str = BACKBONE, pretrained: bool = True,
                 train_blocks: int = 4, image_size: Sequence[int] = (224, 308),
                 num_clusters: int = 64, cluster_dim: int = 128, token_dim: int = 256,
                 anyloc_layer: int = -1, anyloc_k: int = 32, weights: str | None = None) -> None:
        """``train_blocks``: how many of the last ViT blocks are trainable (0 freezes the
        backbone). ``weights``: a local timm/safetensors file instead of the HF hub download.
        ``anyloc_layer``: which block's output feeds AnyLoc VLAD (-1 = last)."""
        super().__init__()
        import timm

        if mode not in ("salad", "anyloc"):
            raise ValueError(f"mode must be salad or anyloc, got {mode!r}")
        h, w = image_size
        if h % 14 or w % 14:
            raise ValueError(f"image_size {image_size} must be multiples of 14")
        self.config = dict(mode=mode, backbone=backbone, train_blocks=train_blocks,
                           image_size=list(image_size), num_clusters=num_clusters,
                           cluster_dim=cluster_dim, token_dim=token_dim,
                           anyloc_layer=anyloc_layer, anyloc_k=anyloc_k)
        kwargs = dict(pretrained=pretrained or weights is not None, num_classes=0,
                      img_size=(h, w), dynamic_img_size=True)
        if weights is not None:
            kwargs["pretrained_cfg_overlay"] = dict(file=str(weights))
        self.backbone = timm.create_model(backbone, **kwargs)
        self.embed_dim = self.backbone.embed_dim
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        self.mode = mode
        self.image_size = (h, w)
        self.set_trainable(train_blocks if mode == "salad" else 0)
        if mode == "salad":
            self.head = SALAD(self.embed_dim, num_clusters, cluster_dim, token_dim)
        else:
            self.head = None
            self.register_buffer("vocab", torch.zeros(anyloc_k, self.embed_dim))
            self.vocab_fitted = False
        self.anyloc_layer = anyloc_layer

    # -- parameters

    def set_trainable(self, n_blocks: int) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        blocks = list(self.backbone.blocks)
        if n_blocks > 0:
            for blk in blocks[-n_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

    def param_groups(self, lr: float, backbone_lr: float) -> list[dict]:
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        head = [] if self.head is None else list(self.head.parameters())
        groups = [{"params": head, "lr": lr}]
        if bb:
            groups.append({"params": bb, "lr": backbone_lr})
        return groups

    @property
    def dim(self) -> int:
        if self.head is not None:
            return self.head.dim
        return self.vocab.shape[0] * self.embed_dim

    # -- forward

    def tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, H, W) normalised -> patch tokens (B, n, C), class token (B, C)."""
        if self.mode == "anyloc" and self.anyloc_layer != -1:
            depth = len(self.backbone.blocks)
            layer = self.anyloc_layer % depth
            feats = self.backbone.forward_intermediates(
                x, indices=[layer], norm=False, output_fmt="NLC", intermediates_only=True,
                return_prefix_tokens=True)
            patches, prefix = feats[0]
            return patches, prefix[:, 0]
        t = self.backbone.forward_features(x)
        return t[:, self.n_prefix :], t[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches, cls = self.tokens(x)
        if self.head is not None:
            return self.head(patches, cls)
        return self._vlad(patches)

    def _vlad(self, patches: torch.Tensor) -> torch.Tensor:
        if not self.vocab_fitted:
            raise RuntimeError("AnyLoc mode: call fit_vocabulary(images) first")
        f = F.normalize(patches.float(), dim=-1)  # (B, n, C)
        c = self.vocab.float()  # (k, C)
        assign = (f @ c.T).argmax(-1)  # (B, n)
        onehot = F.one_hot(assign, c.shape[0]).float()  # (B, n, k)
        resid = torch.einsum("bnk,bnc->bkc", onehot, f) - onehot.sum(1).unsqueeze(-1) * c
        resid = F.normalize(resid, dim=-1)  # intra-normalisation
        return F.normalize(resid.flatten(1), dim=-1)

    # -- images in, vectors out

    def preprocess(self, images_bgr: Sequence[np.ndarray]) -> torch.Tensor:
        h, w = self.image_size
        batch = np.empty((len(images_bgr), h, w, 3), np.float32)
        for i, img in enumerate(images_bgr):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (h, w):
                interp = cv2.INTER_AREA if rgb.shape[0] > h else cv2.INTER_LINEAR
                rgb = cv2.resize(rgb, (w, h), interpolation=interp)
            batch[i] = rgb
        batch = (batch / 255.0 - MEAN) / STD
        return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def describe(self, images_bgr: Sequence[np.ndarray] | np.ndarray,
                 batch_size: int = 64) -> np.ndarray:
        """BGR image(s) -> L2-normalised descriptors: (N, D), or (D,) for a single image."""
        single = isinstance(images_bgr, np.ndarray) and images_bgr.ndim == 3
        images = [images_bgr] if single else list(images_bgr)
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        out = []
        for s in range(0, len(images), batch_size):
            x = self.preprocess(images[s : s + batch_size]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                out.append(self(x).float().cpu().numpy())
        self.train(was_training)
        vecs = np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)
        return vecs[0] if single else vecs

    @torch.no_grad()
    def fit_vocabulary(self, images_bgr: Sequence[np.ndarray], max_tokens: int = 200_000,
                       batch_size: int = 32, seed: int = 0) -> None:
        """AnyLoc: k-means on L2-normalised patch tokens of ``images_bgr``."""
        from sklearn.cluster import KMeans

        assert self.mode == "anyloc"
        self.eval()
        device = next(self.parameters()).device
        feats = []
        for s in range(0, len(images_bgr), batch_size):
            x = self.preprocess(images_bgr[s : s + batch_size]).to(device)
            patches, _ = self.tokens(x)
            feats.append(F.normalize(patches.float(), dim=-1).reshape(-1, self.embed_dim).cpu())
        feats = torch.cat(feats).numpy()
        rng = np.random.default_rng(seed)
        if len(feats) > max_tokens:
            feats = feats[rng.choice(len(feats), max_tokens, replace=False)]
        k = self.vocab.shape[0]
        km = KMeans(n_clusters=k, n_init=1, max_iter=100, random_state=seed).fit(feats)
        centers = torch.from_numpy(km.cluster_centers_).float()
        self.vocab.copy_(F.normalize(centers, dim=-1).to(self.vocab.device))
        self.vocab_fitted = True

    # -- checkpoints

    def save(self, path: str | Path, **extra) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"config": self.config, "state_dict": self.state_dict(), **extra}
        if self.mode == "anyloc":
            state["vocab_fitted"] = self.vocab_fitted
        torch.save(state, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device | None = None) -> DinoPlace:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(pretrained=False, **ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        if model.mode == "anyloc":
            model.vocab_fitted = ckpt.get("vocab_fitted", True)
        return model.to(pick_device(device)).eval()


def load(checkpoint: str | Path, device: str | torch.device | None = None) -> DinoPlace:
    """``DinoPlace.load``: the whole model from a checkpoint, on cuda/mps/cpu."""
    return DinoPlace.load(checkpoint, device)
