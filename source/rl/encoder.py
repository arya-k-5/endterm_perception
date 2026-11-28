"""
The frozen image encoder of the target-driven policy (Zhu et al., ICRA 2017): an ImageNet
ResNet-50 with its classifier removed, so each 320x240 BGR frame becomes the 2048-D output of
the global average pool. The paper froze the same network; nothing here is trained.

    enc = ResNet50Encoder("mps")
    feats = enc.encode(frames)        # (N, 240, 320, 3) uint8 BGR -> (N, 2048) float32 tensor

`PixelEncoder` has the same interface without a network (a downscaled grey image): fast, for
tests and for debugging the training loop without the 98 MB weight download.

Weights come from torchvision's cache (~/.cache/torch, or $TORCH_HOME); on a cluster without
internet, fetch them once on the login node (see scripts/hpc/README.md).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _batch(frames: np.ndarray | list[np.ndarray]) -> np.ndarray:
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        frames = frames[None]
    return np.ascontiguousarray(np.stack(list(frames)) if isinstance(frames, list) else frames)


class ResNet50Encoder:
    """ImageNet ResNet-50 up to the average pool, frozen, in fp16 on a GPU (fp32 on CPU)."""

    name = "resnet50"
    feature_dim = 2048

    def __init__(
        self, device: str | torch.device = "auto", *, pretrained: bool = True, size: int = 224
    ) -> None:
        from torchvision.models import ResNet50_Weights, resnet50

        self.device = pick_device(device) if isinstance(device, str) else device
        # IMAGENET1K_V1 is the original torchvision/Caffe-era training, closest to the paper's.
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = torch.nn.Identity()
        self.half = self.device.type in ("cuda", "mps")
        model = model.eval().to(self.device, memory_format=torch.channels_last)
        if self.half:
            model = model.half()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.size = size
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, frames: np.ndarray | list[np.ndarray], batch: int = 64) -> torch.Tensor:
        """BGR uint8 frames, (N, H, W, 3) or a list -> (N, 2048) float32 on `self.device`."""
        frames = _batch(frames)
        out = []
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i : i + batch]).to(self.device)
            x = x.flip(-1).permute(0, 3, 1, 2).float().div_(255.0)  # BGR -> RGB, NCHW
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
            x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
            if self.half:
                x = x.half()
            out.append(self.model(x).float())
        return torch.cat(out)


class PixelEncoder:
    """A stand-in with the encoder's interface: the frame in grey at 32x24, as a 768-D vector."""

    name = "pixels"
    feature_dim = 768

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = pick_device(device) if isinstance(device, str) else device

    @torch.no_grad()
    def encode(self, frames: np.ndarray | list[np.ndarray], batch: int = 64) -> torch.Tensor:
        x = torch.from_numpy(_batch(frames)).float().mean(-1, keepdim=True).permute(0, 3, 1, 2)
        x = F.adaptive_avg_pool2d(x / 255.0, (24, 32)).flatten(1)
        return x.to(self.device)


def make_encoder(name: str, device: str | torch.device = "auto"):
    if name == "resnet50":
        return ResNet50Encoder(device)
    if name == "resnet50-random":  # same compute, no download: smoke tests only
        return ResNet50Encoder(device, pretrained=False)
    if name == "pixels":
        return PixelEncoder(device)
    raise ValueError(f"unknown encoder {name!r}: resnet50, resnet50-random or pixels")
