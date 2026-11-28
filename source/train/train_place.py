"""
Fine-tune DinoPlace (DINOv2 + SALAD) on simulator frames with a multi-similarity loss.

    uv run source/train/train_place.py --data data/place --steps 6000          # HPC, 1 GPU
    uv run source/train/train_place.py --data data/place_tiny --steps 5 \\
        --places 8 --per-place 3 --no-pretrained --eval-every 5                 # smoke test

Batches are ``--places`` anchor frames, each with ``--per-place - 1`` positives (same maze,
within 0.2 m and 30 degrees). Labels between every pair in the batch come from the true
poses (``place_data.pair_masks``): positive as above, negative if another maze or farther
than 1.0 m, otherwise ignored. Half the anchors come from a hard-negative pool, refreshed
every ``--mine-every`` steps: frames whose nearest descriptor is a true negative (similar
look, wrong place: the repeating wall textures), so both sides of the confusion land in the
same batch. The loss is multi-similarity (Wang et al. 2019) with its own pair miner.

Seeds: the last ``--val-seeds`` mazes found under ``--data`` (or an explicit list) are held
out for Recall@1/5 (database: driven frames, queries: rendered and goal views). Checkpoints:
``models/place_<name>_last.pt`` and ``_best.pt`` (by validation R@1), plus a CSV log.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from place_data import PlaceIndex, evaluate, pair_masks, yaw_diff  # noqa: E402
from place_model import MEAN, STD, DinoPlace, pick_device  # noqa: E402

# -- loss --------------------------------------------------------------------------------


def multi_similarity_loss(emb: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor,
                          alpha: float = 2.0, beta: float = 50.0, base: float = 0.5,
                          eps: float = 0.1) -> tuple[torch.Tensor, dict]:
    """MS loss with MS mining on unit embeddings (B, D) and boolean pair masks (B, B)."""
    sim = emb.float() @ emb.float().T
    inf = torch.tensor(float("inf"), device=sim.device)
    min_pos = torch.where(pos, sim, inf).min(1).values
    max_neg = torch.where(neg, sim, -inf).max(1).values
    hard_neg = neg & (sim + eps > min_pos[:, None])
    hard_pos = pos & (sim - eps < max_neg[:, None])
    rows = hard_pos.any(1) & hard_neg.any(1)
    if not rows.any():
        return sim.sum() * 0.0, {"active": 0.0}
    zero = torch.zeros(sim.shape[0], 1, device=sim.device)
    pos_term = torch.logsumexp(
        torch.cat([zero, torch.where(hard_pos, -alpha * (sim - base), -inf)], 1), 1) / alpha
    neg_term = torch.logsumexp(
        torch.cat([zero, torch.where(hard_neg, beta * (sim - base), -inf)], 1), 1) / beta
    loss = (pos_term + neg_term)[rows].mean()
    with torch.no_grad():
        stats = {"active": rows.float().mean().item(),
                 "pos_sim": sim[pos].mean().item() if pos.any() else float("nan"),
                 "neg_sim": sim[neg].mean().item()}
    return loss, stats


# -- sampling ----------------------------------------------------------------------------


class PlaceSampler:
    """Builds batches of anchors + positives, half of the anchors from the mined pool."""

    def __init__(self, index: PlaceIndex, args: argparse.Namespace, rng: np.random.Generator):
        self.index, self.args, self.rng = index, args, rng
        self.by_seed = {s: np.flatnonzero(index.seed == s) for s in index.seeds}
        self.hard_pairs: np.ndarray = np.zeros((0, 2), int)  # (anchor, hard negative)

    def positives(self, i: int) -> np.ndarray:
        idx = self.by_seed[int(self.index.seed[i])]
        d = np.linalg.norm(self.index.xy[idx] - self.index.xy[i], axis=1)
        dy = yaw_diff(self.index.yaw[idx], self.index.yaw[i])
        ok = (d < self.args.pos_dist) & (dy < math.radians(self.args.pos_yaw)) & (idx != i)
        return idx[ok]

    def place(self, i: int) -> list[int] | None:
        pos = self.positives(i)
        if len(pos) == 0:
            return None
        k = self.args.per_place - 1
        return [i, *self.rng.choice(pos, k, replace=len(pos) < k).tolist()]

    def batch(self) -> list[int]:
        a = self.args
        out: list[int] = []
        anchors: list[int] = []
        if len(self.hard_pairs):
            picks = self.rng.integers(len(self.hard_pairs), size=a.places // 4)
            for pair in self.hard_pairs[picks]:  # both sides of each confusion
                anchors.extend(pair.tolist())
        tries = 0
        while len(out) < a.places * a.per_place and tries < a.places * 20:
            tries += 1
            i = anchors.pop() if anchors else int(self.rng.integers(len(self.index)))
            group = self.place(i)
            if group:
                out.extend(group)
        return out

    @torch.no_grad()
    def mine(self, model: DinoPlace, loader_fn) -> None:
        """Describe a random pool; keep pairs whose nearest neighbour is a true negative."""
        a = self.args
        pool = self.rng.choice(len(self.index), min(a.mine_pool, len(self.index)), replace=False)
        desc = []
        model.eval()
        for s in range(0, len(pool), a.eval_batch):
            x = loader_fn(pool[s : s + a.eval_batch], augment=False)
            desc.append(model(x).float())
        model.train()
        desc = torch.cat(desc)
        sim = (desc @ desc.T).cpu().numpy()
        _, neg = pair_masks(self.index.seed[pool], self.index.xy[pool], self.index.yaw[pool],
                            a.pos_dist, a.pos_yaw, a.neg_dist, a.neg_yaw)
        sim = np.where(neg, sim, -np.inf)
        nn_idx = sim.argmax(1)
        nn_sim = sim[np.arange(len(pool)), nn_idx]
        keep = np.argsort(-nn_sim)[: max(1, len(pool) // 4)]  # the most confusable quarter
        self.hard_pairs = np.stack([pool[keep], pool[nn_idx[keep]]], 1)
        print(f"  mined {len(keep)} hard pairs, mean sim {nn_sim[keep].mean():.3f}", flush=True)


# -- images ------------------------------------------------------------------------------


class Loader:
    """Reads, resizes, augments and normalises frames into a device tensor."""

    def __init__(self, index: PlaceIndex, image_size, device, rng, workers: int = 8):
        from concurrent.futures import ThreadPoolExecutor

        self.index, self.h, self.w, self.device, self.rng = index, *image_size, device, rng
        self.pool = ThreadPoolExecutor(max(1, workers))

    def _one(self, i: int, augment: bool, seed: int) -> np.ndarray:
        img = cv2.cvtColor(self.index.image(i), cv2.COLOR_BGR2RGB)
        if augment:
            r = np.random.default_rng(seed)
            hh, ww = img.shape[:2]
            s = r.uniform(0.85, 1.0)  # mild random crop, aspect kept
            ch, cw = int(hh * s), int(ww * s)
            y0, x0 = r.integers(0, hh - ch + 1), r.integers(0, ww - cw + 1)
            img = img[y0 : y0 + ch, x0 : x0 + cw]
        img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32)
        if augment:
            img = img * r.uniform(0.75, 1.25) + r.uniform(-20, 20)  # contrast, brightness
            img = img * r.uniform(0.92, 1.08, size=3)  # colour balance
            img = np.clip(img, 0, 255)
        return ((img / 255.0 - MEAN) / STD).astype(np.float32)

    def __call__(self, idx, augment: bool = True) -> torch.Tensor:
        seeds = self.rng.integers(0, 2**31, size=len(idx))
        arr = np.stack(list(self.pool.map(lambda t: self._one(int(t[0]), augment, int(t[1])),
                                          zip(idx, seeds, strict=True))))
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(self.device,
                                                                         non_blocking=True)


# -- main --------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="fine-tune DinoPlace with multi-similarity loss")
    p.add_argument("--data", type=Path, default=Path("data/place"))
    p.add_argument("--val-seeds", default="10",
                   help="a count (the last N seeds found) or a list like 290-299")
    p.add_argument("--out", type=Path, default=Path("models"))
    p.add_argument("--name", default="salad")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--places", type=int, default=48, help="anchors per batch")
    p.add_argument("--per-place", type=int, default=4, help="images per anchor (1 + positives)")
    p.add_argument("--lr", type=float, default=2e-4, help="SALAD head learning rate")
    p.add_argument("--backbone-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--train-blocks", type=int, default=4, help="last ViT blocks to fine-tune")
    p.add_argument("--image-size", type=int, nargs=2, default=(224, 308), metavar=("H", "W"))
    p.add_argument("--num-clusters", type=int, default=64)
    p.add_argument("--cluster-dim", type=int, default=128)
    p.add_argument("--token-dim", type=int, default=256)
    p.add_argument("--pos-dist", type=float, default=0.2)
    p.add_argument("--pos-yaw", type=float, default=30.0, help="degrees")
    p.add_argument("--neg-dist", type=float, default=1.0)
    p.add_argument("--neg-yaw", type=float, default=None,
                   help="also count same-spot views facing > this many degrees away as negatives")
    p.add_argument("--mine-every", type=int, default=500)
    p.add_argument("--mine-pool", type=int, default=4000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-max-db", type=int, default=1500)
    p.add_argument("--eval-max-queries", type=int, default=300)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-pretrained", action="store_true",
                   help="random backbone (smoke tests without downloading weights)")
    p.add_argument("--weights", default=None, help="local DINOv2 weights file for timm")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    full = PlaceIndex.load(args.data)
    seeds = full.seeds
    if args.val_seeds.isdigit() and "-" not in args.val_seeds and "," not in args.val_seeds:
        n_val = min(int(args.val_seeds), max(len(seeds) - 1, 0))
        val_seeds = seeds[len(seeds) - n_val :] if n_val else []
    else:
        from make_dataset import parse_seeds

        val_seeds = parse_seeds(args.val_seeds)
    train_idx = full.subset(~np.isin(full.seed, val_seeds))
    val_idx = full.subset(np.isin(full.seed, val_seeds)) if val_seeds else None
    print(f"device {device}; train {len(train_idx)} frames / {len(train_idx.seeds)} seeds; "
          f"val seeds {val_seeds}", flush=True)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = DinoPlace(pretrained=False, **ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        start_step = ckpt.get("step", 0)
    else:
        model = DinoPlace("salad", pretrained=not args.no_pretrained, weights=args.weights,
                          train_blocks=args.train_blocks, image_size=args.image_size,
                          num_clusters=args.num_clusters, cluster_dim=args.cluster_dim,
                          token_dim=args.token_dim)
        ckpt, start_step = None, 0
    model.to(device).train()
    opt = torch.optim.AdamW(model.param_groups(args.lr, args.backbone_lr),
                            weight_decay=args.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]  # before a resumed state overwrites them
    if ckpt and "optimizer" in ckpt:
        opt.load_state_dict(ckpt["optimizer"])
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    sampler = PlaceSampler(train_idx, args, rng)
    loader = Loader(train_idx, model.image_size, device, rng, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / f"place_{args.name}_log.csv"
    log = log_path.open("a", newline="")
    writer = csv.writer(log)
    if log_path.stat().st_size == 0:
        writer.writerow(["step", "loss", "active", "pos_sim", "neg_sim", "lr", "R@1", "R@5",
                         "secs"])
    best = ckpt.get("best_r1", -1.0) if ckpt else -1.0

    def validate() -> dict:
        if val_idx is None:
            return {}
        res = evaluate(val_idx, lambda ims: model.describe(ims, args.eval_batch),
                       max_db=args.eval_max_db, max_queries=args.eval_max_queries,
                       pos_dist=args.pos_dist, pos_yaw_deg=args.pos_yaw)
        model.train()
        return res

    def checkpoint(step: int, tag: str, r1: float) -> None:
        # only _last carries the optimizer (for --resume); _best is the deployable model
        extra = {"optimizer": opt.state_dict()} if tag == "last" else {}
        model.save(args.out / f"place_{args.name}_{tag}.pt", step=step, best_r1=best,
                   **extra, val_seeds=val_seeds, args=vars(args) | {
                       "data": str(args.data), "out": str(args.out),
                       "resume": str(args.resume) if args.resume else None},
                   r1=r1)

    t0 = time.time()
    for step in range(start_step + 1, args.steps + 1):
        if args.mine_every and (step == start_step + 1 or step % args.mine_every == 0):
            sampler.mine(model, loader)
        frac = min(1.0, step / max(1, args.warmup))
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for g, lr in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = lr * frac * cos
        idx = sampler.batch()
        x = loader(idx, augment=True)
        pos, neg = pair_masks(train_idx.seed[idx], train_idx.xy[idx], train_idx.yaw[idx],
                              args.pos_dist, args.pos_yaw, args.neg_dist, args.neg_yaw)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            emb = model(x)
        loss, stats = multi_similarity_loss(emb, torch.from_numpy(pos).to(device),
                                            torch.from_numpy(neg).to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], 1.0)
        opt.step()

        res = {}
        if step % args.eval_every == 0 or step == args.steps:
            res = validate()
            r1 = res.get("R@1", float("nan"))
            if r1 == r1 and r1 > best:
                best = r1
                checkpoint(step, "best", r1)
            checkpoint(step, "last", r1)
        if step % 10 == 0 or res or step == start_step + 1:
            print(f"step {step:6d} loss {loss.item():.4f} active {stats.get('active', 0):.2f} "
                  f"pos {stats.get('pos_sim', float('nan')):.3f} "
                  f"neg {stats.get('neg_sim', float('nan')):.3f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s"
                  + (f" | val R@1 {res['R@1']:.3f} R@5 {res['R@5']:.3f} "
                     f"({res['queries']} queries)" if res else ""), flush=True)
            writer.writerow([step, f"{loss.item():.5f}", f"{stats.get('active', 0):.3f}",
                             f"{stats.get('pos_sim', float('nan')):.4f}",
                             f"{stats.get('neg_sim', float('nan')):.4f}",
                             f"{opt.param_groups[0]['lr']:.3e}", res.get("R@1", ""),
                             res.get("R@5", ""), f"{time.time() - t0:.1f}"])
            log.flush()
    log.close()
    print(f"done; best val R@1 {best:.3f}; checkpoints in {args.out}/place_{args.name}_*.pt")


if __name__ == "__main__":
    main()
