"""
Recall@1/5 of place descriptors on held-out mazes.

    uv run source/train/benchmark_place.py --data data/place --checkpoint models/place_salad_best.pt

Methods (each skipped with a note if it cannot run):

    vlad       the baseline: vlad.VLADExtractor (RootSIFT + VLAD), codebook fitted per maze on
               that maze's database frames, as the baseline agent fits it on exploration data
    anyloc     zero training: DINOv2 ViT-S/14 patch tokens + VLAD, vocabulary by k-means on
               database frames of the evaluated mazes (or --anyloc-checkpoint)
    finetuned  DinoPlace checkpoints given with --checkpoint (several allowed)

Per maze the database is the driven frames (explore/random routes) and the queries are the
rendered and goal-style views; a query counts if some database frame is within --pos-dist
metres and --pos-yaw degrees. Seeds: --seeds, else the checkpoint's held-out ``val_seeds``,
else every seed under --data.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from place_data import DB_KINDS, QUERY_KINDS, PlaceIndex, evaluate  # noqa: E402


def subsample(index: PlaceIndex, max_db: int, max_queries: int, seed: int = 0) -> PlaceIndex:
    """The same database/query frames for every method."""
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(index), bool)
    for s in index.seeds:
        for kinds, cap in ((DB_KINDS, max_db), (QUERY_KINDS, max_queries)):
            idx = np.flatnonzero((index.seed == s) & np.isin(index.kind, kinds))
            if cap and len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            keep[idx] = True
    return index.subset(keep)


def merge(results: list[dict]) -> dict:
    total = sum(r["queries"] for r in results)
    out = {"queries": total}
    for key in ("R@1", "R@5"):
        out[key] = (sum(r[key] * r["queries"] for r in results if r["queries"]) / total
                    if total else float("nan"))
    return out


def bench_vlad(index: PlaceIndex, args) -> dict:
    from vlad import Frame, VLADExtractor

    results = []
    cache_root = Path(args.cache) if args.cache else Path(tempfile.mkdtemp(prefix="vlad_"))
    for s in index.seeds:
        sub = index.subset(index.seed == s)
        db = np.flatnonzero(np.isin(sub.kind, DB_KINDS))
        ext = VLADExtractor(n_clusters=args.vlad_k, cache_dir=cache_root / f"seed_{s}")
        ext.fit([Frame(sub.root / sub.paths[i], "FORWARD", 0) for i in db])
        results.append(evaluate(sub, lambda ims, e=ext: np.stack([e.extract(im) for im in ims]),
                                pos_dist=args.pos_dist, pos_yaw_deg=args.pos_yaw))
    return merge(results)


def bench_anyloc(index: PlaceIndex, args) -> dict:
    from place_model import DinoPlace, pick_device

    if args.anyloc_checkpoint:
        model = DinoPlace.load(args.anyloc_checkpoint, args.device)
    else:
        model = DinoPlace("anyloc", pretrained=not args.no_pretrained, weights=args.weights,
                          anyloc_layer=args.anyloc_layer, anyloc_k=args.anyloc_k)
        model.to(pick_device(args.device))
        rng = np.random.default_rng(0)
        db = np.flatnonzero(np.isin(index.kind, DB_KINDS))
        pick = rng.choice(db, min(args.anyloc_vocab_images, len(db)), replace=False)
        model.fit_vocabulary([index.image(i) for i in pick])
        if args.save_anyloc:
            model.save(args.save_anyloc)
    return evaluate(index, lambda ims: model.describe(ims, args.batch),
                    pos_dist=args.pos_dist, pos_yaw_deg=args.pos_yaw)


def bench_checkpoint(index: PlaceIndex, path: Path, args) -> dict:
    from place_model import DinoPlace

    model = DinoPlace.load(path, args.device)
    return evaluate(index, lambda ims: model.describe(ims, args.batch),
                    pos_dist=args.pos_dist, pos_yaw_deg=args.pos_yaw)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Recall@1/5 of place descriptors on held-out mazes")
    p.add_argument("--data", type=Path, default=Path("data/place"))
    p.add_argument("--seeds", default=None, help="e.g. 290-299; default: see module docstring")
    p.add_argument("--checkpoint", type=Path, nargs="*", default=[])
    p.add_argument("--methods", default="vlad,anyloc,finetuned")
    p.add_argument("--max-db", type=int, default=1500, help="database frames per maze")
    p.add_argument("--max-queries", type=int, default=400, help="query frames per maze")
    p.add_argument("--pos-dist", type=float, default=0.2)
    p.add_argument("--pos-yaw", type=float, default=30.0)
    p.add_argument("--vlad-k", type=int, default=128)
    p.add_argument("--cache", default=None, help="VLAD cache directory (default: a temp dir)")
    p.add_argument("--anyloc-k", type=int, default=32)
    p.add_argument("--anyloc-layer", type=int, default=-1)
    p.add_argument("--anyloc-vocab-images", type=int, default=1000)
    p.add_argument("--anyloc-checkpoint", type=Path, default=None)
    p.add_argument("--save-anyloc", type=Path, default=None,
                   help="save the fitted AnyLoc model, e.g. models/place_anyloc.pt")
    p.add_argument("--no-pretrained", action="store_true",
                   help="random DINOv2 for AnyLoc (pipeline test; numbers are meaningless)")
    p.add_argument("--weights", default=None, help="local DINOv2 weights file for timm")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    seeds = None
    if args.seeds:
        from make_dataset import parse_seeds

        seeds = parse_seeds(args.seeds)
    elif args.checkpoint:
        import torch

        ckpt = torch.load(args.checkpoint[0], map_location="cpu", weights_only=False)
        seeds = ckpt.get("val_seeds") or None
    index = subsample(PlaceIndex.load(args.data, seeds), args.max_db, args.max_queries)
    print(f"seeds {index.seeds}: {np.isin(index.kind, DB_KINDS).sum()} database frames, "
          f"{np.isin(index.kind, QUERY_KINDS).sum()} queries "
          f"(positive: < {args.pos_dist} m and < {args.pos_yaw} deg)", flush=True)

    methods = [m.strip() for m in args.methods.split(",")]
    rows: list[tuple[str, dict | str, float]] = []
    jobs = []
    if "vlad" in methods:
        jobs.append((f"RootSIFT+VLAD (k={args.vlad_k})", lambda: bench_vlad(index, args)))
    if "anyloc" in methods:
        label = "AnyLoc DINOv2-S" + (" [random init]" if args.no_pretrained else "")
        jobs.append((label, lambda: bench_anyloc(index, args)))
    if "finetuned" in methods:
        for ck in args.checkpoint:
            jobs.append((f"DinoPlace {ck.name}", lambda ck=ck: bench_checkpoint(index, ck, args)))
    for name, fn in jobs:
        t0 = time.time()
        try:
            res: dict | str = fn()
        except Exception as e:  # noqa: BLE001 -- report and keep benchmarking the others
            res = f"failed: {type(e).__name__}: {e}"
        rows.append((name, res, time.time() - t0))
        print(f"  {name}: {res}", flush=True)

    print()
    print(f"{'method':<44} {'R@1':>7} {'R@5':>7} {'queries':>8} {'secs':>7}")
    print("-" * 77)
    for name, res, secs in rows:
        if isinstance(res, str):
            print(f"{name:<44} {res}")
        else:
            print(f"{name:<44} {res['R@1']:>7.3f} {res['R@5']:>7.3f} {res['queries']:>8d} "
                  f"{secs:>7.1f}")


if __name__ == "__main__":
    main()
