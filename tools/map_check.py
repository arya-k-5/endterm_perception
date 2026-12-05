"""
The SfM map against the truth: every frame's position before and after closures and the pose
graph, per drive.

    uv run tools/map_check.py --maze local-7

Reads the truth (evaluation only).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

from sptm import closures as C  # noqa: E402
from sptm.features import cache_name  # noqa: E402
from sptm.mapping import build_map  # noqa: E402
from sptm.trajectory import wrap  # noqa: E402
from trajectory_check import truth_in_map  # noqa: E402


def errors(poses, truth):
    e = np.hypot(*(poses[:, :2] - truth[:, :2]).T)
    eth = np.degrees(np.abs(wrap(poses[:, 2] - truth[:, 2])))
    return e, eth


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", default="local-7")
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()
    t0 = time.time()
    m = build_map(ROOT / "data" / args.maze, ROOT / "cache" / args.maze / cache_name(), rounds=args.rounds)
    build = time.time() - t0
    truth = truth_in_map(args.maze)
    tp = [truth[d.name] for d in m.drives]
    # closures against the truth
    cerr = []
    for cl, w, used in zip(m.closures, m.graph.closure_weight, m.graph.used, strict=True):
        true = C.relative(tp[cl.a[0]][cl.a[1]], tp[cl.b[0]][cl.b[1]])
        cerr.append((np.hypot(*(cl.rel[:2] - true[:2])), w, used))
    ce = np.array(cerr).reshape(-1, 3)
    bad = ce[:, 0] > 0.1
    print(
        f"{args.maze}: {len(m.closures)} closures, error median {np.median(ce[:, 0]) if len(ce) else 0:.3f} m, "
        f"{bad.sum()} off by > 10 cm (their mean weight {ce[bad, 1].mean() if bad.any() else 0:.2f}; "
        f"good ones {ce[~bad, 1].mean() if (~bad).any() else 0:.2f}); {int((ce[:, 2] == 0).sum())} failed the heading check"
    )
    allb, alla = [], []
    for d, drive in enumerate(m.drives):
        eb, ethb = errors(m.tracks[d].poses, tp[d])
        ea, eth = errors(m.poses[d], tp[d])
        allb.append(eb)
        alla.append(ea)
        print(
            f"  {drive.name} ({len(eb)} frames): track median {np.median(eb):.3f} max {eb.max():.3f} m"
            f"  ->  map median {np.median(ea):.3f} p95 {np.percentile(ea, 95):.3f} max {ea.max():.3f} m;"
            f" heading p95 {np.percentile(ethb, 95):.1f} -> {np.percentile(eth, 95):.1f} deg,"
            f" max {ethb.max():.1f} -> {eth.max():.1f}"
        )
    eb, ea = np.concatenate(allb), np.concatenate(alla)
    print(
        f"  all frames: track median {np.median(eb):.3f}, >0.2 m {np.mean(eb > 0.2):.1%}  ->  "
        f"map median {np.median(ea):.3f}, >0.1 m {np.mean(ea > 0.1):.1%}, >0.2 m {np.mean(ea > 0.2):.1%}; "
        f"built in {build:.0f} s"
    )


if __name__ == "__main__":
    main()
