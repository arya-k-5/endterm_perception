"""
DINOv2 + SALAD place recognition on a local maze: for each of the four goal photos, the most
similar exploration frames, and how far from the true goal they were taken.

    uv run tools/dino_retrieval.py --maze local-7
    uv run tools/dino_retrieval.py --maze local-27 --every 2 --top 5

Uses models/place_salad_best.pt (no download). Positions come from the maze's SfM map (built
by the agent; cached), compared with the truth (evaluation only).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

from goal_check import true_goal  # noqa: E402
from place.place_model import DinoPlace  # noqa: E402
from sptm import goal  # noqa: E402
from sptm.features import cache_name  # noqa: E402
from sptm.mapping import build_map  # noqa: E402
from sptm.trajectory import wrap  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", default="local-7")
    p.add_argument("--checkpoint", default=str(ROOT / "models" / "place_salad_best.pt"))
    p.add_argument("--every", type=int, default=2, help="describe every n-th exploration frame")
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()
    m = build_map(ROOT / "data" / args.maze, ROOT / "cache" / args.maze / cache_name())
    model = DinoPlace.load(args.checkpoint)
    nodes = [(d, k) for d, pp in enumerate(m.poses) for k in range(0, len(pp), args.every)]
    poses = np.array([m.poses[d][k] for d, k in nodes])
    t0 = time.time()
    db = []
    for i in range(0, len(nodes), 64):
        db.append(model.describe([m.drives[d].image(k) for d, k in nodes[i : i + 64]]))
    db = np.concatenate(db)
    t1 = time.time()
    views = goal.load_views(ROOT / "data" / args.maze)
    q = model.describe(views)
    tg = true_goal(args.maze)
    print(
        f"{args.maze}: {len(nodes)} map frames described in {t1 - t0:.0f} s; true goal "
        f"({tg[0]:+.2f}, {tg[1]:+.2f}) m"
    )
    for i in range(4):
        sim = db @ q[i]
        best = np.argsort(-sim)[: args.top]
        view_heading = tg[2] + i * np.pi / 2
        rows = []
        for j in best:
            dist = float(np.hypot(*(poses[j, :2] - tg[:2])))
            dh = float(np.degrees(abs(wrap(poses[j, 2] - view_heading))))
            rows.append(f"{dist:.2f} m/{dh:.0f} deg ({sim[j]:.2f})")
        print(f"  goal view {i}: top {args.top} frames are " + ", ".join(rows))


if __name__ == "__main__":
    main()
