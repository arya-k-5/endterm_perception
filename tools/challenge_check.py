"""
Self-consistency of everything the agent builds before a session, for a maze without truth
(e.g. a downloaded challenge). Offline: reads data/<name>/ and cache/<name>/sfm/ only.

    uv run tools/challenge_check.py --maze <data dir name>

Reports, per stage, numbers that are good on the local mazes (where the truth confirmed them):
- map: closures and how well the solved poses agree with them; how far the graph moved the
  drive tracks (large moves mean a track went wrong somewhere);
- wall map: edges with conflicting votes;
- goal: the scan's fit to the walls at the chosen pose, the appearance margin over the runner-up;
- plan: ticks, narrow gaps.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from sptm import closures as C  # noqa: E402
from sptm import goal, planner, wallmap  # noqa: E402
from sptm.features import cache_name  # noqa: E402
from sptm.mapping import build_map  # noqa: E402
from sptm.trajectory import wrap  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", required=True)
    p.add_argument("--label", default=None, help="name to print instead of the maze id")
    args = p.parse_args()
    name = args.label or args.maze
    cache = ROOT / "cache" / args.maze / cache_name()
    t0 = time.time()
    m = build_map(ROOT / "data" / args.maze, cache)
    frames = sum(len(t.poses) for t in m.tracks)
    # closures vs the solved poses
    res, used = [], 0
    for cl, w, ok in zip(m.closures, m.graph.closure_weight, m.graph.used, strict=True):
        pa, pb = m.poses[cl.a[0]][cl.a[1]], m.poses[cl.b[0]][cl.b[1]]
        res.append(np.hypot(*(C.relative(pa, pb)[:2] - cl.rel[:2])))
        used += int(ok and w > 0.5)
    res = np.array(res)
    moved = np.concatenate(
        [np.hypot(*(t.poses[:, :2] - pp[:, :2]).T) for t, pp in zip(m.tracks, m.poses, strict=True)]
    )
    turned = np.concatenate(
        [
            np.degrees(np.abs(wrap(t.poses[:, 2] - pp[:, 2])))
            for t, pp in zip(m.tracks, m.poses, strict=True)
        ]
    )
    span = np.ptp(np.concatenate([pp[:, :2] for pp in m.poses]), axis=0)
    print(
        f"{name}: {len(m.drives)} drives, {frames} frames, map spans {span[0]:.1f} x {span[1]:.1f} m"
    )
    print(
        f"  map: {len(m.closures)} closures, {used} trusted ({used / max(1, len(m.closures)):.0%}); "
        f"residual median {np.median(res) * 100:.1f} cm, >10 cm {np.mean(res > 0.1):.1%}; "
        f"graph moved tracks median {np.median(moved) * 100:.1f} cm, >0.3 m {np.mean(moved > 0.3):.1%}, "
        f"turned >20 deg {np.mean(turned > 20):.1%}"
    )
    wm = wallmap.build(m.poses, [wallmap.floor_rows_cached(d, cache) for d in m.drives])
    conflict = 0
    seen = 0
    for w_, o_ in ((wm.ex_wall, wm.ex_open), (wm.ey_wall, wm.ey_open)):
        tot = w_ + o_
        s = tot > 20
        seen += int(s.sum())
        conflict += int((s & (np.minimum(w_, o_) > 0.25 * tot)).sum())
    ex, ey = wm.states()
    print(
        f"  wall map: {seen} edges seen, {conflict} with conflicting votes (minority > 25%); "
        f"{int((ex == 1).sum() + (ey == 1).sum())} open, {int((ex == -1).sum() + (ey == -1).sum())} blocked"
    )
    views = goal.load_views(ROOT / "data" / args.maze)
    est = goal.localise(
        views,
        wm,
        np.concatenate(m.poses),
        [(d, k) for d, pp in enumerate(m.poses) for k in range(len(pp))],
        lambda d, k: m.drives[d].image(k),
    )
    if est.pose is None:
        print("  goal: NOT FOUND")
        return
    best = max(
        (c for c in est.candidates if np.allclose(c.pose, est.pose)), key=lambda c: c.geometric
    )
    scan = goal.goal_scan(views)
    print(
        f"  goal: at ({est.pose[0]:+.2f}, {est.pose[1]:+.2f}) m, {np.degrees(est.pose[2]):+.0f} deg; "
        f"scan on walls {best.geometric:.2f}, beam {best.beam:.2f}, appearance {best.appearance:.0f} "
        f"(margin {est.margin:.2f}), {len(scan.lines)} scan lines"
    )
    pl = planner.plan(wm, np.zeros(3), est.pose)
    if pl is None:
        print("  plan: NO ROUTE")
    else:
        print(f"  plan: {pl.ticks:.0f} ticks, {len(pl.cells)} cells, {pl.narrow} narrow gaps")
    print(f"  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
