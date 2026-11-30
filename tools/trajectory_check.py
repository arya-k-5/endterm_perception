"""
Drive trajectories against the truth: drift of chained odometry, with and without the
lattice snap.

    uv run tools/trajectory_check.py --maze local-7

Reads the truth (evaluation only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

import mazes  # noqa: E402
from sptm.trajectory import track_drive, wrap  # noqa: E402


def truth_in_map(maze: str):
    """Each drive's true poses in the map frame (origin spawn, x along its heading)."""
    import vis_nav_sim as sim

    parts = maze.split("-")
    seed, size = int(parts[1]), int(parts[2]) if len(parts) > 2 else 31
    sx, sy, syaw = mazes.simulator(sim.Textures.find(), seed, size).spawn
    c, s = np.cos(-syaw), np.sin(-syaw)
    out = {}
    for traj in sorted((ROOT / "truth" / maze).glob("traj_*")):
        p = np.array(json.loads((traj / "poses.json").read_text()))
        dx, dy = p[:, 0] - sx, p[:, 1] - sy
        out[traj.name] = np.stack([c * dx - s * dy, s * dx + c * dy, wrap(p[:, 2] - syaw)], 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", default="local-7")
    p.add_argument("--limit", type=int, default=100000, help="frames per drive")
    args = p.parse_args()
    truth = truth_in_map(args.maze)
    for traj in sorted((ROOT / "data" / args.maze).glob("traj_*")):
        recs = json.loads((traj / "data_info.json").read_text())[: args.limit]
        images = [cv2.imread(str(traj / r["image"])) for r in recs]
        labels = [r["action"][0] for r in recs]
        tp = truth[traj.name][: len(recs)]
        for snap in (False, True):
            t0 = time.time()
            tr = track_drive(images, labels, snap=snap)
            e = np.hypot(*(tr.poses[:, :2] - tp[:, :2]).T)
            eth = np.degrees(np.abs(wrap(tr.poses[:, 2] - tp[:, 2])))
            print(
                f"{traj.name} ({len(recs)} frames) snap={'on ' if snap else 'off'}: position err median {np.median(e):.3f} m, "
                f"max {e.max():.3f} m, final {e[-1]:.3f} m; heading err median {np.median(eth):.1f}, max {eth.max():.1f} deg; "
                f"fallbacks bearing {tr.source.count('bearing')} label {tr.source.count('label')}; {time.time() - t0:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
