"""
Frame-to-frame motion against the truth: how often the odometry answers, and how wrong it is.

    uv run tools/odometry_check.py --maze local-7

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

from sptm.odometry import Odometry  # noqa: E402


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def true_motion(pa, pb):
    c, s = np.cos(pa[2]), np.sin(pa[2])
    d = np.array(pb[:2]) - np.array(pa[:2])
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], wrap(pb[2] - pa[2])])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maze", default="local-7")
    p.add_argument("--step", type=int, default=1, help="frame gap")
    p.add_argument("--limit", type=int, default=100000)
    args = p.parse_args()
    odo = Odometry()
    truth = ROOT / "truth" / args.maze
    errs, misses, n = [], 0, 0
    t0 = time.time()
    for traj in sorted(truth.glob("traj_*")):
        poses = json.loads((traj / "poses.json").read_text())
        recs = json.loads((traj / "data_info.json").read_text())
        prev = None
        for k in range(0, min(len(recs), args.limit), args.step):
            f = odo.features(
                cv2.imread(str(ROOT / "data" / args.maze / traj.name / recs[k]["image"]))
            )
            if prev is not None:
                n += 1
                m = odo.step(prev[1], f, recs[k]["action"][0])
                t = true_motion(poses[prev[0]], poses[k])
                if m is None:
                    misses += 1
                else:
                    errs.append(
                        (
                            np.hypot(m.dx - t[0], m.dy - t[1]),
                            abs(wrap(m.dth - t[2])),
                            np.hypot(t[0], t[1]),
                            m.inliers,
                            wrap(m.dth - t[2]),
                        )
                    )
            prev = (k, f)
    e = np.array(errs)
    print(
        f"{args.maze}: {n} pairs, no answer {misses} ({misses / n:.1%}), {time.time() - t0:.0f} s"
    )
    print(
        f"  translation error: median {np.median(e[:, 0]) * 100:.2f} cm, p90 {np.percentile(e[:, 0], 90) * 100:.2f} cm, p99 {np.percentile(e[:, 0], 99) * 100:.1f} cm (true step median {np.median(e[:, 2]) * 100:.1f} cm)"
    )
    print(
        f"  rotation error:    median {np.degrees(np.median(e[:, 1])):.2f} deg, p90 {np.degrees(np.percentile(e[:, 1], 90)):.2f} deg, p99 {np.degrees(np.percentile(e[:, 1], 99)):.1f} deg"
    )
    print(
        f"  signed rotation error mean {np.degrees(e[:, 4].mean()):+.3f} deg/step (bias); summed |rotation error| {np.degrees(e[:, 1].sum()):.0f} deg"
    )
    print(f"  inliers median {np.median(e[:, 3]):.0f}")


if __name__ == "__main__":
    main()
