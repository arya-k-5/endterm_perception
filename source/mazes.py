"""
Local mazes for development: the exploration data an agent gets, and, kept apart, the truth.

    data/<name>/    what a challenge hands out: traj_<i>/<k>.jpg, data_info.json, target.jpg
    truth/<name>/   the same recording with each drive's true poses (traj_<i>/poses.json)

<name> is ``local-<seed>`` for the default 31 x 31 maze and ``local-<seed>-<size>`` otherwise.
Each maze is recorded once, with the truth, and the agent's copy is that recording minus the
poses: agents only ever read data/, evaluation code may read truth/.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_EVERY = 5


def name(seed: int, size: int = 31) -> str:
    return f"local-{seed}" if size == 31 else f"local-{seed}-{size}"


def simulator(textures, seed: int, size: int = 31, motion_seed: int | None = None):
    import vis_nav_sim as sim

    return sim.Simulator(
        textures,
        seed,
        motion_noise=sim.DEFAULT_NOISE,
        motion_seed=seed if motion_seed is None else motion_seed,
        rows=size,
        cols=size,
    )


def record(textures, seed: int, size: int = 31, root: Path = ROOT) -> tuple[Path, Path]:
    """``(data_dir, truth_dir)`` for a maze, recording it the first time (three drives, a
    frame every 5 ticks, as a challenge has)."""
    data, truth = root / "data" / name(seed, size), root / "truth" / name(seed, size)
    if not (truth / "target.jpg").exists():
        world = simulator(textures, seed, size)
        world.record(truth, routes=3, seed=seed, capture_every=CAPTURE_EVERY, student_files=False)
    if not (data / "target.jpg").exists():
        if data.exists():
            shutil.rmtree(data)
        shutil.copytree(truth, data, ignore=shutil.ignore_patterns("poses.json"))
    return data, truth


@dataclass
class Truth:
    """True poses of the exploration frames, ``{(traj_dir_name, image_name): (x, y, yaw)}``,
    in world coordinates (metres, radians)."""

    poses: dict[tuple[str, str], tuple[float, float, float]]

    @classmethod
    def load(cls, truth_dir: Path) -> Truth:
        poses = {}
        for traj in sorted(truth_dir.glob("traj_*")):
            records = json.loads((traj / "data_info.json").read_text())
            pose_list = json.loads((traj / "poses.json").read_text())
            for record_, pose in zip(records, pose_list, strict=True):
                poses[(traj.name, record_["image"])] = tuple(pose)
        return cls(poses)

    def of(self, image_path: Path) -> np.ndarray:
        return np.array(self.poses[(image_path.parent.name, image_path.name)])
