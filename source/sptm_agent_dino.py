"""
Variant V3 of the SfM agent: SfM + SuperGlue + DINOv2/SALAD place recognition.

Built on the SfM agent (sptm_agent.py); DINO adds appearance where the SfM agent relies on
geometry alone (sptm/dino.py):
- loop closures: keyframes that *look* alike are proposed and verified, besides those whose
  tracked poses are near;
- goal: lattice cells near the keyframes the goal photos retrieve join the candidates, and DINO
  support breaks the photometric check's near-ties.

Point features default to SuperGlue (V3 = V2 + DINO); ``SPTM_FEATURES=sift`` gives SIFT + DINO
for the ablation. Maps are cached in cache/<maze>/sfm_superglue (or sfm), with DINO's own
closure file and keyframe descriptors beside the shared tracks.

    uv run source/sptm_agent_dino.py --local 7
    uv run source/evaluate.py --agent source/sptm_agent_dino.py --seeds 7,8,11 --jobs 2

Needs models/place_salad_best.pt (or SPTM_DINO_CKPT), timm, and SuperGlue (SUPERGLUE_DIR or
third_party/SuperGlue) unless SPTM_FEATURES=sift.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SPTM_FEATURES", "superglue")  # before anything builds an odometry
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from sptm import (  # noqa: E402
    dino,  # noqa: E402
    planner,
    wallmap,
)
from sptm import goal as goal_mod  # noqa: E402
from sptm.features import backend, cache_name  # noqa: E402
from sptm_agent import SfmAgent  # noqa: E402
from vis_nav_sdk import run  # noqa: E402


class DinoAgent(SfmAgent):
    PLACE = "dino"
    """Name of the place-recognition model in the report (subclasses swap the model)."""

    @staticmethod
    def load_place_model():
        return dino.load_model()

    def __init__(self, data_dir: Path, cache_dir: Path | None = None) -> None:
        # the SfM agent's construction, with DINO's map and goal (SfmAgent.__init__ is not
        # called: it would build the map without DINO first)
        t0 = time.time()
        self.data_dir = Path(data_dir)
        cache = (
            Path(cache_dir) / cache_name()
            if cache_dir
            else self.data_dir.parent.parent / "cache" / self.data_dir.name / cache_name()
        )
        self.model = self.load_place_model()
        self.map, self.index = dino.build_map_dino(self.data_dir, cache, self.model)
        self.walls = wallmap.build(
            self.map.poses, [wallmap.floor_rows_cached(d, cache) for d in self.map.drives]
        )
        self.field = goal_mod.WallField(self.walls)
        self.poses = np.concatenate(self.map.poses)
        self.nodes = [(d, k) for d, p in enumerate(self.map.poses) for k in range(len(p))]
        self.views = goal_mod.load_views(self.data_dir)
        self.goal_info: dino.DinoGoal | None = None
        self.goal = self._localise(self.views)
        self.plan = (
            planner.plan(self.walls, np.zeros(3), self.goal) if self.goal is not None else None
        )
        self.build_s = time.time() - t0
        self.stats: dict = {}

    def _localise(self, views):
        by_node = {(d, k): self.map.poses[d][k] for d, k in self.index.nodes}
        self.goal_info = dino.localise(
            views,
            self.walls,
            self.poses,
            self.nodes,
            lambda d, k: self.map.drives[d].image(k),
            self.index,
            self.model,
            by_node,
        )
        return self.goal_info.estimate.pose

    def report(self) -> dict:
        s = super().report()
        s["features"] = f"{backend()}+{self.PLACE}"
        s["dino_closures"] = len(self.map.closures)
        s["dino_goal_extra"] = self.goal_info.extra if self.goal_info else 0
        return s


def make_agent(data_dir: Path, cache_dir: Path | None = None) -> DinoAgent:
    return DinoAgent(data_dir, cache_dir)


if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(DinoAgent(data), cli.challenge(args), **cli.run_options(args))
