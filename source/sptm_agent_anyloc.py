"""
SfM + SuperGlue + AnyLoc: the DINO variant (sptm_agent_dino.py) with the trained SALAD model
swapped for AnyLoc, which needs no training (sptm/anyloc.py): frozen DINOv2 tokens of the
wall band, a VLAD vocabulary fitted on this maze's own exploration keyframes.

Used exactly where SALAD is: appearance loop-closure candidates (verified by features +
RANSAC + the photometric check) and goal candidates near the keyframes the goal photos
retrieve, with similarity support among near-ties. ``SPTM_FEATURES=sift`` gives SIFT + AnyLoc
(or use sptm_agent_sift_anyloc.py).

    uv run source/sptm_agent_anyloc.py --local 7
    uv run source/evaluate.py --agent source/sptm_agent_anyloc.py --seeds 7,8,11 --jobs 2

Needs the DINOv2 ViT-S/14 weights in the torch hub cache (or SPTM_DINOV2_WEIGHTS), timm,
scikit-learn, and SuperGlue (SUPERGLUE_DIR or third_party/SuperGlue) unless
SPTM_FEATURES=sift. Nothing is downloaded.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SPTM_FEATURES", "superglue")  # before anything builds an odometry
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sptm import anyloc  # noqa: E402
from sptm_agent_dino import DinoAgent  # noqa: E402
from vis_nav_sdk import run  # noqa: E402


class AnyLocAgent(DinoAgent):
    PLACE = "anyloc"

    @staticmethod
    def load_place_model():
        return anyloc.load_model()


def make_agent(data_dir: Path, cache_dir: Path | None = None) -> AnyLocAgent:
    return AnyLocAgent(data_dir, cache_dir)


if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(AnyLocAgent(data), cli.challenge(args), **cli.run_options(args))
