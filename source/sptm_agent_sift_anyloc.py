"""
SfM + SIFT + AnyLoc: the AnyLoc agent (sptm_agent_anyloc.py) with SIFT point features instead
of SuperGlue. With sptm_agent_sift_dino.py this compares untrained AnyLoc with trained SALAD
on the same SIFT pipeline.

    uv run source/sptm_agent_sift_anyloc.py --local 7
    uv run source/evaluate.py --agent source/sptm_agent_sift_anyloc.py --seeds 7,8,11 --jobs 2

Shares V1's SIFT drive tracks (cache/<maze>/sfm); AnyLoc's vocabulary, keyframe descriptors
and closures are cached beside them. Needs the DINOv2 ViT-S/14 weights in the torch hub cache
(or SPTM_DINOV2_WEIGHTS), timm and scikit-learn (no SuperGlue).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["SPTM_FEATURES"] = "sift"  # before the AnyLoc agent's default (superglue) applies
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sptm_agent_anyloc import AnyLocAgent, make_agent  # noqa: E402, F401
from vis_nav_sdk import run  # noqa: E402

if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(AnyLocAgent(data), cli.challenge(args), **cli.run_options(args))
