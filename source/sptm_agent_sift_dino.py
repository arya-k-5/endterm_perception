"""
SfM + SIFT + DINOv2/SALAD place recognition: the DINO agent (sptm_agent_dino.py) with SIFT
point features instead of SuperGlue -- the fourth corner of the ablation (V1 SIFT, V2
SuperGlue, V3 SuperGlue + DINO, and this).

    uv run source/sptm_agent_sift_dino.py --local 7
    uv run source/evaluate.py --agent source/sptm_agent_sift_dino.py --seeds 7,8,11 --jobs 2

Shares V1's SIFT drive tracks (cache/<maze>/sfm); DINO's keyframe descriptors and closures are
cached beside them. Needs models/place_salad_best.pt and timm (no SuperGlue).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["SPTM_FEATURES"] = "sift"  # before the DINO agent's default (superglue) applies
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sptm_agent_dino import DinoAgent, make_agent  # noqa: E402, F401
from vis_nav_sdk import run  # noqa: E402

if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(DinoAgent(data), cli.challenge(args), **cli.run_options(args))
