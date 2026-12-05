"""
Variant V2 of the SfM agent: SuperPoint + SuperGlue instead of SIFT for point matching (the
odometry's turn check, offline and online, and loop-closure verification). Everything else is
the SfM agent (sptm_agent.py). Maps are cached apart, in cache/<maze>/sfm_superglue/.

    uv run source/sptm_agent_superglue.py --local 7
    uv run source/evaluate.py --agent source/sptm_agent_superglue.py --seeds 7,8,11 --jobs 3

Needs Magic Leap's SuperGlue (SUPERGLUE_DIR or third_party/SuperGlue; see sptm/superglue.py).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["SPTM_FEATURES"] = "superglue"  # before anything builds an odometry
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sptm_agent import SfmAgent, make_agent  # noqa: E402, F401
from vis_nav_sdk import run  # noqa: E402

if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(SfmAgent(data), cli.challenge(args), **cli.run_options(args))
