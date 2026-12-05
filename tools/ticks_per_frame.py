"""
Ticks between consecutive exploration frames of a dataset, measured from its images (offline).

    uv run tools/ticks_per_frame.py data/<challenge folder>

Local recordings read 5, the server's practice mazes 1. The agent has been tested at 1, 2 and 5
(10/10 on a 61x61 maze at 2); at 9 the drive tracks still break on collision frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from sptm.mapping import estimate_ticks, load_drives  # noqa: E402

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        drives = load_drives(Path(arg))
        frames = sum(len(d.images) for d in drives)
        print(
            f"{Path(arg).name[:4]}...: {len(drives)} drives, {frames} frames, "
            f"{estimate_ticks(drives)} ticks per frame"
        )
