#!/bin/zsh
# retrack, heading check, map check, wall check for each maze given; writes runs/pipe_<maze>.log
cd "$(dirname "$0")/.."
for m in "$@"; do
  out=runs/pipe_$m.log
  : > $out
  uv run python runs/cache_tracks.py $m 2>&1 | grep -v "Warn\|left =" >> $out
  uv run python runs/first_heading_fail.py $m 2>&1 | grep "traj_\|never" >> $out
  uv run tools/map_check.py --maze $m 2>&1 | grep -v Warn >> $out
  uv run tools/wallmap_check.py --maze $m 2>&1 | grep -v Warn | tail -1 >> $out
  uv run tools/goal_check.py --maze $m 2>&1 | grep -v Warn | head -1 >> $out
  uv run tools/plan_check.py --maze $m 2>&1 | grep -v Warn >> $out
  echo DONE >> $out
done
