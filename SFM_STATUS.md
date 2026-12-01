# SfM navigation agent: status (2026-11-30)

## How it works

Before the session (offline, from the exploration data):

1. **Drive tracks** (`source/sptm/trajectory.py`): direct photometric odometry over the walls'
   dense depth (walls are vertical, so each column's floor-line depth applies to every wall pixel
   above it), checked against the features' turn and the action label; headings held on the
   0.4 m lattice by the frame's wall lines.
2. **Loop closures** (`closures.py`) and a **two-stage robust pose graph** (`posegraph.py`):
   headings, then positions; Cauchy weights with graduated non-convexity.
3. **Wall map** (`wallmap.py`): each lattice edge open / wall / stub, each corner free / narrow /
   occupied, voted by every frame's range scan.
4. **Goal** (`goal.py`) from `target.jpg`'s four views (a lower camera: 0.162 m, not 0.212 m):
   360 deg scan -> heading mod 90 and position mod 0.4 -> beam model over every lattice cell ->
   refine on the wall distance field -> photometric check against close map frames.
5. **Plan** (`planner.py`): Dijkstra by ticks (length/0.03 + turning/0.06, the oracle's count)
   on the 0.2 m grid.

During the session (`source/sptm_agent.py`): commands of at most 5 ticks; after each, odometry
plus a fit of the frame's range scan to the wall map (`localiser.py`); the controller
(`controller.py`) aims at the next waypoint, never undoes a turn, never backs up, turns to the
goal heading and checks in.

## Commands

    uv run source/sptm_agent.py --local 7                                        # viewer
    uv run source/evaluate.py --agent source/sptm_agent.py --seeds 7,8,11,20-30 --jobs 3
    uv run source/evaluate.py --agent source/sptm_agent.py --seeds 1,2 --size 99 --jobs 2
    uv run tools/map_check.py --maze local-7        # map vs truth
    uv run tools/wallmap_check.py --maze local-7    # wall map vs truth
    uv run tools/goal_check.py --maze local-7       # goal vs truth
    uv run tools/plan_check.py --maze local-7       # plan vs oracle
    uv run python runs/drive_trace.py 22            # each command, estimated vs true pose
    uv run pytest -q tests && uv run ruff check .

Maps are cached in `cache/<maze>/sfm/` (31x31: ~1.5 min to build the first time; 99x99:
~30 min). Logs go to `runs/` (gitignored).

## Results on the local simulator

| set | reached | points | SPL | bumps / reversals / revisits |
|---|---|---|---|---|
| 31x31 seeds 7, 8, 11, 20-30 | 14/14 | 10.00 mean (all 10/10) | 0.982 | 0 / 0 / 0 |
| 99x99 seeds 1, 2 | 2/2 | 10.00 (both 10/10) | 0.976 | 0 / 0 / 0 |
| course reference (baseline), 31x31 | 10/14 | 6.57 | 0.644 | |
| best ladder agent (v7), 31x31 | 6/14 | 2.07 | 0.084 | |

On 99x99: goal within 2 mm and 0.3 deg, ticks 1478 / 1434 and 1195 / 1174 against the oracle,
tracking 6 mm median; seed 2 was never used for tuning.

## Open issues for tomorrow

- **Server scores**: reported 1/10 on the small, medium and XL mazes and 9/10 on the large one,
  apparently SPL-related. To check: which agent was run; the server's maze sizes and step
  budget; whether exploration data, camera (target camera height!), motion noise or the rubric
  differ from the local simulator; build time vs the session's limits (120 s silence, 300 s
  grace, 3600 s total; the map is built before the session).
- The oracle itself exceeds 1000 ticks on the 99x99 mazes (1174, 1434), so an under-1000-tick
  goal on a bigger maze needs checking against how the budget is defined.
- Maze 22 stopped exactly 0.10 m from the goal (the edge of the 3-point distance tier).
- 99x99 seed 2: 2 walls read as open and 14 open edges as walls in the wall map; 0.8% of frames
  over 10 cm in the map.
- Narrow gaps (between panel ends, ~+-4 cm of play) are used only when they save > 20 ticks.
