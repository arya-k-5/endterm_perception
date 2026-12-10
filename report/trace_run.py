"""Drive the SuperGlue agent on a local maze; save each command's estimated and true pose,
the planned route and the goal (for the report's Figure 2)."""
import json, math, os, sys
from pathlib import Path
import numpy as np
os.environ["SPTM_FEATURES"] = "superglue"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
import mazes, vis_nav_sim as sim
from evaluate import load_agent_module, _wrap
from vis_nav_sdk import Action
from vis_nav_sdk.agent import decide
from vis_nav_sdk.session import Camera, Limits, Observation, SessionInfo
seed, size = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 31
T = sim.Textures.find()
data, _ = mazes.record(T, seed, size)
agent = load_agent_module(ROOT / "source/sptm_agent_superglue.py").make_agent(data, ROOT / "cache" / data.name)
w = mazes.simulator(T, seed, size, 1234 + seed)
sx, sy, syaw = w.spawn
info = SessionInfo("t", {"id": "x", "name": data.name, "local": True}, Camera(320, 240, "bgr", "raw", w.intrinsic_matrix), Limits(6000, 256, 0, None, 120, 300, 3600), w.targets())
agent.setup(info)
def to_map(x, y, yaw):
    dx, dy = x - sx, y - sy; c, s = math.cos(-syaw), math.sin(-syaw)
    return [c*dx - s*dy, s*dx + c*dy, _wrap(yaw - syaw)]
img = w.initial_frame(); steps = 0; rows = []
while steps < 3000:
    a, n = decide(agent.act(Observation(img, steps, 6000 - steps)), 1)
    rows.append({"step": steps, "est": [float(v) for v in agent.localiser.pose], "true": [float(v) for v in to_map(*w.pose())], "action": int(a), "n": int(n)})
    if a & int(Action.CHECKIN):
        break
    img = w.step(a, n)[-1]; steps += n
tx, ty, tyaw = w.target
out = {"maze": data.name, "rows": rows, "goal_est": [float(v) for v in agent.goal], "goal_true": to_map(tx, ty, tyaw),
       "plan": [[0.2 * a, 0.2 * b] for a, b in agent.plan.cells], "steps": steps}
Path(ROOT / "report" / f"trace_{data.name}.json").write_text(json.dumps(out))
print("steps", steps, "final err", np.hypot(*(np.array(rows[-1]["true"][:2]) - out["goal_true"][:2])))
