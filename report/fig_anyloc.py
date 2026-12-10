"""Figure 1: the final challenge's map as the SuperGlue agent built it (offline, cached):
drive tracks after the pose graph, the wall map, loop closures, goal estimate and planned route."""
import os, sys
from pathlib import Path
import cv2, numpy as np
os.environ["SPTM_FEATURES"] = "superglue"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from sptm_agent_anyloc import AnyLocAgent as SfmAgent
from sptm import wallmap as W
data = sorted((p for p in (ROOT / "data").iterdir() if p.is_dir() and not p.name.startswith("local")), key=lambda p: p.stat().st_mtime)[-1]
a = SfmAgent(data)
P = np.concatenate(a.map.poses)
lo = P[:, :2].min(0) - 0.4; hi = P[:, :2].max(0) + 0.4
S = 110; pad = 40
Wd, Ht = int((hi[0]-lo[0])*S) + 2*pad, int((hi[1]-lo[1])*S) + 2*pad + 70
img = np.full((Ht, Wd, 3), 255, np.uint8)
def px(x, y):  # map x right, y up
    return (int(pad + (x - lo[0]) * S), int(Ht - 70 - pad - (y - lo[1]) * S))
cols = [(200, 120, 40), (60, 160, 60), (40, 110, 220)]
for d, p in enumerate(a.map.poses):
    pts = np.array([px(x, y) for x, y in p[::3, :2]], np.int32)
    cv2.polylines(img, [pts], False, tuple(int(c*0.5+127) for c in cols[d]), 1, cv2.LINE_AA)
ex, ey = a.walls.states()
i0, j0 = a.walls.lo
for (st, horiz) in ((ex, True), (ey, False)):
    for ii, jj in zip(*np.nonzero(st == -1)):
        i, j = ii + i0, jj + j0
        if horiz:   # edge (i,j)-(i+1,j): wall panel at x = 0.4 i + 0.2
            x = 0.4*i + 0.2; p1, p2 = px(x, 0.4*j - 0.2), px(x, 0.4*j + 0.2)
        else:
            y = 0.4*j + 0.2; p1, p2 = px(0.4*i - 0.2, y), px(0.4*i + 0.2, y)
        cv2.line(img, p1, p2, (30, 30, 30), 3, cv2.LINE_AA)
by = {(d, k): a.map.poses[d][k] for d, p in enumerate(a.map.poses) for k in range(len(p))}
rng = np.random.default_rng(0)
for c in rng.permutation(a.map.closures)[:150]:
    pa, pb = by[c.a], by[c.b]
    cv2.line(img, px(*pa[:2]), px(*pb[:2]), (180, 80, 200), 1, cv2.LINE_AA)
route = np.array([px(0.2*u, 0.2*v) for u, v in a.plan.cells], np.int32)
cv2.polylines(img, [route], False, (0, 0, 230), 3, cv2.LINE_AA)
cv2.circle(img, px(0, 0), 8, (0, 160, 0), -1)
g = a.goal; gp = px(*g[:2])
cv2.circle(img, gp, 9, (0, 0, 230), -1)
tip = px(g[0] + 0.35*np.cos(g[2]), g[1] + 0.35*np.sin(g[2]))
cv2.arrowedLine(img, gp, tip, (0, 0, 230), 3, cv2.LINE_AA, tipLength=0.35)
f = cv2.FONT_HERSHEY_SIMPLEX
leg = [("drive tracks after AnyLoc closures", (150, 150, 150)), ("wall map (blocked edges)", (30, 30, 30)),
       ("150 of 2,461 closures (165 from AnyLoc)", (180, 80, 200)), (f"AnyLoc route: {a.plan.ticks:.0f} ticks (SuperGlue: 943)", (0, 0, 230))]
for k, (t, c) in enumerate(leg):
    y = Ht - 58 + 26*(k//2); x = pad + (k % 2) * (Wd//2)
    cv2.line(img, (x, y-5), (x+28, y-5), c, 3); cv2.putText(img, t, (x+36, y), f, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
cv2.putText(img, "start", (px(0, 0)[0]+10, px(0, 0)[1]+20), f, 0.6, (0, 120, 0), 2, cv2.LINE_AA)
cv2.putText(img, "goal", (gp[0]+12, gp[1]-12), f, 0.6, (0, 0, 200), 2, cv2.LINE_AA)
out = ROOT / "report" / "figs" / "fig3_anyloc_final_map.png"
cv2.imwrite(str(out), img); print(out, img.shape, "goal", np.round(g, 2), "ticks", a.plan.ticks)
