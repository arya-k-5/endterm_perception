"""Figure 2: a real drive of the SuperGlue agent on local maze 7: estimated vs true path,
planned route, goal estimate vs true goal, and the localisation error along the run."""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
os.environ["SPTM_FEATURES"] = "superglue"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from sptm_agent import SfmAgent
tr = json.loads((ROOT / "report" / "trace_local-7.json").read_text())
a = SfmAgent(ROOT / "data" / "local-7")
E = np.array([r["est"] for r in tr["rows"]]); T = np.array([r["true"] for r in tr["rows"]])
err = np.hypot(*(E[:, :2] - T[:, :2]).T) * 100
herr = np.degrees(np.abs(np.angle(np.exp(1j * (E[:, 2] - T[:, 2])))))
P = np.concatenate(a.map.poses)
lo = P[:, :2].min(0) - 0.4; hi = P[:, :2].max(0) + 0.4
S = 120; pad = 40; plot_h = 230
Wd = int((hi[0]-lo[0])*S) + 2*pad; Hm = int((hi[1]-lo[1])*S) + 2*pad
Ht = Hm + plot_h + 60
img = np.full((Ht, Wd, 3), 255, np.uint8)
def px(x, y): return (int(pad + (x - lo[0]) * S), int(Hm - pad - (y - lo[1]) * S))
ex, ey = a.walls.states(); i0, j0 = a.walls.lo
for st, horiz in ((ex, True), (ey, False)):
    for ii, jj in zip(*np.nonzero(st == -1)):
        i, j = ii + i0, jj + j0
        if horiz: x = 0.4*i + 0.2; p1, p2 = px(x, 0.4*j - 0.2), px(x, 0.4*j + 0.2)
        else: y = 0.4*j + 0.2; p1, p2 = px(0.4*i - 0.2, y), px(0.4*i + 0.2, y)
        cv2.line(img, p1, p2, (40, 40, 40), 3, cv2.LINE_AA)
plan = np.array([px(*p) for p in tr["plan"]], np.int32)
cv2.polylines(img, [plan], False, (200, 200, 200), 9, cv2.LINE_AA)
cv2.polylines(img, [np.array([px(*p[:2]) for p in T], np.int32)], False, (40, 170, 40), 3, cv2.LINE_AA)
cv2.polylines(img, [np.array([px(*p[:2]) for p in E], np.int32)], False, (220, 90, 30), 1, cv2.LINE_AA)
def arrow(p, col):
    c = px(*p[:2]); t = px(p[0] + 0.3*np.cos(p[2]), p[1] + 0.3*np.sin(p[2]))
    cv2.arrowedLine(img, c, t, col, 2, cv2.LINE_AA, tipLength=0.35); cv2.circle(img, c, 6, col, -1)
arrow(tr["goal_true"], (40, 170, 40)); arrow(tr["goal_est"], (0, 0, 220))
cv2.circle(img, px(0, 0), 7, (0, 0, 0), -1)
f = cv2.FONT_HERSHEY_SIMPLEX
cv2.putText(img, "start", (px(0, 0)[0]+10, px(0, 0)[1]+22), f, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
# error plot
x0, y0, w, h = pad + 50, Hm + 20, Wd - 2*pad - 60, plot_h - 60
cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (180, 180, 180), 1)
steps = np.array([r["step"] for r in tr["rows"]]); ymax = 10.0
for v in (0, 5, 10):
    yy = int(y0 + h - v / ymax * h); cv2.line(img, (x0, yy), (x0 + w, yy), (225, 225, 225), 1)
    cv2.putText(img, f"{v}", (x0 - 30, yy + 5), f, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
pts = np.array([(int(x0 + s / steps.max() * w), int(y0 + h - min(e, ymax) / ymax * h)) for s, e in zip(steps, err)], np.int32)
cv2.polylines(img, [pts], False, (220, 90, 30), 2, cv2.LINE_AA)
cv2.putText(img, "position error (cm)", (x0, y0 - 6), f, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
cv2.putText(img, f"step 0 ... {steps.max()}", (x0 + w - 130, y0 + h + 18), f, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
leg = [("true path", (40, 170, 40)), ("estimated path", (220, 90, 30)), ("planned route", (190, 190, 190)), ("goal estimate", (0, 0, 220))]
for k, (t, c) in enumerate(leg):
    x = pad + k * (Wd - 2*pad) // 4; y = Ht - 22
    cv2.line(img, (x, y - 5), (x + 26, y - 5), c, 4); cv2.putText(img, t, (x + 32, y), f, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
out = ROOT / "report" / "figs" / "fig2_run_maze7.png"
cv2.imwrite(str(out), img)
ge = np.hypot(*(np.array(tr["goal_est"][:2]) - tr["goal_true"][:2])) * 100
print(out, img.shape, f"steps {tr['steps']}, err median {np.median(err):.1f} cm, 95% {np.percentile(err,95):.1f}, max {err.max():.1f}; heading median {np.median(herr):.1f} max {herr.max():.1f}; goal est off {ge:.1f} cm; final {err[-1]:.1f}")
