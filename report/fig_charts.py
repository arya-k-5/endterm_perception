"""Charts for the paper: increments ladder, RL training curves, final-maze steps.

Numbers come from the local evaluation logs, models/target_policy_log.csv (RL worktree)
and the server's result pages; they are copied here so the script runs without them.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "figs"
INK, MUTED, GRID = "#1d2433", "#6b7385", "#e4e7ee"
BLUE, LIGHT, ORANGE, RED, GREY = "#1f4e8c", "#8fb1dd", "#d9772b", "#b8322a", "#a3a9b5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def increments():
    steps = ["5 goal + plan", "6 localiser", "7 goal check", "8 latch", "9 SuperGlue", "10 30 inliers"]
    points = [7.86, 9.29, 10.0, 10.0, None, 9.93]
    spl = [0.772, 0.914, 0.982, 0.985, None, 0.973]
    reached = [11, 13, 14, 14, 12, 14]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    x = range(len(steps))
    w = 0.36
    ax.bar([i - w / 2 for i in x], [p or 0 for p in points], w, color=BLUE, label="mean points / 10")
    ax.bar([i + w / 2 for i in x], [(s or 0) * 10 for s in spl], w, color=LIGHT, label="SPL × 10")
    for i, (p, s, r) in enumerate(zip(points, spl, reached)):
        if p is None:
            ax.text(i, 0.6, f"{r}/14 reached\n(not scored)", ha="center", va="bottom", fontsize=7.5, color=RED)
            continue
        ax.text(i - w / 2, p + 0.15, f"{p:.2f}", ha="center", fontsize=7, color=INK)
        ax.text(i + w / 2, s * 10 + 0.15, f"{s:.3f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(list(x), [f"{t}\n{r}/14" for t, r in zip(steps, reached)], fontsize=7.5)
    ax.set_ylim(0, 12.6)
    ax.set_ylabel("score")
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2, bbox_to_anchor=(0, 1.04))
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "fig4_increments.png")


def rl():
    m = [i / 2 for i in range(41)]
    ret = [0.78, 1.56, 2.25, 2.4, 2.4, 2.53, 2.6, 2.62, 2.66, 2.73, 2.6, 2.65, 2.94, 2.87, 3.06, 2.96, 2.86, 2.83, 3.23, 3.1, 3.1,
           3.05, 3.28, 3.19, 2.93, 3.29, 3.1, 3.39, 3.56, 3.33, 3.52, 3.27, 3.36, 3.45, 3.32, 3.47, 3.35, 3.45, 3.56, 3.68, 3.59]
    dist = [3.79, 3.27, 3.26, 3.05, 3.12, 3.07, 3.14, 3.07, 3.0, 3.14, 3.05, 2.95, 2.95, 2.92, 2.97, 2.92, 2.81, 2.9, 2.91, 2.75, 2.79,
            2.62, 2.66, 2.78, 2.6, 2.63, 2.69, 2.74, 2.71, 2.84, 2.51, 2.47, 2.78, 2.6, 2.69, 2.43, 2.6, 2.51, 2.45, 2.55, 2.39]
    succ = [0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.5, 1.0, 1.5, 2.0, 1.1, 0.0, 1.6, 3.0, 1.4, 0.5, 3.2, 2.4, 1.4,
            3.6, 3.8, 5.7, 1.8, 5.7, 2.3, 6.1, 4.7, 3.6, 4.4, 4.5, 5.8, 3.2, 5.0, 2.1, 4.5, 5.1, 4.9, 3.5, 4.5]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.4))
    a.plot(m, ret, color=BLUE, lw=1.6, label="shaped return")
    a.plot(m, dist, color=ORANGE, lw=1.6, label="distance left at end (m)")
    a.set_xlabel("million decisions")
    a.set_ylim(0, 4.2)
    a.legend(frameon=False, fontsize=7.5, loc="lower right")
    b.plot(m, succ, color=RED, lw=1.6)
    b.axhline(0, color=INK, lw=0.8)
    b.set_xlabel("million decisions")
    b.set_ylabel("success on 1–4 m goals (%)")
    b.set_ylim(-0.5, 10)
    b.text(20, 8.6, "held-out mazes 7–30: 0 / 42", ha="right", fontsize=8, color=RED)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "fig5_rl_training.png")


def steps():
    labels = ["planned offline", "attempt 1  SuperGlue", "attempt 3  SuperGlue + SALAD", "attempt 2  SIFT"]
    vals = [943, 970, 1014, 1129]
    score = ["", "10/10 · SPL 0.97", "9/10 · SPL 0.93", "8/10 · SPL 0.84"]
    cols = [GREY, BLUE, LIGHT, ORANGE]
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    y = range(len(vals))[::-1]
    ax.barh(list(y), vals, color=cols, height=0.6)
    for yi, v, s in zip(y, vals, score):
        ax.text(v + 12, yi, f"{v:,}  {s}", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), labels, fontsize=8)
    ax.set_xlim(0, 1450)
    ax.set_xlabel("steps on the final maze (server's shortest route ≈ 943)")
    ax.axvline(943, color=INK, lw=0.8, ls=(0, (3, 3)))
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig6_final_steps.png")


if __name__ == "__main__":
    increments()
    rl()
    steps()
    print("ok")
