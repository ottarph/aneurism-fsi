"""Inflow, Newton iterations and Jacobian reassemblies of the 800k higher-flow run (dt = 1e-4)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/home/ottarhellan/code/aneurism-fsi/.claude/worktrees/vasp-pipeline-integration-63682e")
from pulsatile_bcs import cosine_ramp, fourier_series, read_fourier_coefficients  # noqa: E402

OUT = Path(sys.argv[2])
d = json.load(open(sys.argv[1]))
t, its, reb, tim = (np.array(d[k]) for k in ("t", "its", "rebuilds", "time"))
PERIOD, Q_MEAN = 0.951, 3.5753e-6
shape = read_fourier_coefficients(Path("/home/ottarhellan/code/VaSP/src/vasp/simulations/FC_MCA_10"))
tq = np.linspace(0, 1.902, 4000)
q = fourier_series(shape, PERIOD, tq).real
q = q / q.mean() * Q_MEAN * 6e7 * np.array([cosine_ramp(s, 0.25) for s in tq])  # mL/min, VaSP's 0.25 s ramp

INK, MUTED, GRID = "#1f1f1f", "#5b5b57", "#e6e5e0"
BLUE, GREEN, GREY = "#2a78d6", "#1f9e6e", "#b9b8b2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "font.family": "DejaVu Sans"})


def rug(ax, x):
    ax.vlines(x, 0, 1, color=GREEN, lw=0.6)
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("Jacobian\nrebuilt", rotation=0, ha="right", va="center", labelpad=8)


# Figure 1: the whole run
fig, axes = plt.subplots(3, 1, figsize=(8.6, 5.2), sharex=True, height_ratios=[1.1, 1.3, 0.35], layout="constrained")
ax = axes[0]
ax.plot(tq, q, color=INK, lw=1.4)
ax.set_ylabel("inflow\n[mL/min]")
ax.axvspan(0, 0.25, color=GREY, alpha=0.18, lw=0)
ax.text(0.125, 30, "ramp-up", ha="center", fontsize=8, color=MUTED)
ax.set_title("Inflow, Newton iterations per time step, and Jacobian rebuilds (800k mesh, 215 mL/min, dt = 0.1 ms)",
             loc="left", fontsize=9.5, color=INK)
ax = axes[1]
ax.step(t, its, where="post", color=BLUE, lw=0.35, alpha=0.35)
w = 101  # 10 ms running mean
mean = np.convolve(its, np.ones(w) / w, mode="same")
ax.plot(t[w:-w], mean[w:-w], color=BLUE, lw=1.6, label="running mean over 10 ms")
ax.set_ylabel("Newton iterations\nper step")
ax.set_ylim(1.5, 5.5); ax.set_yticks([2, 3, 4, 5])
ax.legend(frameon=False, loc="upper right", fontsize=8)
rug(axes[2], t[reb > 0])
axes[2].set_xlabel("t [s]")
axes[2].set_xlim(0, 1.902)
for ax in axes:
    ax.axvline(0.951, color=MUTED, lw=0.8, ls=":")
axes[0].text(0.951 + 0.012, 15, "second cycle", fontsize=8, color=MUTED)
fig.savefig(OUT / "reassembly_full.png", dpi=220)

# Figure 2: a close-up of systole in the second cycle
lo, hi = 1.04, 1.10
m = (t > lo) & (t <= hi)
fig, axes = plt.subplots(4, 1, figsize=(8.6, 6.0), sharex=True, height_ratios=[1.0, 1.0, 1.2, 0.35], layout="constrained")
ax = axes[0]
mq = (tq >= lo) & (tq <= hi)
ax.plot(tq[mq], q[mq], color=INK, lw=1.4)
ax.set_ylabel("inflow\n[mL/min]")
ax.set_title(f"Close-up, t = {lo}–{hi} s (early systole of the second cycle), one value per time step",
             loc="left", fontsize=9.5, color=INK)
ax = axes[1]
ax.step(t[m], its[m], where="mid", color=BLUE, lw=1.0)
ax.set_ylabel("Newton iterations\nper step")
ax.set_ylim(1.5, 4.5); ax.set_yticks([2, 3, 4])
ax = axes[2]
col = np.where(reb[m] > 0, GREEN, GREY)
ax.bar(t[m], tim[m], width=1e-4 * 0.85, color=col, lw=0)
ax.set_ylabel("Newton time\nper step [s]")
ax.bar([np.nan], [np.nan], color=GREEN, label="step with a Jacobian rebuild")
ax.bar([np.nan], [np.nan], color=GREY, label="Jacobian reused")
ax.legend(frameon=False, loc="upper left", fontsize=8, ncol=2)
ax.set_ylim(0, 8)
rug(axes[3], t[m & (reb > 0)])
axes[3].set_xlabel("t [s]")
axes[3].set_xlim(lo, hi)
fig.savefig(OUT / "reassembly_zoom.png", dpi=220)
