# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Figures of the aneurysm QoIs (aneurysm_qoi.py) of one or more runs over time:

    python qoi_figures.py 5M=<run>/qoi/<run>.txt 800k=<twin>/qoi/<twin>.txt --out <folder> \\
        [--cycle 0.951 1.902] [--split 25] [--rms-window 0.05]

Writes to ``<folder>``:

- ``qoi_overview.png``: p_mean, wss_mean, u_n, dV and |F| of every run over the whole run;
- ``qoi_cycle.png``: the same over the cycle ``--cycle``;
- ``qoi_split.png``: u_n, p_mean and wss_mean over the cycle, split at ``--split`` Hz into the pulsation (low-pass)
  and the vibration (high-pass), with the moving RMS of the vibration over ``--rms-window`` seconds, as in
  Yamamoto et al. 2025 (25 Hz, a window of 250 steps at 5 kHz = 50 ms);
- ``qoi_cycle.csv``: the mean, minimum and maximum of each QoI over the cycle, and the peak moving RMS of the
  vibration, per run.

The filters are zero-phase Butterworth filters (``sosfiltfilt``) of order 6, as VaSP's spectrogram filter, applied
from 0.15 s before the cycle so that its start is clear of the filters' edge effect. The run ends at the end of the
cycle, at the start of the next systole, so the series is continued past the end with the first 0.15 s of the same
cycle (the flow is periodic): without it, the edge effect makes up a vibration in the last ~30 ms. Each run is
filtered at its own rate (the QoI file has a row at every solver step). Restarted jobs append to the QoI file: the
last row of each time is used.

The runs' u_n are each at the P2 node of their own mesh nearest the dome point, so runs on different meshes differ by
the distance between those nodes as well. p_mean is at t^{n+theta} (see aneurysm_qoi.py); the half step is not
corrected for here.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

from qoi_compare import read_qoi  # noqa: E402

# Validated categorical slots (light surface): blue, orange, aqua, in this order
COLORS = ("#257de0", "#f47230", "#00b894")
TEXT, MUTED = "#191919", "#666666"

# QoI: (label, scale to the plotted unit)
PLOTTED = {
    "p_mean": ("mean pressure on the wall [Pa]", 1.0),
    "wss_mean": ("mean WSS on the wall [Pa]", 1.0),
    "u_n": ("dome displacement, normal [µm]", 1e6),
    "dV": ("volume change [mm³]", 1e9),
    "F": ("|force on the wall| [mN]", 1e3),
}
SPLIT = ("u_n", "p_mean", "wss_mean")
MARGIN = 0.15


def last_rows(columns):
    """Keep the last row of each time (a restarted job appends rows from its start time)."""
    t = columns["t"]
    _, first_from_end = np.unique(t[::-1].round(10), return_index=True)
    keep = len(t) - 1 - first_from_end
    return {k: v[keep] for k, v in columns.items()}


def split(t, x, cutoff, order=6):
    """(low-pass, high-pass) of x at ``cutoff`` Hz, zero phase, with the rate of t."""
    fs = 1.0 / np.median(np.diff(t))
    sos = butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    low = sosfiltfilt(sos, x)
    return low, x - low


def periodic_window(t, x, cycle):
    """t and x from MARGIN before the cycle to MARGIN after it, the part after the cycle taken from its start,
    shifted by one period."""
    period = cycle[1] - cycle[0]
    eps = 1e-9
    body = (t >= cycle[0] - MARGIN - eps) & (t <= cycle[1] + eps)
    after = (t > cycle[0] + eps) & (t <= cycle[0] + MARGIN + eps)
    return np.concatenate([t[body], t[after] + period]), np.concatenate([x[body], x[after]])


def moving_rms(t, x, window):
    """RMS of x over a centred window of ``window`` seconds."""
    n = max(1, int(round(window / np.median(np.diff(t)))))
    kernel = np.ones(n) / n
    return np.sqrt(np.convolve(x**2, kernel, mode="same"))


def style(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")


def plot_qois(runs, window, path, title):
    fig, axes = plt.subplots(len(PLOTTED), 1, figsize=(9, 2.0 * len(PLOTTED)), sharex=True)
    for ax, (q, (label, scale)) in zip(axes, PLOTTED.items(), strict=True):
        for (name, c), color in zip(runs.items(), COLORS[: len(runs)], strict=True):
            m = (c["t"] >= window[0]) & (c["t"] <= window[1])
            ax.plot(c["t"][m], scale * c[q][m], color=color, linewidth=1.0, label=name)
        ax.set_ylabel(label, fontsize=8, color=TEXT)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, ncol=len(runs), loc="upper right")
    axes[-1].set_xlabel("t [s]", color=TEXT)
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_split(runs, cycle, cutoff, window, path):
    """Rows: the QoIs of SPLIT; columns: pulsation, vibration, moving RMS of the vibration."""
    fig, axes = plt.subplots(len(SPLIT), 3, figsize=(13, 2.4 * len(SPLIT)), sharex=True)
    peaks = {}
    for row, q in enumerate(SPLIT):
        label, scale = PLOTTED[q]
        for (name, c), color in zip(runs.items(), COLORS[: len(runs)], strict=True):
            t, x = periodic_window(c["t"], scale * c[q], cycle)
            low, high = split(t, x, cutoff)
            rms = moving_rms(t, high, window)
            shown = (t >= cycle[0]) & (t <= cycle[1] + 1e-9)
            for col, y in enumerate((low, high, rms)):
                axes[row, col].plot(t[shown], y[shown], color=color, linewidth=0.8 if col == 1 else 1.0, label=name)
            k = np.argmax(np.where(shown, rms, -np.inf))
            peaks[(name, q)] = (rms[k] / scale, t[k])
        axes[row, 0].set_ylabel(label, fontsize=8, color=TEXT)
    for col, head in enumerate(
        (f"pulsation (< {cutoff:g} Hz)", f"vibration (> {cutoff:g} Hz)", f"vibration, RMS over {1e3 * window:g} ms")
    ):
        axes[0, col].set_title(head, fontsize=9, color=TEXT)
        axes[-1, col].set_xlabel("t [s]", color=TEXT)
    for ax in axes.flat:
        style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", metavar="LABEL=QOI_FILE")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycle", type=float, nargs=2, default=(0.951, 1.902), metavar=("T0", "T1"))
    parser.add_argument("--split", type=float, default=25.0, help="cutoff between pulsation and vibration [Hz]")
    parser.add_argument("--rms-window", type=float, default=0.05, help="moving RMS window [s]")
    args = parser.parse_args()
    if len(args.runs) > len(COLORS):
        parser.error(f"at most {len(COLORS)} runs")
    runs = {}
    for item in args.runs:
        name, path = item.split("=", 1)
        runs[name] = last_rows(read_qoi(path))
    args.out.mkdir(parents=True, exist_ok=True)
    t_end = min(c["t"][-1] for c in runs.values())
    plot_qois(runs, (0.0, t_end), args.out / "qoi_overview.png", "Aneurysm QoIs over the run")
    plot_qois(runs, args.cycle, args.out / "qoi_cycle.png", f"Aneurysm QoIs, t = {args.cycle[0]} to {args.cycle[1]} s")
    peaks = plot_split(runs, args.cycle, args.split, args.rms_window, args.out / "qoi_split.png")
    lines = ["run,qoi,unit,mean,min,max,peak_rms_above_split,t_peak_rms"]
    for name, c in runs.items():
        m = (c["t"] >= args.cycle[0]) & (c["t"] <= args.cycle[1])
        for q in PLOTTED:
            x = c[q][m]
            rms, tp = peaks.get((name, q), (np.nan, np.nan))
            lines.append(f"{name},{q},SI,{x.mean():.6g},{x.min():.6g},{x.max():.6g},{rms:.6g},{tp:.6g}")
    (args.out / "qoi_cycle.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
