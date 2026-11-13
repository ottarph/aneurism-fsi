"""Compare the 800k qg runs: dt = 1e-4 (theta = 0.5001) against dt = 1e-3 at theta = 0.51 and 0.501.

Usage: python compare_800k_qg.py DIR, with the three QoI files below copied into DIR."""
import sys

import numpy as np

D = sys.argv[1].rstrip("/") + "/"
RUNS = {
    "dt1e-4 th0.5001": "vasp08_800k_qg_dt1e-4.txt",
    "dt1e-3 th0.51": "vasp08_800k_qg_th051_dt1e-3.txt",
    "dt1e-3 th0.501": "vasp08_800k_qg_dt1e-3.txt",
}
COLS = "t F_x F_y F_z p_mean wss_mean wss_max u_x u_y u_z u_n dV".split()
T_CYCLE = 0.951


def load(name):
    a = np.loadtxt(D + name)
    # keep the last row of any repeated time (restarts)
    _, idx = np.unique(np.round(a[:, 0], 7)[::-1], return_index=True)
    a = a[::-1][idx]
    d = {c: a[:, i] for i, c in enumerate(COLS)}
    d["F"] = np.sqrt(d["F_x"] ** 2 + d["F_y"] ** 2 + d["F_z"] ** 2)
    d["u"] = np.sqrt(d["u_x"] ** 2 + d["u_y"] ** 2 + d["u_z"] ** 2)
    return d


data = {k: load(v) for k, v in RUNS.items()}
ref = data["dt1e-4 th0.5001"]
qois = ["p_mean", "wss_mean", "wss_max", "F", "F_x", "u_n", "dV"]
units = {"p_mean": "Pa", "wss_mean": "Pa", "wss_max": "Pa", "F": "mN", "F_x": "mN", "u_n": "um", "dV": "mm3"}
scale = {"p_mean": 1, "wss_mean": 1, "wss_max": 1, "F": 1e3, "F_x": 1e3, "u_n": 1e6, "dV": 1e9}


def window(d, t0, t1):
    m = (d["t"] > t0 - 1e-9) & (d["t"] < t1 + 1e-9)
    return {k: v[m] for k, v in d.items()}


for label, (t0, t1) in {"cycle 1 after the ramps [0.25, 0.951]": (0.25, T_CYCLE), "cycle 2 [0.951, 1.902]": (T_CYCLE, 2 * T_CYCLE)}.items():
    print(f"\n== {label}: mean, max (time of max), and against dt = 1e-4 sampled at the dt = 1e-3 times")
    r = window(ref, t0, t1)
    for q in qois:
        s = scale[q]
        line = f"{q:8s} [{units[q]}] dt1e-4: mean {np.mean(r[q]) * s:9.4g} max {np.max(r[q]) * s:9.4g} (t={r['t'][np.argmax(r[q])]:.3f})"
        for k in ("dt1e-3 th0.51", "dt1e-3 th0.501"):
            w = window(data[k], t0, t1)
            ri = np.interp(w["t"], r["t"], r[q])
            rng = np.max(r[q]) - np.min(r[q])
            line += (f" | {k}: mean {100 * (np.mean(w[q]) / np.mean(r[q]) - 1):+5.1f}% max {100 * (np.max(w[q]) / np.max(r[q]) - 1):+5.1f}%"
                     f" rms diff {100 * np.sqrt(np.mean((w[q] - ri) ** 2)) / rng:4.1f}% of range")
        print(line)


def hp(t, y, width=0.01):
    """y minus its running mean over `width` s (removes the cardiac waveform, keeps ~100+ Hz)."""
    dt = t[1] - t[0]
    n = max(3, int(round(width / dt)) | 1)
    k = np.ones(n) / n
    return (y - np.convolve(y, k, mode="same"))[n:-n], t[n:-n]


print("\n== F_x oscillation above ~100 Hz: rms per 0.1 s window [mN]")
edges = np.arange(0.0, 1.95, 0.1)
print("window   " + " ".join(f"{e:5.1f}" for e in edges[:-1]))
for k, d in data.items():
    y, tt = hp(d["t"], d["F_x"])
    row = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (tt >= a) & (tt < b)
        row.append(np.sqrt(np.mean(y[m] ** 2)) * 1e3 if m.any() else np.nan)
    print(f"{k:16s} " + " ".join(f"{x:5.2f}" for x in row))

# dominant frequency of the high-passed F_x over cycle 2
for k, d in data.items():
    y, tt = hp(d["t"], d["F_x"])
    m = tt >= T_CYCLE
    yy = y[m] - y[m].mean()
    f = np.fft.rfftfreq(yy.size, tt[1] - tt[0])
    amp = np.abs(np.fft.rfft(yy)) * 2 / yy.size
    band = (f > 50) & (f < 400)
    print(f"{k:16s} cycle 2: strongest high-frequency F_x component {f[band][np.argmax(amp[band])]:.0f} Hz, amplitude {amp[band].max() * 1e3:.2f} mN")
