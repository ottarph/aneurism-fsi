"""Detrended F_x rms (mN) in 0.1 s windows for the qg runs: does the ~125 Hz mode grow before 400k fails?"""
import glob
import numpy as np
R = "/home/hellanottar/aneurismFSI/runs/"
for r in ["vasp08_200k_qg_dt1e-3", "vasp08_200k_qg_dt1e-4", "damptest_200k_qg_th051_dt1e-3", "damptest_200k_qg_th055_dt1e-3", "damptest_200k_qg_th0501_dt2.5e-4"]:
    d = np.loadtxt(sorted(glob.glob(R + r + "/qoi/*"))[0])
    t, fx = d[:, 0], d[:, 1]
    dt = np.median(np.diff(t))
    k = max(1, int(round(0.025 / dt)))
    xs = fx - np.convolve(fx, np.ones(k) / k, mode="same")
    row = []
    for a in np.arange(0.1, 1.4, 0.1):
        s = (t >= a) & (t < a + 0.1) & (t > t[k]) & (t < t[-k])
        row.append(f"{1e3*np.sqrt(np.mean(xs[s]**2)):5.1f}" if s.sum() > 10 else "   - ")
    print(f"{r:24s}", " ".join(row))
print(" " * 24, " ".join(f"{a:5.1f}" for a in np.arange(0.1, 1.4, 0.1)))
# cycle-1-and-early-cycle-2 means over [0.951, 1.4] against dt = 1e-4
ref = None
for r in ["vasp08_200k_qg_dt1e-4", "vasp08_200k_qg_dt1e-3", "damptest_200k_qg_th051_dt1e-3",
          "damptest_200k_qg_th055_dt1e-3", "damptest_200k_qg_th0501_dt2.5e-4"]:
    try:
        d = np.loadtxt(sorted(glob.glob(R + r + "/qoi/*"))[0])
    except (IndexError, OSError):
        continue
    t = d[:, 0]
    w = (t >= 0.951) & (t <= 1.4)
    F = np.sqrt(d[:, 1]**2 + d[:, 2]**2 + d[:, 3]**2)
    m = np.array([d[w, 4].mean(), d[w, 5].mean(), d[w, 6].mean(), F[w].mean(), d[w, 11].mean()])
    if ref is None:
        ref = m
    rel = 100 * (m / ref - 1)
    print(f"{r:34s} t_end={t[-1]:.3f} p {rel[0]:+5.1f}% wss {rel[1]:+5.1f}% wssmax {rel[2]:+5.1f}% |F| {rel[3]:+5.1f}% dV {rel[4]:+5.1f}%")
