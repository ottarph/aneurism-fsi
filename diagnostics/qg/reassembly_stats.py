"""Jacobian reassembly in the 800k higher-flow run at dt = 1e-4: where, and what it costs."""
import json
import sys

import numpy as np

a = np.loadtxt(sys.argv[1])
t, it, asm, tm = a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3]
res = a[:, 4]
keys, first = np.unique(np.round(t, 7), return_index=True)
order = np.argsort(first)
keys, first = keys[order], first[order]
bounds = list(first) + [len(t)]
steps = []
prev_time = None
for k in range(len(keys)):
    rows = slice(bounds[k], bounds[k + 1])
    r_it, r_asm, r_tm, r_res = it[rows], asm[rows], tm[rows], res[rows]
    if len(r_it) == 0 or r_it.max() == 0:
        continue
    d = np.diff(r_tm)  # time of each Newton iterate (cumulative column)
    steps.append({
        "t": float(keys[k]), "its": int(r_it.max()), "rebuilds": int(r_asm[1:].sum()),
        "time": float(r_tm.max()),
        "iter_times": [(int(x), float(y)) for x, y in zip(r_asm[1:], d)],
        "rebuild_at": [int(i) for i, x in zip(r_it[1:], r_asm[1:]) if x],
        "ratios": [float(r_res[j] / r_res[j - 1]) for j in range(1, len(r_res)) if r_res[j - 1] > 0],
    })
ts = np.array([s["t"] for s in steps])
its = np.array([s["its"] for s in steps])
reb = np.array([s["rebuilds"] for s in steps])
tim = np.array([s["time"] for s in steps])
print(f"{len(steps)} steps, {reb.sum()} rebuilds ({100 * np.mean(reb > 0):.1f}% of steps), total Newton time {tim.sum() / 3600:.2f} h")
it_re = np.array([y for s in steps for x, y in s["iter_times"] if x])
it_no = np.array([y for s in steps for x, y in s["iter_times"] if not x])
print(f"Newton iteration time: reused J median {np.median(it_no):.2f} s (IQR {np.percentile(it_no, 25):.2f}-{np.percentile(it_no, 75):.2f}, n={len(it_no)}); "
      f"rebuilt J median {np.median(it_re):.2f} s (IQR {np.percentile(it_re, 25):.2f}-{np.percentile(it_re, 75):.2f}, n={len(it_re)})")
from collections import Counter
print("rebuild at Newton iteration:", dict(sorted(Counter(i for s in steps for i in s["rebuild_at"]).items())))
for lo, hi, lab in ((0.0, 0.0951, "cycle 1, first 0.095 s"), (0.951, 1.33, "cycle 2 systole 0.951-1.33"), (1.33, 1.902, "cycle 2 rest")):
    m = (ts > lo) & (ts <= hi)
    w, wo = m & (reb > 0), m & (reb == 0)
    print(f"{lab}: steps {m.sum()}, with rebuild {w.sum()} ({100 * w.sum() / m.sum():.1f}%), "
          f"Newton time/step with rebuild {tim[w].mean() if w.any() else float('nan'):.2f} s ({its[w].mean() if w.any() else float('nan'):.2f} its), "
          f"without {tim[wo].mean():.2f} s ({its[wo].mean():.2f} its)")
# time between rebuilds in systole
m = (ts > 0.951) & (ts <= 1.33) & (reb > 0)
gaps = np.diff(np.flatnonzero((ts > 0.951) & (ts <= 1.33) & (reb > 0)))
print(f"cycle-2 systole: steps between rebuilds median {np.median(gaps):.0f}, mean {gaps.mean():.1f}")
# residual reduction of iteration 2 on steps with / without a rebuild at 3
r2_w = [s["ratios"][1] for s in steps if 3 in s["rebuild_at"] and len(s["ratios"]) > 1]
print(f"residual ratio ||R2||/||R1|| on steps rebuilt at iteration 3: median {np.median(r2_w):.2f}")
json.dump({"t": ts.tolist(), "its": its.tolist(), "rebuilds": reb.tolist(), "time": tim.tolist()}, open(sys.argv[2], "w"))
