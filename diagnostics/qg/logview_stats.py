"""Per-step Newton statistics of the log_view run and the same window of the original run."""
import re
import sys

import numpy as np

D = sys.argv[1]


def newton(path):
    a = np.loadtxt(path)
    steps = {}
    for t, it, asm, tm in a[:, :4]:
        s = steps.setdefault(round(t, 7), {"its": 0, "asm": 0, "time": 0.0, "it_times": []})
        if it > 0:
            s["its"] = int(it)
            s["asm"] += int(asm)
            s["it_times"].append((int(asm), tm - s["time"]))
            s["time"] = tm
    return steps


for name, f in (("log_view run 1496341", "vasp08_800k_qg_dt1e-4_logview_newton.txt"),
                ("original 1494200, same window", "orig_window_newton.txt")):
    st = newton(f"{D}/{f}")
    its = np.array([s["its"] for s in st.values()])
    asm = np.array([s["asm"] for s in st.values()])
    tm = np.array([s["time"] for s in st.values()])
    itt = [x for s in st.values() for x in s["it_times"]]
    t_re = np.array([d for a, d in itt if a])
    t_no = np.array([d for a, d in itt if not a])
    print(f"{name}: {len(st)} steps, Newton its/step mean {its.mean():.2f} (min {its.min()}, max {its.max()}), "
          f"rebuilds {asm.sum()} ({asm.sum() / len(st):.2f}/step), Newton time/step mean {tm.mean():.2f} s, "
          f"median {np.median(tm):.2f}; per iterate: reused J {np.median(t_no):.2f} s (n={len(t_no)}), "
          f"rebuilt J {np.median(t_re):.2f} s (n={len(t_re)})")
    # which Newton iterate rebuilds
    pos = {}
    for s in st.values():
        for k, (a, d) in enumerate(s["it_times"], 1):
            if a:
                pos[k] = pos.get(k, 0) + 1
    print("   rebuilds by Newton iterate:", dict(sorted(pos.items())))

log = open(f"{D}/v08-800k-qg-logview_1496341.txt").read()
step = np.array([float(x) for x in re.findall(r"step time ([\d.]+) s", log)])
lin = re.findall(r"linear iterations (\d+) in (\d+) solves", log)
lin_its = np.array([int(a) for a, b in lin]); solves = np.array([int(b) for a, b in lin])
reasons = re.findall(r"Linear solver_ solve converged due to (\w+) iterations (\d+)", log)
print(f"job log: {len(step)} steps, step time first {step[0]:.1f} s, rest mean {step[1:].mean():.2f} s, "
      f"total {step.sum():.0f} s; FGMRES its/step {lin_its.mean():.1f}, per solve {lin_its.sum() / solves.sum():.1f}")
from collections import Counter
c = Counter(r for r, _ in reasons)
print("linear convergence reasons:", dict(c))
by_pos = {}
for blk in re.findall(r"t = [\d.]+\n((?:    Linear.*\n)+)", log):
    for k, m in enumerate(re.findall(r"iterations (\d+)", blk), 1):
        by_pos.setdefault(k, []).append(int(m))
print("FGMRES its by Newton iterate (mean):", {k: round(np.mean(v), 1) for k, v in by_pos.items()})
