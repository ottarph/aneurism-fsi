"""Per stage: total, and over the ranks min/mean/max of the time outside wait-type events and of those waits."""
import collections, re, sys
import numpy as np
pat = re.compile(r'^Stages\["([^"]+)"\]\["([^"]+)"\]\[(\d+)\] = \{(.*)\}$')
d = collections.defaultdict(dict)
counts = collections.defaultdict(dict)
for line in open(sys.argv[1]):
    m = pat.match(line.strip())
    if m:
        st, ev, r, body = m.groups()
        d[(st, ev)][int(r)] = float(re.search(r'"time" : ([0-9.e+-]+)', body).group(1))
        c = re.search(r'"count" : ([0-9]+)', body)
        if c: counts[(st, ev)][int(r)] = int(c.group(1))
WAITS = ["VecScatterEnd", "VecNorm", "VecMDot", "VecDot", "VecReduceComm", "SFBcastEnd", "SFReduceEnd", "MatAssemblyEnd", "MatAssemblyBegin", "VecAssemblyEnd"]
stages = list(dict.fromkeys(st for st, _ in d))
for st in stages:
    if (st, "summary") not in d: continue
    n = len(d[(st, "summary")])
    tot = np.array([d[(st, "summary")][r] for r in range(n)])
    wait = np.zeros(n)
    for ev in WAITS:
        if (st, ev) in d:
            wait += np.array([d[(st, ev)].get(r, 0.0) for r in range(n)])
    busy = tot - wait
    print(f"{st:16s} {tot.max():7.1f} s | busy min/mean/max {busy.min():6.1f} {busy.mean():6.1f} {busy.max():6.1f} (rank {busy.argmax()}) "
          f"| comm+wait min/mean/max {wait.min():6.1f} {wait.mean():6.1f} {wait.max():6.1f}")
    if len(sys.argv) > 2 and st == sys.argv[2]:
        evs = [ev for (s, ev) in d if s == st and ev != "summary"]
        rows = []
        for ev in evs:
            t = np.array([d[(st, ev)].get(r, 0.0) for r in range(n)])
            if t.max() > 1.0:
                rows.append((t.max(), ev, t.min(), t.mean(), t.argmax(), t.argmin()))
        for mx, ev, mn, me, am, an in sorted(rows, reverse=True)[:14]:
            print(f"    {ev:22s} min {mn:7.1f} mean {me:7.1f} max {mx:7.1f}  (max on rank {am}, min on {an})")
