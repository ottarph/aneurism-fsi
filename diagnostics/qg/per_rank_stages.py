"""Per-rank stage times and VecScatterEnd waits from a -log_view :file:ascii_info_detail dump."""
import collections
import re
import sys

path = sys.argv[1]
pat = re.compile(r'^Stages\["([^"]+)"\]\["([^"]+)"\]\[(\d+)\] = \{(.*)\}$')
d = collections.defaultdict(dict)
for line in open(path):
    m = pat.match(line.strip())
    if m:
        st, ev, r, body = m.groups()
        t = re.search(r'"time" : ([0-9.e+-]+)', body)
        d[(st, ev)][int(r)] = float(t.group(1))
stages = sorted({st for st, _ in d}, key=lambda s: list(dict.fromkeys(st for st, _ in d)).index(s))
for st in stages:
    if (st, "summary") not in d:
        continue
    n = len(d[(st, "summary")])
    tot = [d[(st, "summary")][r] for r in range(n)]
    wait = [d.get((st, "VecScatterEnd"), {}).get(r, 0.0) for r in range(n)]
    busy = [a - b for a, b in zip(tot, wait)]
    print(f"{st:16s} total {max(tot):8.2f} s; per rank: VecScatterEnd wait " + " ".join(f"{w:6.2f}" for w in wait)
          + " | rest " + " ".join(f"{b:6.2f}" for b in busy))
