import sys
lines = open(sys.argv[1]).read().splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("--- Event Stage 0"))
ev = {}
for l in lines[start + 1:]:
    if l.startswith("-----"):
        break
    p = l.split()
    if len(p) < 20:
        continue
    try:
        ev[p[0]] = (int(p[1]), float(p[3]), int(p[-10]))
    except ValueError:
        continue
total = 1429.0
for name, (c, t, pct) in sorted(ev.items(), key=lambda kv: -kv[1][1]):
    if t > 5:
        print(f"{name:24s} count {c:7d}  max time {t:8.1f} s  {100 * t / total:5.1f}%")
