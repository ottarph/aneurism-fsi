"""Per-rank partition counts (partition_counts.py) against per-rank busy time per stage (-log_view detail)."""
import collections, io, re, sys
import numpy as np
counts_path, detail_path = sys.argv[1], sys.argv[2]
lines = open(counts_path).read().splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("rank,"))
end = next(i for i, l in enumerate(lines) if l.startswith("Partition over"))
c = np.genfromtxt(io.StringIO("\n".join(lines[start:end])), delimiter=",", names=True)
pat = re.compile(r'^Stages\["([^"]+)"\]\["([^"]+)"\]\[(\d+)\] = \{(.*)\}$')
d = collections.defaultdict(dict)
fl = collections.defaultdict(dict)
for line in open(detail_path):
    m = pat.match(line.strip())
    if m:
        st, ev, r, body = m.groups()
        d[(st, ev)][int(r)] = float(re.search(r'"time" : ([0-9.e+-]+)', body).group(1))
        fl[(st, ev)][int(r)] = float(re.search(r'"flop" : ([0-9.e+-]+)', body).group(1))
n = len(c)
arr = lambda st, ev, D=d: np.array([D[(st, ev)].get(r, 0.0) for r in range(n)])
WAITS = ["VecScatterEnd", "VecNorm", "VecMDot", "VecDot", "MatAssemblyEnd"]
busy = {st: arr(st, "summary") - sum(arr(st, e) for e in WAITS if (st, e) in d) for st in ["Time step solve", "Residual", "Jacobian"]}
solid, fluid = c["solid_cells"], c["fluid_cells"]
print("rank  fluid  solid  vdofs ghosts inlet | solve busy  residual busy  MatMult  MatSolve  PCApplyOnBlocks")
mm, ms, pb = arr("Time step solve", "MatMult"), arr("Time step solve", "MatSolve"), arr("Time step solve", "PCApplyOnBlocks")
for r in np.argsort(busy["Time step solve"])[::-1]:
    print(f"{r:4d} {fluid[r]:6.0f} {solid[r]:6.0f} {c['v_dofs'][r]:6.0f} {c['ghost_v_dofs'][r]:6.0f} {c['INLET_facets'][r]:5.0f} |"
          f" {busy['Time step solve'][r]:8.1f} {busy['Residual'][r]:12.1f} {mm[r]:9.1f} {ms[r]:8.1f} {pb[r]:9.1f}")
def corr(a, b): return np.corrcoef(a, b)[0, 1]
print("\ncorrelation over the 56 ranks:")
for name, x in [("solid cells", solid), ("fluid cells", fluid), ("v dofs", c["v_dofs"]), ("ghost v dofs", c["ghost_v_dofs"])]:
    print(f"  {name:13s}: solve busy {corr(x, busy['Time step solve']):+.2f}, MatMult {corr(x, mm):+.2f}, "
          f"MatSolve {corr(x, ms):+.2f}, PCApplyOnBlocks {corr(x, pb):+.2f}, residual busy {corr(x, busy['Residual']):+.2f}")
mmf = arr("Time step solve", "MatMult", fl)
print(f"  MatMult flops vs MatMult time: {corr(mmf, mm):+.2f}; flops vs solid cells {corr(mmf, solid):+.2f}")
top = np.argsort(busy["Time step solve"])[::-1][:8]
print(f"\nranks 0-7: solid mean {solid[:8].mean():.0f}, others {solid[8:].mean():.0f}; fluid {fluid[:8].mean():.0f} vs {fluid[8:].mean():.0f}")
print(f"8 busiest in the solve: {sorted(top.tolist())}")
