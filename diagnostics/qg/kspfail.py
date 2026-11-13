"""KSP iterations per Newton iteration over the steps before a failure, with the Jacobian age inferred from
the reuse rule of aneurismFSI.solve (reassembled at Newton iteration l >= 1 when r_l > gamma * r_(l-1)).
Usage: python3 kspfail.py LOG [num_steps] [gamma]"""
import re
import sys

path = sys.argv[1]
num = int(sys.argv[2]) if len(sys.argv) > 2 else 40
gamma = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
text = open(path).read()
blocks = re.split(r"\nt = ([\d.]+)\n", text)
steps = []
for t, body in zip(blocks[1::2], blocks[2::2]):
    its, res, conv = [], [], []
    for m in re.finditer(
        r"Linear solver_ solve (converged|did not converge) due to (\w+) iterations (\d+)"
        r"|Newton iteration (\d+): r \(atol\) = ([\d.e+-]+)",
        body,
    ):
        if m.group(1):
            its.append(int(m.group(3)))
            conv.append(m.group(2).replace("CONVERGED_", "").replace("DIVERGED_", "!"))
        else:
            res.append(float(m.group(5)))
    steps.append((t, its, conv, res))

# Jacobian age: steps since the last reassembly. Reassembly at Newton iteration l >= 1 if r_l > gamma r_(l-1);
# the solve after Newton iteration l uses the Jacobian assembled (or not) at x_l.
age = None
rows = []
for t, its, conv, res in steps:
    ages = []
    for k in range(len(its)):
        if k >= 1 and k < len(res) and res[k] > gamma * res[k - 1]:
            age = 0
        ages.append("?" if age is None else str(age))
    rows.append((t, its, conv, res, ages))
    if age is not None:
        age += 1
    if any(c.startswith("!") for c in conv):
        break
print(f"{path}: {len(steps)} steps; last {num} (its/reason, age of J in steps at each solve, r per Newton it)")
for t, its, conv, res, ages in rows[-num:]:
    solves = " ".join(f"{i}{'' if c in ('RTOL', 'ATOL') else c}[{a}]" for i, c, a in zip(its, conv, ages))
    print(f"t={t}  {solves:40s}  r: " + " ".join(f"{r:.1e}" for r in res))
all_its = [i for _, its, _, _, _ in rows for i in its]
print(f"overall: {len(all_its)} solves, mean {sum(all_its) / len(all_its):.1f}, max {max(all_its)}, "
      f">100: {sum(i > 100 for i in all_its)}, >150: {sum(i > 150 for i in all_its)}")
