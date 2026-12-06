"""Compare the runs of jobs/experiments/pc_block_swap_twin.sh: Newton and FGMRES counts, the FGMRES iterations per
decade of residual reduction, Jacobian assemblies and step times, one row per run.

    python jobs/experiments/pc_block_swap_summary.py ~/aneurismFSI/logs/pcswap_twin_*.txt

Each argument is a run's Slurm log (or, with LOCAL=1, its log in RUNS/logs). The Newton log is found from the
``newton_log_path`` of the solve() call the job script echoes. FGMRES iterations per decade: for the l-th linear
solve of a step, with r_l the residual of Newton iterate l, iterations / log10(r_l / max(rtol r_l, atol)); solves
with less than 0.3 decades to go are left out. ``atol`` is the mass tolerance of the twin, 1e-7 Q (--atol). The
first step, which assembles the first Jacobian and sets up the preconditioner, is left out of the step times; the
assemblies count it.
"""

import argparse
import re
from pathlib import Path

import numpy as np

STEP = re.compile(r"^t = ([0-9.]+)\s*$")
LINEAR = re.compile(r"Linear solver_ solve (?:converged|diverged) due to (\w+) iterations (\d+)")
STEP_TIME = re.compile(r"step time ([0-9.]+) s")
NEWTON_LOG = re.compile(r'newton_log_path="([^"]+)"')


def read_slurm_log(path):
    """Steps of a Slurm log: {t: (FGMRES iterations per solve, reasons, step time)}, and the Newton log path."""
    steps, newton_log, t, its, reasons = {}, None, None, [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        if newton_log is None and (m := NEWTON_LOG.search(line)):
            newton_log = m.group(1)
        if m := STEP.match(line):
            t, its, reasons = round(float(m.group(1)), 6), [], []
        elif t is not None and (m := LINEAR.search(line)):
            reasons.append(m.group(1))
            its.append(int(m.group(2)))
        elif t is not None and (m := STEP_TIME.search(line)):
            steps[t] = (its, reasons, float(m.group(1)))
            t = None
    return steps, newton_log


def read_newton_log(path):
    """{t: rows (iterate, assembled, |R|, |R_v|, |R_p|) sorted by iterate}."""
    steps = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            continue
        f = line.split()
        steps.setdefault(round(float(f[0]), 6), []).append((int(f[1]), int(f[2]), *map(float, f[4:7])))
    return {t: sorted(rows) for t, rows in steps.items()}


def summarise(path, rtol, atol):
    steps, newton_path = read_slurm_log(path)
    if not steps or newton_path is None or not Path(newton_path).is_file():
        return None
    newton = read_newton_log(newton_path)
    times = sorted(steps)
    newton_its, solves, first, rates, assemblies, step_times, reductions = [], [], [], [], 0, [], {}
    for i, t in enumerate(times):
        its, _, step_time = steps[t]
        rows = newton.get(t, [])
        newton_its.append(len(its))
        solves += its
        if its:
            first.append(its[0])
        assemblies += sum(row[1] for row in rows)
        if i > 0:
            step_times.append(step_time)
        for k, iterations in enumerate(its):
            if k < len(rows):
                r = rows[k][2]
                decades = np.log10(r / max(rtol * r, atol))
                if decades >= 0.3:
                    rates.append(iterations / decades)
        for k in range(1, len(rows)):
            reductions.setdefault(k, []).append(rows[k - 1][2] / rows[k][2])
    run = Path(newton_path).name.removesuffix("_newton.txt")
    return {
        "run": run,
        "steps": len(times),
        "t": f"{times[0]:.4f}-{times[-1]:.4f}",
        "Newton/step": np.mean(newton_its),
        "FGMRES/solve": np.mean(solves) if solves else np.nan,
        "1st solve": np.mean(first) if first else np.nan,
        "its/decade": np.median(rates) if rates else np.nan,
        "assemblies": assemblies,
        "s/step": np.mean(step_times) if step_times else np.nan,
        "|R| reduction by Newton it": " ".join(f"{np.median(reductions[k]):.3g}" for k in sorted(reductions)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-4, help="FGMRES rtol (default 1e-4)")
    parser.add_argument("--atol", type=float, default=3.57524e-13, help="FGMRES atol, the mass tolerance 1e-7 Q")
    args = parser.parse_args()
    rows = [row for path in args.logs if (row := summarise(path, args.rtol, args.atol)) is not None]
    if not rows:
        raise SystemExit("No run with steps and a Newton log")
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for row in rows:
        cells = [f"{value:.2f}" if isinstance(value, float) else str(value) for value in row.values()]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
