"""Summarize job logs of aneurismFSI.py (jobs/fsi/aneurismFSI.sh): per run, the mean FGMRES iterations of the first
linear solve of each step, the mean per solve, the mean step time over the steps after the first (which holds the
set-up and the first factorization) and the Newton solves per step. Used for jobs/experiments/pin_v_r.sh.

    python pin_v_r_summary.py LOG [LOG ...]
"""

import re
import sys


def summarize(path):
    first_solve, step_times, iterations, solves, in_step = [], [], 0, 0, False
    with open(path) as f:
        for line in f:
            if line.startswith("t = "):
                in_step = True
            elif in_step and "Linear solver_ solve converged" in line:
                first_solve.append(int(line.split()[-1]))
                in_step = False
            elif m := re.match(r"\s*step time ([\d.]+) s, linear iterations (\d+) in (\d+) solves", line):
                step_times.append(float(m[1]))
                iterations += int(m[2])
                solves += int(m[3])
    if not step_times:
        return f"{path}: no steps"
    later = step_times[1:] or step_times
    return (
        f"{path}: {len(step_times)} steps, first-solve FGMRES {sum(first_solve) / len(first_solve):.1f}, "
        f"FGMRES per solve {iterations / solves:.1f}, solves per step {solves / len(step_times):.2f}, "
        f"s/step after the first {sum(later) / len(later):.2f}"
    )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(summarize(path))
