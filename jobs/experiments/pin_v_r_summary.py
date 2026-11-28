"""Summarize job logs of aneurismFSI.py (jobs/fsi/aneurismFSI.sh): per run, the mean FGMRES iterations of the first
linear solve of each step, the mean per solve, the mean step time over the steps after the first (which holds the
set-up and the first factorization) and the Newton solves per step. Used for jobs/experiments/pin_v_r.sh.

    python pin_v_r_summary.py LOG [LOG ...]
    python pin_v_r_summary.py --qoi QOI.txt REFERENCE_QOI.txt

With --qoi, the QoI files of two runs (aneurismFSI's qoi/<run>.txt) are compared over the times they share: per
column, max_t |q - q_ref| / max_t |q_ref|, and both values at the last shared time.
"""

import re
import sys

import numpy as np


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


def compare_qois(path, reference_path):
    with open(path) as f:
        names = f.readline().lstrip("#").split()
    run, reference = np.loadtxt(path), np.loadtxt(reference_path)
    times, i, j = np.intersect1d(np.round(run[:, 0], 8), np.round(reference[:, 0], 8), return_indices=True)
    run, reference = run[i], reference[j]
    print(f"{path} against {reference_path}: {len(times)} shared times, t = {times[0]:g} to {times[-1]:g}")
    for k, name in enumerate(names[1:], start=1):
        scale = np.abs(reference[:, k]).max()
        difference = np.abs(run[:, k] - reference[:, k])
        print(
            f"  {name:16s} max |diff| / max |ref| {difference.max() / scale:.2e}   at the end {run[-1, k]:.6e} "
            f"against {reference[-1, k]:.6e}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "--qoi":
        compare_qois(sys.argv[2], sys.argv[3])
    else:
        for path in sys.argv[1:]:
            print(summarize(path))
