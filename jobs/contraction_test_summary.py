"""Summarize the runs of jobs/contraction_test.sh: per mesh, the Newton iterations per step and the
contraction ||R_(k+1)|| / ||R_k|| of J_0, from the Newton logs, against the mesh size.

    python jobs/contraction_test_summary.py [--runs ~/aneurismFSI/runs] [--prefix ctest] [--repo .]

The first SKIP steps are left out: the first step after the checkpoint meets a jump of the state (on
100k its initial residual was 5.7 against 1.3e-3 in the next step, in a test on 8 ranks), as the
checkpoints of the full runs come with a plug inflow. The first iteration of a step starts from the
previous step without a prediction, so its contraction is reported apart from the later ones. The
later contractions leave out the iterations whose new residual is below FLOOR times the step's
initial residual, a guard against round-off: in the test, the contraction stayed steady down to the
relative tolerance of 1e-9. The mesh size h is relative to the coarsest mesh found, from the number
of cells, h ~ N^(-1/3). As a reference, the spectral radius of J_0^-1 N on the 2D FSI2 meshes
followed the CFL number about as (dt / h)^0.25 (fenicsx_fsi_solver,
notes/newton-mesh-refinement/report.md); at a fixed dt, that predicts a growth of h^-0.25.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from xfsi_solver.tools.newton_log import read_newton_log

MESHES = ("100k", "200k", "400k", "600k", "800k")
SKIP = 1
FLOOR = 1.0e-11
CELLS_RE = re.compile(r'NumberOfElements="(\d+)"')


def num_cells(xdmf: Path) -> int:
    return int(CELLS_RE.search(xdmf.read_text()).group(1))


def contractions(path: Path) -> dict:
    rows = read_newton_log(path)
    it, res = rows["it"], rows["residual"]
    starts = np.flatnonzero(it == 0)
    ends = np.append(starts[1:], len(rows))
    starts, ends = starts[SKIP:], ends[SKIP:]
    first, later, iterations = [], [], []
    for start, end in zip(starts, ends, strict=True):
        r = res[start:end]
        iterations.append(len(r) - 1)
        if len(r) > 1:
            first.append(r[1] / r[0])
        later += [r[k + 1] / r[k] for k in range(1, len(r) - 1) if r[k + 1] > FLOOR * r[0]]
    return {"steps": len(starts), "iterations": np.array(iterations), "first": np.array(first),
            "later": np.array(later)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path.home() / "aneurismFSI" / "runs")
    parser.add_argument("--prefix", default="ctest")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()

    found = []
    print(f"{'mesh':>5} {'cells':>8} {'h':>5} {'steps':>5} {'its/step':>8} {'max its':>7} {'first':>9} "
          f"{'later: median':>13} {'IQR':>19} {'n':>5} {'h^-0.25':>7}")  # fmt: skip
    h_ref = None
    for mesh in MESHES:
        name = f"{args.prefix}_{mesh}"
        log = args.runs / name / "qoi" / f"{name}_newton.txt"
        if not log.exists():
            print(f"{mesh:>5} no Newton log at {log}")
            continue
        h = num_cells(args.repo / "new_meshes" / f"final_mesh_{mesh}_tagged.xdmf") ** (-1.0 / 3.0)
        h_ref = h_ref or h
        c = contractions(log)
        q = np.percentile(c["later"], [25, 50, 75]) if len(c["later"]) else [np.nan] * 3
        print(f"{mesh:>5} {round(h ** -3):>8} {h / h_ref:5.3f} {c['steps']:>5} {c['iterations'].mean():8.2f} "
              f"{c['iterations'].max():>7} {np.median(c['first']):9.2e} {q[1]:13.2e} [{q[0]:.2e}, {q[2]:.2e}] "
              f"{len(c['later']):>5} {(h / h_ref) ** -0.25:7.3f}")  # fmt: skip
        found.append((h / h_ref, q[1]))
    if len(found) >= 2:
        h, rate = np.array(found).T
        slope = np.polyfit(np.log(h), np.log(rate), 1)[0]
        print(f"Later contraction against h: about h^{slope:.2f} (a fit over {len(found)} meshes)")


if __name__ == "__main__":
    main()
