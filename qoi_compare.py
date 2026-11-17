# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Compare the aneurysm QoIs (aneurysm_qoi.py) of several runs over a time window, e.g. the second cycle:

    python qoi_compare.py --window 0.951 1.902 --reference 800k \\
        800k=<run>/qoi/<run>.txt 400k=<run>/qoi/<run>.txt 200k=<run>/qoi/<run>.txt \\
        [--plot figure.png] [--newton]

For each QoI, and for |F|, the magnitude of the force, prints per run the mean, minimum and maximum over the
window, and against the reference run:

- ``max diff``: max_t |q(t) - q_ref(t)| / max_t |q_ref(t)|, on the time steps of the reference (other runs
  are interpolated linearly in time onto them);
- ``mean diff``: (mean q - mean q_ref) / mean |q_ref|, the difference of the time means.

Runs on different reference meshes (the imaged mesh and a predeformed one) measure the displacements from
different configurations. ``--dome-node LABEL=X,Y,Z`` adds (node - DOME_POINT) . DOME_NORMAL (aneurysm_qoi.py) to
``u_n`` of that run, with the dome node its log prints, so that ``u_n`` becomes the normal position of the dome
relative to the dome point. ``--shift LABEL:QOI=VALUE`` adds a constant to a QoI, e.g. to ``dV`` the volume
between the imaged and the predeformed wall from ``predeform_check.py volume``, so that ``dV`` becomes the volume
change relative to the imaged mesh.

With ``--newton``, also the Newton iterations per step and the Jacobian assemblies over the window, from
``<qoi>_newton.txt`` next to each QoI file. With ``--plot``, the QoIs of every run over the window in one figure.
"""

import argparse
from pathlib import Path

import numpy as np

QOIS = ("u_n", "dV", "wss_mean", "wss_max", "p_mean", "F", "F_x", "F_y", "F_z")


def read_qoi(path):
    """The QoI file as a dict of columns, with ``F`` = |(F_x, F_y, F_z)| added."""
    with open(path) as f:
        names = f.readline().lstrip("#").split()
    data = np.loadtxt(path, ndmin=2)
    columns = {name: data[:, i] for i, name in enumerate(names)}
    columns["F"] = np.sqrt(columns["F_x"] ** 2 + columns["F_y"] ** 2 + columns["F_z"] ** 2)
    return columns


def window_mask(t, window):
    eps = 1e-9 * max(1.0, abs(window[1]))
    return (t >= window[0] - eps) & (t <= window[1] + eps)


def compare(runs, reference, window, qois=QOIS):
    """``runs``: {label: columns}. Returns {qoi: {label: (mean, min, max, max diff, mean diff)}}."""
    ref = runs[reference]
    t_ref = ref["t"][window_mask(ref["t"], window)]
    result = {}
    for q in qois:
        q_ref = ref[q][window_mask(ref["t"], window)]
        scale_max, scale_mean = np.abs(q_ref).max(), np.abs(q_ref).mean()
        result[q] = {}
        for label, columns in runs.items():
            mask = window_mask(columns["t"], window)
            values = columns[q][mask]
            on_ref = np.interp(t_ref, columns["t"], columns[q])
            result[q][label] = (
                values.mean(),
                values.min(),
                values.max(),
                np.abs(on_ref - q_ref).max() / scale_max,
                (values.mean() - q_ref.mean()) / scale_mean,
            )
    return result


def dome_offset(node):
    """(node - DOME_POINT) . DOME_NORMAL: the normal position of a dome node relative to the dome point."""
    from aneurysm_qoi import DOME_NORMAL, DOME_POINT

    return float((np.asarray(node) - DOME_POINT) @ DOME_NORMAL)


def newton_stats(path, window):
    """Newton iterations per step, the largest, and the Jacobian assemblies, of the steps in the window."""
    # Columns t, it, assembled (1 if the Jacobian of the step to this iterate was assembled anew), ...
    data = np.loadtxt(path, ndmin=2)
    rows = data[window_mask(data[:, 0], window)]
    steps, counts = np.unique(rows[:, 0], return_counts=True)
    its = counts - 1  # the row of iteration 0 is the initial residual
    return len(steps), its.mean(), its.max(), int(rows[:, 2].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", metavar="LABEL=QOI_FILE")
    parser.add_argument("--window", type=float, nargs=2, required=True, metavar=("T0", "T1"))
    parser.add_argument("--reference", help="label of the reference run (default: the first)")
    parser.add_argument("--plot", help="write a figure of the QoIs over the window to this file")
    parser.add_argument("--newton", action="store_true", help="also the Newton statistics")
    parser.add_argument("--dome-node", action="append", default=[], metavar="LABEL=X,Y,Z")
    parser.add_argument("--shift", action="append", default=[], metavar="LABEL:QOI=VALUE")
    args = parser.parse_args()
    paths = dict(run.split("=", 1) for run in args.runs)
    runs = {label: read_qoi(path) for label, path in paths.items()}
    for item in args.dome_node:
        label, node = item.split("=", 1)
        runs[label]["u_n"] = runs[label]["u_n"] + dome_offset([float(c) for c in node.split(",")])
    for item in args.shift:
        target, value = item.split("=", 1)
        label, q = target.split(":", 1)
        runs[label][q] = runs[label][q] + float(value)
    reference = args.reference or next(iter(runs))
    result = compare(runs, reference, args.window)
    print(f"Window [{args.window[0]}, {args.window[1]}], reference {reference}")
    width = max(len(label) for label in runs)
    for q, rows in result.items():
        print(f"{q}:")
        for label, (mean, lo, hi, max_diff, mean_diff) in rows.items():
            print(
                f"  {label:{width}s} mean {mean: .5e}, min {lo: .5e}, max {hi: .5e}; "
                f"max diff {100 * max_diff:7.3f}%, mean diff {100 * mean_diff:+7.3f}%"
            )
    if args.newton:
        print("Newton: steps, iterations per step (mean, max), Jacobian assemblies")
        for label, path in paths.items():
            newton = Path(path).with_name(Path(path).stem + "_newton.txt")
            if newton.exists():
                steps, mean, most, assembled = newton_stats(newton, args.window)
                print(f"  {label:{width}s} {steps} steps, {mean:.2f} / {most} its, {assembled} assemblies")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        qois = ("u_n", "dV", "wss_mean", "wss_max", "p_mean", "F")
        fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
        for ax, q in zip(axes.ravel(), qois, strict=True):
            for label, columns in runs.items():
                mask = window_mask(columns["t"], args.window)
                ax.plot(columns["t"][mask], columns[q][mask], label=label, lw=1)
            ax.set_title(q)
            ax.set_xlabel("t [s]")
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)


if __name__ == "__main__":
    main()
