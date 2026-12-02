"""Extract the wall's two-step oscillation from a follower_nan_replay.py run, for plotting on a workstation.

Reads the run's ``iterates.vtkhdf`` and ``dumps.txt``, takes the converged state (last Newton iterate) of the
last two steps dumped, and writes an npz of the solid cells only (renumbered points, 10-node VTK Lagrange
tetrahedra, VTK cell type 71, as the file holds them) with, at their nodes:

- ``sawtooth`` = |v_n - v_{n-1}| / 2, the amplitude of the part of the velocity that flips sign every step;
- ``mean_v`` = |v_n + v_{n-1}| / 2, the part that does not;
- ``u``, the displacement of step n.

The nodes with the largest |v - v_old| at the last dump, from the run's per-rank worst-node dumps (``worst/``), are
added as ``hot_coords`` and ``hot_dv``.

Usage: python follower_nan_extract.py <run folder> <output npz>
"""

import sys
from pathlib import Path

import h5py
import numpy as np

SOLID = 2


def main():
    run, target = Path(sys.argv[1]), Path(sys.argv[2])
    dumps = np.loadtxt(run / "dumps.txt", dtype=str, ndmin=2)
    converged = {}
    for stamp, t, _ in dumps:
        converged[t] = int(stamp)  # the last iterate of each step wins
    times = sorted(converged, key=float)[-2:]
    stamps = [converged[t] for t in times]
    with h5py.File(run / "iterates.vtkhdf", "r") as f:
        mesh = f["VTKHDF/mesh"]
        points = mesh["Points"][:]
        connectivity = mesh["Connectivity"][:]
        offsets = mesh["Offsets"][:]
        tags = mesh["CellData/cell_tags"][:, 0]
        n = mesh["NumberOfPoints"][0]
        steps = f["VTKHDF/Steps"]
        fields = {}
        for name in ("u", "v"):
            start = steps[f"PointDataOffsets/{name}"][:]
            fields[name] = [mesh[f"PointData/{name}"][start[s] : start[s] + n] for s in stamps]
    if np.any(np.diff(offsets) != 10):
        raise ValueError("expected 10-node tetrahedra")
    cells = connectivity.reshape(-1, 10)[tags == SOLID]
    used, renumbered = np.unique(cells, return_inverse=True)
    v_previous, v_now = fields["v"]
    hot_coords, hot_dv = [], []
    last = dumps[-1][0]
    for path in sorted((run / "worst").glob(f"dump{int(last):03d}-rank*.npz")):
        with np.load(path) as worst:
            hot_coords.append(worst["dv_coords"])
            hot_dv.append(worst["dv_values"])
    hot_coords, hot_dv = np.concatenate(hot_coords), np.concatenate(hot_dv)
    order = np.argsort(-np.nan_to_num(hot_dv, nan=-1.0))[:40]
    np.savez(
        target,
        points=points[used],
        tets=renumbered.reshape(-1, 10).astype(np.int64),
        sawtooth=np.linalg.norm(v_now - v_previous, axis=1)[used] / 2,
        mean_v=np.linalg.norm(v_now + v_previous, axis=1)[used] / 2,
        u=fields["u"][1][used],
        times=np.array([float(t) for t in times]),
        hot_coords=hot_coords[order],
        hot_dv=hot_dv[order],
    )
    print(f"steps {times}, {cells.shape[0]} solid cells, {used.size} points -> {target}")


if __name__ == "__main__":
    main()
