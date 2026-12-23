"""The hemodynamic indices on the time-mean shape of the wall:

    python mean_wall_shape.py <vaspx run folder> <hemodynamic_indices.vtkhdf> <out.vtkhdf> --start 0.951 --end 1.902

VaSP's ``hemodynamic_indices.vtkhdf`` holds the wall in the run's reference shape, which is the pre-deformed mesh, so
maps drawn from it show the unloaded wall. This writes a copy whose points are moved by the displacement averaged over
[start, end] (trapezoidal rule over every ``--stride``-th output step); the indices themselves are unchanged. The wall
points are P2 nodes of the output and are found by their coordinates.
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

MESH = "VTKHDF/mesh"


def read_step(job):
    """The displacement at the wall points ``nodes`` (sorted) of one step, which starts at ``offset``."""
    path, offset, nodes = job
    first, last = nodes[0], nodes[-1] + 1
    with h5py.File(path, "r") as f:
        return f[f"{MESH}/PointData/displacement"][offset + first : offset + last][nodes - first]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("hemo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()

    # Every step in the interval; a later (restarted) file replaces the steps it repeats
    steps = {}
    for path in (args.folder / "inputs.txt").read_text().split():
        path = path if Path(path).is_absolute() else str(args.folder / path)
        with h5py.File(path, "r") as f:
            times = f[f"{MESH}/Steps/Values"][:]
            offsets = f[f"{MESH}/Steps/PointDataOffsets/displacement"][:]
        steps = {t: s for t, s in steps.items() if t < times[0] - 1e-9}
        steps.update({t: (path, o) for t, o in zip(times, offsets)})
    times = np.array(sorted(t for t in steps if args.start - 1e-9 <= t <= args.end + 1e-9))
    times = np.unique(np.append(times[:: args.stride], times[-1]))
    weights = np.zeros(len(times))
    weights[:-1] += np.diff(times) / 2
    weights[1:] += np.diff(times) / 2
    weights /= weights.sum()

    with h5py.File(args.hemo, "r") as f:
        wall = f[f"{MESH}/Points"][:]
    with h5py.File(steps[times[0]][0], "r") as f:
        points = f[f"{MESH}/Points"][: int(f[f"{MESH}/NumberOfPoints"][0])]
    distance, nodes = cKDTree(points).query(wall)
    assert distance.max() < 1e-9, f"wall points up to {distance.max():.2e} m from the output's nodes"
    nodes, inverse = np.unique(nodes, return_inverse=True)

    mean = np.zeros((len(nodes), 3))
    with ProcessPoolExecutor(args.processes) as pool:
        jobs = [(*steps[t], nodes) for t in times]
        for w, u in zip(weights, pool.map(read_step, jobs)):
            mean += w * u
    mean = mean[inverse]

    shutil.copyfile(args.hemo, args.out)
    with h5py.File(args.out, "r+") as f:
        f[f"{MESH}/Points"][...] = wall + mean

    size = np.linalg.norm(mean, axis=1) * 1e3
    centre = json.loads((args.folder / "parameters.json").read_text())["fsi_region"]
    sac = np.linalg.norm(wall - centre[:3], axis=1) < centre[3]
    print(f"{len(times)} steps, t = {times[0]:.4f} to {times[-1]:.4f}; {len(nodes)} wall nodes")
    print(f"|mean displacement| [mm], sac sphere: median {np.median(size[sac]):.3f}, max {size[sac].max():.3f}; "
          f"whole wall max {size.max():.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
