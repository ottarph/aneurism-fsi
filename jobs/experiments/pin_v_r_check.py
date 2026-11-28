"""Check the pin_v_r test (jobs/experiments/pin_v_r.sh) on VTKHDF snapshots, with h5py and numpy only.

The nodes of a snapshot are split as aneurismFSI.solve splits them for MUMPS_ON_SOLID and pin_v_r: the nodes of solid
cells farther than ``--margin`` from the elastic wall (outside the FSI sphere grown by the margin, or inside the rigid
slabs at the openings shrunk by it) are v_r; the other solid nodes are the elastic wall with the margin, "wall". "band"
is the part of v_r within 1 mm of the wall, where pinning v_r changes the support of the elastic wall most.

    python pin_v_r_check.py MESH.xdmf SNAPSHOT.vtkhdf [--start START.vtkhdf] [--reference REF.vtkhdf] [--margin 1e-3]

- Always: max and RMS of |u| and |v| on v_r, band and wall: how far the dofs inside the rigid wall move when free.
- ``--start``: the snapshot the run started from. Max |u - u_start| and |v| on v_r, which pin_v_r holds at 0 exactly.
- ``--reference``: the same time of a run with v_r free. Max |u - u_ref| on the wall, relative to max |u_ref| there,
  and the same for v and for p on the fluid nodes.

Nodes are matched between files by their coordinates, so the files may come from different partitions.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from boundary_tags import CellTag, read_tag_info  # noqa: E402


def read_snapshot(path):
    with h5py.File(path, "r") as f:
        mesh = f["VTKHDF/mesh"]
        points = mesh["Points"][...]
        connectivity = mesh["Connectivity"][...]
        offsets = mesh["Offsets"][...]
        cell_tags = mesh["CellData/cell_tags"][...].ravel()
        data = {name: mesh[f"PointData/{name}"][...] for name in ("u", "v", "p")}
    nodes_per_cell = np.diff(offsets)
    if not np.all(nodes_per_cell == nodes_per_cell[0]):
        raise ValueError(f"{path}: cells of different sizes")
    cells = connectivity.reshape(-1, nodes_per_cell[0])
    solid = np.zeros(len(points), dtype=bool)
    solid[np.unique(cells[cell_tags == CellTag.SOLID])] = True
    fluid = np.zeros(len(points), dtype=bool)
    fluid[np.unique(cells[cell_tags == CellTag.FLUID])] = True
    return points, solid, fluid, data


def near_elastic_wall(tag_info, points, margin):
    """aneurismFSI.solve's near_elastic_wall."""
    region = tag_info.opening_region()
    if region is None:
        distance = np.linalg.norm(points - np.asarray(tag_info.fsi_center), axis=1)
        return distance <= tag_info.fsi_radius + margin
    return ~region.contains(points, shrink=margin)


def match(points, other_points, path):
    """The index into ``other_points`` of each of ``points``."""
    distance, index = cKDTree(other_points).query(points)
    scale = np.ptp(points, axis=0).max()
    if distance.max() > 1e-9 * scale:
        raise ValueError(f"{path}: {np.sum(distance > 1e-9 * scale)} nodes have no match")
    return index


def stats(values):
    norm = np.linalg.norm(values.reshape(len(values), -1), axis=1)
    return norm.max(initial=0.0), np.sqrt(np.mean(norm**2)) if len(norm) else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", help="the tagged mesh's XDMF file, next to its _tags.json")
    parser.add_argument("snapshot")
    parser.add_argument("--start")
    parser.add_argument("--reference")
    parser.add_argument("--margin", type=float, default=1.0e-3)
    args = parser.parse_args()

    tag_info = read_tag_info(args.mesh)
    points, solid, fluid, data = read_snapshot(args.snapshot)
    near = near_elastic_wall(tag_info, points, args.margin)
    near_band = near_elastic_wall(tag_info, points, args.margin + 1.0e-3)
    groups = {"v_r": solid & ~near, "band": solid & ~near & near_band, "wall": solid & near}
    print(f"{args.snapshot}: {len(points)} nodes, " + ", ".join(f"{k} {np.sum(m)}" for k, m in groups.items()))
    for name, mask in groups.items():
        (u_max, u_rms), (v_max, v_rms) = stats(data["u"][mask]), stats(data["v"][mask])
        print(f"  {name:5s} |u| max {u_max:.4e} rms {u_rms:.4e} m   |v| max {v_max:.4e} rms {v_rms:.4e} m/s")

    if args.start:
        start_points, _, _, start = read_snapshot(args.start)
        index = match(points, start_points, args.start)
        mask = groups["v_r"]
        du = stats(data["u"][mask] - start["u"][index][mask])[0]
        dv = stats(data["v"][mask])[0]
        print(f"  against the start {args.start}: on v_r max |u - u_start| {du:.4e} m, max |v| {dv:.4e} m/s")

    if args.reference:
        ref_points, _, _, ref = read_snapshot(args.reference)
        index = match(points, ref_points, args.reference)
        wall, fluid_only = groups["wall"], fluid & ~solid
        for name, mask in (("u", wall), ("v", wall), ("p", fluid_only)):
            this, other = data[name][mask], ref[name][index][mask]
            diff, scale = stats(this - other)[0], stats(other)[0]
            where = "wall" if name != "p" else "fluid"
            print(
                f"  against {args.reference}: {name} on the {where}: max diff {diff:.4e}, max |ref| {scale:.4e}, "
                f"relative {diff / scale:.3e}"
            )
        band = groups["band"]
        diff, scale = stats(data["u"][band] - ref["u"][index][band])[0], stats(ref["u"][index][band])[0]
        print(f"  u on the band: max diff {diff:.4e}, max |ref| {scale:.4e}")


if __name__ == "__main__":
    main()
