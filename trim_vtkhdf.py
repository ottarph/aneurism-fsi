"""Cut a time window out of an aneurismFSI.py VTKHDF output file, without decompressing it.

The point data of the window is copied chunk by chunk as it is stored (compressed), from the chunk that holds the
first row of the first step to the one that holds the last row of the last step, so the copy is fast and its values
are bit for bit those of the source. The step offsets are shifted to the copied rows; the rows of the outermost chunks
that belong to steps outside the window are kept, and nothing points at them. Everything else (mesh, cell data,
metadata) is copied whole. The source is opened read-only.

    python trim_vtkhdf.py <run>/pv/<run>_from_t0.7500.vtkhdf <out>/<same name> --t-min 0.951
    python trim_vtkhdf.py <file> <out> --t-min 0.951 --t-max 1.902

Needs only h5py and numpy.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

MESH = "VTKHDF/mesh"
# Datasets of a grid with one entry per step
PER_STEP = ("NumberOfPoints", "NumberOfCells", "NumberOfConnectivityIds")


def window(times, t_min, t_max, tol=1e-9):
    """First and last index of the steps with t_min <= t <= t_max."""
    keep = np.flatnonzero((times >= t_min - tol) & (times <= t_max + tol))
    if len(keep) == 0:
        raise ValueError(f"No step in [{t_min}, {t_max}]: the file has {times[0]} to {times[-1]}")
    return int(keep[0]), int(keep[-1])


def copy_chunks(source, parent, name, row0, row1):
    """Copy the chunks of ``source`` that hold rows [row0, row1) into a new dataset ``name`` of ``parent``, with
    the same chunks and filters. Returns the source row of the copy's first row."""
    rows = source.chunks[0]
    c0, c1 = row0 // rows, (row1 - 1) // rows
    first = c0 * rows
    num_rows = min(source.shape[0], (c1 + 1) * rows) - first
    target = parent.create_dataset(
        name,
        shape=(num_rows,) + source.shape[1:],
        maxshape=(None,) + source.shape[1:],
        dtype=source.dtype,
        chunks=source.chunks,
        compression=source.compression,
        compression_opts=source.compression_opts,
        shuffle=source.shuffle,
        fletcher32=source.fletcher32,
    )
    tail = (0,) * (source.ndim - 1)
    for c in range(c0, c1 + 1):
        mask, data = source.id.read_direct_chunk((c * rows,) + tail)
        target.id.write_direct_chunk(((c - c0) * rows,) + tail, data, mask)
    for key, value in source.attrs.items():
        target.attrs[key] = value
    return first


def tracks_order(group):
    """Whether ``group`` (or a file) tracks the creation order of its links, as io4dolfinx's groups do."""
    return bool(group.id.get_create_plist().get_link_creation_order())


def new_group(parent, name, source):
    """A group ``name`` of ``parent`` that tracks creation order if ``source`` does. ParaView's VTKHDF reader
    iterates the groups by creation order and reads no point data from a group without that index."""
    return parent.create_group(name, track_order=tracks_order(source))


def _copy_steps(source, target, k0, k1, shifts):
    """Copy a Steps group with the steps k0..k1, shifting the point data offsets by ``shifts``."""
    for key, value in source.attrs.items():
        target.attrs[key] = value
    target.attrs["NSteps"] = k1 - k0 + 1
    for key, item in source.items():
        if isinstance(item, h5py.Group):
            group = new_group(target, key, item)
            for name, offsets in item.items():
                values = offsets[k0 : k1 + 1]
                if key == "PointDataOffsets":
                    values = values - shifts[name]
                group.create_dataset(name, data=values, maxshape=(None,), chunks=offsets.chunks)
        else:
            target.create_dataset(key, data=item[k0 : k1 + 1], maxshape=(None,), chunks=item.chunks)


def trim(src, dst, t_min=-np.inf, t_max=np.inf):
    """Write the steps of ``src`` in [t_min, t_max] to ``dst``. Returns their times."""
    with h5py.File(src, "r") as s, h5py.File(dst, "w", track_order=tracks_order(s)) as d:
        steps = s[f"{MESH}/Steps"]
        times = steps["Values"][:]
        k0, k1 = window(times, t_min, t_max)
        for key, value in s.attrs.items():
            d.attrs[key] = value
        root = new_group(d, "VTKHDF", s["VTKHDF"])
        for key, value in s["VTKHDF"].attrs.items():
            root.attrs[key] = value
        mesh = new_group(root, "mesh", s[MESH])
        source_mesh = s[MESH]
        for key, value in source_mesh.attrs.items():
            mesh.attrs[key] = value
        shifts = {}
        for key, item in source_mesh.items():
            if key == "PointData":
                group = new_group(mesh, key, item)
                num_points = source_mesh["NumberOfPoints"]
                for name, data in item.items():
                    offsets = steps["PointDataOffsets"][name]
                    row0, row1 = int(offsets[k0]), int(offsets[k1] + num_points[k1])
                    shifts[name] = copy_chunks(data, group, name, row0, row1)
            elif key in PER_STEP:
                mesh.create_dataset(key, data=item[k0 : k1 + 1], maxshape=(None,), chunks=item.chunks)
            elif key != "Steps":
                mesh.copy(item, key)
        _copy_steps(steps, new_group(mesh, "Steps", steps), k0, k1, shifts)
        if "Steps" in s["VTKHDF"]:
            _copy_steps(s["VTKHDF/Steps"], new_group(root, "Steps", s["VTKHDF/Steps"]), k0, k1, shifts)
        for key, item in s["VTKHDF"].items():
            if key not in ("mesh", "Steps"):
                root.copy(item, key)
        if "io4dolfinx" in s:
            d.copy(s["io4dolfinx"], "io4dolfinx")
            for name in d.get("io4dolfinx/mesh/PointData", {}):
                group = d[f"io4dolfinx/mesh/PointData/{name}"]
                indices = group["Steps"][:]
                del group["Steps"]
                kept = indices[(indices >= k0) & (indices <= k1)] - k0
                group.create_dataset("Steps", data=kept, maxshape=(None,), chunks=True)
        return times[k0 : k1 + 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", help="VTKHDF output file of aneurismFSI.py")
    parser.add_argument("dst", help="file to write")
    parser.add_argument("--t-min", type=float, default=-np.inf)
    parser.add_argument("--t-max", type=float, default=np.inf)
    args = parser.parse_args()
    if Path(args.dst).resolve() == Path(args.src).resolve():
        parser.error("dst is src")
    times = trim(args.src, args.dst, args.t_min, args.t_max)
    print(f"{args.dst}: {len(times)} steps, t = {times[0]} to {times[-1]}")


if __name__ == "__main__":
    main()
