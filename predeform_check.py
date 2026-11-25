# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Checks of a mesh from ``vasp-predeform-mesh`` (sub-project 06), with h5py and numpy only.

VaSP's pre-deformation inflates the imaged mesh to the steady state of the mean load (``BCS=predeform``
of jobs/fsi/aneurismFSI.sh), and ``vasp-predeform-mesh`` subtracts the last displacement from the coordinates.
The topology is that of the imaged mesh, so the two are compared cell by cell and vertex by vertex.

**Cell quality**, of the predeformed mesh against the imaged one:

    python predeform_check.py quality meshes/final_mesh_100k.h5 meshes/final_mesh_100k_predeformed.h5

prints, per domain, the smallest signed volume, the smallest ratio of the predeformed to the imaged volume,
the number of inverted cells (a volume of the other sign), and the smallest mean-ratio quality
q = 12 (3 |V|)^(2/3) / sum of the squared edge lengths, 1 for the regular tetrahedron, with its smallest
ratio to that of the imaged cell. It exits with 1 if a cell is inverted or degenerate.

**Error of the one-step inverse** (4778c49:docs/vasp-integration/measurement-caveats.md, item 19). Inflating the
predeformed mesh again with the same load should give back the imaged mesh; it does only to first order. With the
``save_deg=1`` exports (vasp_export.py) of the inflation of the imaged mesh, ``<first>``, and of the predeformed
mesh, ``<second>``:

    python predeform_check.py inverse meshes/final_mesh_100k.h5 meshes/final_mesh_100k_predeformed.h5 \\
        <second> --first <first> [--fsi-region x y z r | --tagged-mesh new_meshes/..._tagged.xdmf]

prints the distance between the inflated predeformed mesh, x_pre + u_2, and the imaged mesh, x, over the
vertices of the FSI wall (the legacy interface, 22, inside the FSI sphere, as boundary_tags.py splits it),
the moving outer wall, and all solid vertices: its maximum and mean, also relative to max |u_1| of the first
inflation, which is the error of not predeforming at all.

**Volume between the imaged and the predeformed wall** (sub-project 08):

    python predeform_check.py volume meshes/final_mesh_200k.h5 <predeformed>.h5 [--fsi-region x y z r]

prints the integral of (x_pre - x) . N over the FSI wall of the imaged mesh, with N out of the fluid, to first
order as the QoI ``dV`` of aneurysm_qoi.py integrates u_f . N. Added to ``dV`` of a run on the predeformed mesh,
it gives the volume change of the sac relative to the imaged mesh, which a run on the imaged mesh measures
directly.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

from vasp_export import FSI_REGION, has_rigid_ends, read_fsi_region

FLUID_ID, SOLID_ID = 1, 2
INTERFACE_ID, OUTER_ID = 22, 33  # the legacy ids of boundary_tags.LegacyFacetTag


def read_mesh(path):
    with h5py.File(path, "r") as f:
        return f["mesh/coordinates"][:], f["mesh/topology"][:].astype(np.int64), f["domains/values"][:]


def signed_volumes(x, cells):
    a, b, c, d = (x[cells[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0


def mean_ratio_quality(x, cells, volumes):
    """12 (3 |V|)^(2/3) / sum of the squared lengths of the six edges: 1 for the regular tetrahedron."""
    squared = sum(np.sum((x[cells[:, i]] - x[cells[:, j]]) ** 2, axis=1) for i in range(4) for j in range(i + 1, 4))
    return 12.0 * (3.0 * np.abs(volumes)) ** (2.0 / 3.0) / squared


def quality(original_path, predeformed_path):
    x, cells, domains = read_mesh(original_path)
    x_pre, cells_pre, domains_pre = read_mesh(predeformed_path)
    if not (np.array_equal(cells, cells_pre) and np.array_equal(domains, domains_pre)):
        raise ValueError(f"{predeformed_path} does not have the cells of {original_path}")
    shift = np.linalg.norm(x_pre - x, axis=1)
    print(f"Vertex shift: max {shift.max():.4e} m, at {np.count_nonzero(shift > 0)} of {len(x)} vertices")
    volume, volume_pre = signed_volumes(x, cells), signed_volumes(x_pre, cells)
    q, q_pre = mean_ratio_quality(x, cells, volume), mean_ratio_quality(x_pre, cells, volume_pre)
    ok = True
    for name, domain in (("fluid", FLUID_ID), ("solid", SOLID_ID), ("all", None)):
        cell = np.ones(len(cells), dtype=bool) if domain is None else domains == domain
        ratio = volume_pre[cell] / volume[cell]
        inverted = np.count_nonzero(ratio <= 0)
        moved = np.any(shift[cells[cell]] > 0, axis=1)
        print(
            f"{name:5s} ({np.count_nonzero(cell)} cells, {np.count_nonzero(moved)} moved): "
            f"min |V| {np.abs(volume[cell]).min():.4e} -> {np.abs(volume_pre[cell]).min():.4e} m^3, "
            f"V_pre / V in [{ratio.min():.4f}, {ratio.max():.4f}], {inverted} inverted; "
            f"min q {q[cell].min():.4f} -> {q_pre[cell].min():.4f}, "
            f"q_pre / q in [{(q_pre[cell] / q[cell]).min():.4f}, {(q_pre[cell] / q[cell]).max():.4f}]"
        )
        ok &= inverted == 0 and np.abs(volume_pre[cell]).min() > 1e-6 * np.abs(volume[cell]).min()
    return ok


def last_displacement(folder):
    """The last step of ``<folder>/Visualization/displacement.h5``, as vasp-predeform-mesh reads it."""
    with h5py.File(Path(folder) / "Visualization" / "displacement.h5", "r") as f:
        return f[f"VisualisationVector/{len(f['VisualisationVector']) - 1}"][:, :]


def wall_vertices(path, fsi_region):
    """The vertices of the FSI wall (legacy interface facets with the midpoint in the sphere, as
    boundary_tags.bc_facet_tags) and of the moving outer wall (outer facets in the sphere)."""
    with h5py.File(path, "r") as f:
        x = f["mesh/coordinates"][:]
        facets = f["boundaries/topology"][:].astype(np.int64)
        values = f["boundaries/values"][:]
    inside = np.linalg.norm(x[facets].mean(axis=1) - np.asarray(fsi_region[:3]), axis=1) <= fsi_region[3]
    tags = (("FSI", INTERFACE_ID), ("outer", OUTER_ID))
    return {name: np.unique(facets[(values == tag) & inside]) for name, tag in tags}


def inverse(original_path, predeformed_path, second, first, fsi_region):
    x, cells, domains = read_mesh(original_path)
    x_pre, _, _ = read_mesh(predeformed_path)
    u_1 = last_displacement(first)
    u_2 = last_displacement(second)
    for name, u in (("first", u_1), ("second", u_2)):
        if u.shape != x.shape:
            raise ValueError(f"The {name} displacement has shape {u.shape}, not {x.shape}: export it with --save-deg 1")
    if not np.allclose(x_pre, x - u_1, rtol=0, atol=1e-12):
        print("Warning: the predeformed mesh is not the imaged mesh minus the first displacement")
    max_u_1 = np.linalg.norm(u_1, axis=1).max()
    error = np.linalg.norm(x_pre + u_2 - x, axis=1)
    print(f"max |u_1| = {max_u_1:.4e} m (first inflation), max |u_2| = {np.linalg.norm(u_2, axis=1).max():.4e} m")
    sets = wall_vertices(original_path, fsi_region)
    sets["solid"] = np.unique(cells[domains == SOLID_ID])
    for name, vertices in sets.items():
        if len(vertices) == 0:
            print(f"{name:6s}: no vertices")
            continue
        e = error[vertices]
        u = np.linalg.norm(u_1[vertices], axis=1)
        print(
            f"{name:6s} ({len(vertices)} vertices): |x_pre + u_2 - x| max {e.max():.4e} m "
            f"({e.max() / max_u_1:.4f} of max |u_1|), mean {e.mean():.4e} m ({e.mean() / max_u_1:.4f}); "
            f"|u_1| there max {u.max():.4e} m, mean {u.mean():.4e} m"
        )


def fsi_facets_out_of_fluid(x, cells, domains, facets, values, fsi_region):
    """The FSI facets of a legacy mesh (interface facets with the midpoint in the sphere), each ordered so that
    its normal (b - a) x (c - a) points out of the fluid cell next to it."""
    center, radius = np.asarray(fsi_region[:3]), fsi_region[3]
    fsi = facets[(values == INTERFACE_ID) & (np.linalg.norm(x[facets].mean(axis=1) - center, axis=1) <= radius)]
    fluid = cells[domains == FLUID_ID]
    # Every face of a fluid cell, with the vertex opposite to it
    faces = np.concatenate([fluid[:, [1, 2, 3]], fluid[:, [0, 2, 3]], fluid[:, [0, 1, 3]], fluid[:, [0, 1, 2]]])
    opposite = np.concatenate([fluid[:, 0], fluid[:, 1], fluid[:, 2], fluid[:, 3]])
    keys = {tuple(face): k for k, face in enumerate(np.sort(faces, axis=1))}
    try:
        rows = np.array([keys[tuple(facet)] for facet in np.sort(fsi, axis=1)])
    except KeyError as missing:
        raise ValueError(f"FSI facet {missing} has no fluid cell next to it") from None
    a, b, c = (x[fsi[:, i]] for i in range(3))
    outward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a - x[opposite[rows]]) > 0
    return np.where(outward[:, None], fsi, fsi[:, [0, 2, 1]])


def volume_shift(original_path, predeformed_path, fsi_region):
    """The integral of (x_pre - x) . N over the FSI wall of the imaged mesh, N out of the fluid: the vertex
    shift is linear on each facet, so its integral is the area times the mean of the three vertices."""
    x, cells, domains = read_mesh(original_path)
    x_pre, _, _ = read_mesh(predeformed_path)
    with h5py.File(original_path, "r") as f:
        facets = f["boundaries/topology"][:].astype(np.int64)
        values = f["boundaries/values"][:]
    fsi = fsi_facets_out_of_fluid(x, cells, domains, facets, values, fsi_region)
    a, b, c = (x[fsi[:, i]] for i in range(3))
    area_normal = 0.5 * np.cross(b - a, c - a)  # area times the unit normal
    shift = (x_pre - x)[fsi].mean(axis=1)
    return float(np.einsum("ij,ij->", shift, area_normal)), float(np.linalg.norm(area_normal, axis=1).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("quality", help="cell quality of the predeformed mesh against the imaged one")
    q.add_argument("original")
    q.add_argument("predeformed")
    i = sub.add_parser("inverse", help="distance of the inflated predeformed mesh to the imaged one")
    i.add_argument("original")
    i.add_argument("predeformed")
    i.add_argument("second", help="save_deg=1 export of the inflation of the predeformed mesh")
    i.add_argument("--first", required=True, help="save_deg=1 export of the inflation of the imaged mesh")
    i.add_argument("--fsi-region", type=float, nargs=4, metavar=("X", "Y", "Z", "R"))
    i.add_argument("--tagged-mesh", help="tagged XDMF mesh whose _tags.json gives the FSI sphere")
    v = sub.add_parser("volume", help="volume between the FSI walls of the imaged and the predeformed mesh")
    v.add_argument("original")
    v.add_argument("predeformed")
    v.add_argument("--fsi-region", type=float, nargs=4, metavar=("X", "Y", "Z", "R"))
    args = parser.parse_args()
    if args.command == "volume":
        shift, area = volume_shift(args.original, args.predeformed, args.fsi_region or FSI_REGION)
        print(f"FSI wall of {area * 1e6:.4f} mm^2: integral of (x_pre - x) . N = {shift:.6e} m^3")
        return
    if args.command == "quality":
        sys.exit(0 if quality(args.original, args.predeformed) else 1)
    if args.tagged_mesh is not None and has_rigid_ends(args.tagged_mesh):
        # These scripts find the FSI wall of the legacy mesh by the FSI sphere
        parser.error(f"{args.tagged_mesh} has the wall rigid only near the openings, which is not supported here")
    fsi_region = args.fsi_region
    if fsi_region is None and args.tagged_mesh is not None:
        fsi_region = read_fsi_region(args.tagged_mesh)
    inverse(args.original, args.predeformed, args.second, args.first, fsi_region or FSI_REGION)


if __name__ == "__main__":
    main()
