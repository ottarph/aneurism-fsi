# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Improve the tetrahedra of a tagged mesh (from make_tagged_mesh.py) with gmsh's optimizers, keeping every tagged
surface fixed, and check the result:

    python optimize_tagged_mesh.py new_meshes/vasp08_800k_tagged.xdmf new_meshes/vasp08_800k_opt_tagged.xdmf

Each facet tag (the FSI interface and the no-slip wall between the domains included) becomes a discrete gmsh
surface, and each cell tag a discrete volume. A vertex on a tagged facet, or on an untagged exterior facet, is
classified on a surface, so it neither moves nor leaves its surface: the optimizers only move the interior
vertices of each domain and swap its tetrahedra. The default is gmsh's tetrahedral optimizer, then node
relocation ("Relocate3D"), then the optimizer again, three iterations each, on the cells below
``Mesh.OptimizeThreshold`` = 0.5. gmsh's Netgen optimizer is not offered: on these discrete models it adds a
second mesh instead of replacing the first.

gmsh improves its own quality measure (the scaled inscribed-to-circumscribed radius ratio), not the dihedral
angles as such: cells far below the threshold are reliably improved, but in a domain whose worst cell is already
around 20 degrees, the smallest angle may drop by a degree or two.

Printed per domain, before and after: the smallest dihedral angle, the cells with a dihedral angle below 5, 10 and
15 degrees and above 165, and the volume. The checks:

- every input surface triangle is in the output, with the same tag, and the output has no other tagged facets;
- the volume of each domain (the sum of the cell volumes) is unchanged, which would not hold if cells folded
  over each other, and no cell is degenerate. (The cells of VaSP's meshes are not consistently oriented, so the
  sign of a cell volume says nothing about inversion.)

The ``_tags.json`` of the input (FSI sphere, dome, probes) holds for the output too and is copied. Serial only.
On vasp08_800k (workstation, 28 s, 0.9 GB) the smallest fluid dihedral angle goes from 3.7 to 10.8 degrees and
the fluid cells below 15 degrees from 2.09% to 0.06%; the solid's thin inner wall sublayer (7.1 degrees) is not
improved, since its flat cells have a vertex on the interface and the middle layer is held by the outer one.
Refining the result with refine_tagged_mesh.py mostly keeps the angles (fluid 8.4 degrees at the smallest, 2 cells
below 10). Optimizing the refined mesh again is not better: it removes the fluid's cells above 165 degrees but
takes the solid's smallest angle from 7.1 to 3.9 degrees (4 min, 4.4 GB for 5.1M cells).
"""

import argparse
import shutil
import time

import dolfinx
import gmsh
import numpy as np
from mpi4py import MPI

from boundary_tags import tag_info_path
from meshread import write_xdmf
from refine_tagged_mesh import cell_values, read_tagged_mesh

# The vertices of the face opposite each vertex of a tetrahedron
FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
# gmsh surface for the exterior facets that carry no tag; not written back
UNTAGGED_SURFACE = 9999
DEFAULT_METHODS = ("", "Relocate3D", "")


def dihedral_angles(x, cells):
    """The smallest and largest dihedral angle of each tetrahedron, in degrees."""
    p = x[cells]
    normals = []
    for k, (a, b, d) in enumerate(FACES):
        n = np.cross(p[:, b] - p[:, a], p[:, d] - p[:, a])
        outward = np.sign(np.einsum("ij,ij->i", n, p[:, a] - p[:, k]))[:, None]
        normals.append(outward * n / np.linalg.norm(n, axis=1, keepdims=True))
    angles = np.stack(
        [
            np.degrees(np.pi - np.arccos(np.clip(np.einsum("ij,ij->i", normals[i], normals[j]), -1.0, 1.0)))
            for i in range(4)
            for j in range(i + 1, 4)
        ],
        axis=1,
    )
    return angles.min(axis=1), angles.max(axis=1)


def _geometry(mesh):
    return mesh.geometry.x, mesh.geometry.dofmaps[0]


def angle_summary(mesh, cell_tags):
    """Per cell tag: cells, smallest dihedral angle, cells below 5, 10 and 15 degrees and above 165, the sum of the
    cell volumes, and degenerate cells (volume below 1e-12 of the median). The cells of VaSP's meshes are not
    consistently oriented, so the sign of a volume says nothing; a fold shows as a larger sum of volumes."""
    x, cells = _geometry(mesh)
    low, high = dihedral_angles(x, cells)
    a, b, c, d = (x[cells[:, i]] for i in range(4))
    volume = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6.0
    tiny = 1e-12 * np.median(volume)
    values = cell_values(mesh, cell_tags)
    summary = {}
    for tag in np.unique(values):
        sel = values == tag
        summary[int(tag)] = {
            "cells": int(sel.sum()), "min_angle": low[sel].min(), "<5": int((low[sel] < 5).sum()),
            "<10": int((low[sel] < 10).sum()), "<15": int((low[sel] < 15).sum()), ">165": int((high[sel] > 165).sum()),
            "volume": volume[sel].sum(), "degenerate": int((volume[sel] < tiny).sum()),
        }
    return summary


def tagged_triangles(mesh, facet_tags):
    """{tag: set of triangles}, each triangle as its sorted vertex coordinates (rounded), so that two meshes with
    different numberings can be compared."""
    x, _ = _geometry(mesh)
    nodes = dolfinx.mesh.entities_to_geometry(mesh, mesh.topology.dim - 1, facet_tags.indices)
    keys = np.round(np.sort(x[nodes], axis=1).reshape(len(nodes), -1), 12)
    triangles = {}
    for tag, key in zip(facet_tags.values.tolist(), map(tuple, keys), strict=True):
        triangles.setdefault(tag, set()).add(key)
    return triangles


def optimize(mesh, cell_tags, facet_tags, methods=DEFAULT_METHODS, niter=3, threshold=0.5, verbosity=2):
    """Optimize the cells of ``mesh`` with gmsh, keeping the tagged and exterior facets. Returns the new mesh and its
    cell and facet tags."""
    tdim = mesh.topology.dim
    x, cells = _geometry(mesh)
    ctag = cell_values(mesh, cell_tags)
    mesh.topology.create_connectivity(tdim - 1, tdim)
    exterior = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    untagged = np.setdiff1d(exterior, facet_tags.indices)
    surfaces = {int(t): facet_tags.indices[facet_tags.values == t] for t in np.unique(facet_tags.values)}
    if len(untagged):
        surfaces[UNTAGGED_SURFACE] = untagged

    # The volumes each surface bounds
    f2c = mesh.topology.connectivity(tdim - 1, tdim)
    volumes = [int(v) for v in np.unique(ctag)]
    bounds = {v: [] for v in volumes}
    for s, facets in surfaces.items():
        adjacent = np.unique(ctag[np.concatenate([f2c.links(f) for f in facets])])
        for v in adjacent:
            bounds[int(v)].append(s)
    surface_nodes = {s: dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, f) for s, f in surfaces.items()}

    # A node is classified on the first surface it lies on, otherwise on its volume
    entity = np.full(len(x), -1)
    dim = np.zeros(len(x), dtype=np.int64)
    for s, tri in surface_nodes.items():
        new = np.unique(tri)
        new = new[dim[new] == 0]
        entity[new], dim[new] = s, 2
    for v in volumes:
        new = np.unique(cells[ctag == v])
        new = new[dim[new] == 0]
        entity[new], dim[new] = v, 3

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Verbosity", verbosity)
        gmsh.option.setNumber("Mesh.OptimizeThreshold", threshold)
        gmsh.model.add("optimize")
        for s in surfaces:
            gmsh.model.addDiscreteEntity(2, s)
        for v in volumes:
            gmsh.model.addDiscreteEntity(3, v, bounds[v])
        node_tags = np.arange(1, len(x) + 1)
        for d, e in sorted(set(zip(dim.tolist(), entity.tolist(), strict=True))):
            sel = (dim == d) & (entity == e)
            gmsh.model.mesh.addNodes(d, e, node_tags[sel].tolist(), x[sel].ravel().tolist())
        element = 1
        for s, tri in surface_nodes.items():
            tags = list(range(element, element + len(tri)))
            gmsh.model.mesh.addElementsByType(s, 2, tags, (tri + 1).ravel().tolist())
            element += len(tri)
        for v in volumes:
            cc = cells[ctag == v]
            gmsh.model.mesh.addElementsByType(v, 4, list(range(element, element + len(cc))), (cc + 1).ravel().tolist())
            element += len(cc)
        for s in surfaces:
            if s != UNTAGGED_SURFACE:
                gmsh.model.addPhysicalGroup(2, [s], s)
        for v in volumes:
            gmsh.model.addPhysicalGroup(3, [v], v)

        for method in methods:
            gmsh.model.mesh.optimize(method, force=True, niter=niter)
        data = dolfinx.io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=x.shape[1])
    finally:
        gmsh.finalize()
    new_mesh, new_ct, new_ft = data.mesh, data.cell_tags, data.facet_tags
    new_ct.name, new_ft.name = cell_tags.name, facet_tags.name
    return new_mesh, new_ct, new_ft


def check_optimized(mesh, cell_tags, facet_tags, new_mesh, new_cell_tags, new_facet_tags, rtol=1e-10):
    """Check ``new_mesh`` against ``mesh`` (see the module docstring); returns a list of failures."""
    failures = []
    before, after = tagged_triangles(mesh, facet_tags), tagged_triangles(new_mesh, new_facet_tags)
    if before.keys() != after.keys():
        failures.append(f"facet tags {sorted(before)} -> {sorted(after)}")
    for tag in before.keys() & after.keys():
        if before[tag] != after[tag]:
            failures.append(
                f"facet tag {tag}: {len(before[tag] - after[tag])} triangles lost, {len(after[tag] - before[tag])} new"
            )
    s0, s1 = angle_summary(mesh, cell_tags), angle_summary(new_mesh, new_cell_tags)
    if s0.keys() != s1.keys():
        failures.append(f"cell tags {sorted(s0)} -> {sorted(s1)}")
    for tag in s0.keys() & s1.keys():
        if abs(s1[tag]["volume"] - s0[tag]["volume"]) > rtol * s0[tag]["volume"]:
            failures.append(f"cell tag {tag}: volume {s0[tag]['volume']} -> {s1[tag]['volume']}")
        if s1[tag]["degenerate"]:
            failures.append(f"cell tag {tag}: {s1[tag]['degenerate']} degenerate cells")
    return failures


def print_angles(label, mesh, cell_tags):
    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    print(f"{label}: {n_cells} cells, {mesh.geometry.x.shape[0]} vertices")
    for tag, s in angle_summary(mesh, cell_tags).items():
        print(
            f"  cell tag {tag}: {s['cells']} cells; min dihedral {s['min_angle']:.2f} deg; < 5: {s['<5']}, "
            f"< 10: {s['<10']}, < 15: {s['<15']} ({100 * s['<15'] / s['cells']:.2f}%); > 165: {s['>165']}; "
            f"volume {s['volume']:.6e}; degenerate {s['degenerate']}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="tagged XDMF mesh from make_tagged_mesh.py")
    parser.add_argument("optimized", help="output tagged XDMF mesh")
    parser.add_argument("--method", nargs="+", default=list(DEFAULT_METHODS),
                        help='gmsh optimizers, in order ("" is the default tetrahedral optimizer)')
    parser.add_argument("--niter", type=int, default=3, help="iterations of each optimizer")
    parser.add_argument("--threshold", type=float, default=0.5, help="gmsh's Mesh.OptimizeThreshold")
    args = parser.parse_args()
    if MPI.COMM_WORLD.size > 1:
        raise SystemExit("optimize_tagged_mesh.py runs on one process")
    if "Netgen" in args.method:
        raise SystemExit("the Netgen optimizer duplicates discrete meshes; see the module docstring")

    mesh, ct, ft = read_tagged_mesh(args.source)
    print_angles("source", mesh, ct)
    start = time.time()
    new_mesh, new_ct, new_ft = optimize(mesh, ct, ft, args.method, args.niter, args.threshold)
    print(f"optimized with {args.method}, {args.niter} iterations each, threshold {args.threshold}, "
          f"in {time.time() - start:.1f} s")
    print_angles("optimized", new_mesh, new_ct)
    failures = check_optimized(mesh, ct, ft, new_mesh, new_ct, new_ft)
    for failure in failures:
        print("FAILED:", failure)
    if failures:
        raise SystemExit(1)
    new_mesh.name = "mesh"
    write_xdmf(args.optimized, new_mesh, new_ft, new_ct)
    if tag_info_path(args.source).exists():
        shutil.copy(tag_info_path(args.source), tag_info_path(args.optimized))
    print(f"wrote {args.optimized}; checked: tagged surfaces unchanged, domain volumes unchanged, no degenerate cells")


if __name__ == "__main__":
    main()
