# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Refine one domain of a tagged mesh (from make_tagged_mesh.py) with dolfinx, carry its cell and facet tags over,
and check the result:

    python refine_tagged_mesh.py new_meshes/vasp08_800k_tagged.xdmf new_meshes/vasp08_800k_rfluid_tagged.xdmf
    python refine_tagged_mesh.py <source.xdmf> <refined.xdmf> --check-only

Every edge of the cells of ``--domain`` (default 1, the fluid) is split, by dolfinx's Plaza refinement. A fluid
cell becomes 8 cells. The interface edges are split as well, so the solid cells along the interface are split
too, into 2 to 8 cells as Plaza keeps the mesh conforming, and some of that reaches the outer wall. New vertices
are edge midpoints: the boundary keeps the facets of the source mesh, so the geometry does not change.

Printed, for the source and the refined mesh: cells and vertices, and per domain the mean-ratio quality q (1 for
the regular tetrahedron, see predeform_check.py) and the smallest volume; then the facets per tag. The checks
of the tags, which compare the two meshes only through geometry, not through dolfinx's parent maps:

- the volume of each domain is unchanged;
- every facet between a fluid and a solid cell carries the FSI or the no-slip tag;
- the centroid of every refined cell lies in a source cell with the same cell tag.

The ``_tags.json`` of the source (FSI sphere, dome, probes) holds for the refined mesh too and is copied. Serial
only: the checks need the whole mesh on one process. On the workstation, vasp08_800k (743k cells) refines to
5.24M cells in about 30 s; the checks, mostly the point location of every refined cell, take another 4.5 min,
with a peak of 2.5 GB.
"""

import argparse
import shutil

import dolfinx
import numpy as np
from mpi4py import MPI

from boundary_tags import CellTag, FacetTag, tag_info_path
from meshread import write_xdmf
from predeform_check import mean_ratio_quality, signed_volumes


def read_tagged_mesh(path, comm=MPI.COMM_SELF):
    """The mesh, cell tags and facet tags of a tagged XDMF file, as make_tagged_mesh.py writes it."""
    with dolfinx.io.XDMFFile(comm, str(path), "r") as f:
        mesh = f.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.none)
        cell_tags = f.read_meshtags(mesh, name="cell_tags")
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        facet_tags = f.read_meshtags(mesh, name="facet_tags")
    return mesh, cell_tags, facet_tags


def refine_domain(mesh, cell_tags, facet_tags, domain=CellTag.FLUID):
    """Split every edge of the cells tagged ``domain``. Returns the refined mesh and its cell and facet tags."""
    tdim = mesh.topology.dim
    mesh.topology.create_entities(1)
    cells = cell_tags.find(domain)
    edges = dolfinx.mesh.compute_incident_entities(mesh.topology, cells, tdim, 1)
    refined, parent_cell, parent_facet = dolfinx.mesh.refine(
        mesh, edges, option=dolfinx.mesh.RefinementOption.parent_cell_and_facet
    )
    refined.topology.create_connectivity(tdim - 1, tdim)
    new_cell_tags = dolfinx.mesh.transfer_meshtag(cell_tags, refined, parent_cell, parent_facet)
    new_facet_tags = dolfinx.mesh.transfer_meshtag(facet_tags, refined, parent_cell, parent_facet)
    new_cell_tags.name, new_facet_tags.name = cell_tags.name, facet_tags.name
    return refined, new_cell_tags, new_facet_tags


def cell_values(mesh, tags):
    """The tag of every local cell (0 if untagged)."""
    values = np.zeros(mesh.topology.index_map(mesh.topology.dim).size_local, dtype=np.int64)
    values[tags.indices] = tags.values
    return values


def cell_geometry(mesh):
    """Coordinates, vertex indices of each cell (in topology order), signed volumes and centroids."""
    x = mesh.geometry.x
    cells = mesh.geometry.dofmaps[0]
    return x, cells, signed_volumes(x, cells), x[cells].mean(axis=1)


def quality_summary(mesh, cell_tags):
    """Per cell tag: the number of cells, the minimum, 1st percentile and median of q, the cells with q < 0.1 and
    q < 0.2, and the smallest volume."""
    x, cells, volumes, _ = cell_geometry(mesh)
    q = mean_ratio_quality(x, cells, volumes)
    values = cell_values(mesh, cell_tags)
    summary = {}
    for tag in np.unique(values):
        qq, vv = q[values == tag], np.abs(volumes[values == tag])
        summary[int(tag)] = {
            "cells": len(qq), "q_min": qq.min(), "q_1%": np.percentile(qq, 1), "q_median": np.median(qq),
            "q<0.1": int((qq < 0.1).sum()), "q<0.2": int((qq < 0.2).sum()), "min_volume": vv.min(),
        }
    return summary


def domain_volumes(mesh, cell_tags):
    _, _, volumes, _ = cell_geometry(mesh)
    values = cell_values(mesh, cell_tags)
    return {int(tag): np.abs(volumes[values == tag]).sum() for tag in np.unique(values)}


def interface_facet_tags(mesh, cell_tags, facet_tags):
    """The facet tags of the facets between cells of different tags, as {tag: count} (0 for untagged)."""
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    f2c = mesh.topology.connectivity(tdim - 1, tdim)
    interior = np.flatnonzero(np.diff(f2c.offsets) == 2)
    values = cell_values(mesh, cell_tags)
    first, second = f2c.array[f2c.offsets[interior]], f2c.array[f2c.offsets[interior] + 1]
    between = interior[values[first] != values[second]]
    fvalues = np.zeros(mesh.topology.index_map(tdim - 1).size_local, dtype=np.int64)
    fvalues[facet_tags.indices] = facet_tags.values
    tags, counts = np.unique(fvalues[between], return_counts=True)
    return dict(zip(tags.tolist(), counts.tolist(), strict=True))


def source_tag_mismatches(source, source_cell_tags, refined, refined_cell_tags):
    """The number of refined cells whose centroid is in no source cell, and of those whose tag differs from that
    of the source cell their centroid lies in."""
    _, _, _, centroids = cell_geometry(refined)
    tree = dolfinx.geometry.bb_tree(source, source.topology.dim)
    candidates = dolfinx.geometry.compute_collisions_points(tree, centroids)
    colliding = dolfinx.geometry.compute_colliding_cells(source, candidates, centroids)
    counts = np.diff(colliding.offsets)
    owner = np.full(len(centroids), -1)
    owner[counts > 0] = colliding.array[colliding.offsets[:-1][counts > 0]]
    outside = owner < 0
    source_values = cell_values(source, source_cell_tags)
    refined_values = cell_values(refined, refined_cell_tags)
    mismatched = ~outside & (source_values[np.maximum(owner, 0)] != refined_values)
    return int(outside.sum()), int(mismatched.sum())


def check_refined(source, source_ct, source_ft, refined, refined_ct, refined_ft, rtol=1e-10):
    """Check the tags of ``refined`` against ``source`` (see the module docstring); returns a list of failures."""
    failures = []
    v0, v1 = domain_volumes(source, source_ct), domain_volumes(refined, refined_ct)
    if v0.keys() != v1.keys() or any(abs(v1[t] - v0[t]) > rtol * v0[t] for t in v0):
        failures.append(f"domain volumes changed: {v0} -> {v1}")
    if 0 in v1:
        failures.append("refined mesh has untagged cells")
    wall = {FacetTag.FSI.value, FacetTag.NO_SLIP.value}
    between = interface_facet_tags(refined, refined_ct, refined_ft)
    if not set(between) <= wall:
        failures.append(f"facets between fluid and solid tagged {between}, not only FSI and no-slip")
    outside, mismatched = source_tag_mismatches(source, source_ct, refined, refined_ct)
    if outside or mismatched:
        failures.append(f"{outside} refined cells outside the source mesh, {mismatched} with another cell tag")
    return failures


def print_mesh(label, mesh, cell_tags, facet_tags):
    tdim = mesh.topology.dim
    print(f"{label}: {mesh.topology.index_map(tdim).size_local} cells, {mesh.geometry.x.shape[0]} vertices")
    for tag, s in quality_summary(mesh, cell_tags).items():
        name = CellTag(tag).name.lower() if tag in CellTag._value2member_map_ else f"cell tag {tag}"
        print(
            f"  {name}: {s['cells']} cells; q min {s['q_min']:.3f}, 1% {s['q_1%']:.3f}, median "
            f"{s['q_median']:.3f}; q < 0.1: {s['q<0.1']}, q < 0.2: {s['q<0.2']}; min volume {s['min_volume']:.3e}"
        )
    tags, counts = np.unique(facet_tags.values, return_counts=True)
    print("  facets per tag:", dict(zip(tags.tolist(), counts.tolist(), strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="tagged XDMF mesh from make_tagged_mesh.py")
    parser.add_argument("refined", help="output (or, with --check-only, existing) tagged XDMF mesh")
    parser.add_argument("--domain", type=int, default=CellTag.FLUID, help="cell tag to refine (default: fluid)")
    parser.add_argument("--check-only", action="store_true", help="only check an existing refined mesh")
    args = parser.parse_args()
    if MPI.COMM_WORLD.size > 1:
        raise SystemExit("refine_tagged_mesh.py runs on one process")

    source, source_ct, source_ft = read_tagged_mesh(args.source)
    print_mesh("source", source, source_ct, source_ft)
    if args.check_only:
        refined, refined_ct, refined_ft = read_tagged_mesh(args.refined)
    else:
        refined, refined_ct, refined_ft = refine_domain(source, source_ct, source_ft, args.domain)
        refined.name = "mesh"
        write_xdmf(args.refined, refined, refined_ft, refined_ct)
        if tag_info_path(args.source).exists():
            shutil.copy(tag_info_path(args.source), tag_info_path(args.refined))
        print(f"wrote {args.refined}")
    print_mesh("refined", refined, refined_ct, refined_ft)

    failures = check_refined(source, source_ct, source_ft, refined, refined_ct, refined_ft)
    for failure in failures:
        print("FAILED:", failure)
    if failures:
        raise SystemExit(1)
    print("tags checked: domain volumes, fluid-solid facets and the cell tag of every refined cell agree")


if __name__ == "__main__":
    main()
