# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Write a legacy dolfin/VaSP mesh.h5 (/mesh, /domains, /boundaries) from a tagged XDMF mesh: the inverse of
make_tagged_mesh.py, for a mesh that has no legacy file of its own, such as one optimized by
optimize_tagged_mesh.py or refined by refine_tagged_mesh.py.

    python tagged_to_legacy.py new_meshes/aneurysm_5M_sac_c063_predeformed_opt_tagged.xdmf \\
        meshes/5M/aneurysm_5M_sac_c063/aneurysm_5M_sac_c063_predeformed_opt.h5

The legacy ids come from ``legacy_ids`` in the mesh's ``_tags.json`` (as make_tagged_mesh.py records them from VaSP's
``_info.json``), or from ``--mesh-info``, a VaSP ``_info.json``. The tags map back as:

    cell FLUID, SOLID                       fluid_volume, solid_volume (1 and 2 for VaSP's meshes)
    INLET, outlet_tag(k)                    inlet, outlets[k]
    FSI, NO_SLIP                            interface (22)
    OUTER_FREE                              outer (33)
    RIGID in the plane of an opening        solid_ends (11)
    RIGID elsewhere                         outer (33)

A RIGID facet is an end-ring facet if it lies in the plane of the inlet or an outlet (within 5% of its diameter, with
its normal within 20 degrees of the opening's) and within two diameters of its axis: a looser form of the test of
``boundary_tags.rigid_ends_facet_tags``, since the ACA ring of final_mesh_100k is up to 1.5% of its diameter and 6.4
degrees out of plane. The outer wall meets the rings at about 90 degrees, so the angle tells them apart. On a
plane-ends mesh, where only the rings are rigid, every RIGID facet must pass it.

VaSP's legacy facet id 1 (a surface of the fluid's boundary layer, inside the fluid, as many facets as the interface)
is not in the tagged mesh and is not written; neither VaSP's post-processing nor vasp_export.py reads it.

The file has the layout of dolfin's ``HDF5File.write``, serial: every facet in /boundaries (0 where untagged), the
vertices of each cell and facet sorted, ``cell_indices``, and the ``celltype`` and ``partition`` attributes. The
coordinates are those of the tagged mesh, in its units (metres, for meshes tagged with ``--scale`` 1e-3 too), in its
order. Only h5py and numpy are used, serially; on the 5M mesh (5.2M cells) it takes 30 s and 1.7 GB.
"""

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np

from boundary_tags import CellTag, FacetTag, LegacyIds, is_outlet_tag, outlet_tag, read_mesh_info, tag_info_path

# The vertices of the face opposite each vertex of a tetrahedron
FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
# The end-ring test: distance from an opening's plane, in its diameters, and angle between the normals, in degrees
PLANE_TOLERANCE = 0.05
ANGLE_TOLERANCE = 20.0


def _data_item(grid):
    """The (h5 file name, dataset path) of each DataItem under the XDMF element ``grid``, by its parent's tag."""
    items = {}
    for parent in grid:
        item = parent.find("DataItem")
        if item is not None:
            file_name, dataset = item.text.strip().split(":", 1)
            items[parent.tag] = (file_name, dataset)
    return items


def read_tagged_xdmf(path):
    """The coordinates, cells, cell tag values (per cell) and tagged facets with their values of a tagged XDMF
    file as dolfinx writes it (grids ``mesh``, ``cell_tags`` and ``facet_tags``), read with h5py."""
    path = Path(path)
    grids = {g.get("Name"): g for g in ET.parse(path).getroot().iter("Grid")}
    missing = {"mesh", "cell_tags", "facet_tags"} - set(grids)
    if missing:
        raise ValueError(f"{path} has no grid {sorted(missing)}")

    def read(grid, kind):
        file_name, dataset = _data_item(grids[grid])[kind]
        with h5py.File(path.with_name(file_name), "r") as f:
            return f[dataset][:]

    x = read("mesh", "Geometry").astype(np.float64)
    cells = read("mesh", "Topology").astype(np.int64)
    tagged_cells = read("cell_tags", "Topology").astype(np.int64)
    cell_values = read("cell_tags", "Attribute").reshape(-1).astype(np.int64)
    facets = read("facet_tags", "Topology").astype(np.int64)
    facet_values = read("facet_tags", "Attribute").reshape(-1).astype(np.int64)

    # The cell tags are a list of cells of their own: match them to the mesh's by their vertices
    n = len(x)
    cell_tag = np.zeros(len(cells), dtype=np.int64)
    position = _lookup(_keys(np.sort(cells, axis=1), n), _keys(np.sort(tagged_cells, axis=1), n))
    if np.any(position < 0):
        raise ValueError(f"{path}: {int((position < 0).sum())} tagged cells are not cells of the mesh")
    cell_tag[position] = cell_values
    if np.any(cell_tag == 0):
        raise ValueError(f"{path}: {int((cell_tag == 0).sum())} of {len(cells)} cells have no tag")
    return x, cells, cell_tag, facets, facet_values


def _keys(rows, n):
    """One integer per row of sorted vertex indices (each < ``n``), equal for equal rows."""
    k = rows.shape[1]
    if float(n) ** k < 2.0**63:
        key = np.zeros(len(rows), dtype=np.int64)
        for j in range(k):
            key = key * n + rows[:, j]
        return key
    return np.ascontiguousarray(rows).view(np.dtype((np.void, rows.dtype.itemsize * k))).reshape(-1)


def _lookup(table, keys):
    """The index in ``table`` (unique keys) of each of ``keys``, or -1."""
    order = np.argsort(table)
    pos = np.searchsorted(table, keys, sorter=order)
    pos = np.minimum(pos, len(table) - 1)
    found = order[pos]
    return np.where(table[found] == keys, found, -1)


def all_facets(cells):
    """The unique facets of the tetrahedra ``cells``, each with its vertices sorted."""
    faces = np.sort(cells[:, FACES].reshape(-1, 3), axis=1)
    return np.unique(faces, axis=0)


def _triangle_normals(x, triangles):
    tri = x[triangles]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(normal, axis=1)
    return tri.mean(axis=1), normal / (2 * area[:, None]), area


def opening_planes(x, facets, values):
    """(tag, centroid, unit normal, equivalent diameter) of the inlet and each outlet among the tagged facets."""
    planes = []
    for tag in sorted(int(t) for t in np.unique(values) if t == FacetTag.INLET or is_outlet_tag(t)):
        mid, normal, area = _triangle_normals(x, facets[values == tag])
        normal = np.where((normal @ normal[np.argmax(area)] < 0)[:, None], -normal, normal)  # one side
        n = area @ normal
        planes.append((tag, area @ mid / area.sum(), n / np.linalg.norm(n), np.sqrt(4 * area.sum() / np.pi)))
    return planes


def in_opening_planes(x, triangles, planes):
    """Boolean mask of the ``triangles`` that lie in the plane of one of the openings ``planes``: within
    ``PLANE_TOLERANCE`` diameters of the plane, with the normal within ``ANGLE_TOLERANCE`` degrees of the opening's,
    and within two diameters of its axis."""
    mid, normal, _ = _triangle_normals(x, triangles)
    ring = np.zeros(len(triangles), dtype=bool)
    for _, c, n, diameter in planes:
        d = mid - c
        s = d @ n
        r = np.linalg.norm(d - np.outer(s, n), axis=1)
        parallel = np.abs(normal @ n) >= np.cos(np.radians(ANGLE_TOLERANCE))
        ring |= (np.abs(s) <= PLANE_TOLERANCE * diameter) & parallel & (r <= 2 * diameter)
    return ring


def legacy_values(x, facets, values, ids, plane_ends):
    """The legacy id of each tagged facet; see the module's docstring."""
    out = np.zeros(len(values), dtype=np.int64)
    out[values == FacetTag.INLET] = ids.inlet
    for k, legacy in enumerate(ids.outlets):
        out[values == outlet_tag(k)] = legacy
    out[np.isin(values, (FacetTag.FSI, FacetTag.NO_SLIP))] = ids.interface
    out[values == FacetTag.OUTER_FREE] = ids.outer
    rigid = values == FacetTag.RIGID
    ring = in_opening_planes(x, facets[rigid], opening_planes(x, facets, values))
    if plane_ends and not ring.all():
        raise ValueError(f"plane-ends mesh: {int((~ring).sum())} RIGID facets are not in the plane of an opening")
    if not ring.any():
        raise ValueError("no RIGID facet lies in the plane of an opening: no solid end rings found")
    out[np.flatnonzero(rigid)[ring]] = ids.solid_ends
    out[np.flatnonzero(rigid)[~ring]] = ids.outer
    unknown = np.unique(values[out == 0])
    if len(unknown):
        raise ValueError(f"facet tags {unknown.tolist()} have no legacy id (outlets in the ids: {list(ids.outlets)})")
    return out


def write_legacy_mesh(path, x, cells, domains, facets, boundaries):
    """Write a legacy mesh.h5 in the serial layout of dolfin's ``HDF5File.write``: the coordinates ``x``, the
    tetrahedra ``cells`` with their ``domains`` values, and the triangles ``facets`` (all facets of the mesh) with
    their ``boundaries`` values. The vertices of each cell and facet should be sorted, as dolfin's are."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for group, topology, values, celltype in (
            ("mesh", cells, None, "tetrahedron"),
            ("domains", cells, domains, "tetrahedron"),
            ("boundaries", facets, boundaries, "triangle"),
        ):
            g = f.create_group(group)
            g["coordinates"] = np.asarray(x, dtype=np.float64)
            t = g.create_dataset("topology", data=np.asarray(topology, dtype=np.int64))
            t.attrs["celltype"] = np.bytes_(celltype)
            t.attrs["partition"] = np.array([0], dtype=np.uint64)
            if group != "boundaries":
                g["cell_indices"] = np.arange(len(cells), dtype=np.int64)
            if values is not None:
                g["values"] = np.asarray(values, dtype=np.uint64)


def tagged_to_legacy(xdmf_path, out_path, mesh_info=None):
    """Write the legacy mesh.h5 of the tagged mesh ``xdmf_path`` to ``out_path``. Returns the counts of the cell
    and facet values written."""
    info_path = tag_info_path(xdmf_path)
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if mesh_info is not None:
        ids = read_mesh_info(mesh_info)
    elif info.get("legacy_ids"):
        data = dict(info["legacy_ids"])
        data["outlets"] = tuple(data["outlets"])
        ids = LegacyIds(**data)
    else:
        raise ValueError(f"{info_path} has no legacy_ids: give the mesh's VaSP _info.json with --mesh-info")
    plane_ends = bool(info.get("plane_ends", False))

    x, cells, cell_tag, facets, facet_values = read_tagged_xdmf(xdmf_path)
    unknown = sorted(set(np.unique(cell_tag).tolist()) - {int(CellTag.FLUID), int(CellTag.SOLID)})
    if unknown:
        raise ValueError(f"cell tags {unknown} are neither FLUID nor SOLID")
    domains = np.where(cell_tag == CellTag.FLUID, ids.fluid_volume, ids.solid_volume)

    cells = np.sort(cells, axis=1)
    faces = all_facets(cells)
    n = len(x)
    facets = np.sort(facets, axis=1)
    facets, first = np.unique(facets, axis=0, return_index=True)
    facet_values = facet_values[first]
    position = _lookup(_keys(faces, n), _keys(facets, n))
    if np.any(position < 0):
        raise ValueError(f"{int((position < 0).sum())} tagged facets are not facets of the mesh")
    boundaries = np.zeros(len(faces), dtype=np.uint64)
    boundaries[position] = legacy_values(x, facets, facet_values, ids, plane_ends)

    write_legacy_mesh(out_path, x, cells, domains, faces, boundaries)
    cell_counts = dict(zip(*(a.tolist() for a in np.unique(domains, return_counts=True)), strict=True))
    facet_counts = dict(zip(*(a.tolist() for a in np.unique(boundaries, return_counts=True)), strict=True))
    return cell_counts, facet_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("infile", help="tagged .xdmf mesh (from make_tagged_mesh.py, optimize_tagged_mesh.py, ...)")
    parser.add_argument("outfile", help="legacy .h5 mesh to write")
    parser.add_argument("--mesh-info", help="VaSP _info.json for the legacy ids (default: legacy_ids of _tags.json)")
    args = parser.parse_args()
    start = time.perf_counter()
    cell_counts, facet_counts = tagged_to_legacy(args.infile, args.outfile, args.mesh_info)
    print(f"Wrote {args.outfile} in {time.perf_counter() - start:.0f} s")
    print(f"  domains: {cell_counts}")
    print(f"  boundaries: {facet_counts}")


if __name__ == "__main__":
    main()
