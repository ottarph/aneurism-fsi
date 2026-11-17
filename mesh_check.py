# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Checks of a legacy FSI mesh from ``vasp-generate-mesh`` (sub-project 08), with h5py, numpy and scipy:

    python mesh_check.py meshes/vasp08/vasp08_200k/vasp08_200k.h5 \\
        --surface meshes/Pair10a_cl_ex_Alban_ultimate.vtp --surface-scale 1e-3 [--fsi-region x y z r]

prints

- the cells and vertices per domain (1 fluid, 2 solid), the smallest volume, and the mean-ratio quality
  q = 12 (3 |V|)^(2/3) / sum of the squared edge lengths (1 for the regular tetrahedron, see
  predeform_check.py): its minimum, 1st percentile and median per domain;
- the edge lengths of the interface (22) inside the FSI sphere;
- the wall thickness inside the FSI sphere: the distance from each vertex of the outer wall (33) to the
  interface triangles, and from each interface vertex to the outer-wall triangles;
- with ``--surface``, the distance from the interface vertices inside the FSI sphere to the triangles of the
  surface model (read with vtk, scaled by ``--surface-scale`` to the mesh's units);
- every other facet id (the openings): its area, centroid and largest distance from its mean plane.

The FSI sphere is that of boundary_tags.py by default; a vertex is inside it if its distance to the centre is at
most the radius. Lengths are printed in mm.
"""

import argparse

import h5py
import numpy as np
from scipy.spatial import cKDTree

from boundary_tags import SPHERE_CENTER, SPHERE_RADIUS
from predeform_check import FLUID_ID, INTERFACE_ID, OUTER_ID, SOLID_ID, mean_ratio_quality, signed_volumes

# The solid ends, the interface and the outer wall; and 0 and 1, which VaSP's meshes give the facets inside a
# domain and on the old wall
WALL_IDS = (0, 1, 11, INTERFACE_ID, OUTER_ID)


def point_triangle_distance(p, a, b, c):
    """Distance from each point p[i] to the triangle (a[i], b[i], c[i]), all of shape (n, 3). The closest
    point is found by the Voronoi regions of the triangle (Ericson, Real-Time Collision Detection, 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    # The face region by default, then each vertex and edge region where it applies
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v, w = vb / denom, vc / denom
        closest = a + v[:, None] * ab + w[:, None] * ac
        regions = [
            (d1 <= 0) & (d2 <= 0),
            (d3 >= 0) & (d4 <= d3),
            (d6 >= 0) & (d5 <= d6),
            (vc <= 0) & (d1 >= 0) & (d3 <= 0),
            (vb <= 0) & (d2 >= 0) & (d6 <= 0),
            (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
        ]
        t_ab, t_ac = d1 / (d1 - d3), d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        points = [a, b, c, a + t_ab[:, None] * ab, a + t_ac[:, None] * ac, b + t_bc[:, None] * (c - b)]
    done = np.zeros(len(p), dtype=bool)
    for region, point in zip(regions, points, strict=True):
        use = region & ~done
        closest[use] = point[use]
        done |= use
    return np.linalg.norm(p - closest, axis=1)


def surface_distance(points, x, triangles, k=16):
    """Distance from each of ``points`` to the surface of the ``triangles`` (vertex indices into ``x``),
    exact over the ``k`` triangles with the nearest centroids, which is exact unless the triangles are much
    larger than the distance."""
    tree = cKDTree(x[triangles].mean(axis=1))
    k = min(k, len(triangles))
    _, candidates = tree.query(points, k=k)
    candidates = candidates.reshape(len(points), k)
    best = np.full(len(points), np.inf)
    for j in range(k):
        t = triangles[candidates[:, j]]
        best = np.minimum(best, point_triangle_distance(points, x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]))
    return best


def read_surface(path):
    """Points and triangles of a .vtp or .stl surface, with vtk."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    reader = vtk.vtkSTLReader() if str(path).endswith(".stl") else vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputData(reader.GetOutput())
    triangulate.Update()
    surface = triangulate.GetOutput()
    points = vtk_to_numpy(surface.GetPoints().GetData()).astype(float)
    triangles = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    return points, triangles


def stats(values, scale=1e3):
    v = np.asarray(values) * scale
    return f"min {v.min():.4f}, mean {v.mean():.4f}, max {v.max():.4f}"


def facet_areas(x, facets):
    a, b, c = (x[facets[:, i]] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def check(mesh_path, surface_path=None, surface_scale=1.0, fsi_region=(*SPHERE_CENTER, SPHERE_RADIUS)):
    """Print the checks of the module docstring, and return them as a dict."""
    with h5py.File(mesh_path, "r") as f:
        x = f["mesh/coordinates"][:]
        cells = f["mesh/topology"][:].astype(np.int64)
        domains = f["domains/values"][:]
        facets = f["boundaries/topology"][:].astype(np.int64)
        values = f["boundaries/values"][:]
    result = {}
    volumes = signed_volumes(x, cells)
    q = mean_ratio_quality(x, cells, volumes)
    print(f"{mesh_path}: {len(cells)} cells, {len(x)} vertices")
    for name, domain in (("fluid", FLUID_ID), ("solid", SOLID_ID)):
        cell = domains == domain
        result[f"{name}_cells"] = int(cell.sum())
        result[f"{name}_min_q"] = float(q[cell].min())
        print(
            f"  {name}: {cell.sum()} cells, {len(np.unique(cells[cell]))} vertices, "
            f"min |V| {np.abs(volumes[cell]).min():.3e} m^3; "
            f"q min {q[cell].min():.4f}, 1% {np.percentile(q[cell], 1):.4f}, median {np.median(q[cell]):.4f}"
        )

    center, radius = np.asarray(fsi_region[:3]), fsi_region[3]
    inside = np.linalg.norm(x - center, axis=1) <= radius
    interface = facets[values == INTERFACE_ID]
    outer = facets[values == OUTER_ID]
    fsi_facets = interface[np.linalg.norm(x[interface].mean(axis=1) - center, axis=1) <= radius]
    edges = np.concatenate([fsi_facets[:, [0, 1]], fsi_facets[:, [1, 2]], fsi_facets[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    print(
        f"  FSI wall (interface facets with the midpoint in the sphere): {len(fsi_facets)} facets, "
        f"{facet_areas(x, fsi_facets).sum() * 1e6:.3f} mm^2; edge length [mm] "
        f"{stats(np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1))}"
    )

    interface_vertices = np.unique(interface)
    interface_vertices = interface_vertices[inside[interface_vertices]]
    outer_vertices = np.unique(outer)
    outer_vertices = outer_vertices[inside[outer_vertices]]
    to_interface = surface_distance(x[outer_vertices], x, interface)
    to_outer = surface_distance(x[interface_vertices], x, outer)
    result["thickness"] = (float(to_interface.min()), float(to_interface.mean()), float(to_interface.max()))
    print(
        f"  wall thickness in the sphere [mm]: outer wall to interface ({len(outer_vertices)} vertices) "
        f"{stats(to_interface)}; interface to outer wall ({len(interface_vertices)} vertices) {stats(to_outer)}"
    )

    if surface_path is not None:
        points, triangles = read_surface(surface_path)
        distance = surface_distance(x[interface_vertices], surface_scale * points, triangles)
        result["surface_distance"] = (float(distance.mean()), float(distance.max()))
        print(
            f"  interface vertices in the sphere to the surface model [mm]: {stats(distance)}, "
            f"99th percentile {np.percentile(distance, 99) * 1e3:.4f}"
        )

    for value in sorted(set(np.unique(values).tolist()) - set(WALL_IDS)):
        f = facets[values == value]
        areas = facet_areas(x, f)
        centroid = (areas[:, None] * x[f].mean(axis=1)).sum(axis=0) / areas.sum()
        points = x[np.unique(f)]
        _, _, vt = np.linalg.svd(points - points.mean(axis=0))
        off_plane = np.abs((points - points.mean(axis=0)) @ vt[2])
        result[f"opening_{value}"] = (float(areas.sum()), centroid.tolist())
        print(
            f"  facet id {value}: {len(f)} facets, area {areas.sum():.4e} m^2, centroid "
            f"({', '.join(f'{c * 1e3:.2f}' for c in centroid)}) mm, off its plane by at most "
            f"{off_plane.max() * 1e3:.4f} mm"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mesh", help="legacy FEniCS .h5 mesh")
    parser.add_argument("--surface", help="surface model (.vtp or .stl) to measure the lumen against")
    parser.add_argument("--surface-scale", type=float, default=1.0, help="multiply the surface by this (1e-3 for mm)")
    parser.add_argument(
        "--fsi-region",
        type=float,
        nargs=4,
        default=[*SPHERE_CENTER, SPHERE_RADIUS],
        metavar=("X", "Y", "Z", "R"),
        help="the FSI sphere (default: that of boundary_tags.py)",
    )
    args = parser.parse_args()
    check(args.mesh, args.surface, args.surface_scale, args.fsi_region)


if __name__ == "__main__":
    main()
