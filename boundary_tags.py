"""Cell and facet tags for the fluid (v, p) and displacement (u) BCs.

Only the wall inside a sphere around the aneurysm deforms. Outside it, the
wall is rigid, as in Aneu10a.py.

Suggested boundary conditions per facet tag:

    INLET       fluid  v = inflow profile, u = 0
    OUTLET_1/2  fluid  traction (pressure) condition, u = 0 or free
    FSI         interface inside the sphere, coupled: no BC
    NO_SLIP     interface outside the sphere: v = 0, u = 0
    RIGID       solid end rings and outer surface outside the sphere: u = 0
    OUTER_FREE  outer surface inside the sphere: traction free
"""

from enum import IntEnum

import dolfinx
import numpy as np


class CellTag(IntEnum):
    FLUID = 1
    SOLID = 2


class FacetTag(IntEnum):
    INLET = 1
    OUTLET_1 = 2
    OUTLET_2 = 3
    FSI = 4
    NO_SLIP = 5
    RIGID = 6
    OUTER_FREE = 7


class LegacyFacetTag(IntEnum):
    """Facet tags in the original turtleFSI meshes (meshes/*.h5).

    The three openings are tagged 2, 3 and 4, but in a different order in
    each mesh, so bc_facet_tags tells them apart by area instead. The
    anatomy, from Souche & Valen-Sendstad (J. Biomech. 145, 2022), is a
    sidewall aneurysm on the internal carotid artery (ICA), which splits into
    the middle (MCA) and anterior (ACA) cerebral arteries after the sac. The
    inlet is the proximal ICA, the largest opening (3.6 mm equivalent
    diameter), then the MCA (2.6 mm) and the ACA (1.5 mm).
    """

    BOUNDARY_LAYER = 1  # interior fluid facets, not a boundary
    OPENING_A = 2
    OPENING_B = 3
    OPENING_C = 4
    SOLID_ENDS = 11
    INTERFACE = 22
    OUTER = 33


# Sphere around the aneurysm from Aneu10a.py, in metres
SPHERE_CENTER = (0.024, 0.02, 0.03)
SPHERE_RADIUS = 0.008


def facets_in_sphere(domain, facets, center=SPHERE_CENTER, radius=SPHERE_RADIUS):
    """Return a boolean mask of the facets whose midpoint is inside the sphere."""
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, 0)
    mids = dolfinx.mesh.compute_midpoints(domain, fdim, facets)
    return np.linalg.norm(mids - np.asarray(center), axis=1) <= radius


def tagged_area(domain, ft, value):
    """Return the total area of the facets in ft with the given value."""
    n_owned = domain.topology.index_map(ft.dim).size_local
    facets = ft.indices[(ft.values == value) & (ft.indices < n_owned)]
    geom = dolfinx.mesh.entities_to_geometry(domain, ft.dim, facets)
    tri = domain.geometry.x[geom]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    return domain.comm.allreduce(area)


def bc_facet_tags(domain, legacy_ft, center=SPHERE_CENTER, radius=SPHERE_RADIUS):
    """Map legacy facet tags onto FacetTag, splitting the wall at the sphere.

    The openings are matched by area: the largest is the inlet, then
    OUTLET_1 (MCA) and OUTLET_2 (ACA).
    """
    old = legacy_ft.values
    inside = facets_in_sphere(domain, legacy_ft.indices, center, radius)

    openings = (LegacyFacetTag.OPENING_A, LegacyFacetTag.OPENING_B, LegacyFacetTag.OPENING_C)
    by_area = sorted(openings, key=lambda tag: tagged_area(domain, legacy_ft, tag), reverse=True)

    new = np.zeros_like(old)
    for legacy, tag in zip(by_area, (FacetTag.INLET, FacetTag.OUTLET_1, FacetTag.OUTLET_2), strict=True):
        new[old == legacy] = tag
    new[old == LegacyFacetTag.SOLID_ENDS] = FacetTag.RIGID

    interface = old == LegacyFacetTag.INTERFACE
    new[interface & inside] = FacetTag.FSI
    new[interface & ~inside] = FacetTag.NO_SLIP

    outer = old == LegacyFacetTag.OUTER
    new[outer & inside] = FacetTag.OUTER_FREE
    new[outer & ~inside] = FacetTag.RIGID

    keep = new > 0
    ft = dolfinx.mesh.meshtags(domain, legacy_ft.dim, legacy_ft.indices[keep], new[keep].astype(np.int32))
    ft.name = "facet_tags"
    return ft
