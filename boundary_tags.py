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

    The inlet and outlets are checked for final_mesh_100k.h5 (and
    final_mesh_100k_refined.h5, which has the same openings) only, against
    the anatomy in Souche & Valen-Sendstad (J. Biomech. 145, 2022): a
    sidewall aneurysm on the internal carotid artery (ICA), which splits into
    the middle (MCA) and anterior (ACA) cerebral arteries after the sac. The
    inlet is the largest opening, on the far side of the sac from the other
    two. Aneu10a.py defaults to inlet 4 and slurm_script uses inlet 3, so
    check the tags again for other meshes.
    """

    BOUNDARY_LAYER = 1  # interior fluid facets, not a boundary
    INLET = 2  # proximal ICA, 3.58 mm equivalent diameter
    OUTLET_1 = 4  # MCA, 2.54 mm
    OUTLET_2 = 3  # ACA, 1.50 mm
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


def bc_facet_tags(domain, legacy_ft, center=SPHERE_CENTER, radius=SPHERE_RADIUS):
    """Map legacy facet tags onto FacetTag, splitting the wall at the sphere."""
    old = legacy_ft.values
    inside = facets_in_sphere(domain, legacy_ft.indices, center, radius)

    new = np.zeros_like(old)
    new[old == LegacyFacetTag.INLET] = FacetTag.INLET
    new[old == LegacyFacetTag.OUTLET_1] = FacetTag.OUTLET_1
    new[old == LegacyFacetTag.OUTLET_2] = FacetTag.OUTLET_2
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
