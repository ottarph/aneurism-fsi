"""Cell and facet tags for the fluid (v, p) and displacement (u) BCs.

Only the wall inside a sphere around the aneurysm, the FSI region, deforms. Outside it, the wall is rigid, as
in Aneu10a.py.

Suggested boundary conditions per facet tag:

    INLET       fluid  v = inflow profile, u = 0
    outlets     fluid  traction (pressure) condition, u = 0 or free
    FSI         interface inside the sphere, coupled: no BC
    NO_SLIP     interface outside the sphere: v = 0, u = 0
    RIGID       solid end rings and outer surface outside the sphere: u = 0
    OUTER_FREE  outer surface inside the sphere: traction free

There may be any number of outlets, tagged by ``outlet_tag``: ``OUTLET_1`` and ``OUTLET_2`` for the first two,
as in the meshes of the ICA aneurysm, then ``OUTLET_TAG_OFFSET + k`` for outlet k (from 0) after them.

The legacy ids of the input mesh are those of VaSP's ``vasp-generate-mesh``: read from its ``<mesh>_info.json``
when there is one (``read_mesh_info``), or else with the openings told apart by area, the largest being the
inlet (``legacy_ids_by_area``). make_tagged_mesh.py writes the FSI region it tagged with, and the dome of the
displacement QoIs, to ``<tagged mesh>_tags.json`` next to the tagged mesh, which ``read_tag_info`` reads.
"""

import json
import warnings
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path

import dolfinx
import numpy as np
from mpi4py import MPI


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


# Outlet k >= 2 (from 0) is tagged OUTLET_TAG_OFFSET + k, clear of the tags of FacetTag.
OUTLET_TAG_OFFSET = 100

# The tags every tagged mesh has. The outlets are traction free, so there may be none.
REQUIRED_FACET_TAGS = (FacetTag.INLET, FacetTag.FSI, FacetTag.NO_SLIP, FacetTag.RIGID, FacetTag.OUTER_FREE)


def outlet_tag(k):
    """The facet tag of outlet k, counted from 0."""
    if k < 0:
        raise ValueError(f"outlet number {k} < 0")
    return int((FacetTag.OUTLET_1, FacetTag.OUTLET_2)[k]) if k < 2 else OUTLET_TAG_OFFSET + k


def is_outlet_tag(values):
    """Boolean mask of the facet tag ``values`` that are outlet tags."""
    values = np.asarray(values)
    return np.isin(values, (FacetTag.OUTLET_1, FacetTag.OUTLET_2)) | (values >= OUTLET_TAG_OFFSET + 2)


class LegacyFacetTag(IntEnum):
    """Facet tags in the original turtleFSI meshes (meshes/*.h5), which are VaSP's defaults.

    The three openings are tagged 2, 3 and 4, but in a different order in
    each mesh, so bc_facet_tags tells them apart by area instead. The
    anatomy, from Souche & Valen-Sendstad (J. Biomech. 145, 2022), is a
    sidewall aneurysm on the internal carotid artery (ICA), which splits into
    the middle (MCA) and anterior (ACA) cerebral arteries after the sac. The
    inlet is the proximal ICA, the largest opening (3.6 mm equivalent
    diameter), then the MCA (2.6 mm) and the ACA (1.5 mm).
    """

    BOUNDARY_LAYER = 1  # the fluid side of the wall, interior to the FSI mesh
    OPENING_A = 2
    OPENING_B = 3
    OPENING_C = 4
    SOLID_ENDS = 11
    INTERFACE = 22
    OUTER = 33


# The legacy facet ids that are not openings, with VaSP's defaults
NON_OPENING_IDS = (LegacyFacetTag.BOUNDARY_LAYER, LegacyFacetTag.SOLID_ENDS, LegacyFacetTag.INTERFACE,
                   LegacyFacetTag.OUTER)

# Sphere around the aneurysm from Aneu10a.py, in metres: the default FSI region, of the ICA meshes
SPHERE_CENTER = (0.024, 0.02, 0.03)
SPHERE_RADIUS = 0.008


@dataclass(frozen=True)
class LegacyIds:
    """The ids of the boundaries and volumes in a legacy (VaSP or turtleFSI) mesh file, and where they came
    from: ``"mesh_info"`` for a VaSP ``_info.json``, ``"area"`` for the openings told apart by area."""

    inlet: int
    outlets: tuple[int, ...]
    solid_ends: int = int(LegacyFacetTag.SOLID_ENDS)
    interface: int = int(LegacyFacetTag.INTERFACE)
    outer: int = int(LegacyFacetTag.OUTER)
    fluid_volume: int = int(CellTag.FLUID)
    solid_volume: int = int(CellTag.SOLID)
    source: str = "area"


def vasp_file(mesh_path, suffix):
    """VaSP's file ``<mesh><suffix>`` next to the legacy mesh at ``mesh_path``, such as ``_info.json``, or
    ``None`` if there is none.

    vasp-predeform-mesh writes ``<mesh>_predeformed.h5`` with only the coordinates changed and no files of
    its own next to it, so those of ``<mesh>.h5`` are used for it.
    """
    mesh_path = Path(mesh_path)
    stems = [mesh_path.stem]
    if mesh_path.stem.endswith("_predeformed"):
        stems.append(mesh_path.stem.removesuffix("_predeformed"))
    for stem in stems:
        path = mesh_path.with_name(stem + suffix)
        if path.exists():
            return path
    return None


def mesh_info_path(mesh_path):
    """The VaSP ``<mesh>_info.json`` of the legacy mesh at ``mesh_path``, or ``None``; see ``vasp_file``."""
    return vasp_file(mesh_path, "_info.json")


def probe_scale(domain, points):
    """The factor, 1 or 1e-3, that brings VaSP's probe ``points`` into the units of ``domain``: the one that
    puts the most of them inside its bounding box. vasp-generate-mesh writes the fluid probes in the units of
    the surface model, usually mm, also when it scales the mesh to metres. Collective."""
    x = domain.geometry.x
    low, high = np.empty(3), np.empty(3)
    domain.comm.Allreduce(x.min(axis=0) if len(x) else np.full(3, np.inf), low, op=MPI.MIN)
    domain.comm.Allreduce(x.max(axis=0) if len(x) else np.full(3, -np.inf), high, op=MPI.MAX)
    points = np.asarray(points, dtype=float).reshape(-1, 3)

    def inside(scale):
        return int(np.all((scale * points >= low) & (scale * points <= high), axis=1).sum())

    return max((1.0, 1e-3), key=inside)


def _ids(info, *keys):
    for key in keys:
        if key in info:
            value = info[key]
            return [int(v) for v in value] if isinstance(value, list) else [int(value)]
    raise KeyError(f"none of {keys} in the mesh info")


def read_mesh_info(path):
    """The ``LegacyIds`` of the VaSP ``_info.json`` at ``path``.

    vasp-generate-mesh writes ``inlet_id`` and ``outlet_ids`` as lists (with ``--has-multiple-inlets``,
    ``inlet_ids`` and ``outlet_id``), and the facet ids as they are in the ``.h5`` file. It writes the volume
    ids as given to the mesh generator, and the ``.h5`` file has them plus 1 (by default fluid 0 and solid 1
    in the info, 1 and 2 in the mesh), see ``generate_mesh`` and ``convert_xml_mesh_to_hdf5`` in VaSP's
    ``preprocessing_common.py``.
    """
    with open(path) as f:
        info = json.load(f)
    inlets = _ids(info, "inlet_ids", "inlet_id")
    # With several inlets, VaSP writes the outlets as "outlet_id"
    outlet_keys = ("outlet_id", "outlet_ids") if "inlet_ids" in info else ("outlet_ids", "outlet_id")
    if len(inlets) != 1:
        raise NotImplementedError(f"{path} has {len(inlets)} inlets {inlets}; only one inlet is supported")
    return LegacyIds(
        inlet=inlets[0],
        outlets=tuple(_ids(info, *outlet_keys)),
        solid_ends=int(info.get("solid_side_wall_id", LegacyFacetTag.SOLID_ENDS)),
        interface=int(info.get("interface_fsi_id", LegacyFacetTag.INTERFACE)),
        outer=int(info.get("solid_outer_wall_id", LegacyFacetTag.OUTER)),
        fluid_volume=int(info.get("fluid_volume_id", CellTag.FLUID - 1)) + 1,
        solid_volume=int(info.get("solid_volume_id", CellTag.SOLID - 1)) + 1,
        source="mesh_info",
    )


def present_values(domain, tags):
    """The sorted values of the meshtags ``tags`` on all ranks. Collective."""
    local = np.unique(tags.values)
    return np.unique(np.concatenate(domain.comm.allgather(local))).astype(int)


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


def legacy_ids_by_area(domain, legacy_ft):
    """The ``LegacyIds`` of a mesh without a VaSP info file: the openings are the facet ids other than VaSP's
    default wall ids (1, 11, 22, 33), the largest by area is the inlet and the others are the outlets, by
    decreasing area. On the ICA meshes, OUTLET_1 is then the MCA and OUTLET_2 the ACA."""
    openings = [int(v) for v in present_values(domain, legacy_ft) if v not in NON_OPENING_IDS]
    if not openings:
        raise ValueError("the mesh has no openings: no facet ids other than 1, 11, 22 and 33")
    by_area = sorted(openings, key=lambda tag: tagged_area(domain, legacy_ft, tag), reverse=True)
    return LegacyIds(inlet=by_area[0], outlets=tuple(by_area[1:]), source="area")


def legacy_ids(domain, legacy_ft, mesh_path=None, mesh_info=None):
    """The ``LegacyIds`` of the mesh read from ``mesh_path``: from ``mesh_info``, a path to a VaSP info file,
    if given, else from the info file next to the mesh if there is one, else by area."""
    if mesh_info is None and mesh_path is not None:
        mesh_info = mesh_info_path(mesh_path)
    return read_mesh_info(mesh_info) if mesh_info is not None else legacy_ids_by_area(domain, legacy_ft)


def _check_present(domain, tags, expected, what):
    present = present_values(domain, tags)
    missing = sorted(set(expected) - set(present))
    if missing:
        raise ValueError(f"the mesh has no {what} with the ids {missing} (it has {list(present)})")


def bc_facet_tags(domain, legacy_ft, ids=None, center=SPHERE_CENTER, radius=SPHERE_RADIUS):
    """Map legacy facet tags onto FacetTag and the outlet tags, splitting the wall at the sphere.

    ``ids`` are the ``LegacyIds`` of the mesh, by default those of ``legacy_ids_by_area``. The outlets are
    tagged ``outlet_tag(k)`` in the order of ``ids.outlets``.
    """
    if ids is None:
        ids = legacy_ids_by_area(domain, legacy_ft)
    _check_present(domain, legacy_ft, (ids.inlet, *ids.outlets, ids.solid_ends, ids.interface, ids.outer), "facets")

    old = legacy_ft.values
    inside = facets_in_sphere(domain, legacy_ft.indices, center, radius)

    new = np.zeros_like(old)
    new[old == ids.inlet] = FacetTag.INLET
    for k, legacy in enumerate(ids.outlets):
        new[old == legacy] = outlet_tag(k)
    new[old == ids.solid_ends] = FacetTag.RIGID

    interface = old == ids.interface
    new[interface & inside] = FacetTag.FSI
    new[interface & ~inside] = FacetTag.NO_SLIP

    outer = old == ids.outer
    new[outer & inside] = FacetTag.OUTER_FREE
    new[outer & ~inside] = FacetTag.RIGID

    keep = new > 0
    ft = dolfinx.mesh.meshtags(domain, legacy_ft.dim, legacy_ft.indices[keep], new[keep].astype(np.int32))
    ft.name = "facet_tags"
    return ft


def bc_cell_tags(domain, legacy_ct, fluid_volume=CellTag.FLUID, solid_volume=CellTag.SOLID):
    """Map the legacy volume ids ``fluid_volume`` and ``solid_volume`` (those of ``LegacyIds``) onto CellTag.
    Other volume ids, such as those of VaSP's variable wall thickness, are not supported."""
    present = present_values(domain, legacy_ct)
    unknown = sorted(set(present) - {fluid_volume, solid_volume})
    if unknown:
        raise ValueError(f"the mesh has volume ids {unknown} besides fluid {fluid_volume} and solid {solid_volume}")
    _check_present(domain, legacy_ct, (fluid_volume, solid_volume), "cells")
    new = np.where(legacy_ct.values == fluid_volume, CellTag.FLUID, CellTag.SOLID).astype(np.int32)
    ct = dolfinx.mesh.meshtags(domain, legacy_ct.dim, legacy_ct.indices, new)
    ct.name = "cell_tags"
    return ct


def check_facet_tags(values):
    """Raise an error unless the facet tag ``values`` (of all ranks) have every required tag and only known
    tags. Returns the outlet tags present, sorted."""
    values = np.unique(np.asarray(values, dtype=int))
    missing = sorted(int(tag) for tag in REQUIRED_FACET_TAGS if tag not in values)
    known = np.isin(values, list(FacetTag)) | is_outlet_tag(values)
    if missing or not known.all():
        raise RuntimeError(
            f"Unexpected facet tags {values.tolist()}: missing {missing}, unknown {values[~known].tolist()}"
        )
    return values[is_outlet_tag(values)].tolist()


def tag_info_path(xdmf_path):
    """The JSON file make_tagged_mesh.py writes next to the tagged mesh ``xdmf_path``."""
    xdmf_path = Path(xdmf_path)
    return xdmf_path.with_name(xdmf_path.stem + "_tags.json")


@dataclass
class TagInfo:
    """What make_tagged_mesh.py records about a tagged mesh: the FSI region (sphere) it split the wall at,
    the dome point and outward wall normal of the displacement QoIs (``None`` for the defaults of
    aneurysm_qoi.py), the outlet tags, VaSP's fluid and solid probe points in metres (``None`` if there
    are none), and where the tags came from."""

    fsi_center: tuple[float, float, float] = SPHERE_CENTER
    fsi_radius: float = SPHERE_RADIUS
    dome_point: tuple[float, float, float] | None = None
    dome_normal: tuple[float, float, float] | None = None
    outlet_tags: list[int] = field(default_factory=lambda: [int(FacetTag.OUTLET_1), int(FacetTag.OUTLET_2)])
    probe_points: list[list[float]] | None = None
    solid_probe_points: list[list[float]] | None = None
    legacy_ids: dict | None = None
    source_mesh: str | None = None
    scale: float = 1.0


def write_tag_info(xdmf_path, info):
    """Write ``info`` to ``tag_info_path(xdmf_path)``."""
    data = asdict(info)
    with open(tag_info_path(xdmf_path), "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def read_tag_info(xdmf_path):
    """The ``TagInfo`` of the tagged mesh ``xdmf_path``. Meshes tagged before the file was written, all of
    the ICA aneurysm, get the defaults, with a warning."""
    path = tag_info_path(xdmf_path)
    if not path.exists():
        warnings.warn(
            f"{path} not found: using the FSI sphere and dome of the ICA aneurysm meshes", stacklevel=2
        )
        return TagInfo()
    with open(path) as f:
        data = json.load(f)
    for key in ("fsi_center", "dome_point", "dome_normal"):
        if data.get(key) is not None:
            data[key] = tuple(data[key])
    return TagInfo(**data)

