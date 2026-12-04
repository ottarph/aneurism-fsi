# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of the tag mapping of boundary_tags.py and make_tagged_mesh.py, on small synthetic meshes and, when
they are there, on the legacy and VaSP meshes. Run on one rank and on several, as in
``mpirun -n 3 python -m pytest test_boundary_tags.py``.

The VaSP mesh ``meshes/vasp/trifurcation/trifurcation.h5`` (not in git) is made, in the VaSP v1.1 environment,
from the synthetic surface of make_test_surface.py, a parent vessel with a sac and three outlets:

    python make_test_surface.py meshes/vasp/trifurcation/trifurcation.stl
    cd meshes/vasp/trifurcation
    vasp-generate-mesh -i trifurcation.stl -m diameter -c 2.5 -viz False -sch5 0.001 -nbf 1 -nbs 1
"""

import json
import shutil
from pathlib import Path

import dolfinx
import h5py
import numpy as np
import pytest
from mpi4py import MPI

from aneurysm_qoi import dome_from_mesh
from boundary_tags import (
    OUTLET_TAG_OFFSET,
    SPHERE_CENTER,
    SPHERE_RADIUS,
    CellTag,
    FacetTag,
    LegacyIds,
    OpeningRegion,
    TagInfo,
    bc_cell_tags,
    bc_facet_tags,
    check_facet_tags,
    is_outlet_tag,
    legacy_ids,
    legacy_ids_by_area,
    mesh_info_path,
    opening_region,
    outlet_tag,
    probe_scale,
    read_mesh_info,
    read_tag_info,
    rigid_ends_facet_tags,
    tag_info_path,
    vasp_file,
    write_tag_info,
)
from meshread import read_legacy_mesh

ROOT = Path(__file__).parent.parent
LEGACY_100K = ROOT / "meshes" / "final_mesh_100k.h5"
TRIFURCATION = ROOT / "meshes" / "vasp" / "trifurcation" / "trifurcation.h5"
# The FSI sphere around the sac of the trifurcation, in metres
TRIFURCATION_REGION = ((0.0032, 0.0, 0.010), 0.0035)

comm = MPI.COMM_WORLD


def counts(domain, tags):
    """Number of owned entities per tag value, summed over the ranks."""
    n_owned = domain.topology.index_map(tags.dim).size_local
    owned = tags.values[tags.indices < n_owned]
    local = {int(v): int((owned == v).sum()) for v in np.unique(owned)}
    total = {}
    for part in comm.allgather(local):
        for v, n in part.items():
            total[v] = total.get(v, 0) + n
    return total


# The synthetic legacy mesh: the unit cube, fluid for x < 1/2 and solid for x > 1/2. Its facets on x = 0 are
# four openings in strips of y with the areas below, the facets on x = 1/2 the interface, those on x = 1 the
# solid ends and those on z = 1 of the solid the outer wall. The sphere at the centre of the face z = 1 splits
# the interface and the outer wall.
STRIPS = ((0.0, 0.25, 7), (0.25, 0.375, 4), (0.375, 0.75, 2), (0.75, 1.0, 5))  # (y from, y to, legacy id)
STRIP_AREA = {7: 0.25, 4: 0.125, 2: 0.375, 5: 0.25}
CUBE_SPHERE = ((0.5, 0.5, 1.0), 0.3)


@pytest.fixture(scope="module")
def cube():
    domain = dolfinx.mesh.create_unit_cube(comm, 8, 8, 8)
    tdim, fdim = domain.topology.dim, domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, tdim)

    cells = np.arange(domain.topology.index_map(tdim).size_local + domain.topology.index_map(tdim).num_ghosts,
                      dtype=np.int32)
    solid = dolfinx.mesh.compute_midpoints(domain, tdim, cells)[:, 0] > 0.5
    ct = dolfinx.mesh.meshtags(domain, tdim, cells, np.where(solid, 2, 1).astype(np.int32))

    facets, values = [], []

    def add(marker, value):
        found = dolfinx.mesh.locate_entities(domain, fdim, marker)
        facets.append(found)
        values.append(np.full(len(found), value, dtype=np.int32))

    for y0, y1, legacy in STRIPS:
        add(lambda x, y0=y0, y1=y1: np.isclose(x[0], 0.0) & (x[1] >= y0 - 1e-12) & (x[1] <= y1 + 1e-12), legacy)
    add(lambda x: np.isclose(x[0], 0.5), 22)
    add(lambda x: np.isclose(x[0], 1.0), 11)
    add(lambda x: np.isclose(x[2], 1.0) & (x[0] >= 0.5 - 1e-12), 33)
    facets, values = np.concatenate(facets), np.concatenate(values)
    # A facet at the corner of two strips is found by both; keep one
    facets, first = np.unique(facets, return_index=True)
    ft = dolfinx.mesh.meshtags(domain, fdim, facets, values[first])
    return domain, ct, ft


def test_outlet_tags():
    assert [outlet_tag(k) for k in range(4)] == [FacetTag.OUTLET_1, FacetTag.OUTLET_2, OUTLET_TAG_OFFSET + 2,
                                                 OUTLET_TAG_OFFSET + 3]
    assert is_outlet_tag([outlet_tag(k) for k in range(6)]).all()
    assert not is_outlet_tag([t for t in FacetTag if t not in (FacetTag.OUTLET_1, FacetTag.OUTLET_2)]).any()
    with pytest.raises(ValueError):
        outlet_tag(-1)


def test_check_facet_tags():
    required = [FacetTag.INLET, FacetTag.FSI, FacetTag.NO_SLIP, FacetTag.RIGID, FacetTag.OUTER_FREE]
    assert check_facet_tags(required) == []
    assert check_facet_tags(list(FacetTag)) == [FacetTag.OUTLET_1, FacetTag.OUTLET_2]
    assert check_facet_tags([*FacetTag, 102, 103]) == [2, 3, 102, 103]
    with pytest.raises(RuntimeError, match="missing"):
        check_facet_tags([FacetTag.INLET, FacetTag.FSI])
    with pytest.raises(RuntimeError, match="unknown"):
        check_facet_tags([*required, 50])


def test_ids_by_area(cube):
    """Without an info file, the openings are the facet ids other than 1, 11, 22 and 33, the largest by area
    is the inlet and the outlets follow by decreasing area."""
    domain, _, ft = cube
    ids = legacy_ids_by_area(domain, ft)
    assert ids.source == "area"
    assert ids.inlet == 2
    assert sorted(ids.outlets[:2]) == [5, 7]  # of equal area
    assert ids.outlets[2] == 4


def test_bc_facet_tags_by_area(cube):
    domain, ct, ft = cube
    ids = legacy_ids_by_area(domain, ft)
    new = bc_facet_tags(domain, ft, ids, *CUBE_SPHERE)
    n_new, n_old = counts(domain, new), counts(domain, ft)
    assert n_new[FacetTag.INLET] == n_old[2]
    for k, legacy in enumerate(ids.outlets):
        assert n_new[outlet_tag(k)] == n_old[legacy]
    assert n_new[FacetTag.FSI] + n_new[FacetTag.NO_SLIP] == n_old[22]
    assert n_new[FacetTag.OUTER_FREE] + n_new[FacetTag.RIGID] == n_old[33] + n_old[11]
    assert n_new[FacetTag.FSI] > 0 and n_new[FacetTag.NO_SLIP] > 0 and n_new[FacetTag.OUTER_FREE] > 0
    assert check_facet_tags(list(n_new)) == [2, 3, 102]


def test_plane_ends_keep_only_legacy_end_rings_rigid(cube):
    domain, _, ft = cube
    ids = legacy_ids_by_area(domain, ft)
    tags = bc_facet_tags(domain, ft, ids, *CUBE_SPHERE, plane_ends=True)
    original = counts(domain, ft)
    expected = {
        FacetTag.INLET: original[ids.inlet],
        FacetTag.FSI: original[ids.interface],
        FacetTag.RIGID: original[ids.solid_ends],
        FacetTag.OUTER_FREE: original[ids.outer],
        **{outlet_tag(k): original[legacy] for k, legacy in enumerate(ids.outlets)},
    }
    assert counts(domain, tags) == expected
    assert check_facet_tags(list(expected), plane_ends=True) == [2, 3, 102]
    with pytest.raises(RuntimeError, match="NO_SLIP"):
        check_facet_tags([*expected, FacetTag.NO_SLIP], plane_ends=True)
    with pytest.raises(RuntimeError, match="missing"):
        check_facet_tags(list(expected))


def write_info(path, **overrides):
    info = {"inlet_id": [5], "outlet_ids": [7, 2, 4], "solid_side_wall_id": 11, "interface_fsi_id": 22,
            "solid_outer_wall_id": 33, "fluid_volume_id": 0, "solid_volume_id": 1, "inlet_area": 0.25}
    info.update(overrides)
    info = {key: value for key, value in info.items() if value is not None}
    if comm.rank == 0:
        path.write_text(json.dumps(info))
    comm.barrier()
    return path


@pytest.fixture
def shared_tmp(tmp_path):
    """A temporary directory that all ranks share, that of rank 0."""
    return Path(comm.bcast(str(tmp_path), root=0))


def test_read_mesh_info(shared_tmp):
    ids = read_mesh_info(write_info(shared_tmp / "m_info.json"))
    assert ids == LegacyIds(inlet=5, outlets=(7, 2, 4), fluid_volume=1, solid_volume=2, source="mesh_info")
    # vasp-generate-mesh with --has-multiple-inlets writes inlet_ids and outlet_id
    ids = read_mesh_info(write_info(shared_tmp / "n_info.json", inlet_id=None, outlet_ids=None,
                                    inlet_ids=[3], outlet_id=[2]))
    assert (ids.inlet, ids.outlets) == (3, (2,))
    with pytest.raises(NotImplementedError):
        read_mesh_info(write_info(shared_tmp / "o_info.json", inlet_id=[2, 3], outlet_ids=[4]))


def test_mesh_info_path(shared_tmp):
    assert mesh_info_path(shared_tmp / "m.h5") is None
    write_info(shared_tmp / "m_info.json")
    assert mesh_info_path(shared_tmp / "m.h5") == shared_tmp / "m_info.json"
    # vasp-predeform-mesh writes m_predeformed.h5 and no info file of its own
    assert mesh_info_path(shared_tmp / "m_predeformed.h5") == shared_tmp / "m_info.json"


def test_bc_facet_tags_from_mesh_info(cube, shared_tmp):
    """The info file decides the inlet and the order of the outlets, not the areas."""
    domain, _, ft = cube
    write_info(shared_tmp / "m_info.json")
    ids = legacy_ids(domain, ft, mesh_path=shared_tmp / "m.h5")
    assert ids.source == "mesh_info"
    new = bc_facet_tags(domain, ft, ids, *CUBE_SPHERE)
    n_new, n_old = counts(domain, new), counts(domain, ft)
    assert n_new[FacetTag.INLET] == n_old[5]
    assert [n_new[outlet_tag(k)] for k in range(3)] == [n_old[7], n_old[2], n_old[4]]
    # An id in the info file that the mesh does not have
    with pytest.raises(ValueError, match="no facets"):
        bc_facet_tags(domain, ft, LegacyIds(inlet=5, outlets=(7, 2, 4, 9)), *CUBE_SPHERE)


def test_bc_cell_tags(cube):
    domain, ct, _ = cube
    assert counts(domain, bc_cell_tags(domain, ct)) == counts(domain, ct)
    shifted = dolfinx.mesh.meshtags(domain, ct.dim, ct.indices, ct.values - 1)  # VaSP's ids before + 1
    assert counts(domain, bc_cell_tags(domain, shifted, 0, 1)) == counts(domain, ct)
    with pytest.raises(ValueError, match="volume ids"):
        bc_cell_tags(domain, shifted)


def test_probe_scale(cube):
    """VaSP's fluid probes are in the units of the surface model, usually mm, and the solid ones in those of
    the mesh."""
    domain, _, _ = cube
    points = np.array([[0.2, 0.3, 0.4], [0.9, 0.1, 0.5]])  # in the unit cube, in metres
    assert probe_scale(domain, 1000 * points) == 1e-3
    assert probe_scale(domain, points) == 1.0


def test_vasp_file(shared_tmp):
    for name in ("m_probe_point.json", "m_solid_probe.json"):
        if comm.rank == 0:
            (shared_tmp / name).write_text("[[0, 0, 0]]")
    comm.barrier()
    assert vasp_file(shared_tmp / "m.h5", "_probe_point.json") == shared_tmp / "m_probe_point.json"
    assert vasp_file(shared_tmp / "m_predeformed.h5", "_solid_probe.json") == shared_tmp / "m_solid_probe.json"
    assert vasp_file(shared_tmp / "m.h5", "_info.json") is None


@pytest.mark.parametrize("plane_ends", [False, True])
def test_tag_info_roundtrip(shared_tmp, plane_ends):
    xdmf = shared_tmp / "mesh_tagged.xdmf"
    with pytest.warns(UserWarning, match="not found"):
        default = read_tag_info(xdmf)
    assert (default.fsi_center, default.fsi_radius, default.dome_point) == (SPHERE_CENTER, SPHERE_RADIUS, None)
    info = TagInfo(fsi_center=(1.0, 2.0, 3.0), fsi_radius=0.5, dome_point=(1.0, 2.0, 3.5),
                   dome_normal=(0.0, 0.0, 1.0), outlet_tags=[2, 3, 102], scale=1e-3, plane_ends=plane_ends)
    if comm.rank == 0:
        write_tag_info(xdmf, info)
    comm.barrier()
    assert tag_info_path(xdmf).name == "mesh_tagged_tags.json"
    assert read_tag_info(xdmf) == info


@pytest.mark.skipif(not LEGACY_100K.exists(), reason=f"{LEGACY_100K} not found")
def test_legacy_100k_unchanged():
    """The fallback by area gives the tags of the ICA meshes as before: the counts that make_tagged_mesh.py
    printed for final_mesh_100k before outlets and info files were added."""
    domain, ct, ft = read_legacy_mesh(LEGACY_100K)
    ids = legacy_ids(domain, ft, mesh_path=LEGACY_100K)
    assert (ids.source, ids.inlet, ids.outlets) == ("area", 2, (4, 3))
    new = bc_facet_tags(domain, ft, ids)
    assert counts(domain, new) == {FacetTag.INLET: 101, FacetTag.OUTLET_1: 78, FacetTag.OUTLET_2: 48,
                                   FacetTag.FSI: 1490, FacetTag.NO_SLIP: 2965, FacetTag.RIGID: 3132,
                                   FacetTag.OUTER_FREE: 1479}
    assert counts(domain, bc_cell_tags(domain, ct)) == {CellTag.FLUID: 59969, CellTag.SOLID: 26730}


@pytest.mark.skipif(not TRIFURCATION.exists(), reason=f"{TRIFURCATION} not found")
def test_vasp_trifurcation(shared_tmp):
    """A mesh from vasp-generate-mesh with three outlets, from its info file, and the same mesh predeformed:
    vasp-predeform-mesh only moves the coordinates, which gives the same tags."""
    center, radius = TRIFURCATION_REGION
    domain, ct, ft = read_legacy_mesh(TRIFURCATION)
    ids = legacy_ids(domain, ft, mesh_path=TRIFURCATION)
    assert (ids.source, ids.inlet, ids.outlets) == ("mesh_info", 3, (2, 4, 5))
    new = bc_facet_tags(domain, ft, ids, center, radius)
    n_new = counts(domain, new)
    assert check_facet_tags(list(n_new)) == [2, 3, 102]
    assert counts(domain, bc_cell_tags(domain, ct, ids.fluid_volume, ids.solid_volume)) == counts(domain, ct)
    point, normal = dome_from_mesh(domain, new, bc_cell_tags(domain, ct, ids.fluid_volume, ids.solid_volume))
    assert np.linalg.norm(point - center) < radius

    # A predeformed copy, moved by a smooth displacement of 10 um, with the info file of the original only
    predeformed = shared_tmp / "trifurcation_predeformed.h5"
    if comm.rank == 0:
        shutil.copy(TRIFURCATION.with_name("trifurcation_info.json"), shared_tmp)
        shutil.copy(TRIFURCATION, predeformed)
        with h5py.File(predeformed, "r+") as f:
            x = f["mesh/coordinates"]
            x[...] = x[:] + 1e-5 * np.sin(x[:] / 0.01)
    comm.barrier()
    domain_p, _, ft_p = read_legacy_mesh(predeformed)
    ids_p = legacy_ids(domain_p, ft_p, mesh_path=predeformed)
    assert ids_p == ids
    assert counts(domain_p, bc_facet_tags(domain_p, ft_p, ids_p, center, radius)) == n_new


# A straight vessel of square cross-section along x: the box [0, 10] x [-1, 1]^2, fluid where |y|, |z| < 1/2 and
# solid around it, tagged as make_tagged_mesh.py tags a mesh with all of the wall rigid: the inlet at x = 0, the
# outlet at x = 10, the lumen wall NO_SLIP, the outer surface and the end rings RIGID. The openings have area 1.
TUBE_LENGTH = 10.0
TUBE_DIAMETER = np.sqrt(4 / np.pi)


@pytest.fixture(scope="module")
def tube():
    domain = dolfinx.mesh.create_box(comm, [[0.0, -1.0, -1.0], [TUBE_LENGTH, 1.0, 1.0]], [40, 8, 8])
    tdim, fdim = domain.topology.dim, domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, tdim)
    eps = 1e-10

    def lumen(x):
        return (np.abs(x[1]) <= 0.5 + eps) & (np.abs(x[2]) <= 0.5 + eps)

    cells = np.arange(domain.topology.index_map(tdim).size_local + domain.topology.index_map(tdim).num_ghosts,
                      dtype=np.int32)
    mids = dolfinx.mesh.compute_midpoints(domain, tdim, cells)
    ct = dolfinx.mesh.meshtags(domain, tdim, cells, np.where(lumen(mids.T), CellTag.FLUID, CellTag.SOLID)
                               .astype(np.int32))

    ends = (lambda x: np.isclose(x[0], 0.0), lambda x: np.isclose(x[0], TUBE_LENGTH))
    markers = (
        (FacetTag.INLET, lambda x: ends[0](x) & lumen(x)),
        (FacetTag.OUTLET_1, lambda x: ends[1](x) & lumen(x)),
        (FacetTag.NO_SLIP, lambda x: lumen(x) & (np.isclose(np.abs(x[1]), 0.5) | np.isclose(np.abs(x[2]), 0.5))),
        (FacetTag.RIGID, lambda x: (ends[0](x) | ends[1](x)) & ~lumen(x)),
        (FacetTag.RIGID, lambda x: np.isclose(np.abs(x[1]), 1.0) | np.isclose(np.abs(x[2]), 1.0)),
    )
    facets, values = [], []
    for value, marker in markers:
        found = dolfinx.mesh.locate_entities(domain, fdim, marker)
        facets.append(found)
        values.append(np.full(len(found), value, dtype=np.int32))
    facets, values = np.concatenate(facets), np.concatenate(values)
    facets, first = np.unique(facets, return_index=True)
    ft = dolfinx.mesh.meshtags(domain, fdim, facets, values[first])
    ft.name = "facet_tags"
    return domain, ct, ft


def test_opening_region(tube):
    domain, _, ft = tube
    region = opening_region(domain, ft)
    inlet, outlet = region.openings
    assert (inlet.tag, outlet.tag) == (FacetTag.INLET, FacetTag.OUTLET_1)
    assert np.allclose(inlet.centroid, (0, 0, 0)) and np.allclose(outlet.centroid, (TUBE_LENGTH, 0, 0))
    assert np.allclose(inlet.normal, (1, 0, 0)) and np.allclose(outlet.normal, (-1, 0, 0))
    assert np.isclose(inlet.diameter, TUBE_DIAMETER) and np.isclose(outlet.diameter, TUBE_DIAMETER)

    d = TUBE_DIAMETER
    points = np.array([[0.0, 0.9, 0.9], [0.99 * d, 0, 0], [1.01 * d, 0, 0], [5.0, 0, 0],
                       [TUBE_LENGTH - 0.99 * d, 0.5, 0], [-0.05 * d, 0, 0], [-0.2 * d, 0, 0], [0.5, 1.6 * d, 0]])
    assert region.contains(points).tolist() == [True, True, False, False, True, True, False, False]
    # The margin of MUMPS_ON_SOLID moves the far end of each slab towards its opening
    assert region.contains(points[1:2], shrink=0.1).tolist() == [False]
    assert OpeningRegion.from_dict(json.loads(json.dumps(region.to_dict()))) == region


def test_rigid_ends_facet_tags(tube):
    domain, _, ft = tube
    region = opening_region(domain, ft)
    new = rigid_ends_facet_tags(domain, ft, region)
    n_new, n_old = counts(domain, new), counts(domain, ft)
    assert n_new[FacetTag.INLET] == n_old[FacetTag.INLET] and n_new[FacetTag.OUTLET_1] == n_old[FacetTag.OUTLET_1]
    assert n_new[FacetTag.FSI] + n_new[FacetTag.NO_SLIP] == n_old[FacetTag.NO_SLIP]
    assert n_new[FacetTag.OUTER_FREE] + n_new[FacetTag.RIGID] == n_old[FacetTag.RIGID]
    assert check_facet_tags(list(n_new)) == [FacetTag.OUTLET_1]

    # The rigid wall reaches one diameter from each end, measured at the facet midpoints
    mids = dolfinx.mesh.compute_midpoints(domain, ft.dim, new.indices)
    x = mids[:, 0]
    near_end = (x <= TUBE_DIAMETER) | (x >= TUBE_LENGTH - TUBE_DIAMETER)
    for elastic, rigid in ((FacetTag.FSI, FacetTag.NO_SLIP), (FacetTag.OUTER_FREE, FacetTag.RIGID)):
        assert not near_end[new.values == elastic].any()
        assert near_end[new.values == rigid].all()
    # The end rings stay rigid
    ring = (np.isclose(x, 0) | np.isclose(x, TUBE_LENGTH)) & (new.values != FacetTag.INLET) & (
        new.values != FacetTag.OUTLET_1)
    assert (new.values[ring] == FacetTag.RIGID).all()
    # Retagging again gives the same tags
    assert counts(domain, rigid_ends_facet_tags(domain, new, region)) == n_new


def test_opening_diameters(tube):
    """A slab length per opening: three diameters at the inlet, the default one at the outlet."""
    domain, _, ft = tube
    d = TUBE_DIAMETER
    region = opening_region(domain, ft, opening_diameters={int(FacetTag.INLET): 3.0})
    inlet, outlet = region.openings
    assert region.slab_diameters(inlet) == 3.0 and region.slab_diameters(outlet) == 1.0
    points = np.array([[2.9 * d, 0, 0], [3.1 * d, 0, 0], [TUBE_LENGTH - 0.9 * d, 0, 0], [TUBE_LENGTH - 1.1 * d, 0, 0]])
    assert region.contains(points).tolist() == [True, False, True, False]
    # Through JSON (string keys) and back; without overrides the dict is as before
    assert OpeningRegion.from_dict(json.loads(json.dumps(region.to_dict()))) == region
    assert "opening_diameters" not in opening_region(domain, ft).to_dict()
    with pytest.raises(ValueError, match="names no opening"):
        opening_region(domain, ft, opening_diameters={7: 2.0})

    new = rigid_ends_facet_tags(domain, ft, region)
    x = dolfinx.mesh.compute_midpoints(domain, ft.dim, new.indices)[:, 0]
    near_end = (x <= 3 * d) | (x >= TUBE_LENGTH - d)
    for elastic, rigid in ((FacetTag.FSI, FacetTag.NO_SLIP), (FacetTag.OUTER_FREE, FacetTag.RIGID)):
        assert not near_end[new.values == elastic].any()
        assert near_end[new.values == rigid].all()


def test_rigid_ends_keeps_end_rings(tube):
    """A slab too narrow to take in the end rings is refused, not tagged traction free."""
    domain, _, ft = tube
    with pytest.raises(ValueError, match="end rings"):
        rigid_ends_facet_tags(domain, ft, opening_region(domain, ft, lateral=0.6))


def test_tag_info_rigid_region(tube, shared_tmp):
    domain, _, ft = tube
    region = opening_region(domain, ft)
    xdmf = shared_tmp / "tube_tagged.xdmf"
    if comm.rank == 0:
        write_tag_info(xdmf, TagInfo(rigid_region=region.to_dict()))
    comm.barrier()
    info = read_tag_info(xdmf)
    assert info.opening_region() == region
    assert TagInfo().opening_region() is None
