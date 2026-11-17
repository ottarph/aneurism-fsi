# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of aneurysm_qoi.py on final_mesh_100k, with the FSI measures of aneurismFSI.solve. Run on one rank
and on several, as in ``mpirun -n 4 python -m pytest test_aneurysm_qoi.py``."""

from pathlib import Path
from types import SimpleNamespace

import dolfinx
import numpy as np
import pytest
import scifem
import ufl
from mpi4py import MPI
from xfsi_solver.tools.qoi import drag_lift_forms, find_point_dof

from aneurysm_qoi import DOME_NORMAL, DOME_POINT, WSS_EPSILON, aneurysm_qois, dome_from_mesh, nearest_facet_node
from boundary_tags import CellTag, FacetTag

MESH_PATH = Path(__file__).parent.parent / "new_meshes" / "final_mesh_100k_tagged.xdmf"
MAX_QUADRATURE_DEGREE = 6


@pytest.fixture(scope="module")
def problem():
    """The mesh, the FSI measures and the fields of aneurismFSI.solve, with the QoIs of aneurysm_qois."""
    if not MESH_PATH.exists():
        pytest.skip(f"{MESH_PATH} not found")
    comm = MPI.COMM_WORLD
    with dolfinx.io.XDMFFile(comm, MESH_PATH, "r") as infile:
        mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
        cell_tags = infile.read_meshtags(mesh, name="cell_tags")
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        facet_tags = infile.read_meshtags(mesh, name="facet_tags")
    tdim = mesh.topology.dim
    fluid_mesh, fluid_cell_map, _, _ = dolfinx.mesh.create_submesh(mesh, tdim, cell_tags.find(CellTag.FLUID))
    solid_mesh, solid_cell_map, _, _ = dolfinx.mesh.create_submesh(mesh, tdim, cell_tags.find(CellTag.SOLID))
    entity_maps = [fluid_cell_map, solid_cell_map]

    fsi_facets = facet_tags.find(FacetTag.FSI)
    idata = scifem.compute_interface_data(cell_tags, fsi_facets)
    fluid_entities, solid_entities = idata[:, :2], idata[:, 2:]
    ds_fsi_fluid = ufl.Measure("ds", domain=mesh, subdomain_data=[(101, fluid_entities.flatten())])(101)
    ds_fsi_solid = ufl.Measure("ds", domain=mesh, subdomain_data=[(102, solid_entities.flatten())])(102)

    element = ("P", 2, (3,))
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, element))
    p = dolfinx.fem.Function(dolfinx.fem.functionspace(fluid_mesh, ("P", 1)))
    u_f = dolfinx.fem.Function(dolfinx.fem.functionspace(fluid_mesh, element))
    u_s = dolfinx.fem.Function(dolfinx.fem.functionspace(solid_mesh, element))
    rho_f = dolfinx.fem.Constant(mesh, 1025.0)
    nu_f = dolfinx.fem.Constant(mesh, 3.5e-3 / 1025.0)

    measure = aneurysm_qois(
        mesh,
        u_f,
        u_s,
        v,
        p,
        nu_f,
        rho_f,
        ds_fsi_fluid,
        ds_fsi_solid,
        fsi_facets,
        fluid_entities,
        entity_maps,
        max_quadrature_degree=MAX_QUADRATURE_DEGREE,
    )
    return SimpleNamespace(
        comm=comm,
        mesh=mesh,
        v=v,
        p=p,
        u_f=u_f,
        u_s=u_s,
        rho_f=rho_f,
        nu_f=nu_f,
        mu_f=1025.0 * 3.5e-3 / 1025.0,
        ds_fsi_fluid=ds_fsi_fluid,
        fluid_entities=fluid_entities,
        entity_maps=entity_maps,
        measure=measure,
    )


def test_force_has_the_sign_of_drag_lift_forms(problem):
    """F_x is the drag and F_y minus the lift of drag_lift_forms, on a state that is not affine."""
    k = 300.0  # 1/m
    center = np.array([0.024, 0.02, 0.03])
    problem.v.interpolate(lambda x: 0.5 * np.vstack([np.sin(k * x[1]), np.cos(k * x[2]), np.sin(k * (x[0] + x[1]))]))
    problem.p.interpolate(lambda x: 5000.0 + 1000.0 * np.sin(k * x[0]) * np.cos(k * x[2]))
    problem.u_f.interpolate(lambda x: 1e-6 * (x - center[:, None]) / 0.008 * np.cos(k * x[2]))

    row = problem.measure()
    drag_forms, lift_forms = drag_lift_forms(
        problem.mesh,
        problem.u_f,
        problem.v,
        problem.p,
        problem.nu_f,
        problem.rho_f,
        [problem.ds_fsi_fluid],
        problem.entity_maps,
        max_quadrature_degree=MAX_QUADRATURE_DEGREE,
    )
    drag = problem.comm.reduce(dolfinx.fem.assemble_scalar(drag_forms[0]))
    lift = problem.comm.reduce(dolfinx.fem.assemble_scalar(lift_forms[0]))
    if problem.comm.rank == 0:
        assert row[0] == pytest.approx(drag, rel=1e-12)
        assert row[1] == pytest.approx(-lift, rel=1e-12)


def _fsi_facet_geometry(problem):
    """Area, centroid and unit normal out of the fluid of the FSI facets of ``problem.fluid_entities``."""
    mesh = problem.mesh
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim, tdim - 1)
    cell_to_facet = mesh.topology.connectivity(tdim, tdim - 1)
    cells, local_facets = problem.fluid_entities[:, 0], problem.fluid_entities[:, 1]
    facets = np.array([cell_to_facet.links(c)[f] for c, f in zip(cells, local_facets, strict=True)], dtype=np.int32)
    x = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, facets)]
    cell_centroids = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, tdim, cells)].mean(axis=1)
    cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    centroid = x.mean(axis=1)
    normal = cross / (2.0 * area[:, None])
    normal *= np.sign(np.sum(normal * (centroid - cell_centroids), axis=1))[:, None]
    return area, centroid, normal


def test_affine_state(problem):
    """On u = B x, v = G x and a constant pressure, the stress, the normal and det(F) are constant on each
    facet, so the QoIs are sums over the facets, which are computed here from the vertex coordinates."""
    B = 0.05 * np.array([[0.3, -0.2, 0.1], [0.4, 0.2, -0.5], [-0.1, 0.6, 0.1]])
    G = 100.0 * np.array([[0.2, 1.0, -0.3], [-0.7, 0.1, 0.5], [0.4, -0.2, -0.3]])  # 1/s
    p0 = 1000.0
    problem.u_f.interpolate(lambda x: B @ x)
    problem.u_s.interpolate(lambda x: B @ x)
    problem.v.interpolate(lambda x: G @ x)
    problem.p.x.array[:] = p0

    row = problem.measure()

    area, centroid, N = _fsi_facet_geometry(problem)
    F = np.eye(3) + B
    F_inv = np.linalg.inv(F)
    L = G @ F_inv  # the spatial velocity gradient
    sigma = -p0 * np.eye(3) + problem.mu_f * (L + L.T)
    pulled_back_normal = N @ F_inv  # rows F^{-T} N
    force = -np.linalg.det(F) * (area[:, None] * pulled_back_normal @ sigma.T).sum(axis=0)
    n = pulled_back_normal / np.linalg.norm(pulled_back_normal, axis=1)[:, None]
    t = n @ sigma.T
    tau = t - np.sum(t * n, axis=1)[:, None] * n
    wss = np.sqrt(np.sum(tau * tau, axis=1) + WSS_EPSILON**2)
    dV = np.sum(area * np.sum((centroid @ B.T) * N, axis=1))

    comm = problem.comm
    total_area = comm.allreduce(area.sum(), op=MPI.SUM)
    force = comm.allreduce(force, op=MPI.SUM)
    wss_mean = comm.allreduce(np.sum(area * wss), op=MPI.SUM) / total_area
    wss_max = comm.allreduce(np.max(wss, initial=0.0), op=MPI.MAX)
    dV = comm.allreduce(dV, op=MPI.SUM)
    u_spot = B @ DOME_POINT

    if comm.rank == 0:
        expected = [*force, p0, wss_mean, wss_max, *u_spot, u_spot @ DOME_NORMAL, dV]
        np.testing.assert_allclose(row, expected, rtol=1e-10)


@pytest.mark.parametrize(("mesh_name", "max_distance"), [("final_mesh_100k", 1e-12), ("final_mesh_200k", 4e-5)])
def test_dome_node(mesh_name, max_distance):
    """The dome node is DOME_POINT on final_mesh_100k, and the P2 node on the FSI wall nearest it on the others,
    which the solid displacement has on exactly one rank."""
    mesh_path = MESH_PATH.with_name(f"{mesh_name}_tagged.xdmf")
    if not mesh_path.exists():
        pytest.skip(f"{mesh_path} not found")
    comm = MPI.COMM_WORLD
    with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
        mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
        cell_tags = infile.read_meshtags(mesh, name="cell_tags")
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        facet_tags = infile.read_meshtags(mesh, name="facet_tags")
    solid_mesh, _, _, _ = dolfinx.mesh.create_submesh(mesh, mesh.topology.dim, cell_tags.find(CellTag.SOLID))
    element = ("P", 2, (3,))

    dome_node = nearest_facet_node(dolfinx.fem.functionspace(mesh, element), facet_tags.find(FacetTag.FSI), DOME_POINT)

    assert np.linalg.norm(dome_node - DOME_POINT) <= max_distance
    assert np.all(comm.allgather(dome_node) == dome_node)
    find_point_dof(dolfinx.fem.functionspace(solid_mesh, element), dome_node, atol=1e-9)


def test_dome_from_mesh_100k():
    """The dome rule gives DOME_POINT on final_mesh_100k, where it was defined, and nearly DOME_NORMAL."""
    if not MESH_PATH.exists():
        pytest.skip(f"{MESH_PATH} not found")
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, MESH_PATH, "r") as infile:
        mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
        ct = infile.read_meshtags(mesh, name="cell_tags")
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        ft = infile.read_meshtags(mesh, name="facet_tags")
    point, normal = dome_from_mesh(mesh, ft, ct)
    np.testing.assert_allclose(point, DOME_POINT, rtol=0, atol=1e-12)
    assert np.degrees(np.arccos(normal @ DOME_NORMAL)) < 1.0
    near, near_normal = dome_from_mesh(mesh, ft, ct, near=DOME_POINT + 1e-5)
    np.testing.assert_allclose(near, DOME_POINT, rtol=0, atol=1e-12)
    np.testing.assert_allclose(near_normal, normal, rtol=0, atol=1e-14)
