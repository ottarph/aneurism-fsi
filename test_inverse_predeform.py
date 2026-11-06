# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of inverse_predeform.py: round trips forward and back on a small block, and the whole-mesh
displacement on a two-domain box. Run in parallel with ``mpirun -n 2 python -m pytest test_inverse_predeform.py``
(the P2 round trip on a curved mesh is serial)."""

import basix.ufl
import dolfinx
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from boundary_tags import CellTag, FacetTag
from inverse_predeform import (
    InverseProblem,
    RampedNewton,
    TaggedMesh,
    forward_residual,
    inverse_residual,
    lame,
    vertex_values,
)

E, NU = 1.0e6, 0.45
LENGTH, THICKNESS = 1.0, 0.25


def block(comm, n=4):
    return dolfinx.mesh.create_box(
        comm, [[0.0, 0.0, 0.0], [LENGTH, LENGTH, THICKNESS]], [n, n, 2], dolfinx.mesh.CellType.tetrahedron,
        ghost_mode=dolfinx.mesh.GhostMode.shared_facet,
    )


def curved_p2_block(n=3):
    """The block with a P2 coordinate element (serial), so that it can take a P2 displacement exactly."""
    linear = block(MPI.COMM_SELF, n)
    V = dolfinx.fem.functionspace(linear, ("P", 2))
    element = basix.ufl.element("Lagrange", "tetrahedron", 2, shape=(3,))
    return dolfinx.mesh.create_mesh(MPI.COMM_SELF, V.dofmap.list.astype(np.int64), ufl.Mesh(element),
                                    V.tabulate_dof_coordinates())


def node_values(u):
    """u at the geometry nodes of its mesh: the space must have the coordinate element's layout (P1 on an
    affine mesh, P2 on a P2 mesh)."""
    mesh = u.function_space.mesh
    values = np.zeros_like(mesh.geometry.x)
    values[mesh.geometry.dofmaps[0]] = u.x.array.reshape(-1, 3)[u.function_space.dofmap.list]
    return values


def solve(residual_of, mesh, degree, load, pressure, clamped, loaded, prefix, quadrature_degree):
    fdim = mesh.topology.dim - 1
    V = dolfinx.fem.functionspace(mesh, ("P", degree, (3,)))
    u = dolfinx.fem.Function(V)
    tags = dolfinx.mesh.meshtags(mesh, fdim, loaded, np.ones_like(loaded))
    bcs = [dolfinx.fem.dirichletbc(dolfinx.fem.Function(V), dolfinx.fem.locate_dofs_topological(V, fdim, clamped))]
    scale = dolfinx.fem.Constant(mesh, 0.0)
    lmbda, mu = lame(E, NU)
    residual = residual_of(
        u, ufl.TestFunction(V), lmbda, mu, scale * pressure, ufl.Measure("dx", domain=mesh),
        ufl.Measure("ds", domain=mesh, subdomain_data=tags)(1), load,
    )
    newton = RampedNewton(residual, u, bcs, scale, prefix=prefix, quadrature_degree=quadrature_degree,
                          options={"snes_atol": 1e-9, "snes_rtol": 1e-12})
    history = newton.solve(steps=4, verbose=False)  # raises if it fails
    newton.destroy()
    assert history[-1][0] == 1.0
    return u


def round_trip(mesh, degree, load, pressure=2000.0, quadrature_degree=4):
    """Inflate the block (clamped at x = 0, pressure on the top) forward, move the mesh to the deformed
    geometry, solve the inverse problem there, and return max |x + w - X| / max |u| over the nodes, and
    max |u| / LENGTH."""
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    clamped = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[0], 0.0))
    loaded = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[2], THICKNESS))
    reference = mesh.geometry.x.copy()

    u = solve(forward_residual, mesh, degree, load, pressure, clamped, loaded, "forward_", quadrature_degree)
    displacement = node_values(u)
    mesh.geometry.x[:] += displacement  # the same mesh, with the same facets, now at x = X + u
    w = solve(inverse_residual, mesh, degree, load, pressure, clamped, loaded, "inverse_", quadrature_degree)
    recovered = mesh.geometry.x + node_values(w)

    comm = mesh.comm
    max_u = comm.allreduce(np.linalg.norm(displacement, axis=1).max(), op=MPI.MAX)
    error = comm.allreduce(np.linalg.norm(recovered - reference, axis=1).max(), op=MPI.MAX)
    return error / max_u, max_u / LENGTH


@pytest.mark.parametrize("load", ["dead", "follower"])
def test_round_trip_p1(load):
    """With P1 on an affine mesh, the deformed mesh is affine, every integrand is constant on its cell or
    facet, and the inverse problem is the forward one written on x: it recovers X to solver tolerance."""
    error, deflection = round_trip(block(MPI.COMM_WORLD), 1, load, pressure=5000.0)
    assert deflection > 0.1  # a large deformation, not a linear one
    assert error < 1e-9


def test_round_trip_dead_differs_from_follower():
    """The two loads give different deformations, so the round trips test different things."""
    mesh_dead, mesh_follower = block(MPI.COMM_WORLD), block(MPI.COMM_WORLD)
    _, deflection = round_trip(mesh_dead, 1, "dead", pressure=5000.0)
    round_trip(mesh_follower, 1, "follower", pressure=5000.0)
    difference = np.abs(mesh_dead.geometry.x - mesh_follower.geometry.x).max()  # the deformed geometries
    assert MPI.COMM_WORLD.allreduce(difference, op=MPI.MAX) > 0.02 * deflection * LENGTH


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="the curved mesh is built in serial")
@pytest.mark.parametrize("load", ["dead", "follower"])
def test_round_trip_p2_curved(load):
    """With P2 on a P2 mesh, the deformed mesh is curved (P2 geometry) and the P2 space on it is the forward
    space mapped there. The round trip is then exact for any quadrature: at each quadrature point of the
    reference cell, sigma : grad_x v det(dx/dxi) = P : grad_X v det(dX/dxi), and on the facets Nanson's
    formula holds pointwise, so the discrete inverse equations are the forward ones, point by point."""
    for q in (4, 6):
        error, deflection = round_trip(curved_p2_block(), 2, load, quadrature_degree=q)
        assert deflection > 0.1
        assert error < 1e-9


def two_domain_box(path):
    """A unit cube, fluid for x < 0.5 and solid for x > 0.5, clamped (RIGID) at x = 1, with the FSI interface
    at x = 0.5 and the rest of the fluid boundary tagged INLET, written as make_tagged_mesh.py writes it."""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 4, 4, 4, dolfinx.mesh.CellType.tetrahedron)
    tdim, fdim = 3, 2
    mesh.topology.create_connectivity(fdim, tdim)
    n_cells = mesh.topology.index_map(tdim).size_local
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(n_cells, dtype=np.int32))
    cell_values = np.where(midpoints[:, 0] < 0.5, CellTag.FLUID, CellTag.SOLID).astype(np.int32)
    cell_tags = dolfinx.mesh.meshtags(mesh, tdim, np.arange(n_cells, dtype=np.int32), cell_values)
    cell_tags.name = "cell_tags"

    interface = dolfinx.mesh.locate_entities(mesh, fdim, lambda x: np.isclose(x[0], 0.5))
    rigid = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[0], 1.0))
    fluid_boundary = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: x[0] < 0.5 + 1e-12)
    indices = np.concatenate([interface, rigid, fluid_boundary])
    values = np.concatenate([np.full(len(interface), FacetTag.FSI), np.full(len(rigid), FacetTag.RIGID),
                             np.full(len(fluid_boundary), FacetTag.INLET)]).astype(np.int32)
    order = np.argsort(indices)
    facet_tags = dolfinx.mesh.meshtags(mesh, fdim, indices[order], values[order])
    facet_tags.name = "facet_tags"
    with dolfinx.io.XDMFFile(comm, path, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(cell_tags, mesh.geometry)
        f.write_meshtags(facet_tags, mesh.geometry)


def test_whole_mesh_displacement(tmp_path):
    """The inverse problem on the solid of a two-domain box, and w extended into the fluid: w is that of the
    solid on the solid and the interface, 0 on the rest of the fluid boundary, and harmonic in between."""
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "box.xdmf"), root=0)
    two_domain_box(path)
    tm = TaggedMesh(path)
    problem = InverseProblem(tm, 2.0e4, degree=2)
    problem.solve(steps=2)
    w = problem.whole_mesh_displacement()
    np.testing.assert_array_equal(w.x.array[problem.solid_dofs], problem.w.x.array)

    comm = MPI.COMM_WORLD
    max_w = comm.allreduce(np.linalg.norm(problem.w.x.array.reshape(-1, 3), axis=1).max(), op=MPI.MAX)
    assert max_w > 1e-3  # the pressure pushes the solid towards the clamp

    V = w.function_space
    coordinates = V.tabulate_dof_coordinates()
    values = w.x.array.reshape(-1, 3)
    outer_fluid = (coordinates[:, 0] < 0.5 - 1e-9) & (
        np.isclose(coordinates, 0.0).any(axis=1) | np.isclose(coordinates[:, 1:], 1.0).any(axis=1)
    )
    assert np.abs(values[outer_fluid]).max(initial=0.0) == 0.0
    inner_fluid = (coordinates[:, 0] < 0.5 - 1e-9) & ~outer_fluid
    assert comm.allreduce(np.abs(values[inner_fluid]).max(initial=0.0), op=MPI.MAX) > 0.1 * max_w

    # Inflating X (with straight edges) forward lands near x: the P2 nodes of X off the straight edges are lost
    reached, fsi_error, solid_error, max_u = problem.forward_check(1.0)
    assert reached == 1.0
    assert abs(max_u - max_w) < 0.1 * max_w
    assert solid_error < 0.05 * max_w

    points, vertex_w = vertex_values(w)
    if comm.rank == 0:
        assert len(points) == 125
        on_clamp = np.isclose(points[:, 0], 1.0)
        assert np.abs(vertex_w[on_clamp]).max() < 1e-15  # interpolated from P2
