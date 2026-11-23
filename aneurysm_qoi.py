# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Quantities of interest of the aneurysm sac: the fluid load and the wall shear stress on the FSI wall, and the
deformation of the wall."""

from collections.abc import Callable
from pathlib import Path

import basix
import dolfinx
import numpy as np
import ufl
from mpi4py import MPI
from scipy.spatial import cKDTree
from xfsi_solver.fsi.materials import Fluid
from xfsi_solver.tools.qoi import find_point_dof
from xfsi_solver.tools.quadrature import cap_quadrature_degree

from boundary_tags import CellTag, FacetTag

ANEURYSM_QOI_HEADER = "t\tF_x\tF_y\tF_z\tp_mean\twss_mean\twss_max\tu_x\tu_y\tu_z\tu_n\tdV"

# The y-axis labels of plot_run_qois, by column of ANEURYSM_QOI_HEADER.
ANEURYSM_QOI_LABELS = {
    "F_x": "$x$-component of the fluid force on the sac [N]",
    "F_y": "$y$-component of the fluid force on the sac [N]",
    "F_z": "$z$-component of the fluid force on the sac [N]",
    "p_mean": "Mean pressure on the sac [Pa]",
    "wss_mean": "Mean wall shear stress on the sac [Pa]",
    "wss_max": "Maximum wall shear stress on the sac [Pa]",
    "u_x": "$x$-displacement of the dome [m]",
    "u_y": "$y$-displacement of the dome [m]",
    "u_z": "$z$-displacement of the dome [m]",
    "u_n": "Normal displacement of the dome [m]",
    "dV": "Volume change of the sac [m$^3$]",
}

# The dome of the ICA aneurysm: the FSI vertex farthest from the clamped wall on final_mesh_100k (see
# dome_from_mesh). The other meshes have no node there, and their farthest vertices wander by up to 0.5 mm, so
# the QoIs take the P2 node on the FSI wall nearest this point instead, 34 to 84 um from it on the 200k to 800k
# meshes. Other geometries get their dome from dome_from_mesh, through make_tagged_mesh.py.
DOME_POINT = np.array([0.0287731, 0.0206753, 0.0286068])
# The outward wall normal at the dome, out of the lumen, computed from the legacy mesh.
DOME_NORMAL = np.array([0.403, 0.880, -0.251])
DOME_NORMAL /= np.linalg.norm(DOME_NORMAL)

# Regularizes |tau| = sqrt(tau . tau + WSS_EPSILON^2), so that it is differentiable at tau = 0. Small next to
# the wall shear stress of the inflow, of order 1 Pa.
WSS_EPSILON = 1e-10  # Pa


def piola_traction(
    mesh: dolfinx.mesh.Mesh,
    u: dolfinx.fem.Function,
    v: dolfinx.fem.Function,
    p: dolfinx.fem.Function,
    nu_f: dolfinx.fem.Constant,
    rho_f: dolfinx.fem.Constant,
) -> tuple[ufl.core.expr.Expr, ufl.core.expr.Expr, ufl.core.expr.Expr]:
    """The fluid traction of ``drag_lift_forms`` in xfsi_solver.tools.qoi, as ``(traction, F, normal)``: the
    Cauchy stress times the pulled-back normal, sigma F^{-T} N, with F = I + grad(u) and N the reference normal
    of ``mesh``, out of the fluid on the fluid side of a facet. Times det(F), it is the force on the fluid per
    reference area. The library builds it inside drag_lift_forms, so the same lines are here.
    """
    normal = ufl.FacetNormal(mesh)
    F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u)
    transformed_normal = ufl.dot(ufl.inv(F.T), normal)
    traction = ufl.dot(Fluid.NS(u, v, p, nu_f, rho_f), transformed_normal)
    return traction, F, normal


def facet_area(mesh: dolfinx.mesh.Mesh, facets: np.ndarray) -> float:
    """Area of the owned facets among the triangles ``facets`` of the affine tetrahedral ``mesh``, summed over
    the ranks from the vertex coordinates. Collective."""
    fdim = mesh.topology.dim - 1
    owned = facets[facets < mesh.topology.index_map(fdim).size_local]
    x = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, fdim, owned)]
    local = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum()
    return mesh.comm.allreduce(local, op=MPI.SUM)


def nearest_facet_node(space: dolfinx.fem.FunctionSpace, facets: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Coordinates of the node of ``space`` on ``facets`` nearest to ``point``, on every rank. Collective."""
    comm = space.mesh.comm
    dofs = dolfinx.fem.locate_dofs_topological(space, space.mesh.topology.dim - 1, facets)
    coordinates = space.tabulate_dof_coordinates()[dofs]
    distances = np.linalg.norm(coordinates - point, axis=1)
    nearest = np.argmin(distances) if len(dofs) > 0 else None
    _, root = comm.allreduce((distances[nearest] if nearest is not None else np.inf, comm.rank), op=MPI.MINLOC)
    return comm.bcast(coordinates[nearest] if comm.rank == root else None, root=root)


def dome_from_mesh(
    mesh: dolfinx.mesh.Mesh,
    facet_tags: dolfinx.mesh.MeshTags,
    cell_tags: dolfinx.mesh.MeshTags,
    near: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The dome of the aneurysm, as ``(point, normal)`` on every rank: the vertex of the FSI facets farthest
    from the vertices of the clamped (NO_SLIP) part of the lumen wall, or with ``near``, the FSI vertex nearest
    that point, and the outward wall normal there, out of the fluid, the area-weighted mean of the normals of
    the FSI facets at the vertex. On final_mesh_100k, these are ``DOME_POINT`` and, to 0.5 degrees,
    ``DOME_NORMAL``. Collective.
    """
    comm = mesh.comm
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    n_owned = mesh.topology.index_map(fdim).size_local

    def owned_triangles(tag):
        facets = facet_tags.find(tag)
        facets = facets[facets < n_owned]
        return facets, mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, fdim, facets)]

    fsi_facets, fsi_triangles = owned_triangles(FacetTag.FSI)
    _, clamped_triangles = owned_triangles(FacetTag.NO_SLIP)
    fsi_points = comm.gather(fsi_triangles.reshape(-1, 3), root=0)
    clamped_points = comm.gather(clamped_triangles.reshape(-1, 3), root=0)
    point = None
    if comm.rank == 0:
        candidates = np.unique(np.concatenate(fsi_points), axis=0)
        if near is None:
            distances, _ = cKDTree(np.concatenate(clamped_points)).query(candidates)
            point = candidates[np.argmax(distances)]
        else:
            point = candidates[np.argmin(np.linalg.norm(candidates - np.asarray(near), axis=1))]
    point = comm.bcast(point, root=0)

    # The FSI facets at the dome, with their normals out of their fluid cell
    is_fluid = np.zeros(mesh.topology.index_map(mesh.topology.dim).size_local
                        + mesh.topology.index_map(mesh.topology.dim).num_ghosts, dtype=bool)
    is_fluid[cell_tags.indices[cell_tags.values == CellTag.FLUID]] = True
    facet_to_cell = mesh.topology.connectivity(fdim, mesh.topology.dim)
    at_dome = np.all(np.isclose(fsi_triangles, point, rtol=0.0, atol=1e-12), axis=2).any(axis=1)
    normal = np.zeros(3)
    for facet, triangle in zip(fsi_facets[at_dome], fsi_triangles[at_dome], strict=True):
        scaled = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])  # 2 * area * unit normal
        fluid_cell = [c for c in facet_to_cell.links(facet) if is_fluid[c]][0]
        cell_mid = dolfinx.mesh.compute_midpoints(mesh, mesh.topology.dim, np.array([fluid_cell], dtype=np.int32))
        normal += scaled if scaled @ (triangle.mean(axis=0) - cell_mid[0]) > 0 else -scaled
    normal = comm.allreduce(normal, op=MPI.SUM)
    return point, normal / np.linalg.norm(normal)


def aneurysm_qois(
    mesh: dolfinx.mesh.Mesh,
    u_f: dolfinx.fem.Function,
    u_s: dolfinx.fem.Function,
    v: dolfinx.fem.Function,
    p: dolfinx.fem.Function,
    nu_f: dolfinx.fem.Constant,
    rho_f: dolfinx.fem.Constant,
    ds_fsi_fluid: ufl.Measure,
    ds_fsi_solid: ufl.Measure,
    fsi_facets: np.ndarray,
    fluid_entities: np.ndarray,
    entity_maps: list[dolfinx.mesh.EntityMap],
    max_quadrature_degree: int | None = None,
    dome_point: np.ndarray = DOME_POINT,
    dome_normal: np.ndarray = DOME_NORMAL,
    force_u: ufl.core.expr.Expr | None = None,
    force_v: ufl.core.expr.Expr | None = None,
) -> Callable[[], np.ndarray | None]:
    """The QoIs of the columns of ``ANEURYSM_QOI_HEADER`` after ``t``, of the FSI wall of the sac, which
    ``ds_fsi_fluid`` and ``ds_fsi_solid`` integrate over from the fluid and the solid side, with ``u_f`` the
    fluid displacement, ``u_s`` the solid one, and ``fluid_entities`` the (fluid cell, local facet) pairs of
    ``ds_fsi_fluid``. ``fsi_facets`` are the FSI facets of ``mesh``, for checking the area of the interface.

    Returns a collective function that computes, from the current state, on rank 0 (``None`` on the other
    ranks):

    - ``F_x``, ``F_y``, ``F_z``: the fluid force on the wall, -∫ sigma n da, with the sign of drag_lift_forms:
      F_x is its drag and F_y minus its lift;
    - ``p_mean``: the mean pressure, ∫ p dA / A;
    - ``wss_mean``: the mean wall shear stress, ∫ |tau| dA / A, with tau = t - (t . n) n the tangential part of
      the traction t = sigma n, and n the unit normal of the current configuration, out of the fluid;
    - ``wss_max``: the maximum of |tau| at the P2 nodes of the FSI facets, from each fluid cell on the wall;
    - ``u_x``, ``u_y``, ``u_z``: the displacement of the dome, at the P2 node on the FSI wall nearest
      ``dome_point``;
    - ``u_n``: its component along the outward wall normal ``dome_normal``;
    - ``dV``: the volume change of the sac, ∫ u_f . N dA, to first order in u_f, with N out of the fluid, so
      that dV > 0 when the sac inflates. u_f is u_s on the interface and 0 on the rest of the lumen wall.

    The means are over the reference area A of the interface, and integrate over the reference
    configuration, with dA in place of the current da = det(F) |F^{-T} N| dA: the wall displacements are of
    nm to um, so that the relative difference is of order 1e-4 or smaller.

    The force is computed from the displacement ``force_u`` and the velocity ``force_v`` (UFL expressions, by
    default ``u_f`` and ``v``) and from ``p``. The pressure of a theta-scheme step approximates the pressure at
    t^{n+theta}, not at t^{n+1}, so the force from v, u_f and p of the new time level is only first order in time;
    with the theta averages ``theta * u_f + (1 - theta) * u_f_old`` and ``theta * v + (1 - theta) * v_old`` it is
    the force at t^{n+theta}, and second order, as the drag and lift of ``drag_lift_forms``. The other QoIs are
    those of ``u_f``, ``u_s``, ``v`` and ``p`` as they are, so ``p_mean`` is also the mean pressure at
    t^{n+theta} = t - (1 - theta) dt, half a step before the time of its row, while the shear stress and the
    displacements are those of t^{n+1}. Compare ``p_mean`` of runs with different dt, or with other codes, at
    that time.

    The QoIs are reduced over the ranks in one collective call.
    """
    comm = mesh.comm
    traction, F, N = piola_traction(mesh, u_f, v, p, nu_f, rho_f)
    J = ufl.det(F)
    if force_u is None and force_v is None:
        force_traction, force_J = traction, J
    else:
        force_u = u_f if force_u is None else force_u
        force_v = v if force_v is None else force_v
        force_traction, force_F, _ = piola_traction(mesh, force_u, force_v, p, nu_f, rho_f)
        force_J = ufl.det(force_F)

    # Current unit normal, along F^{-T} N by Nanson's formula, and the Cauchy traction sigma n
    n_scale = ufl.sqrt(ufl.dot(ufl.dot(ufl.inv(F.T), N), ufl.dot(ufl.inv(F.T), N)))
    n = ufl.dot(ufl.inv(F.T), N) / n_scale
    t = traction / n_scale
    tau = t - ufl.dot(t, n) * n
    wss = ufl.sqrt(ufl.dot(tau, tau) + WSS_EPSILON**2)

    def form(functional):
        if max_quadrature_degree is not None:
            functional = cap_quadrature_degree(functional, max_quadrature_degree)
        return dolfinx.fem.form(functional, entity_maps=entity_maps)

    one = dolfinx.fem.Constant(mesh, 1.0)
    area_fluid = comm.allreduce(dolfinx.fem.assemble_scalar(form(one * ds_fsi_fluid)), op=MPI.SUM)
    area_solid = comm.allreduce(dolfinx.fem.assemble_scalar(form(one * ds_fsi_solid)), op=MPI.SUM)
    area_mesh = facet_area(mesh, fsi_facets)
    if not np.allclose([area_fluid, area_solid], area_mesh, rtol=1e-10, atol=0.0):
        raise RuntimeError(
            f"The FSI area differs between the fluid side ({area_fluid:.12e}), the solid side ({area_solid:.12e}) "
            f"and the mesh ({area_mesh:.12e})"
        )
    if comm.rank == 0:
        print(f"FSI area: {area_fluid:.12e} m^2 (fluid side), {area_solid:.12e} (solid side), {area_mesh:.12e} (mesh)")

    # The force on the wall is minus that on the fluid.
    sum_forms = [form(-force_J * force_traction[i] * ds_fsi_fluid) for i in range(mesh.geometry.dim)]
    sum_forms += [form(p * ds_fsi_fluid), form(wss * ds_fsi_fluid), form(ufl.dot(u_f, N) * ds_fsi_fluid)]

    # |tau| at the P2 nodes of the reference facet
    facet_points = basix.create_lattice(basix.CellType.triangle, 2, basix.LatticeType.equispaced, True)
    wss_expression = dolfinx.fem.Expression(wss, facet_points, entity_maps=entity_maps)
    wss_entities = fluid_entities.reshape(-1, 2)

    # The P2 nodes of v on the FSI facets are those of u_s there, with the same coordinates
    dome_point = np.asarray(dome_point, dtype=float)
    dome_normal = np.asarray(dome_normal, dtype=float) / np.linalg.norm(dome_normal)
    dome_node = nearest_facet_node(v.function_space, fsi_facets, dome_point)
    spot_dof = find_point_dof(u_s.function_space, dome_node, atol=1e-9)
    if comm.rank == 0:
        distance = np.linalg.norm(dome_node - dome_point)
        print(f"Dome node: {dome_node}, {distance * 1e6:.1f} um from the dome point {dome_point}")
    bs = u_s.function_space.dofmap.index_map_bs

    def measure():
        # The integrals, the displacement of the dome on the rank that owns it, and the local maximum of |tau|
        local = np.zeros(len(sum_forms) + bs + 1)
        local[: len(sum_forms)] = [dolfinx.fem.assemble_scalar(f) for f in sum_forms]
        if spot_dof is not None:
            local[len(sum_forms) : -1] = u_s.x.array[bs * spot_dof : bs * (spot_dof + 1)]
        local[-1] = np.max(wss_expression.eval(mesh, wss_entities), initial=0.0)

        gathered = comm.gather(local, root=0)
        if comm.rank != 0:
            return None
        gathered = np.array(gathered)
        *force, p_int, wss_int, dV = gathered[:, : len(sum_forms)].sum(axis=0)
        u_spot = gathered[:, len(sum_forms) : -1].sum(axis=0)
        wss_max = gathered[:, -1].max()
        return np.array([*force, p_int / area_fluid, wss_int / area_fluid, wss_max, *u_spot, u_spot @ dome_normal, dV])

    return measure


def append_row(qoi_path: str | Path, comm: MPI.Intracomm, t: float, values: np.ndarray | None) -> None:
    """Append the row ``t, *values`` to the QoI file on rank 0, where ``values`` are."""
    if comm.rank == 0:
        with open(qoi_path, "ab") as f:
            np.savetxt(f, [[t, *values]], fmt="%.12e", delimiter="\t")
