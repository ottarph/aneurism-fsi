# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Move the inflation of a coarse mesh onto a finer mesh of the same surface, for the pre-deformation of a mesh too
large to inflate itself.

The pre-deformation inflates the imaged mesh x under the mean load (``BCS=predeform``) and writes X_1 = x - u
(predeform_iterate.py update). The inflation is resolved on a coarse mesh already (max |u| differs by under 1% from
200k to 800k cells on the vasp08 surface), so the displacement of a coarse mesh of the same surface can stand in for
that of the fine mesh:

    python transfer_displacement.py <coarse.h5> <coarse export> <fine.h5> <fine export>
    python predeform_iterate.py update <fine.h5> <fine.h5> <fine export> <fine_predeformed.h5>

``<coarse export>`` is the ``save_deg=1`` export of the inflation of the coarse mesh (vasp_export.py), and the
fine export is written in the same layout, ``Visualization/displacement.h5``, with one step, so that
predeform_iterate.py (and vasp-predeform-mesh) read it as an export of an inflation of the fine mesh.

- **Solid:** the coarse displacement, P1 on the coarse solid, is evaluated at every vertex of the fine solid. A fine
  vertex outside every coarse solid cell (the two walls differ by the surface discretization, a few µm) takes the
  linear extension of the nearest coarse solid cell; their number and largest distance are printed
  (``--max-outside`` stops the script if a vertex is farther out).
- **Fluid:** as the solver moves the fluid mesh: -div(grad u) = 0 on the fine fluid (P1), u equal to the solid
  displacement on the vertices it shares with the solid and 0 on the rest of its boundary, the openings.

Both meshes are legacy FEniCS meshes (``mesh/coordinates``, ``mesh/topology``, ``domains/values``: 1 fluid, 2 solid)
in the same units. Runs in serial.
"""

import argparse
from pathlib import Path

import dolfinx
import h5py
import numpy as np
import ufl
from basix.ufl import element
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI

from predeform_check import FLUID_ID, SOLID_ID, last_displacement, read_mesh


def submesh(x, cells):
    """A serial dolfinx mesh of ``cells`` (indices into x) and the index into x of each of its geometry nodes."""
    vertices, local = np.unique(cells, return_inverse=True)
    local = local.reshape(cells.shape)
    domain = ufl.Mesh(element("Lagrange", "tetrahedron", 1, shape=(3,)))
    mesh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, local, domain, x[vertices])
    return mesh, vertices[mesh.geometry.input_global_indices]


def p1_function(mesh, nodes, values):
    """The P1 vector function on ``mesh`` with ``values[nodes[i]]`` at geometry node i."""
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    u = dolfinx.fem.Function(V)
    # P1 on a P1 mesh: the dofs are the vertices, and vertex v is geometry node v
    dofmap = V.dofmap.list
    geometry = mesh.geometry.dofmaps[0]
    for i in range(3):
        u.x.array[dofmap.ravel() * 3 + i] = values[nodes[geometry.ravel()], i]
    return u


def evaluate(u, points):
    """u at ``points``, from the cell that contains each point or, for a point outside the mesh, from the linear
    extension of the nearest cell. Returns the values and each point's distance outside the mesh (0 inside)."""
    mesh = u.function_space.mesh
    tdim = mesh.topology.dim
    tree = dolfinx.geometry.bb_tree(mesh, tdim)
    candidates = dolfinx.geometry.compute_collisions_points(tree, points)
    colliding = dolfinx.geometry.compute_colliding_cells(mesh, candidates, points)
    cells = np.full(len(points), -1, dtype=np.int32)
    for i in range(len(points)):
        links = colliding.links(i)
        if len(links) > 0:
            cells[i] = links[0]
    outside = np.flatnonzero(cells < 0)
    distance = np.zeros(len(points))
    if len(outside) > 0:
        num_cells = mesh.topology.index_map(tdim).size_local
        midpoint_tree = dolfinx.geometry.create_midpoint_tree(mesh, tdim, np.arange(num_cells, dtype=np.int32))
        nearest = dolfinx.geometry.compute_closest_entity(tree, midpoint_tree, mesh, points[outside])
        cells[outside] = nearest
        x, dofs = mesh.geometry.x, mesh.geometry.dofmaps[0]
        gjk = dolfinx.geometry.compute_distance_gjk
        distance[outside] = [np.linalg.norm(gjk(x[dofs[c]], p)) for c, p in zip(nearest, points[outside], strict=True)]
    return u.eval(points, cells), distance


def fluid_extension(x, fluid_cells, boundary_values, boundary_vertices):
    """-div(grad u) = 0 on the fluid (P1), with u = boundary_values on ``boundary_vertices`` (indices into x) and 0 on
    the rest of the fluid boundary. Returns u at the fluid vertices, and their indices into x."""
    mesh, nodes = submesh(x, fluid_cells)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, facets)
    # Geometry node -> dof (both are the vertices of a P1 mesh, numbered apart)
    node_of_dof = np.empty(V.dofmap.index_map.size_local, dtype=np.int64)
    node_of_dof[V.dofmap.list.ravel()] = mesh.geometry.dofmaps[0].ravel()
    lookup = {v: k for k, v in enumerate(boundary_vertices)}
    given = np.array([lookup.get(nodes[node_of_dof[d]], -1) for d in dofs])
    result = np.zeros((len(node_of_dof), 3))
    v, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(v), ufl.grad(w)) * ufl.dx
    zero = dolfinx.fem.Constant(mesh, 0.0)
    L = zero * w * ufl.dx
    for i in range(3):
        g = dolfinx.fem.Function(V)
        g.x.array[dofs] = np.where(given >= 0, boundary_values[np.maximum(given, 0), i], 0.0)
        bc = dolfinx.fem.dirichletbc(g, dofs)
        problem = LinearProblem(
            a,
            L,
            bcs=[bc],
            petsc_options_prefix=f"transfer_{i}_",
            petsc_options={"ksp_type": "cg", "pc_type": "hypre", "ksp_rtol": 1e-12, "ksp_atol": 1e-16},
        )
        uh = problem.solve()
        if isinstance(uh, tuple):
            uh = uh[0]
        result[:, i] = uh.x.array[: len(node_of_dof)]
    return result, nodes[node_of_dof]


def write_export(folder, u):
    """``folder/Visualization/displacement.h5`` with u as its only step, the layout last_displacement reads."""
    path = Path(folder) / "Visualization" / "displacement.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("VisualisationVector/0", data=u)


def transfer(coarse, coarse_export, fine, fine_export, max_outside=None):
    x_c, cells_c, domains_c = read_mesh(coarse)
    u_c = last_displacement(coarse_export)
    if u_c.shape != x_c.shape:
        raise ValueError(f"The coarse displacement has shape {u_c.shape}, not {x_c.shape}: export it with --save-deg 1")
    x_f, cells_f, domains_f = read_mesh(fine)

    solid_c, solid_c_nodes = submesh(x_c, cells_c[domains_c == SOLID_ID])
    u_solid_c = p1_function(solid_c, solid_c_nodes, u_c)
    solid_f = np.unique(cells_f[domains_f == SOLID_ID])
    u_solid_f, distance = evaluate(u_solid_c, x_f[solid_f])
    out = np.count_nonzero(distance > 0)
    print(
        f"Solid: {len(solid_f)} fine vertices, {out} outside the coarse solid, at most {distance.max() * 1e6:.2f} µm "
        f"(mean of those {distance[distance > 0].mean() * 1e6 if out else 0:.2f} µm; 99th percentile "
        f"{np.percentile(distance[distance > 0], 99) * 1e6 if out else 0:.2f} µm)"
    )
    if out:
        far = np.argsort(distance)[::-1][:5]
        print("  farthest at " + ", ".join(f"{np.round(x_f[solid_f[k]], 6)} ({distance[k] * 1e6:.1f} µm)" for k in far))
    if max_outside is not None and distance.max() > max_outside:
        raise ValueError(
            f"A fine solid vertex is {distance.max():.3e} outside the coarse solid, more than {max_outside}"
        )

    u_f = np.zeros_like(x_f)
    u_f[solid_f] = u_solid_f
    u_fluid, fluid_vertices = fluid_extension(x_f, cells_f[domains_f == FLUID_ID], u_solid_f, solid_f)
    interface = np.intersect1d(fluid_vertices, solid_f)
    fluid_only = np.setdiff1d(fluid_vertices, solid_f)
    position = {v: k for k, v in enumerate(fluid_vertices)}
    u_f[fluid_only] = u_fluid[[position[v] for v in fluid_only]]
    mismatch = np.abs(u_fluid[[position[v] for v in interface]] - u_f[interface]).max()
    print(
        f"Fluid: {len(fluid_vertices)} fine vertices, {len(interface)} on the interface "
        f"(extension matches the solid there to {mismatch:.2e})"
    )

    norm_c, norm_f = np.linalg.norm(u_c, axis=1), np.linalg.norm(u_f, axis=1)
    print(f"max |u|: coarse {norm_c.max():.4e}, fine {norm_f.max():.4e}")
    write_export(fine_export, u_f)
    print(f"Wrote {Path(fine_export) / 'Visualization' / 'displacement.h5'}")
    return u_f


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("coarse", help="legacy mesh of the coarse inflation")
    parser.add_argument("coarse_export", help="save_deg=1 export of the coarse inflation (vasp_export.py)")
    parser.add_argument("fine", help="legacy mesh to move the displacement onto")
    parser.add_argument("fine_export", help="folder for the fine displacement, in the export's layout")
    parser.add_argument(
        "--max-outside", type=float, help="stop if a fine solid vertex lies farther than this outside the coarse solid"
    )
    args = parser.parse_args()
    if MPI.COMM_WORLD.size > 1:
        parser.error("run in serial")
    transfer(args.coarse, args.coarse_export, args.fine, args.fine_export, args.max_outside)


if __name__ == "__main__":
    main()
