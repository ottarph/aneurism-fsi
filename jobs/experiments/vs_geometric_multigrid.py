"""Geometric prolongation for the P2 solid block on the optimized/refined mesh pair."""

import dolfinx.fem
import dolfinx.geometry
import dolfinx.io
import dolfinx.mesh
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from boundary_tags import CellTag

COMM = MPI.COMM_WORLD
DIM = 3


def coarse_solid_space(path):
    with dolfinx.io.XDMFFile(COMM, str(path), "r") as source:
        parent = source.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.none)
        tags = source.read_meshtags(parent, name="cell_tags")
    solid, *_ = dolfinx.mesh.create_submesh(parent, parent.topology.dim, tags.find(CellTag.SOLID))
    return dolfinx.fem.functionspace(solid, ("Lagrange", 2))


def interpolate_at_nodes(space, points):
    """Find the coarse P2 nodal weights at the owned fine points."""
    mesh = space.mesh
    padding = 1e-11
    ownership = dolfinx.geometry.determine_point_ownership(mesh, points, padding)
    unmatched = COMM.allreduce(np.count_nonzero(ownership.src_owner < 0), op=MPI.SUM)
    if unmatched:
        raise RuntimeError(f"{unmatched} unconstrained fine nodes lie outside the coarse solid")
    active = [np.flatnonzero(ownership.src_owner == rank) for rank in range(COMM.size)]
    requests = COMM.alltoall([points[indices] for indices in active])
    query = np.concatenate(requests)
    tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim, padding=padding)
    boxes = dolfinx.geometry.compute_collisions_points(tree, query)
    cells = dolfinx.geometry.compute_colliding_cells(mesh, boxes, query)
    counts = np.diff(cells.offsets)
    unmatched = COMM.allreduce(np.count_nonzero(counts == 0), op=MPI.SUM)
    if unmatched:
        raise RuntimeError(f"No containing coarse tetrahedron was found for {unmatched} fine nodes")
    cell = cells.array[cells.offsets[:-1]]
    vertices = mesh.geometry.x[mesh.geometry.dofmaps[0][cell]]
    edges = np.swapaxes(vertices[:, 1:] - vertices[:, :1], 1, 2)
    local_points = np.linalg.solve(edges, (query - vertices[:, 0])[..., None])[..., 0]
    whole_space = space.dofmap.list[cell]
    columns = space.dofmap.index_map.local_to_global(whole_space.ravel()).reshape(whole_space.shape)
    weights = space.element.basix_element.tabulate(0, local_points)[0, :, :, 0]
    weights[np.abs(weights) < 1e-10] = 0

    starts = np.cumsum([0, *(len(request) for request in requests)])
    values = COMM.alltoall([(columns[a:b], weights[a:b]) for a, b in zip(starts[:-1], starts[1:], strict=True)])
    fine_columns = np.empty((len(points), whole_space.shape[1]), dtype=PETSc.IntType)
    fine_weights = np.empty(fine_columns.shape, dtype=PETSc.ScalarType)
    for indices, (local_columns, local_weights) in zip(active, values, strict=True):
        fine_columns[indices] = local_columns
        fine_weights[indices] = local_weights
    return fine_columns, fine_weights


def prolongation(matrix, coordinates, dirichlet, coarse_mesh):
    """Keep the coarse correction unknowns whose coincident fine node is free."""
    if dirichlet is None:
        raise ValueError("Capture the fine block with the Dirichlet mask before constructing prolongation")
    mask = dirichlet.reshape(-1, DIM)
    if COMM.allreduce(np.any(mask != mask[:, :1]), op=MPI.LOR):
        raise ValueError("Geometric interpolation requires whole-node Dirichlet conditions")
    free = ~mask[:, 0]
    coarse = coarse_solid_space(coarse_mesh)
    coarse_map = coarse.dofmap.index_map
    columns, weights = interpolate_at_nodes(coarse, coordinates[free])

    unit = np.count_nonzero(weights, axis=1) == 1
    unit &= np.isclose(weights.max(axis=1), 1.0, rtol=0, atol=1e-8)
    coincident = np.unique(columns[unit, weights[unit].argmax(axis=1)])
    selected = PETSc.Vec().createMPI((coarse_map.size_local, coarse_map.size_global), comm=COMM)
    selected.set(0)
    selected.setValues(coincident, np.ones(len(coincident), dtype=PETSc.ScalarType))
    selected.assemble()
    start, _ = coarse_map.local_range
    selected_nodes = np.flatnonzero(selected.getArray(readonly=True) > 0).astype(PETSc.IntType) + start
    selected.destroy()
    coarse_is = PETSc.IS().createBlock(DIM, selected_nodes, comm=COMM)
    if coarse_is.getSize() == 0:
        raise RuntimeError("No coincident unconstrained coarse nodes were identified")

    order = np.argsort(columns, axis=1)
    columns = np.take_along_axis(columns, order, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    nonzero = weights != 0
    per_row = np.zeros(mask.size, dtype=PETSc.IntType)
    per_row[np.repeat(free, DIM)] = np.repeat(np.count_nonzero(nonzero, axis=1), DIM)
    offsets = np.empty(len(per_row) + 1, dtype=PETSc.IntType)
    offsets[0] = 0
    np.cumsum(per_row, out=offsets[1:])
    vector_columns = DIM * columns[:, None, :] + np.arange(DIM, dtype=PETSc.IntType)[None, :, None]
    indices = np.ascontiguousarray(vector_columns[np.broadcast_to(nonzero[:, None, :], vector_columns.shape)])
    values = np.ascontiguousarray(
        np.broadcast_to(weights[:, None, :], vector_columns.shape)[
            np.broadcast_to(nonzero[:, None, :], vector_columns.shape)
        ]
    )
    local_rows, global_rows = matrix.getSizes()[0]
    transfer = PETSc.Mat().createAIJ(
        ((local_rows, global_rows), (DIM * coarse_map.size_local, DIM * coarse_map.size_global)),
        csr=(offsets, indices, values),
        bsize=DIM,
        comm=COMM,
    )
    first, _ = matrix.getOwnershipRange()
    fine_is = PETSc.IS().createStride(local_rows, first, 1, comm=COMM)
    fine_is.setBlockSize(DIM)
    constrained_transfer = transfer.createSubMatrix(fine_is, coarse_is)
    transfer.destroy()
    fine_is.destroy()
    coarse_is.destroy()
    PETSc.Sys.Print(f"Geometric interpolation {constrained_transfer.getSize()} from nested P2 nodes")
    return constrained_transfer
