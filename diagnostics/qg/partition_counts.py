"""Per-rank counts of the partition aneurismFSI.solve gets for a mesh: the mesh is read as there, so with the
same number of ranks the partition is the same. Prints one CSV line per rank, and the min/mean/max summary in
the format of aneurismFSI's partition print, to compare with a run's log.

Usage: srun -n N python partition_counts.py MESH_XDMF
"""
import sys

import dolfinx
import numpy as np
from mpi4py import MPI

from boundary_tags import CellTag, FacetTag

comm = MPI.COMM_WORLD
with dolfinx.io.XDMFFile(comm, sys.argv[1], "r") as infile:
    mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    cell_tags = infile.read_meshtags(mesh, name="cell_tags")
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    facet_tags = infile.read_meshtags(mesh, name="facet_tags")

n_cells = mesh.topology.index_map(cell_tags.dim).size_local
cell_values = cell_tags.values[cell_tags.indices < n_cells]
n_facets = mesh.topology.index_map(facet_tags.dim).size_local
facet_values = facet_tags.values[facet_tags.indices < n_facets]
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (3,)))
counts = {
    "fluid cells": int(np.sum(cell_values == CellTag.FLUID)),
    "solid cells": int(np.sum(cell_values == CellTag.SOLID)),
    "v dofs": V.dofmap.index_map.size_local * V.dofmap.index_map_bs,
    "ghost v dofs": V.dofmap.index_map.num_ghosts * V.dofmap.index_map_bs,
    **{f"{tag.name} facets": int(np.sum(facet_values == tag)) for tag in (FacetTag.INLET, FacetTag.NO_SLIP, FacetTag.RIGID, FacetTag.FSI)},
}
gathered = comm.gather(counts, root=0)
if comm.rank == 0:
    keys = list(counts)
    print("rank," + ",".join(keys))
    for r, c in enumerate(gathered):
        print(f"{r}," + ",".join(str(c[k]) for k in keys))
    print("Partition over the ranks (min / mean / max, max/mean, rank of the max):")
    for k in keys:
        v = np.array([c[k] for c in gathered])
        print(f"  {k}: {v.min()} / {v.mean():.0f} / {v.max()}, {v.max() / v.mean() if v.mean() else np.nan:.2f}, rank {v.argmax()}")
