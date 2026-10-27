from mpi4py import MPI
from h5py import File
import ufl
import basix.ufl
import dolfinx
import numpy as np


def read_legacy_mesh(path, comm=MPI.COMM_WORLD):
    """Read a legacy FEniCS HDF5 mesh with /mesh, /domains and /boundaries.

    Returns the dolfinx mesh, the cell tags and the facet tags. Facets with
    value 0 (untagged) are dropped. The file is read on rank 0 only, so this
    also works in parallel.
    """
    if comm.rank == 0:
        with File(path, "r") as infile:
            points = infile["mesh"]["coordinates"][:]
            connectivity = infile["mesh"]["topology"][:].astype(np.int64)
            m_vals = infile["domains"]["values"][:].astype(np.int32)
            b_top = infile["boundaries"]["topology"][:].astype(np.int64)
            b_vals = infile["boundaries"]["values"][:].astype(np.int32)
        tagged = b_vals > 0
        b_top, b_vals = b_top[tagged], b_vals[tagged]
    else:
        points = np.empty((0, 3), dtype=np.float64)
        connectivity = np.empty((0, 4), dtype=np.int64)
        m_vals = np.empty(0, dtype=np.int32)
        b_top = np.empty((0, 3), dtype=np.int64)
        b_vals = np.empty(0, dtype=np.int32)

    ud = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    domain = dolfinx.mesh.create_mesh(comm, cells=connectivity, x=points, e=ud)

    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    ft = _meshtags_from_input(domain, tdim - 1, b_top, b_vals)
    ft.name = "facet_tags"
    ct = _meshtags_from_input(domain, tdim, connectivity, m_vals)
    ct.name = "cell_tags"

    return domain, ct, ft


def _meshtags_from_input(domain, dim, entities, values):
    # Map entities given in input vertex numbering onto the distributed mesh
    local_ents, local_vals = dolfinx.io.distribute_entity_data(
        domain, dim, entities, values
    )
    ents = dolfinx.graph.adjacencylist(local_ents)
    return dolfinx.mesh.meshtags_from_entities(domain, dim, ents, local_vals)


def write_xdmf(path, domain, *tags):
    """Write the mesh and any number of meshtags to one XDMF file."""
    with dolfinx.io.XDMFFile(domain.comm, path, "w") as xdmf:
        xdmf.write_mesh(domain)
        for tag in tags:
            xdmf.write_meshtags(tag, domain.geometry)


if __name__ == "__main__":
    domain, ct, ft = read_legacy_mesh("meshes/final_mesh_100k_refined.h5")
    write_xdmf("new_meshes/final_mesh_100k_refined_new.xdmf", domain, ft, ct)
