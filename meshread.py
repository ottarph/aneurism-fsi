from mpi4py import MPI
from h5py import File
import ufl
import basix.ufl
import dolfinx
import numpy as np

infile = File("meshes/final_mesh_100k_refined.h5", "r")

inf_mesh = infile["mesh"]
points = infile["mesh"]["coordinates"][:]
connectivity = infile["mesh"]["topology"][:]
m_vals = infile["domains"]["values"][:]

b_top = infile["boundaries"]["topology"][:]
b_vals = infile["boundaries"]["values"][:]

ud = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
domain = dolfinx.mesh.create_mesh(MPI.COMM_WORLD, cells=connectivity, x=points, e=ud)

domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)
local_ents, local_vals = dolfinx.io.distribute_entity_data(
    domain, domain.topology.dim - 1, b_top, b_vals.astype(np.int32)
)
ents = dolfinx.graph.adjacencylist(local_ents)
ft = dolfinx.mesh.meshtags_from_entities(
    domain, domain.topology.dim - 1, ents, local_vals
)
ft.name = "facet_tags"


local_ents, local_vals = dolfinx.io.distribute_entity_data(
    domain, domain.topology.dim, connectivity, m_vals.astype(np.int32)
)
ents = dolfinx.graph.adjacencylist(local_ents)
ct = dolfinx.mesh.meshtags_from_entities(domain, domain.topology.dim, ents, local_vals)
ct.name = "cell_tags"


with dolfinx.io.XDMFFile(
    MPI.COMM_WORLD, "new_meshes/final_mesh_100k_refined_new.xdmf", "w"
) as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_meshtags(ft, domain.geometry)
    xdmf.write_meshtags(ct, domain.geometry)
