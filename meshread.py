import basix.ufl
import dolfinx
import numpy as np
import ufl
from h5py import File
from mpi4py import MPI


def read_legacy_mesh(path, comm=MPI.COMM_WORLD, scale=1.0):
    """Read a legacy FEniCS HDF5 mesh with /mesh, /domains and /boundaries.

    Returns the dolfinx mesh, the cell tags and the facet tags. Facets with
    value 0 (untagged) are dropped. The coordinates are multiplied by
    ``scale``, for example 1e-3 for a mesh in mm. The file is read on rank 0
    only, so this also works in parallel.
    """
    if comm.rank == 0:
        with File(path, "r") as infile:
            points = scale * infile["mesh"]["coordinates"][:]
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


def write_facet_xdmf(path, domain, ft):
    """Write only the tagged facets, as one triangle grid, for viewing in ParaView.

    Unlike write_xdmf, the file has no separate (untagged) mesh block, so
    nothing is drawn in ParaView's NaN colour.
    """
    fdim = ft.dim
    n_owned = domain.topology.index_map(fdim).size_local
    owned = ft.indices < n_owned
    geom = dolfinx.mesh.entities_to_geometry(domain, fdim, ft.indices[owned])
    triangles = domain.geometry.x[geom]
    values = ft.values[owned]

    triangles = domain.comm.gather(triangles, root=0)
    values = domain.comm.gather(values, root=0)
    if domain.comm.rank != 0:
        return

    # Merge the per-facet vertex copies into one shared point set
    triangles = np.concatenate(triangles)
    values = np.concatenate(values)
    points, topology = np.unique(
        triangles.reshape(-1, 3), axis=0, return_inverse=True
    )
    topology = topology.reshape(-1, 3)

    h5_path = path.removesuffix(".xdmf") + ".h5"
    h5_name = h5_path.rsplit("/", 1)[-1]
    with File(h5_path, "w") as h5:
        h5["geometry"] = points
        h5["topology"] = topology.astype(np.int64)
        h5[ft.name] = values.astype(np.int32)

    n_points, n_cells = len(points), len(topology)
    with open(path, "w") as xdmf:
        xdmf.write(f"""<?xml version="1.0"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="{ft.name}" GridType="Uniform">
      <Topology TopologyType="Triangle" NumberOfElements="{n_cells}" NodesPerElement="3">
        <DataItem Dimensions="{n_cells} 3" NumberType="Int" Precision="8" Format="HDF">{h5_name}:/topology</DataItem>
      </Topology>
      <Geometry GeometryType="XYZ">
        <DataItem Dimensions="{n_points} 3" Precision="8" Format="HDF">{h5_name}:/geometry</DataItem>
      </Geometry>
      <Attribute Name="{ft.name}" AttributeType="Scalar" Center="Cell">
        <DataItem Dimensions="{n_cells} 1" NumberType="Int" Format="HDF">{h5_name}:/{ft.name}</DataItem>
      </Attribute>
    </Grid>
  </Domain>
</Xdmf>
""")


if __name__ == "__main__":
    domain, ct, ft = read_legacy_mesh("meshes/final_mesh_100k_refined.h5")
    write_xdmf("new_meshes/final_mesh_100k_refined_new.xdmf", domain, ft, ct)
