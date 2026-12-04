"""Visualization files for the local 3D solvers."""

from pathlib import Path

import dolfinx
from xfsi_solver.tools.vtkhdf import VTKHDFWriter


def visualization_paths(output_path):
    """Return the output paths before any restart suffix is added."""
    path = Path(output_path)
    if path.suffix == ".vtkhdf":
        return (path,)
    path = path.with_suffix(".bp")
    return path, path.with_name(f"{path.stem}_p.bp"), path.with_name(f"{path.stem}_cell_tags.bp")


def visualization_writers(paths, mesh, fields, submeshes, cell_tags, t):
    """Open a VTX series and write its static cell tags, or open an explicit VTKHDF series."""
    if not paths:
        return []
    if len(paths) == 1:
        return [VTKHDFWriter(paths[0], mesh, fields, submeshes, cell_tags)]

    uv_path, pressure_path, tags_path = paths
    if mesh.comm.rank == 0:
        Path(uv_path).parent.mkdir(parents=True, exist_ok=True)
    mesh.comm.barrier()
    # Use the parent mesh's cells in the same order as the u/v file so ParaView can join the tags.
    tag = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)), name="cell_tags")
    tag.x.array[tag.function_space.dofmap.list[cell_tags.indices, 0]] = cell_tags.values
    tag.x.scatter_forward()
    with dolfinx.io.VTXWriter(mesh.comm, tags_path, [tag], engine="BP4") as writer:
        writer.write(t)

    u, v, p = fields
    return [
        dolfinx.io.VTXWriter(mesh.comm, path, functions, engine="BP4", mesh_policy=dolfinx.io.VTXMeshPolicy.reuse)
        for path, functions in ((uv_path, [u, v]), (pressure_path, [p]))
    ]
