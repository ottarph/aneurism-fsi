# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of vasp_export.py on tiny output files, written on one and on two ranks in a subprocess: VTX files by
dolfinx, as aneurismFSI.py wrote them before fenicsx_fsi_solver 4b538e0, and VTKHDF files by
xfsi_solver.tools.vtkhdf.VTKHDFWriter, as it writes them since.

Run serially, ``python -m pytest test_vasp_export.py``; the tests start the MPI writers themselves. This
file is also the writer: ``python test_vasp_export.py <mesh.h5> <out.bp> <out_p.bp> <offset> <t> ...``, or
with ``<out.vtkhdf> none`` in place of the two VTX files. The VTKHDF writer needs io4dolfinx >= 1.5.1.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from vasp_export import (
    FSI_REGION,
    default_variables,
    export,
    padding_times,
    parse_run_info,
    read_legacy_mesh,
    vtkhdf_steps,
    vtx_steps,
)

# The patterns of VaSP v1.1's postprocessing_common.output_file_lists
# (src/vasp/postprocessing/postprocessing_common.py), which parses the XDMF files of turtleFSI's output
TIME_PATTERN = '<Time Value="(.+?)"'
H5_PATTERN = '"HDF">(.+?):/'
INDEX_PATTERN = "VisualisationVector/(.+?)</DataItem"

FLUID, SOLID = 1, 2


def u_exact(x, t):
    """A displacement in P2, so the VTX values at the P2 nodes are exact."""
    return np.stack([x[0] * x[1], x[2] ** 2, x[0] + t])


def v_exact(x, t):
    return np.stack([x[1] + t, x[0] * x[2], x[2] ** 2 - t])


def p_exact(x, t):
    return 1.0 + x[0] + 2.0 * x[1] + 3.0 * x[2] + t


def write_legacy_mesh(path, n=3):
    """A unit cube of 6 n^3 tetrahedra in legacy mesh.h5 form, fluid for x < 1/2 and solid for x > 1/2."""
    g = np.linspace(0.0, 1.0, n + 1)
    coordinates = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)

    def vertex(i, j, k):
        return (i * (n + 1) + j) * (n + 1) + k

    cells = []
    for i, j, k in np.ndindex(n, n, n):
        c = [vertex(i + a, j + b, k + d) for a in (0, 1) for b in (0, 1) for d in (0, 1)]
        # Kuhn's split of the cube into 6 tetrahedra along its diagonal c[0]-c[7]
        for path_ in [(4, 6), (4, 5), (2, 6), (2, 3), (1, 5), (1, 3)]:
            cells.append([c[0], c[path_[0]], c[path_[0] | path_[1]], c[7]])
    cells = np.array(cells, dtype=np.int64)
    centroid_x = coordinates[cells, 0].mean(axis=1)
    domains = np.where(centroid_x < 0.5, FLUID, SOLID).astype(np.uint64)
    # Shuffle the vertices, so that their order is not that of a grid
    perm = np.random.default_rng(1).permutation(len(coordinates))
    inverse = np.argsort(perm)
    with h5py.File(path, "w") as f:
        f["mesh/coordinates"] = coordinates[perm]
        f["mesh/topology"] = inverse[cells]
        f["domains/topology"] = inverse[cells]
        f["domains/values"] = domains
        f["domains/coordinates"] = coordinates[perm]


def write_vtx(mesh_path, out, out_p, times, offset=0.0):
    """Write u, v (P2, parent mesh) and p (P1, fluid submesh) as aneurismFSI.solve does, at ``times``."""
    import basix.ufl
    import dolfinx
    import ufl
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    with h5py.File(mesh_path, "r") as f:
        x = f["mesh/coordinates"][:] if comm.rank == 0 else np.zeros((0, 3))
        cells = f["mesh/topology"][:] if comm.rank == 0 else np.zeros((0, 4), dtype=np.int64)
        domains = f["domains/values"][:]
    element = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    mesh = dolfinx.mesh.create_mesh(comm, cells=cells, x=x, e=element)
    n_local = mesh.topology.index_map(3).size_local
    original = mesh.topology.original_cell_index[:n_local]
    fluid_cells = np.flatnonzero(domains[original] == FLUID).astype(np.int32)
    fluid_mesh, _, _, _ = dolfinx.mesh.create_submesh(mesh, 3, fluid_cells)

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (3,)))
    P = dolfinx.fem.functionspace(fluid_mesh, ("Lagrange", 1))
    u, v, p = dolfinx.fem.Function(V, name="u"), dolfinx.fem.Function(V, name="v"), dolfinx.fem.Function(P, name="p")
    policy = dolfinx.io.VTXMeshPolicy.reuse
    with (
        dolfinx.io.VTXWriter(comm, out, [u, v], engine="BP4", mesh_policy=policy) as writer,
        dolfinx.io.VTXWriter(comm, out_p, [p], engine="BP4", mesh_policy=policy) as writer_p,
    ):
        for t in times:
            u.interpolate(lambda x, t=t: u_exact(x, t) + offset)
            v.interpolate(lambda x, t=t: v_exact(x, t) + offset)
            p.interpolate(lambda x, t=t: p_exact(x, t) + offset)
            writer.write(t)
            writer_p.write(t)


def write_vtkhdf(mesh_path, out, times, offset=0.0):
    """Write u, v (P2, parent mesh) and p (P1, fluid submesh) to one VTKHDF file, as aneurismFSI.solve does."""
    import dolfinx
    from mpi4py import MPI
    from xfsi_solver.tools.vtkhdf import VTKHDFWriter

    comm = MPI.COMM_WORLD
    mesh, cell_tags = read_dolfinx_mesh(mesh_path, comm)
    fluid_mesh, fluid_cell_map, _, _ = dolfinx.mesh.create_submesh(mesh, 3, cell_tags.find(FLUID))
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (3,)))
    P = dolfinx.fem.functionspace(fluid_mesh, ("Lagrange", 1))
    u, v, p = dolfinx.fem.Function(V, name="u"), dolfinx.fem.Function(V, name="v"), dolfinx.fem.Function(P, name="p")
    writer = VTKHDFWriter(out, mesh, [u, v, p], [(fluid_mesh, fluid_cell_map)], cell_tags)
    for t in times:
        u.interpolate(lambda x, t=t: u_exact(x, t) + offset)
        v.interpolate(lambda x, t=t: v_exact(x, t) + offset)
        p.interpolate(lambda x, t=t: p_exact(x, t) + offset)
        writer.write(t)


def read_dolfinx_mesh(mesh_path, comm):
    """The legacy mesh as a dolfinx mesh, read from an XDMF file as aneurismFSI.solve reads its mesh, and its cell
    tags (FLUID, SOLID)."""
    import basix.ufl
    import dolfinx
    import ufl

    with h5py.File(mesh_path, "r") as f:
        x = f["mesh/coordinates"][:] if comm.rank == 0 else np.zeros((0, 3))
        cells = f["mesh/topology"][:] if comm.rank == 0 else np.zeros((0, 4), dtype=np.int64)
        domains = f["domains/values"][:]
    element = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    created = dolfinx.mesh.create_mesh(comm, cells=cells, x=x, e=element)
    n_local = created.topology.index_map(3).size_local
    original = created.topology.original_cell_index[:n_local]
    tags = dolfinx.mesh.meshtags(created, 3, np.arange(n_local, dtype=np.int32), domains[original].astype(np.int32))
    created.name = "mesh"
    tags.name = "cell_tags"
    xdmf = Path(mesh_path).with_suffix(f".{comm.size}.xdmf")
    with dolfinx.io.XDMFFile(comm, xdmf, "w") as f:
        f.write_mesh(created)
        f.write_meshtags(tags, created.geometry)
    with dolfinx.io.XDMFFile(comm, xdmf, "r") as f:
        mesh = f.read_mesh(name="mesh")
        cell_tags = f.read_meshtags(mesh, name="cell_tags")
    return mesh, cell_tags


def run_writer(mesh_path, out, out_p, times, nproc, offset=0.0):
    mpiexec = Path(sys.base_prefix) / "bin" / "mpiexec"
    command = [str(mpiexec) if mpiexec.exists() else "mpiexec", "-n", str(nproc), sys.executable, __file__]
    command += [str(mesh_path), str(out), str(out_p or "none"), str(offset)] + [repr(t) for t in times]
    # One thread per rank: otherwise each rank's BLAS starts threads of its own
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    # The script runs from tests/, so put the repository root, with vasp_export.py, and the pinned
    # fenicsx_fsi_solver, for the VTKHDF writer, on its path, as conftest.py does for the tests
    root = Path(__file__).parent.parent
    paths = [str(root), str(root / "external" / "fenicsx_fsi_solver" / "src"), env.get("PYTHONPATH")]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    subprocess.run(command, check=True, env=env)


def parse_xdmf(path):
    """(h5 files, times, indices) of an XDMF file, the way VaSP's output_file_lists finds them."""
    h5_files, times, indices = [], [], []
    for line in Path(path).read_text().splitlines():
        if "<Time Value" in line:
            times.append(float(re.findall(TIME_PATTERN, line)[0]))
        if "VisualisationVector" in line:
            h5_files.append(re.findall(H5_PATTERN, line)[0])
            indices.append(int(re.findall(INDEX_PATTERN, line)[0]))
    return h5_files, times, indices


@pytest.fixture(scope="module")
def mesh_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "mesh.h5"
    write_legacy_mesh(path)
    return path


def read_step(out, field, index):
    with h5py.File(out / "Visualization" / f"{field}.h5", "r") as f:
        return f["Mesh/0/mesh/geometry"][:], f[f"VisualisationVector/{index}"][:]


@pytest.mark.parametrize("nproc", [1, 2])
def test_export_values_and_points(tmp_path, mesh_path, nproc):
    """The duplicated points of the ranks are removed, and every field is at the right point."""
    times = [0.1, 0.2, 0.3]
    run_writer(mesh_path, tmp_path / "run.bp", tmp_path / "run_p.bp", times, nproc)
    out = tmp_path / "vasp"
    assert export(tmp_path / "run.bp", mesh_path, out) == times

    mesh = read_legacy_mesh(mesh_path)
    n_vertices = len(mesh.coordinates)
    # On two ranks, the VTX file holds the points on the rank boundary twice
    _, (vtx_geometry, _), _ = next(vtx_steps(tmp_path / "run.bp", []))
    assert (len(vtx_geometry) > n_vertices + len(mesh.edges)) == (nproc > 1)
    for k, t in enumerate(times):
        x, u = read_step(out, "displacement", k)
        _, v = read_step(out, "velocity", k)
        # The vertices of the refined mesh: those of the mesh, in its order, then the edge midpoints
        assert len(x) == n_vertices + len(mesh.edges)
        np.testing.assert_array_equal(x, mesh.p2_points)
        np.testing.assert_allclose(u, u_exact(x.T, t).T, atol=1e-13)
        np.testing.assert_allclose(v, v_exact(x.T, t).T, atol=1e-13)

        xp, p = read_step(out, "pressure", k)
        np.testing.assert_array_equal(xp, mesh.coordinates)
        assert p.shape == (n_vertices, 1)
        fluid = np.zeros(n_vertices, dtype=bool)
        fluid[mesh.vertices_of(FLUID)] = True
        np.testing.assert_allclose(p[fluid, 0], p_exact(xp[fluid].T, t), atol=1e-13)
        np.testing.assert_array_equal(p[~fluid, 0], 0.0)

    with h5py.File(out / "Visualization" / "velocity.h5", "r") as f:
        # 8 tetrahedra per cell, on the points
        topology = f["Mesh/0/mesh/topology"][:]
        assert topology.shape == (8 * len(mesh.cells), 4)
        assert set(np.unique(topology)) == set(range(len(x)))
    assert (out / "Mesh" / "mesh.h5").read_bytes() == Path(mesh_path).read_bytes()


# The datasets whose coordinates vasp-predeform-mesh (VaSP v1.1, postprocessing/predeform_mesh.py) moves
PREDEFORM_DATASETS = ["mesh/coordinates", "domains/coordinates", "boundaries/coordinates"]


@pytest.mark.parametrize("nproc", [1, 2])
def test_save_deg_1_predeform_mesh(tmp_path, mesh_path, nproc):
    """With save_deg = 1, displacement.h5 holds u at the vertices of the legacy mesh, in its order, so that
    vasp-predeform-mesh's formula, the coordinates of a copy of the mesh minus the last step of
    displacement.h5, moves every vertex of the fluid and of the solid by -u."""
    times = [0.1, 0.2, 0.3]
    run_writer(mesh_path, tmp_path / "run.bp", tmp_path / "run_p.bp", times, nproc)
    out = tmp_path / "vasp"
    assert export(tmp_path / "run.bp", mesh_path, out, save_deg=1) == times
    mesh = read_legacy_mesh(mesh_path)
    variables = json.loads((out / "Checkpoint" / "default_variables.json").read_text())
    assert variables["save_deg"] == 1
    for field in ["displacement", "velocity", "pressure"]:
        _, xdmf_times, indices = parse_xdmf(out / "Visualization" / f"{field}.xdmf")
        assert xdmf_times == times and indices == [0, 1, 2]
        with h5py.File(out / "Visualization" / f"{field}.h5", "r") as f:
            np.testing.assert_array_equal(f["Mesh/0/mesh/geometry"][:], mesh.coordinates)
            np.testing.assert_array_equal(f["Mesh/0/mesh/topology"][:], mesh.cells)
    _, v = read_step(out, "velocity", 1)
    np.testing.assert_allclose(v, v_exact(mesh.coordinates.T, times[1]).T, atol=1e-13)

    # The mesh as VaSP writes it has the coordinates in all three groups
    original = tmp_path / "mesh.h5"
    shutil.copyfile(mesh_path, original)
    with h5py.File(original, "r+") as f:
        f["boundaries/coordinates"] = f["mesh/coordinates"][:]
    # vasp-predeform-mesh's formula, on a copy <mesh>_predeformed.h5
    predeformed = tmp_path / "mesh_predeformed.h5"
    shutil.copyfile(original, predeformed)
    with h5py.File(out / "Visualization" / "displacement.h5", "r") as f:
        last = f[f"VisualisationVector/{len(f['VisualisationVector']) - 1}"][:, :]
    with h5py.File(predeformed, "r+") as f:
        for name in PREDEFORM_DATASETS:
            f[name][...] = f[name][:, :] - last

    x = mesh.coordinates
    expected = x - u_exact(x.T, times[-1]).T
    with h5py.File(predeformed, "r") as f:
        moved = {name: f[name][:] for name in PREDEFORM_DATASETS}
    for name in PREDEFORM_DATASETS:
        for domain in (FLUID, SOLID):
            vertices = mesh.vertices_of(domain)
            assert len(vertices) > 0
            np.testing.assert_allclose(moved[name][vertices], expected[vertices], atol=1e-13)
    # u is not 0 at any vertex, so every vertex has moved
    assert np.all(np.linalg.norm(moved["mesh/coordinates"] - x, axis=1) > 0)

    with pytest.raises(ValueError, match="save_deg"):
        export(tmp_path / "run.bp", mesh_path, tmp_path / "vasp3", save_deg=3)


def test_xdmf_matches_vasp_patterns(tmp_path, mesh_path):
    """A window that starts late is padded from t = dt on, so VaSP's indices int(t / dt) - 1 find t."""
    times = [0.3, 0.4, 0.5]
    run_writer(mesh_path, tmp_path / "run.bp", tmp_path / "run_p.bp", times, 1)
    out = tmp_path / "vasp"
    export(tmp_path / "run.bp", mesh_path, out)

    for field in ["velocity", "displacement", "pressure"]:
        h5_files, xdmf_times, indices = parse_xdmf(out / "Visualization" / f"{field}.xdmf")
        np.testing.assert_allclose(xdmf_times, [0.1, 0.2, 0.3, 0.4, 0.5])
        assert h5_files == [f"{field}_padding.h5"] * 2 + [f"{field}.h5"] * 3
        assert indices == [0, 0, 0, 1, 2]
        # vasp-create-hdf5's start index, int(st / dt) - 1, with -st half a step past the first step: at
        # the first step, int(0.3 / 0.1) = 2 would start one step early, at the padding
        start = int((times[0] + 0.05) / 0.1) - 1
        assert xdmf_times[start] == pytest.approx(times[0])
        # and its end index, int(et / dt), with -et at the last step
        assert xdmf_times[int(times[-1] / 0.1) - 1] == pytest.approx(times[-1])
        with h5py.File(out / "Visualization" / f"{field}_padding.h5", "r") as f:
            assert np.isnan(f["VisualisationVector/0"][:]).all()
            assert f["VisualisationVector/0"].id.get_storage_size() == 0

    variables = json.loads((out / "Checkpoint" / "default_variables.json").read_text())
    assert variables["dt"] == 0.1 and variables["save_step"] == 1 and variables["T"] == 0.5
    assert (variables["save_deg"], variables["dx_f_id"], variables["dx_s_id"]) == (2, FLUID, SOLID)


def test_no_padding(tmp_path, mesh_path):
    times = [0.3, 0.4]
    run_writer(mesh_path, tmp_path / "run.bp", tmp_path / "run_p.bp", times, 1)
    export(tmp_path / "run.bp", mesh_path, tmp_path / "vasp", pad=False)
    _, xdmf_times, indices = parse_xdmf(tmp_path / "vasp" / "Visualization" / "velocity.xdmf")
    assert xdmf_times == times and indices == [0, 1]


def test_join_restart(tmp_path, mesh_path):
    """A restart from t = 0.3 takes over from its first step, also from the steps the first run wrote
    after its checkpoint, and on another partition of the mesh."""
    run_writer(mesh_path, tmp_path / "run.bp", tmp_path / "run_p.bp", [0.1, 0.2, 0.3, 0.4, 0.5], 1)
    restart_times = [0.4, 0.5, 0.6]
    offset = 100.0
    run_writer(
        mesh_path, tmp_path / "run_from_t0.3000.bp", tmp_path / "run_p_from_t0.3000.bp", restart_times, 2, offset
    )
    out = tmp_path / "vasp"
    written = export(tmp_path / "run.bp", mesh_path, out, t_min=0.2, stride=1, pad=False)
    assert written == [0.2, 0.3, 0.4, 0.5, 0.6]

    _, xdmf_times, _ = parse_xdmf(out / "Visualization" / "velocity.xdmf")
    assert xdmf_times == written
    for k, t in enumerate(written):
        shift = offset if t in restart_times else 0.0
        x, v = read_step(out, "velocity", k)
        np.testing.assert_allclose(v, v_exact(x.T, t).T + shift, atol=1e-12)
        xp, p = read_step(out, "pressure", k)
        fluid = read_legacy_mesh(mesh_path).vertices_of(FLUID)
        np.testing.assert_allclose(p[fluid, 0], p_exact(xp[fluid].T, t) + shift, atol=1e-12)

    # With a stride, over the joined series; t = 0.1 is not a multiple of 0.2, so VaSP cannot index it
    written = export(tmp_path / "run.bp", mesh_path, tmp_path / "vasp2", stride=2, pad=False)
    assert written == [0.1, 0.3, 0.5]
    with pytest.raises(ValueError, match="not a multiple"):
        export(tmp_path / "run.bp", mesh_path, tmp_path / "vasp3", stride=2)


RUN_INFO = """=== job 123 on n001, 2026-10-30T12:00:00+01:00, 32 ranks
af7383f Add VaSP integration plan and sub-project briefs
fenicsx_fsi_solver: 324a9c6 ...
from aneurismFSI import DEFAULT_DIRECT_SOLVER_OPTIONS, solve

solve(
    mesh_path="{tagged}",
    T=1.0,
    dt_val=0.05,
    output_path="/home/x/runs/{name}/pv/{name}.bp",
    output_path_p="/home/x/runs/{name}/pv/{name}_p.bp",
    vtx_save_every=2,
    restart=False,
)
"""


def test_run_dir(tmp_path, mesh_path):
    """A run directory of jobs/fsi/aneurismFSI.sh: the VTX files in pv/, dt and the interval in run_info.txt."""
    name = "aneurismFSI_tiny"
    (tmp_path / "pv").mkdir()
    run_writer(mesh_path, tmp_path / "pv" / f"{name}.bp", tmp_path / "pv" / f"{name}_p.bp", [0.1, 0.2, 0.3], 1)
    (tmp_path / "run_info.txt").write_text(RUN_INFO.format(name=name, tagged="/home/x/mesh_tagged.xdmf"))
    out = tmp_path / "vasp"
    assert export(tmp_path, mesh_path, out) == [0.1, 0.2, 0.3]
    variables = json.loads((out / "Checkpoint" / "default_variables.json").read_text())
    assert (variables["dt"], variables["solver_dt"], variables["output_every"]) == (0.1, 0.05, 2)
    # The tagged mesh of the run record is not here: the sphere of the ICA meshes
    assert variables["fsi_region"] == FSI_REGION
    # No fluid in the run record: solve()'s defaults
    assert (variables["rho_f"], variables["mu_f"]) == (1025.0, 3.5e-3)


def test_fluid_from_run_info(tmp_path):
    """rho_f and mu_f = rho_f nu_f from the run record, as jobs/fsi/aneurismFSI.sh writes them with BCS=vasp."""
    run_info = RUN_INFO.format(name="run", tagged="/home/x/mesh_tagged.xdmf").replace(
        "    restart=False,", "    rho_f=1000.0,\n    nu_f=3.5e-3 / 1000.0,\n    restart=False,"
    )
    (tmp_path / "run_info.txt").write_text(run_info)
    parsed = parse_run_info(tmp_path / "run_info.txt")
    assert parsed["rho_f"] == 1000.0
    assert parsed["nu_f"] == pytest.approx(3.5e-6)
    variables = default_variables(0.1, 1.0, parsed, FSI_REGION)
    assert variables["rho_f"] == variables["fluid_properties"][0]["rho_f"] == 1000.0
    assert variables["mu_f"] == variables["fluid_properties"][0]["mu_f"] == pytest.approx(3.5e-3)


def test_fsi_region_from_tags(tmp_path, mesh_path):
    """fsi_region from the _tags.json of make_tagged_mesh.py, next to --tagged-mesh or the run's mesh_path."""
    name = "aneurismFSI_tiny"
    (tmp_path / "pv").mkdir()
    run_writer(mesh_path, tmp_path / "pv" / f"{name}.bp", tmp_path / "pv" / f"{name}_p.bp", [0.1, 0.2], 1)
    tags = {"fsi_center": [0.5, 0.25, 0.75], "fsi_radius": 0.125, "dome_point": None, "outlet_tags": [3, 4]}
    (tmp_path / "mesh_tagged_tags.json").write_text(json.dumps(tags))
    other_tags = dict(tags, fsi_center=[0.0, 0.0, 0.0], fsi_radius=1.0)
    (tmp_path / "other_tagged_tags.json").write_text(json.dumps(other_tags))
    (tmp_path / "run_info.txt").write_text(RUN_INFO.format(name=name, tagged=tmp_path / "mesh_tagged.xdmf"))

    def fsi_region(out):
        return json.loads((out / "Checkpoint" / "default_variables.json").read_text())["fsi_region"]

    export(tmp_path, mesh_path, tmp_path / "a")
    assert fsi_region(tmp_path / "a") == [0.5, 0.25, 0.75, 0.125]
    # --tagged-mesh before the run record
    export(tmp_path, mesh_path, tmp_path / "b", tagged_mesh=tmp_path / "other_tagged.xdmf")
    assert fsi_region(tmp_path / "b") == [0.0, 0.0, 0.0, 1.0]
    # and --fsi-region before both
    export(tmp_path, mesh_path, tmp_path / "c", fsi_region=[1.0, 2.0, 3.0, 4.0])
    assert fsi_region(tmp_path / "c") == [1.0, 2.0, 3.0, 4.0]


def test_padding_times():
    assert padding_times(0.9, 0.001)[:2] == [0.001, 0.002]
    assert len(padding_times(0.9, 0.001)) == 899
    assert padding_times(0.001, 0.001) == []
    with pytest.raises(ValueError):
        padding_times(0.9005, 0.001)


def test_wrong_mesh(tmp_path, mesh_path):
    run_writer(mesh_path, tmp_path / "run.bp", tmp_path / "run_p.bp", [0.1, 0.2], 1)
    other = tmp_path / "other.h5"
    write_legacy_mesh(other, n=2)
    with pytest.raises(ValueError, match="not on a point of the mesh"):
        export(tmp_path / "run.bp", other, tmp_path / "vasp")


# --- VTKHDF output -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nproc", [1, 2])
def test_export_vtkhdf(tmp_path, mesh_path, nproc):
    """VTKHDF output, each node once and p at every node (0 outside the fluid), exports as VTX output does."""
    times = [0.1, 0.2, 0.3]
    run_writer(mesh_path, tmp_path / "run.vtkhdf", None, times, nproc)
    mesh = read_legacy_mesh(mesh_path)
    _, (points, _), _ = next(vtkhdf_steps(tmp_path / "run.vtkhdf", []))
    assert len(points) == len(mesh.p2_points)
    for save_deg in (1, 2):
        out = tmp_path / f"vasp{save_deg}"
        assert export(tmp_path / "run.vtkhdf", mesh_path, out, save_deg=save_deg) == times
        n_written = len(mesh.coordinates) if save_deg == 1 else len(mesh.p2_points)
        for k, t in enumerate(times):
            x, u = read_step(out, "displacement", k)
            _, v = read_step(out, "velocity", k)
            assert len(x) == n_written
            np.testing.assert_allclose(u, u_exact(x.T, t).T, atol=1e-13)
            np.testing.assert_allclose(v, v_exact(x.T, t).T, atol=1e-13)
            xp, p = read_step(out, "pressure", k)
            np.testing.assert_array_equal(xp, mesh.coordinates)
            fluid = np.zeros(len(xp), dtype=bool)
            fluid[mesh.vertices_of(FLUID)] = True
            np.testing.assert_allclose(p[fluid, 0], p_exact(xp[fluid].T, t), atol=1e-13)
            np.testing.assert_array_equal(p[~fluid, 0], 0.0)


def test_export_vtkhdf_matches_vtx(tmp_path, mesh_path):
    """The VaSP folders of the same fields written as VTX and as VTKHDF are the same."""
    times = [0.1, 0.2]
    run_writer(mesh_path, tmp_path / "run.bp", tmp_path / "run_p.bp", times, 2)
    run_writer(mesh_path, tmp_path / "run.vtkhdf", None, times, 2)
    export(tmp_path / "run.bp", mesh_path, tmp_path / "a")
    export(tmp_path / "run.vtkhdf", mesh_path, tmp_path / "b")
    for field in ["displacement", "velocity", "pressure"]:
        for k in range(len(times)):
            xa, a = read_step(tmp_path / "a", field, k)
            xb, b = read_step(tmp_path / "b", field, k)
            np.testing.assert_array_equal(xa, xb)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


def test_join_restart_vtkhdf(tmp_path, mesh_path):
    """A VTKHDF restart file, <stem>_from_t<t>.vtkhdf, takes over from its first step."""
    run_writer(mesh_path, tmp_path / "run.vtkhdf", None, [0.1, 0.2, 0.3, 0.4], 1)
    offset = 100.0
    run_writer(mesh_path, tmp_path / "run_from_t0.3000.vtkhdf", None, [0.4, 0.5], 2, offset)
    written = export(tmp_path / "run.vtkhdf", mesh_path, tmp_path / "vasp", pad=False)
    assert written == [0.1, 0.2, 0.3, 0.4, 0.5]
    for k, t in enumerate(written):
        x, v = read_step(tmp_path / "vasp", "velocity", k)
        np.testing.assert_allclose(v, v_exact(x.T, t).T + (offset if t > 0.35 else 0.0), atol=1e-12)


def test_join_restart_from_vtkhdf_to_vtx(tmp_path, mesh_path):
    pv = tmp_path / "pv"
    pv.mkdir()
    run_writer(mesh_path, pv / "run.vtkhdf", None, [0.1, 0.2, 0.3, 0.4, 0.5], 1)
    run_writer(mesh_path, pv / "run_from_t0.3000.bp", pv / "run_p_from_t0.3000.bp", [0.4, 0.5, 0.6], 2, 100.0)
    (tmp_path / "run_info.txt").write_text(
        '    output_path="/home/x/runs/run/pv/run.vtkhdf",\n'
        '    output_path="/home/x/runs/run/pv/run.bp",\n'
    )

    out = tmp_path / "vasp"
    times = export(tmp_path, mesh_path, out, pad=False)
    assert times == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    fluid = read_legacy_mesh(mesh_path).vertices_of(FLUID)
    for i, t in enumerate(times):
        offset = 100.0 if t >= 0.4 else 0.0
        x, v = read_step(out, "velocity", i)
        np.testing.assert_allclose(v, v_exact(x.T, t).T + offset, atol=1e-12)
        x, p = read_step(out, "pressure", i)
        expected_p = np.zeros(len(x))
        expected_p[fluid] = p_exact(x[fluid].T, t) + offset
        np.testing.assert_allclose(p.ravel(), expected_p, atol=1e-12)


def test_run_dir_vtkhdf(tmp_path, mesh_path):
    """A run directory of jobs/fsi/aneurismFSI.sh since VTKHDF: <run>.vtkhdf in pv/, output_every in run_info.txt,
    and a Mooney-Rivlin solid with a Robin wall, which default_variables.json names as turtleFSI does."""
    name = "aneurismFSI_tiny"
    (tmp_path / "pv").mkdir()
    run_writer(mesh_path, tmp_path / "pv" / f"{name}.vtkhdf", None, [0.1, 0.2, 0.3], 1)
    run_info = (
        RUN_INFO.format(name=name, tagged="/home/x/mesh_tagged.xdmf")
        .replace(f"{name}/pv/{name}.bp", f"{name}/pv/{name}.vtkhdf")
        .replace(f'    output_path_p="/home/x/runs/{name}/pv/{name}_p.bp",\n', "")
        .replace("    vtx_save_every=2,", "    output_every=2,")
        .replace(
            "    restart=False,",
            '    solid_material="mooney_rivlin_3",\n'
            '    mooney_rivlin_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6},\n'
            "    robin_k_s=1.0e5,\n    robin_c_s=10.0,\n    restart=False,",
        )
    )
    (tmp_path / "run_info.txt").write_text(run_info)
    out = tmp_path / "vasp"
    assert export(tmp_path, mesh_path, out) == [0.1, 0.2, 0.3]
    variables = json.loads((out / "Checkpoint" / "default_variables.json").read_text())
    assert (variables["dt"], variables["solver_dt"], variables["output_every"]) == (0.1, 0.05, 2)
    solid = variables["solid_properties"][0]
    assert solid["material_model"] == "MooneyRivlin"
    assert (solid["C01"], solid["C10"], solid["C11"]) == (0.02e6, 0.0, 1.8e6)
    assert (variables["robin_bc"], variables["k_s"], variables["c_s"]) == (True, [1.0e5], [10.0])


if __name__ == "__main__":
    mesh_arg, out_arg, out_p_arg, offset_arg, *times_arg = sys.argv[1:]
    if Path(out_arg).suffix == ".vtkhdf":
        write_vtkhdf(mesh_arg, out_arg, [float(t) for t in times_arg], float(offset_arg))
    else:
        write_vtx(mesh_arg, out_arg, out_p_arg, [float(t) for t in times_arg], float(offset_arg))
