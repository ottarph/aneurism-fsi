# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT
"""Tests of vaspx_run_folder.py on tiny VTKHDF output written by xfsi_solver's VTKHDFWriter (on one and on two ranks,
in a subprocess, by tests/test_vasp_export.py), with a tagged XDMF mesh made from the same cube."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import vaspx_run_folder as rf  # noqa: E402
from test_vasp_export import FLUID, SOLID, run_writer, write_legacy_mesh  # noqa: E402
from vasp_log import format_parameters  # noqa: E402

TIMES = [0.1, 0.2, 0.3, 0.4]
RESTART_TIMES = [0.3, 0.4, 0.5]
D1 = 6.0e-7
LOG_PARAMETERS = {
    "T": 0.5,
    "rho_f": 1000.0,
    "mu_f": 0.0035,
    "rho_s": 1000.0,
    "mu_s": 344827.5862068966,
    "lambda_s": 3103448.275862068,
    "solid_material": "mooney_rivlin_3",
    "mooney_rivlin_3": {"C10": 0.0, "C01": 20000.0, "C11": 1800000.0, "D1": D1},
    "outlet_tags": [2],
    "interface_ale_rows": ["momentum", "mass"],
}


def write_tagged_mesh(mesh_path, xdmf):
    """The cube of ``mesh_path`` as make_tagged_mesh.py writes a tagged mesh: cell tags, and facet tags INLET on
    x = 0, OUTLET_1 on x = 1, FSI between fluid (x < 1/2) and solid, NO_SLIP on the rest of the fluid's boundary
    and RIGID on the rest of the solid's. Returns the facet tags as (vertex coordinates, values)."""
    import basix.ufl
    import dolfinx
    import ufl
    from mpi4py import MPI

    with h5py.File(mesh_path, "r") as f:
        x, cells, domains = f["mesh/coordinates"][:], f["mesh/topology"][:], f["domains/values"][:]
    element = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    mesh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, cells=cells, x=x, e=element)
    mesh.name = "mesh"
    num_cells = mesh.topology.index_map(3).size_local
    cell_values = domains[mesh.topology.original_cell_index[:num_cells]].astype(np.int32)
    cell_tags = dolfinx.mesh.meshtags(mesh, 3, np.arange(num_cells, dtype=np.int32), cell_values)
    cell_tags.name = "cell_tags"

    mesh.topology.create_connectivity(2, 3)
    f2c = mesh.topology.connectivity(2, 3)
    num_facets = mesh.topology.index_map(2).size_local
    midpoints = dolfinx.mesh.compute_midpoints(mesh, 2, np.arange(num_facets, dtype=np.int32))
    values = np.zeros(num_facets, dtype=np.int32)
    for facet in range(num_facets):
        sides = cell_values[f2c.links(facet)]
        if len(sides) == 2:
            values[facet] = rf.FSI if sides[0] != sides[1] else 0
        elif np.isclose(midpoints[facet, 0], 0.0):
            values[facet] = rf.INLET
        elif np.isclose(midpoints[facet, 0], 1.0):
            values[facet] = rf.OUTLET_1
        else:
            values[facet] = rf.NO_SLIP if sides[0] == FLUID else rf.RIGID
    tagged = np.flatnonzero(values).astype(np.int32)
    facet_tags = dolfinx.mesh.meshtags(mesh, 2, tagged, values[tagged])
    facet_tags.name = "facet_tags"
    with dolfinx.io.XDMFFile(MPI.COMM_SELF, xdmf, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(facet_tags, mesh.geometry)
        f.write_meshtags(cell_tags, mesh.geometry)
    vertices = dolfinx.mesh.entities_to_geometry(mesh, 2, tagged)
    return mesh.geometry.x[vertices], values[tagged]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A run directory as jobs/fsi/aneurismFSI.sh leaves it, with a restart segment, and its tagged mesh."""
    root = tmp_path_factory.mktemp("run")
    mesh_path = root / "mesh.h5"
    write_legacy_mesh(mesh_path)
    tagged = root / "mesh_tagged.xdmf"
    facets = write_tagged_mesh(mesh_path, tagged)
    (root / "mesh_tagged_tags.json").write_text(
        json.dumps({"fsi_center": [0.5, 0.5, 0.5], "fsi_radius": 0.25, "probe_points": [[0.25, 0.5, 0.5]]})
    )
    run_dir = root / "tiny"
    (run_dir / "pv").mkdir(parents=True)
    (run_dir / "vasp_logs").mkdir()
    run_writer(mesh_path, run_dir / "pv" / "tiny.vtkhdf", None, TIMES, 1)
    run_writer(mesh_path, run_dir / "pv" / "tiny_from_t0.3000.vtkhdf", None, RESTART_TIMES, 2, 100.0)
    (run_dir / "run_info.txt").write_text(f'    mesh_path="{tagged}",\n    output_path="{run_dir}/pv/tiny.vtkhdf",\n')
    (run_dir / "vasp_logs" / "tiny-fsi1.txt").write_text(
        format_parameters(LOG_PARAMETERS) + "\nSolved for timestep 1\n"
    )
    out = root / "vaspx"
    wrappers = rf.make_run_folder(run_dir, out)
    return run_dir, out, wrappers, facets


def test_tags_agree_with_boundary_tags():
    from boundary_tags import OUTLET_TAG_OFFSET, CellTag, FacetTag

    assert (rf.FLUID, rf.SOLID) == (CellTag.FLUID, CellTag.SOLID) == (FLUID, SOLID)
    assert [rf.INLET, rf.OUTLET_1, rf.OUTLET_2, rf.FSI, rf.NO_SLIP, rf.RIGID, rf.OUTER_FREE] == [
        FacetTag.INLET,
        FacetTag.OUTLET_1,
        FacetTag.OUTLET_2,
        FacetTag.FSI,
        FacetTag.NO_SLIP,
        FacetTag.RIGID,
        FacetTag.OUTER_FREE,
    ]
    assert rf.OUTLET_TAG_OFFSET == OUTLET_TAG_OFFSET


def test_files(run):
    run_dir, out, wrappers, _ = run
    assert [w.name for w in wrappers] == ["fsi.vtkhdf", "fsi_from_t0.3000.vtkhdf"]
    assert (out / "inputs.txt").read_text().split() == [str(w.resolve()) for w in wrappers]


@pytest.mark.parametrize("k", [0, 1])
def test_fields_renamed(run, k):
    """Every step of u, v, p reads as displacement, velocity, pressure, through links, and the source is unchanged."""
    run_dir, _, wrappers, _ = run
    source = sorted((run_dir / "pv").glob("*.vtkhdf"))[k]
    with h5py.File(source, "r") as s, h5py.File(wrappers[k], "r") as d:
        assert sorted(d["VTKHDF/mesh/PointData"]) == ["displacement", "pressure", "velocity"]
        for old, new in rf.FIELD_NAMES.items():
            link = d["VTKHDF/mesh/PointData"].get(new, getlink=True)
            assert isinstance(link, h5py.ExternalLink) and Path(link.filename) == source.resolve()
            np.testing.assert_array_equal(d[f"VTKHDF/mesh/PointData/{new}"][:], s[f"VTKHDF/mesh/PointData/{old}"][:])
            for steps in ("VTKHDF/mesh/Steps", "VTKHDF/Steps"):
                np.testing.assert_array_equal(
                    d[f"{steps}/PointDataOffsets/{new}"][:], s[f"{steps}/PointDataOffsets/{old}"][:]
                )
        np.testing.assert_array_equal(d["VTKHDF/mesh/Steps/Values"][:], s["VTKHDF/mesh/Steps/Values"][:])
        assert sorted(d["io4dolfinx/mesh/PointData"]) == ["displacement", "pressure", "velocity"]
        assert sorted(s["VTKHDF/mesh/PointData"]) == ["p", "u", "v"]
        # The tags are in the first file only
        assert ("mesh_boundaries" in d["VTKHDF"]) == (k == 0)


def test_vasp_reader_layout(run):
    """The layout VaSP's h5py reader (vasp.postprocessing.vtkhdf.VTKHDFFile) and io4dolfinx's look up."""
    _, _, wrappers, _ = run
    with h5py.File(wrappers[0], "r") as d:
        assert d["VTKHDF"].attrs["Type"] in (b"MultiBlockDataSet", "MultiBlockDataSet")
        assert sorted(d["VTKHDF/Assembly/mesh"]) == ["boundaries", "domains", "mesh"]
        for name in ("mesh", "domains", "boundaries"):
            assert d[f"VTKHDF/Assembly/mesh/{name}"].attrs["Type"] in (b"UnstructuredGrid", "UnstructuredGrid")


def test_domains(run):
    run_dir, _, wrappers, _ = run
    with h5py.File(run_dir / "pv" / "tiny.vtkhdf", "r") as s, h5py.File(wrappers[0], "r") as d:
        np.testing.assert_array_equal(
            d["VTKHDF/mesh_domains/CellData/domains"][:], s["VTKHDF/mesh/CellData/cell_tags"][:]
        )
        np.testing.assert_array_equal(d["VTKHDF/mesh_domains/Connectivity"][:], s["VTKHDF/mesh/Connectivity"][:])


def test_boundaries(run):
    """Each tagged facet is a P2 triangle on the output's points: its vertices, then its edge midpoints in VTK's
    order, with the facet's tag."""
    _, _, wrappers, (corners, values) = run
    with h5py.File(wrappers[0], "r") as d:
        group = d["VTKHDF/mesh_boundaries"]
        points = group["Points"][:]
        cells = group["Connectivity"][:].reshape(-1, 6)
        tags = group["CellData/boundaries"][:]
        assert (group["Types"][:] == rf.VTK_LAGRANGE_TRIANGLE).all()
        np.testing.assert_array_equal(group["Offsets"][:], 6 * np.arange(len(cells) + 1))
    np.testing.assert_array_equal(tags, values)
    np.testing.assert_allclose(points[cells[:, :3]], corners, atol=1e-14)
    for k, (a, b) in enumerate(rf.TRIANGLE_EDGES):
        np.testing.assert_allclose(points[cells[:, 3 + k]], (corners[:, a] + corners[:, b]) / 2, atol=1e-14)


def test_parameters(run):
    _, out, _, _ = run
    parameters = json.loads((out / "parameters.json").read_text())
    assert (parameters["rho_f"], parameters["mu_f"]) == (1000.0, 0.0035)
    assert parameters["cell_tags"] == {"fluid": 1, "solid": 2}
    assert parameters["facet_tags"] == {"inlet": 1, "outlets": [2], "fsi": [4, 5], "solid_ends": 6}
    (material,) = parameters["solid_materials"]
    assert material["model"] == "MooneyRivlin" and material["cell_tag"] == 2
    assert (material["C01"], material["C10"], material["C11"]) == (20000.0, 0.0, 1800000.0)
    # VaSP's bulk modulus lambda_s + 2 mu_s / 3 is the run's 2 / D1
    np.testing.assert_allclose(material["lambda_s"] + 2 * material["mu_s"] / 3, 2 / D1, rtol=1e-12)
    assert parameters["fsi_region"] == [0.5, 0.5, 0.5, 0.25]
    assert parameters["probe_points"] == [[0.25, 0.5, 0.5]]


def test_wrong_mesh(run, tmp_path):
    """A tagged mesh whose facets are not on the output's points is refused."""
    run_dir, _, _, _ = run
    mesh_path = tmp_path / "mesh.h5"
    write_legacy_mesh(mesh_path, n=2)
    tagged = tmp_path / "other_tagged.xdmf"
    write_tagged_mesh(mesh_path, tagged)
    with pytest.raises(ValueError, match="not output points"):
        rf.make_run_folder(run_dir, tmp_path / "out", tagged_mesh=tagged)


def test_read_with_io4dolfinx(run):
    """io4dolfinx reads the mesh and both tags back through the links, as VaSP's FSIOutput does."""
    io4dolfinx = pytest.importorskip("io4dolfinx")
    from mpi4py import MPI

    _, _, wrappers, (_, values) = run
    try:
        mesh = io4dolfinx.read_mesh(wrappers[0], MPI.COMM_WORLD, backend="vtkhdf", time=TIMES[0])
        domains = io4dolfinx.read_meshtags(wrappers[0], mesh, "domains", backend="vtkhdf")
        boundaries = io4dolfinx.read_meshtags(wrappers[0], mesh, "boundaries", backend="vtkhdf")
    except TypeError as error:
        pytest.skip(f"this io4dolfinx reads no VTKHDF mesh tags: {error}")
    assert np.array_equal(np.unique(domains.values), [FLUID, SOLID])
    num_cells = mesh.topology.index_map(3).size_global
    assert len(domains.values) == num_cells
    tags, counts = np.unique(boundaries.values, return_counts=True)
    expected_tags, expected_counts = np.unique(values, return_counts=True)
    np.testing.assert_array_equal(tags, expected_tags)
    np.testing.assert_array_equal(counts, expected_counts)
