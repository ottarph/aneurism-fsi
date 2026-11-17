# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of vasp_log.py: the lines match the patterns of VaSP's vasp-log-plotter and carry the right values,
on a small cube. Run on one rank and on several, as in ``mpirun -n 3 python -m pytest test_vasp_log.py``.
With the VaSP environment at ``VASP_PYTHON``, the last test also parses a log with the plotter itself."""

import ast
import io
import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import dolfinx
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from vasp_log import CellAverages, NewtonPrinter, PointEvaluator, VaspLog, cell_diameters, format_parameters

comm = MPI.COMM_WORLD

# The patterns of parse_log_file in VaSP v1.1, src/vasp/postprocessing/log_plotter.py (around line 71), which
# matches each from the start of a line
PATTERNS = {
    "step": r"Solved for timestep (.*), t = (.*) in (.*) s",
    "ramp": r"ramp_factor = (.*) m\^3/s",
    "pressure": r"Instantaneous normal stress prescribed at the FSI interface (.*) Pa",
    "newton": r"Newton iteration (.*): r \(atol\) = (.*) \(tol = .*\), r \(rel\) = (.*) \(tol = .*\)",
    "probe": r"Probe Point (.*): Velocity: \((.*), (.*), (.*)\) \| Pressure: (.*)",
    "probe_displacement": r"Probe Point (.*): Displacement: \((.*), (.*), (.*)\)",
    "flow_rate": r"\s*Flow Rate at Inlet: (.*)",
    "velocity": r"\s*Velocity \(mean, min, max\): (.*), (.*), (.*)",
    "cfl": r"\s*CFL \(mean, min, max\): (.*), (.*), (.*)",
    "reynolds": r"\s*Reynolds Numbers \(mean, min, max\): (.*), (.*), (.*)",
    "min_jacobian": r"Minimum jacobian: (.*)",
}
VASP_PYTHON = Path(os.environ.get("VASP_PYTHON", Path.home() / "miniforge3/envs/vasp/bin/python"))


def parse(lines):
    """The groups of each pattern over ``lines``, as floats (the probe index included), by pattern name."""
    found = {name: [] for name in PATTERNS}
    for line in lines:
        for name, pattern in PATTERNS.items():
            match = re.match(pattern, line)
            if match:
                found[name].append([float(g) for g in match.groups()])
    return found


def test_format_parameters():
    text = format_parameters({"T": np.float64(1.0), "dt": 1e-4, "cardiac_cycle": 1.0, "n": np.int32(3),
                              "region": (np.float64(0.1), 0.2), "path": Path("a/b"), "flag": None})
    lines = text.splitlines()
    assert lines[0] == "{" and lines[-1] == "}" and len(lines) == 9
    parsed = ast.literal_eval(text)
    assert parsed == {"T": 1.0, "dt": 1e-4, "cardiac_cycle": 1.0, "n": 3, "region": [0.1, 0.2], "path": "a/b",
                      "flag": None}


def fake_snes(updates):
    """A SNES with the tolerances (rtol, atol) = (1e-12, 1e-7) whose Newton updates have the norms
    ``updates``, in turn."""
    norms = iter(updates)
    return SimpleNamespace(getTolerances=lambda: (1e-12, 1e-7, 0.0, 50),
                           getSolutionUpdate=lambda: SimpleNamespace(norm=lambda: next(norms)))


def test_newton_printer(capsys):
    """As turtleFSI: line k has the residual of the iterate k and the norm of the update from it, so the
    last iterate has no line."""
    snes = fake_snes([0.5, 2e-4])
    printer = NewtonPrinter(comm)
    for it, residual in enumerate((2.0, 1e-3, 1e-9)):
        printer(snes, it, residual)
    lines = capsys.readouterr().out.splitlines()
    if comm.rank == 0:
        assert parse(lines)["newton"] == [[0, 2.0, 0.5], [1, 1e-3, 2e-4]]
    else:
        assert lines == []


@pytest.fixture(scope="module")
def cube():
    """The unit cube, fluid for x < 1/2 and solid for x > 1/2, with the inlet at x = 0, and the fields: a
    constant velocity, the pressure p = x, the displacement u = (-0.3 x, 0, 0), so det F = 0.7, and the solid
    displacement u_s = (0, 0, y)."""
    mesh = dolfinx.mesh.create_unit_cube(comm, 6, 6, 6, ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    cells = np.arange(n_cells, dtype=np.int32)
    is_solid = dolfinx.mesh.compute_midpoints(mesh, tdim, cells)[:, 0] > 0.5
    fluid_cells, solid_cells = cells[~is_solid], cells[is_solid]
    fluid_mesh, *_ = dolfinx.mesh.create_submesh(mesh, tdim, fluid_cells)
    solid_mesh, *_ = dolfinx.mesh.create_submesh(mesh, tdim, solid_cells)

    inlet = dolfinx.mesh.locate_entities_boundary(mesh, tdim - 1, lambda x: np.isclose(x[0], 0.0))
    ft = dolfinx.mesh.meshtags(mesh, tdim - 1, inlet, np.full(len(inlet), 1, dtype=np.int32))
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=ft)

    velocity = np.array([0.3, -0.4, 1.2])  # |v| = 1.3
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("P", 2, (3,))))
    v.interpolate(lambda x: np.tile(velocity[:, None], (1, x.shape[1])))
    p = dolfinx.fem.Function(dolfinx.fem.functionspace(fluid_mesh, ("P", 1)))
    p.interpolate(lambda x: x[0])
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("P", 2, (3,))))
    u.interpolate(lambda x: np.vstack([-0.3 * x[0], 0 * x[0], 0 * x[0]]))
    u_s = dolfinx.fem.Function(dolfinx.fem.functionspace(solid_mesh, ("P", 2, (3,))))
    u_s.interpolate(lambda x: np.vstack([0 * x[0], 0 * x[0], x[1]]))
    flux = dolfinx.fem.form(ufl.dot(v, ufl.FacetNormal(mesh)) * ds(1))
    return SimpleNamespace(mesh=mesh, v=v, p=p, u=u, u_s=u_s, flux=flux, velocity=velocity)


def test_cell_averages(cube):
    """The cell averages of x are the x of the cell midpoints."""
    x = ufl.SpatialCoordinate(cube.mesh)
    averages = CellAverages(x[0], cube.mesh)()
    owned = np.arange(cube.mesh.topology.index_map(3).size_local, dtype=np.int32)
    midpoints = dolfinx.mesh.compute_midpoints(cube.mesh, 3, owned)[:, 0]
    np.testing.assert_allclose(np.sort(averages), np.sort(midpoints), rtol=1e-12)


def test_print_step(cube, capsys):
    dt, nu, inlet_area = 1e-3, 3e-6, 0.5
    probes = [[0.25, 0.5, 0.5], [-1e-6, 0.3, 0.6], [5.0, 5.0, 5.0]]  # inside, just outside, far outside
    solid_probes = [[0.75, 0.2, 0.9]]
    log = VaspLog(cube.v, cube.p, cube.u, cube.u_s, cube.flux, inlet_area, dt, nu, probes, solid_probes)
    capsys.readouterr()
    log.print_step(7, 0.0123, 1.5, 4321.0, 0.25)
    lines = capsys.readouterr().out.splitlines()

    # The smallest cell diameter of the mesh, for VaSP's CFL number
    owned = np.arange(cube.mesh.topology.index_map(3).size_local, dtype=np.int32)
    h_min = comm.allreduce(cell_diameters(cube.mesh, owned).min(initial=np.inf), op=MPI.MIN)
    if comm.rank != 0:
        assert lines == []
        return

    assert all(re.match(pattern, line) for line in lines if line != "Flow Properties:"
               for pattern in [next((p for p in PATTERNS.values() if re.match(p, line)), "$^")])
    found = parse(lines)
    speed = np.linalg.norm(cube.velocity)
    assert found["step"] == [[7, 0.0123, 1.5]]
    assert found["ramp"] == [[0.25]]
    assert found["pressure"] == [[4321.0]]
    np.testing.assert_allclose(found["flow_rate"], [[cube.velocity[0]]], rtol=1e-6)  # |integral of v . n|
    np.testing.assert_allclose(found["velocity"], [[speed] * 3], rtol=1e-6)
    np.testing.assert_allclose(found["cfl"], [[speed * dt / h_min * 2] * 3], rtol=1e-6)  # P2 velocity
    diameter = np.sqrt(4 * inlet_area / np.pi)
    np.testing.assert_allclose(found["reynolds"], [[speed * diameter / nu] * 3], rtol=1e-6)
    np.testing.assert_allclose(found["min_jacobian"], [[0.7]], rtol=1e-12)

    probe = np.array(found["probe"])
    np.testing.assert_array_equal(probe[:, 0], [0, 1, 2])
    np.testing.assert_allclose(probe[:2, 1:4], [cube.velocity, cube.velocity], rtol=1e-6)
    np.testing.assert_allclose(probe[:2, 4], [0.25, -1e-6], atol=1e-9)  # p = x, extrapolated just outside
    assert np.isnan(probe[2, 1:]).all()
    np.testing.assert_allclose(found["probe_displacement"], [[0, 0.0, 0.0, 0.2]], atol=1e-12)


def test_point_evaluator_tolerance(cube):
    points = np.array([[0.5, 0.5, 1.0 + 5e-5], [0.5, 0.5, 1.0 + 5e-3]])
    evaluator = PointEvaluator(cube.mesh, points, tolerance=1e-4)
    np.testing.assert_array_equal(evaluator.found, [True, False])
    values = evaluator(cube.v)
    if comm.rank == 0:
        np.testing.assert_allclose(values[0], cube.velocity, rtol=1e-6)
        assert np.isnan(values[1]).all()


@pytest.mark.skipif(not VASP_PYTHON.exists(), reason=f"VaSP environment {VASP_PYTHON} not found")
def test_lines_to_file(cube, capsys):
    """With ``file``, the Newton and per-step lines go there and not to stdout, on rank 0 only."""
    file = io.StringIO() if comm.rank == 0 else None
    log = VaspLog(cube.v, cube.p, cube.u, cube.u_s, cube.flux, 1.0, 1e-3, 3e-6, [[0.25, 0.5, 0.5]],
                  [[0.75, 0.2, 0.9]], file=file)
    newton = NewtonPrinter(comm, file=file)
    snes = fake_snes([0.1, 1e-5])
    for it, residual in enumerate((1.0, 1e-4, 1e-9)):
        newton(snes, it, residual)
    log.print_step(1, 1e-3, 0.5, 100.0, 1e-6)
    assert capsys.readouterr().out == ""
    if comm.rank == 0:
        parsed = parse(file.getvalue().splitlines())
        assert [line[0] for line in parsed["newton"]] == [0, 1]
        assert parsed["step"] == [[1.0, 1e-3, 0.5]]


def test_vasp_log_plotter_parses(cube, capsys, tmp_path):
    """VaSP's own parser reads a log of two steps: the parameter dict, and every per-step series once per
    step."""
    if comm.size > 1:
        pytest.skip("runs the plotter's parser once, in serial")
    print(format_parameters({"T": 2e-3, "dt": 1e-3, "cardiac_cycle": 2e-3, "mesh_path": "m.xdmf"}))
    log = VaspLog(cube.v, cube.p, cube.u, cube.u_s, cube.flux, 1.0, 1e-3, 3e-6, [[0.25, 0.5, 0.5]],
                  [[0.75, 0.2, 0.9]])
    for step in (1, 2):
        snes = fake_snes([0.1, 1e-5, 1e-10])
        newton = NewtonPrinter(comm)
        for it, residual in enumerate((1.0, 1e-4, 1e-9, 1e-14)):
            newton(snes, it, residual)
        log.print_step(step, step * 1e-3, 0.5, 100.0 * step, 1e-6 * step)
    path = tmp_path / "run.log"
    path.write_text(capsys.readouterr().out)

    script = (
        "import json, sys\n"
        "from vasp.postprocessing.log_plotter import parse_log_file, parse_dictionary_from_log\n"
        "d = parse_log_file(sys.argv[1]); p = parse_dictionary_from_log(sys.argv[1])\n"
        "print(json.dumps({'params': p, 'time': d['time'].tolist(), 'atol': len(d['newton_iteration']['atol']),"
        " 'flow_rate': len(d['flow_properties']['flow_rate']), 'cfl': len(d['flow_properties']['cfl_max']),"
        " 'pressure': d['pressure'].tolist(), 'ramp': d['ramp_factor'].tolist(),"
        " 'jacobian': len(d['min_jacobian']), 'probes': len(d['probe_points'][0]['pressure']),"
        " 'displacement': len(d['probe_points_displacement'][0]['displacement'])}))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PATH"] = f"{VASP_PYTHON.parent}:{env.get('PATH', '')}"
    result = subprocess.run([str(VASP_PYTHON), "-c", script, str(path)], capture_output=True, text=True,
                            env=env, check=True)
    parsed = json.loads(result.stdout.strip().splitlines()[-1])
    assert parsed["params"] == {"T": 2e-3, "dt": 1e-3, "cardiac_cycle": 2e-3, "mesh_path": "m.xdmf"}
    assert parsed["time"] == [1e-3, 2e-3]
    assert parsed["atol"] == 6
    assert parsed["pressure"] == [100.0, 200.0]
    assert parsed["ramp"] == [1e-6, 2e-6]
    assert parsed["flow_rate"] == parsed["cfl"] == parsed["jacobian"] == 2
    assert parsed["probes"] == parsed["displacement"] == 2
