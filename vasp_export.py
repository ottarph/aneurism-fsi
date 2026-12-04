"""Convert the output of an aneurismFSI.py run, VTKHDF or VTX, into a VaSP run folder.

VaSP's post-processing (https://github.com/KVSlab/VaSP, v1.1, from ``vasp-refine-mesh`` on) reads the
output of turtleFSI. This script writes our output in that layout, so those commands run on it unchanged:

    <out>/Mesh/mesh.h5                                  copy of the legacy mesh (/mesh, /domains, /boundaries)
    <out>/Visualization/velocity.xdmf + velocity.h5     v, P1 on the refined mesh (= our P2 nodes)
    <out>/Visualization/displacement.xdmf + .h5         u, the same
    <out>/Visualization/pressure.xdmf + pressure.h5     p, P1 on the vertices of the legacy mesh, 0 on the solid
    <out>/Checkpoint/default_variables.json             parameters VaSP reads (dt, save_step, save_deg, ...)

With ``--save-deg 1`` (turtleFSI's ``save_deg=1``), v and u are written P1 instead, on the vertices of the
legacy mesh in the order of its ``mesh/coordinates``, as the pressure: our P2 values at the vertices. That is
the layout ``vasp-predeform-mesh`` reads, which subtracts the last step of displacement.h5 from the
coordinates of the mesh (sub-project 06):

    python vasp_export.py <predeform run_dir> meshes/final_mesh_100k.h5 <out> --save-deg 1
    vasp-predeform-mesh --folder <out> --mesh-path meshes/final_mesh_100k.h5   # in VaSP's environment

Usage, in our environment (it needs h5py, numpy and scipy, and adios2 for VTX files; VaSP's environment has
no adios2):

    python vasp_export.py <run_dir> meshes/final_mesh_100k.h5 ~/aneurismFSI_vasp/100k
    python vasp_export.py run.vtkhdf meshes/final_mesh_100k.h5 out [--t-min 0.9 --t-max 1 --stride 2]
    python vasp_export.py run.bp meshes/final_mesh_100k.h5 out --p run_p.bp

``<run_dir>`` is a run directory of jobs/fsi/aneurismFSI.sh, with the output in ``pv/`` and ``run_info.txt``.
The VTX output is split between the parent mesh's ``<run>.bp`` for u and v and the fluid submesh's
``<run>_p.bp`` for p. VTKHDF output stores all three fields in one ``<run>.vtkhdf`` file. Give a run
directory or a visualization path. Pressure is read from the matching output file unless ``--p``
selects a file or ``--p none`` skips it. Restart files carry ``_from_t<t>`` in their stems. For a run
directory, the exporter joins VTX and VTKHDF segments, with a later segment taking over from its
first time.

VaSP's ``fsi_region``, the sphere its spectra sample in, comes from the ``<tagged>_tags.json`` that
make_tagged_mesh.py writes next to the run's tagged mesh: that given by ``--tagged-mesh``, or else the
``mesh_path`` of the run record. Without one, it is the sphere of the ICA meshes.

The legacy mesh must be the one the run's XDMF mesh was made from by make_tagged_mesh.py. Then in VaSP's
environment (``conda activate vasp``), for the window [t0, t1] that was converted, with dt the time
between the written steps (the ``dt`` of default_variables.json), and ``<out>`` an absolute path (VaSP
names the spectra after the parent folder):

    vasp-refine-mesh --folder <out>
    vasp-separate-mesh --folder <out>
    vasp-create-hdf5 --folder <out> -st <t0 + dt/2> -et <t1>
    python -c "from vasp.postprocessing.postprocessing_h5py import create_spectrum as c, spectrograms as s; \
        r = s.read_command_line_spec; \
        s.read_command_line_spec = lambda: (a := r(), setattr(a, 'point_id', a.point_ids), a)[2]; c.main()" \
        --folder <out> --quantity v --start-time <t0> --end-time <t1>

``vasp-create-spectrum`` itself fails in VaSP v1.1 (and on its master as of 2026-11): its main() reads
``args.point_id``, but its parser defines ``--point-ids``. The ``python -c`` line runs the same main() with
that attribute added. For ``--quantity p``, add ``--component mag``: the default, ``all``, looks for x, y
and z components.

Point order: the points of velocity.h5 and displacement.h5 are the vertices of the legacy mesh, in its
order, then the midpoints of its edges, (a + b) / 2 as dolfin's refine() computes them. On the 100k mesh,
vasp-refine-mesh finds its refined mesh numbered as velocity.h5 already, with equal coordinates. The points
of the output (our P2 nodes: in VTKHDF each once, in VTX block by rank, with ghosts) are matched to these by
coordinates, which differ by rounding, about 1e-17 m, once per file. The points of pressure.h5 are the
vertices of the legacy mesh, as turtleFSI writes a P1 pressure with save_deg = 2: our pressure lives on the
fluid submesh, so it is 0 at the vertices of the solid only.

Time steps: VaSP assumes the series starts at t = dt * save_step and is evenly spaced, and its h5py tools
(vasp-create-spectrum and the others) index the series by t / dt. So ``dt`` in default_variables.json is
the time between the written steps and ``save_step`` is 1; the solver's own dt and output interval are kept
as ``solver_dt`` and ``output_every`` (``vtx_save_every`` before VTKHDF) when the run record has them. A
series that starts later, such as a window t in [0.9, 1], gets padding entries in the XDMF files from t = dt
on, pointing to ``<field>_padding.h5``, which reads as NaN and takes no space; ParaView shows NaN before t0.
vasp-create-hdf5 starts at index int(st / dt) - 1, which with ``-st t0`` can round down to the padding
step before t0 (0.3 / 0.1 = 2.9999999999999996): hence ``-st t0 + dt/2``. Without ``-st`` it starts at
the padding and writes NaN.
"""

import argparse
import ast
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

# Parameters of aneurismFSI.solve (its defaults) that VaSP's post-processing reads. rho_f and mu_f are taken
# from the run record instead when it has them (BCS=vasp runs have rho_f = 1000, see parse_run_info).
FLUID_ID = 1
SOLID_ID = 2
RHO_F = 1025.0
MU_F = 3.5e-3
RHO_S = 1.0e3
E_S = 1.0e6
NU_S = 0.45
# The aneurysm sphere of the ICA meshes, (x, y, z, r), VaSP's fsi_region: SPHERE_CENTER and SPHERE_RADIUS of
# boundary_tags.py, for tagged meshes without a _tags.json
FSI_REGION = [0.024, 0.02, 0.03, 0.008]

# The 6 edges of a tetrahedron, as pairs of local vertices
TET_EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

FIELDS = {"u": "displacement", "v": "velocity", "p": "pressure"}


# --- Mesh and point sets ---------------------------------------------------------------------------------


@dataclass
class LegacyMesh:
    """The tetrahedra of a legacy (dolfin) mesh.h5 and the P2 nodes of it."""

    coordinates: np.ndarray  # (n_vertices, 3)
    cells: np.ndarray  # (n_cells, 4)
    domains: np.ndarray  # (n_cells,), the cell markers
    edges: np.ndarray  # (n_edges, 2), sorted vertex pairs
    cell_edges: np.ndarray  # (n_cells, 6), index into edges of TET_EDGES of each cell

    @property
    def p2_points(self):
        """Vertices, then edge midpoints: the vertices of the plaza-refined mesh."""
        x = self.coordinates
        return np.vstack([x, (x[self.edges[:, 0]] + x[self.edges[:, 1]]) / 2])

    def refined_cells(self):
        """The 8 tetrahedra of each cell after splitting at its edge midpoints, numbered as p2_points."""
        n = len(self.coordinates)
        v = self.cells
        m = {pair: n + self.cell_edges[:, i] for i, pair in enumerate(TET_EDGES)}
        corners = [
            (v[:, 0], m[0, 1], m[0, 2], m[0, 3]),
            (m[0, 1], v[:, 1], m[1, 2], m[1, 3]),
            (m[0, 2], m[1, 2], v[:, 2], m[2, 3]),
            (m[0, 3], m[1, 3], m[2, 3], v[:, 3]),
        ]
        # The octahedron in the middle, split along its diagonal from m01 to m23
        inner = [
            (m[0, 1], m[2, 3], m[0, 2], m[0, 3]),
            (m[0, 1], m[2, 3], m[0, 3], m[1, 3]),
            (m[0, 1], m[2, 3], m[1, 3], m[1, 2]),
            (m[0, 1], m[2, 3], m[1, 2], m[0, 2]),
        ]
        return np.concatenate([np.stack(c, axis=1) for c in corners + inner])

    def vertices_of(self, domain_id):
        """Sorted indices of the vertices of the cells marked ``domain_id``."""
        return np.unique(self.cells[self.domains == domain_id])


def read_legacy_mesh(path):
    """Read the tetrahedra and cell markers of a legacy mesh.h5 (as written by dolfin's HDF5File)."""
    with h5py.File(path, "r") as f:
        coordinates = f["mesh/coordinates"][:]
        cells = f["mesh/topology"][:].astype(np.int64)
        domains = f["domains/values"][:]
        if not np.array_equal(f["domains/topology"][:], cells):
            raise ValueError(f"{path}: /domains/topology is not /mesh/topology")
    local = np.concatenate([cells[:, list(pair)] for pair in TET_EDGES])
    local.sort(axis=1)
    edges, inverse = np.unique(local, axis=0, return_inverse=True)
    cell_edges = inverse.reshape(len(TET_EDGES), len(cells)).T
    return LegacyMesh(coordinates, cells, domains, edges, cell_edges)


def match_points(points, targets, priority=None, rtol=1e-9):
    """Index array ``src`` with ``points[src[j]]`` at ``targets[j]``, or -1 for targets with no point.

    Each point must lie within ``rtol`` times the size of the target set of a target. Where several points
    lie on one target (the ghosts of the ranks), the one with the smallest ``priority`` is taken.
    """
    tol = rtol * np.ptp(targets, axis=0).max()
    distance, nearest = cKDTree(targets).query(points, distance_upper_bound=10 * tol)
    if np.any(distance > tol):
        bad = np.flatnonzero(distance > tol)
        raise ValueError(
            f"{len(bad)} of {len(points)} points are not on a point of the mesh, e.g. {points[bad[0]]} "
            f"(tolerance {tol:.3g}); is it the mesh the run was made from?"
        )
    order = np.lexsort((np.zeros(len(points)) if priority is None else priority, nearest))
    first = np.ones(len(order), dtype=bool)
    first[1:] = nearest[order[1:]] != nearest[order[:-1]]
    src = np.full(len(targets), -1, dtype=np.int64)
    src[nearest[order[first]]] = order[first]
    return src


# --- Run output: VTKHDF and VTX ----------------------------------------------------------------------------

VTKHDF_SUFFIX = ".vtkhdf"
VTKHDF_GRID = "VTKHDF/mesh"


def series_steps(path, fields, want=lambda t: True):
    """Yield (t, mesh, values) for each step of an output file, by its suffix: VTKHDF or VTX."""
    if Path(path).suffix == VTKHDF_SUFFIX:
        return vtkhdf_steps(path, fields, want)
    return vtx_steps(path, fields, want)


def series_times(path):
    """The times of the steps of an output file, VTKHDF or VTX."""
    if Path(path).suffix == VTKHDF_SUFFIX:
        return vtkhdf_times(path)
    return vtx_times(path)


def vtkhdf_times(path):
    """The times of the steps of a VTKHDF file of xfsi_solver.tools.vtkhdf."""
    with h5py.File(path, "r") as f:
        return [float(t) for t in f[f"{VTKHDF_GRID}/Steps/Values"][:]]


def vtkhdf_steps(path, fields, want=lambda t: True):
    """Yield (t, mesh, values) for each step of a VTKHDF file of xfsi_solver.tools.vtkhdf, as vtx_steps does:
    ``mesh`` is (points, None) at the first step and where the points change (they do not, the mesh being
    fixed), else None. Each node is stored once, so there are no ghosts."""
    with h5py.File(path, "r") as f:
        grid = f[VTKHDF_GRID]
        steps = grid["Steps"]
        times = steps["Values"][:]
        point_offsets = steps["PointOffsets"][:]
        num_points = grid["NumberOfPoints"][:]
        for i, t in enumerate(times):
            t = float(t)
            mesh = None
            if i == 0 or point_offsets[i] != point_offsets[i - 1]:
                mesh = (grid["Points"][point_offsets[i] : point_offsets[i] + num_points[i]], None)
            if not want(t):
                yield t, mesh, None
                continue
            values = {}
            for name in fields:
                if name not in grid["PointData"]:
                    raise KeyError(f"{path} has no point data {name}, only {sorted(grid['PointData'])}")
                start = steps["PointDataOffsets"][name][i]
                values[name] = grid["PointData"][name][start : start + num_points[i]].reshape(num_points[i], -1)
            yield t, mesh, values


def vtx_steps(path, fields, want=lambda t: True):
    """Yield (t, mesh, values) for each step of a VTX file: ``values`` maps each of ``fields`` to an array
    of all blocks, or is None where ``want(t)`` is false, and ``mesh`` is (geometry, ghost) of all blocks
    when the step holds the mesh, else None."""
    import adios2

    from trim_vtx import read_variable

    adios = adios2.Adios()
    io = adios.declare_io("vasp_export")
    reader = io.open(str(path), adios2.bindings.Mode.Read)
    try:
        while reader.begin_step() == adios2.bindings.StepStatus.OK:
            names = io.available_variables()
            mesh = None
            if "geometry" in names:
                _, blocks = read_variable(reader, io, "geometry")
                geometry = np.concatenate(blocks)
                ghost = None
                if "vtkGhostType" in names:
                    ghost = np.concatenate([b.ravel() for b in read_variable(reader, io, "vtkGhostType")[1]])
                mesh = (geometry, ghost)
            _, (t,) = read_variable(reader, io, "step")
            t = float(t[0])
            if not want(t):
                reader.end_step()
                yield t, mesh, None
                continue
            values = {}
            for name in fields:
                if name not in names:
                    raise KeyError(f"{path} has no variable {name}, only {sorted(names)}")
                blocks = read_variable(reader, io, name)[1]
                values[name] = np.concatenate([b.reshape(len(b), -1) for b in blocks])
            reader.end_step()
            yield t, mesh, values
    finally:
        reader.close()


def vtx_times(path):
    """The times of the steps of a VTX file, read without the fields."""
    import adios2

    from trim_vtx import read_variable

    adios = adios2.Adios()
    io = adios.declare_io("vasp_export_times")
    reader = io.open(str(path), adios2.bindings.Mode.Read)
    times = []
    try:
        while reader.begin_step() == adios2.bindings.StepStatus.OK:
            times.append(float(read_variable(reader, io, "step")[1][0][0]))
            reader.end_step()
    finally:
        reader.close()
    return times


RESTART_SUFFIX = r"_from_t[0-9.eE+-]+"


def restart_files(path, suffixes=None):
    """The original output and existing restart segments of the requested format(s)."""
    path = Path(path)
    extensions = "|".join(map(re.escape, suffixes or (path.suffix,)))
    pattern = re.compile(rf"{re.escape(path.stem)}(?:{RESTART_SUFFIX})?(?:{extensions})")
    if not path.parent.is_dir():
        return []
    # When identical times appear in both formats, prefer the format recorded by the latest job.
    return sorted(
        (p for p in path.parent.iterdir() if pattern.fullmatch(p.name)),
        key=lambda p: (p.suffix == path.suffix, p.name),
    )


def pressure_file(path):
    """Find the companion of a VTX segment, with the restart suffix after ``_p``."""
    if path.suffix == VTKHDF_SUFFIX:
        return path
    restart = re.search(rf"{RESTART_SUFFIX}$", path.stem)
    stem, suffix = (path.stem[: restart.start()], restart[0]) if restart else (path.stem, "")
    return path.with_name(f"{stem}_p{suffix}.bp")


def join_series(files, t_min=-np.inf, t_max=np.inf, stride=1, tol=1e-9):
    """The steps to write from the output ``files`` of one run and its restarts, as a list of (file, times).

    The files are ordered by their first time, and each is used up to the first time of the next, so a
    restart replaces the steps that the run before it wrote after the checkpoint it restarted from. Of
    the steps in [t_min, t_max], every ``stride``-th is kept.
    """
    series = sorted(((series_times(f), Path(f)) for f in files), key=lambda s: s[0][0] if s[0] else np.inf)
    series = [(times, f) for times, f in series if times]
    selected = []
    for i, (times, f) in enumerate(series):
        t_next = series[i + 1][0][0] if i + 1 < len(series) else np.inf
        selected += [(f, t) for t in times if t < t_next - tol and t_min - tol <= t <= t_max + tol]
    selected = selected[::stride]
    plan = []
    for f, t in selected:
        if not plan or plan[-1][0] != f:
            plan.append((f, []))
        plan[-1][1].append(t)
    return plan


# --- VaSP output -------------------------------------------------------------------------------------------


XDMF_HEAD = """<?xml version="1.0"?>
<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>
<Xdmf Version="3.0" xmlns:xi="http://www.w3.org/2001/XInclude">
  <Domain>
    <Grid Name="TimeSeries_{name}" GridType="Collection" CollectionType="Temporal">
"""
XDMF_FIRST_GRID = """      <Grid Name="mesh_{i}" GridType="Uniform">
        <Topology NumberOfElements="{n_cells}" TopologyType="Tetrahedron" NodesPerElement="4">
          <DataItem Dimensions="{n_cells} 4" NumberType="UInt" Format="HDF">{h5}:/Mesh/0/mesh/topology</DataItem>
        </Topology>
        <Geometry GeometryType="XYZ">
          <DataItem Dimensions="{n_points} 3" Format="HDF">{h5}:/Mesh/0/mesh/geometry</DataItem>
        </Geometry>
"""
XDMF_NEXT_GRID = """      <Grid Name="mesh_{i}" GridType="Uniform">
        <xi:include xpointer="xpointer(//Grid[@Name=&quot;TimeSeries_{name}&quot;]/Grid[1]/*[self::Topology or self::Geometry])" />
"""  # noqa: E501
XDMF_STEP = """        <Time Value="{t}" />
        <Attribute Name="{name}" AttributeType="{kind}" Center="Node">
          <DataItem Dimensions="{n_points} {n_comp}" Format="HDF">{h5}:/VisualisationVector/{index}</DataItem>
        </Attribute>
      </Grid>
"""
XDMF_TAIL = """    </Grid>
  </Domain>
</Xdmf>
"""


def write_xdmf(path, name, entries, n_points, n_cells, n_comp):
    """Write the XDMF of a time series in legacy dolfin's form, ``XDMFFile.write(f, t)`` with
    rewrite_function_mesh off: the mesh in the first grid, and each step on lines that VaSP's
    postprocessing_common.output_file_lists parses. ``entries`` is a list of (t, h5 file name, index)."""
    kind = "Scalar" if n_comp == 1 else "Vector"
    text = XDMF_HEAD.format(name=name)
    for i, (t, h5, index) in enumerate(entries):
        grid = XDMF_FIRST_GRID if i == 0 else XDMF_NEXT_GRID
        # The mesh is in the main h5 file, never in the padding file
        text += grid.format(i=i, name=name, n_cells=n_cells, n_points=n_points, h5=f"{name}.h5")
        text += XDMF_STEP.format(t=repr(t), name=name, kind=kind, n_points=n_points, n_comp=n_comp, h5=h5, index=index)
    text += XDMF_TAIL
    Path(path).write_text(text)


class SeriesWriter:
    """``<folder>/<name>.h5`` in legacy dolfin's layout, a step at a time, and its XDMF at the end."""

    def __init__(self, folder, name, points, cells, n_comp):
        self.folder, self.name, self.n_comp = Path(folder), name, n_comp
        self.n_points, self.n_cells = len(points), len(cells)
        self.h5 = h5py.File(self.folder / f"{name}.h5", "w")
        self.h5.create_dataset("Mesh/0/mesh/geometry", data=points)
        self.h5.create_dataset("Mesh/0/mesh/topology", data=cells.astype(np.uint64))
        self.entries = []
        self.count = 0

    def pad(self, times):
        """Steps at ``times`` that read as NaN, from a padding file with an unallocated dataset."""
        if not times:
            return
        name = f"{self.name}_padding.h5"
        with h5py.File(self.folder / name, "w") as f:
            f.create_dataset(
                "VisualisationVector/0", shape=(self.n_points, self.n_comp), dtype="f8", chunks=True, fillvalue=np.nan
            )
        self.entries += [(t, name, 0) for t in times]

    def write(self, t, values):
        self.h5.create_dataset(f"VisualisationVector/{self.count}", data=values.reshape(self.n_points, self.n_comp))
        self.entries.append((t, f"{self.name}.h5", self.count))
        self.count += 1

    def close(self):
        self.h5.close()
        write_xdmf(self.folder / f"{self.name}.xdmf", self.name, self.entries, self.n_points, self.n_cells, self.n_comp)


def convert_series(plan, fields, writers, targets, fill=None, check_coverage=None, num_written=None):
    """Write the steps of ``plan`` (from join_series) of each ``fields`` name with ``writers[name]``.

    The points of the output files (VTKHDF or VTX) are matched to ``targets`` once per file, from its first
    step, which holds the mesh.
    Targets with no point get ``fill``; ``check_coverage(src)`` may check which targets have one. With
    ``num_written``, only the values at the first ``num_written`` targets are written.
    """
    times = []
    for path, wanted in plan:
        src = None
        wanted = list(wanted)

        def want(t, wanted=wanted):
            return abs(t - wanted[0]) <= 1e-9

        for t, mesh, values in series_steps(path, fields, want):
            if mesh is not None:
                geometry, ghost = mesh
                src = match_points(geometry, targets, priority=ghost)
                if check_coverage is not None:
                    check_coverage(src)
                src = src[:num_written]
                missing = src < 0
                src = np.where(missing, 0, src)
            if values is None:
                if t > wanted[0] + 1e-9:
                    raise RuntimeError(f"{path}: step at t = {wanted[0]} not found")
                continue
            if src is None:
                raise RuntimeError(f"{path}: no mesh before t = {t}")
            for name in fields:
                out = values[name][src]
                out[missing] = fill if fill is not None else np.nan
                writers[name].write(t, out)
            times.append(t)
            wanted.pop(0)
            if not wanted:
                break
    return times


def padding_times(t_first, interval, tol=1e-6):
    """The times interval, 2 interval, ... before ``t_first``, where VaSP expects the series to start."""
    n = t_first / interval
    if abs(n - round(n)) > tol:
        raise ValueError(
            f"The first time, {t_first}, is not a multiple of the time between steps, {interval}, so VaSP cannot "
            "index the series; choose another --t-min, or no padding (--no-pad)"
        )
    return [round(k * interval, 12) for k in range(1, int(round(n)))]


def parse_run_info(path):
    """Arguments of the last solve() call recorded in a run_info.txt of jobs/fsi/aneurismFSI.sh. A number may be
    written as a quotient, as the job script writes ``nu_f=3.5e-3 / 1000.0``."""
    text = Path(path).read_text()
    found = {}
    keys = ["mesh_path", "output_path", "output_path_p", "T", "dt_val", "vtx_save_every", "output_every"]
    keys += ["p_in_max", "U_in", "rho_f", "nu_f", "solid_material", "mooney_rivlin_3", "robin_k_s", "robin_c_s"]
    for key in keys:
        values = re.findall(rf"^\s*{key}=(.+?),?$", text, flags=re.MULTILINE)
        if values:
            value = values[-1].strip().strip('"')
            try:
                if key in ("mesh_path", "output_path", "output_path_p", "solid_material"):
                    found[key] = value
                elif key == "mooney_rivlin_3":
                    found[key] = ast.literal_eval(value)
                elif (quotient := re.fullmatch(r"(\S+)\s*/\s*(\S+)", value)) is not None:
                    found[key] = float(quotient[1]) / float(quotient[2])
                else:
                    found[key] = float(value)
            except ValueError:
                found[key] = value
    return found


def read_fsi_region(tagged_mesh):
    """VaSP's fsi_region, [x, y, z, r], from the ``<tagged>_tags.json`` that make_tagged_mesh.py writes next to
    the tagged mesh (as boundary_tags.read_tag_info, which needs dolfinx), or None if there is none."""
    path = Path(tagged_mesh).expanduser()
    path = path.with_name(path.stem + "_tags.json")
    if not path.exists():
        return None
    info = json.loads(path.read_text())
    return [float(c) for c in info["fsi_center"]] + [float(info["fsi_radius"])]


def has_rigid_ends(tagged_mesh):
    """Whether the ``<tagged>_tags.json`` of ``tagged_mesh`` has the wall rigid only near the openings
    (retag_rigid_ends.py), in which case the FSI sphere marks the aneurysm only, not the elastic wall."""
    path = Path(tagged_mesh).expanduser()
    path = path.with_name(path.stem + "_tags.json")
    return path.exists() and json.loads(path.read_text()).get("rigid_region") is not None


def find_fsi_region(tagged_mesh, run_info):
    """fsi_region from the tags of ``tagged_mesh``, else of the run record's mesh_path, else the ICA sphere."""
    candidates = [tagged_mesh] if tagged_mesh is not None else []
    if "mesh_path" in run_info:
        candidates.append(run_info["mesh_path"])
    for mesh in candidates:
        region = read_fsi_region(mesh)
        if region is not None:
            print(f"fsi_region {region} from the tags of {mesh}")
            return region
    tried = ", ".join(str(m) for m in candidates) or "no tagged mesh (give one with --tagged-mesh)"
    print(f"No _tags.json next to {tried}: fsi_region is the sphere of the ICA meshes, {FSI_REGION}")
    return list(FSI_REGION)


def default_variables(interval, t_end, run_info, fsi_region, save_deg=2):
    """Checkpoint/default_variables.json: the keys VaSP v1.1's post-processing reads, in turtleFSI's form."""
    mu_s = E_S / (2 * (1 + NU_S))
    lambda_s = 2 * mu_s * NU_S / (1 - 2 * NU_S)
    rho_f = run_info["rho_f"] if isinstance(run_info.get("rho_f"), float) else RHO_F
    mu_f = rho_f * run_info["nu_f"] if isinstance(run_info.get("nu_f"), float) else MU_F
    variables = {
        # Time between the written steps, see the docstring; with save_step = 1
        "dt": interval,
        "save_step": 1,
        "T": t_end,
        "save_deg": save_deg,
        "dx_f_id": FLUID_ID,
        "dx_s_id": SOLID_ID,
        "fsi_region": list(fsi_region),
        "rho_f": rho_f,
        "mu_f": mu_f,
        "rho_s": RHO_S,
        "mu_s": mu_s,
        "lambda_s": lambda_s,
        "nu_s": NU_S,
        "fluid_properties": [{"dx_f_id": FLUID_ID, "rho_f": rho_f, "mu_f": mu_f}],
        "solid_properties": [
            {
                "dx_s_id": SOLID_ID,
                "material_model": "StVenantKirchoff",
                "rho_s": RHO_S,
                "mu_s": mu_s,
                "lambda_s": lambda_s,
            }
        ],
        # Not read by VaSP: where this came from
        "converted_by": "aneurism-fsi vasp_export.py",
        "pressure_on_solid": "0 (our pressure lives on the fluid only)",
    }
    if run_info.get("solid_material") == "mooney_rivlin_3" and isinstance(run_info.get("mooney_rivlin_3"), dict):
        # turtleFSI's MooneyRivlin, whose energy is that of the run, with the bulk modulus of mu_s and lambda_s
        # unless the run gave D1
        coefficients = run_info["mooney_rivlin_3"]
        variables["solid_properties"][0].update(
            {"material_model": "MooneyRivlin", **{c: coefficients[c] for c in ("C01", "C10", "C11")}}
        )
        if "D1" in coefficients:
            variables["solid_properties"][0]["D1"] = coefficients["D1"]
    if isinstance(run_info.get("robin_k_s"), float) and (run_info["robin_k_s"] or run_info.get("robin_c_s")):
        variables.update({"robin_bc": True, "k_s": [run_info["robin_k_s"]], "c_s": [run_info.get("robin_c_s", 0.0)]})
    if "dt_val" in run_info:
        variables["solver_dt"] = run_info["dt_val"]
    every = output_every(run_info)
    if every is not None:
        variables["output_every"] = every
    return variables


def output_every(run_info):
    """The output interval of the run record, in steps: output_every, or vtx_save_every before VTKHDF."""
    for key in ("output_every", "vtx_save_every"):
        if isinstance(run_info.get(key), float):
            return int(run_info[key])
    return None


def find_output_files(source):
    """The visualization segments of a run directory or output path and its run record."""
    source = Path(source).expanduser()
    if source.suffix in (".bp", VTKHDF_SUFFIX):
        uv = source
        files = restart_files(uv)
        record = source.parent.parent / "run_info.txt"
        run_info = parse_run_info(record) if record.exists() else {}
    else:
        directory = source / "pv"
        record = source / "run_info.txt"
        run_info = parse_run_info(record) if record.exists() else {}
        uv = directory / Path(run_info["output_path"]).name if "output_path" in run_info else None
        files = restart_files(uv, (".bp", VTKHDF_SUFFIX)) if uv is not None else []
        if not files:
            candidates = [
                path
                for path in sorted([*directory.glob("*.bp"), *directory.glob(f"*{VTKHDF_SUFFIX}")])
                if not re.search(rf"(_p|_cell_tags|{RESTART_SUFFIX})\.(bp|vtkhdf)$", path.name)
            ]
            if len(candidates) != 1:
                raise FileNotFoundError(f"Expected one (u, v) output file in {directory}, found {candidates}")
            uv = candidates[0]
            files = restart_files(uv, (".bp", VTKHDF_SUFFIX))
    if not files:
        raise FileNotFoundError(f"No visualization files for {uv}")
    return uv, files, run_info


def export(
    source,
    mesh_path,
    out,
    p=None,
    t_min=-np.inf,
    t_max=np.inf,
    stride=1,
    pad=True,
    fsi_region=None,
    tagged_mesh=None,
    save_deg=2,
):
    """Convert a run (see the module docstring) and return the times written. With ``save_deg=2``, v and u
    are written on the P2 nodes (the vertices of the refined mesh), with ``save_deg=1`` on the vertices of
    the legacy mesh."""
    if save_deg not in (1, 2):
        raise ValueError(f"save_deg must be 1 or 2, not {save_deg}")
    uv_path, uv_files, run_info = find_output_files(source)
    if fsi_region is None:
        fsi_region = find_fsi_region(tagged_mesh, run_info)
    out = Path(out).expanduser()
    mesh = read_legacy_mesh(mesh_path)

    uv_plan = join_series(uv_files, t_min, t_max, stride)
    times = [t for _, ts in uv_plan for t in ts]
    if len(times) < 2:
        raise ValueError(f"{len(times)} steps of {uv_path} in [{t_min}, {t_max}]; VaSP needs at least two")
    steps = np.diff(times)
    interval = float(f"{np.median(steps):.10g}")  # 1e-3, not 1.0000000000000009e-3, for VaSP's int(t / dt)
    if pad and times[0] < 0.5 * interval:
        # turtleFSI writes no step at t = 0, and VaSP takes the first step to be at t = interval
        print(f"Leaving out the step at t = {times[0]:g}")
        uv_plan = join_series(uv_files, max(t_min, 0.5 * interval), t_max, stride)
        times = [t for _, ts in uv_plan for t in ts]
    if np.any(np.abs(steps - interval) > 1e-6 * interval):
        print(f"Warning: uneven time steps between {steps.min()} and {steps.max()}")
    if "dt_val" in run_info and output_every(run_info) is not None:
        expected = run_info["dt_val"] * output_every(run_info) * stride
        if abs(expected - interval) > 1e-6 * interval:
            print(f"Warning: steps {interval} apart, but dt_val * output_every * stride = {expected}")
    padding = padding_times(times[0], interval) if pad else []

    (out / "Mesh").mkdir(parents=True, exist_ok=True)
    (out / "Visualization").mkdir(exist_ok=True)
    (out / "Checkpoint").mkdir(exist_ok=True)
    shutil.copyfile(mesh_path, out / "Mesh" / "mesh.h5")

    # The points of the output are matched to all P2 nodes; with save_deg = 1, only those at the vertices are written,
    # which come first
    p2_points = mesh.p2_points
    if save_deg == 2:
        points, cells, num_written = p2_points, mesh.refined_cells(), None
    else:
        points, cells, num_written = mesh.coordinates, mesh.cells, len(mesh.coordinates)
    writers = {name: SeriesWriter(out / "Visualization", FIELDS[name], points, cells, 3) for name in ("u", "v")}

    def all_p2_points(src):
        if np.any(src < 0):
            raise ValueError(f"{np.count_nonzero(src < 0)} P2 nodes of the mesh have no point in {uv_path}")

    for w in writers.values():
        w.pad(padding)
    written = convert_series(
        uv_plan, ["u", "v"], writers, p2_points, check_coverage=all_p2_points, num_written=num_written
    )
    for w in writers.values():
        w.close()

    if p is None or str(p).lower() != "none":
        if p is None:
            p_plan = [(pressure_file(file), steps) for file, steps in uv_plan]
        else:
            p_path = Path(p).expanduser()
            p_plan = join_series(restart_files(p_path), times[0], times[-1])
            p_plan = [(f, [t for t in ts if np.min(np.abs(np.array(times) - t)) < 1e-9]) for f, ts in p_plan]

        fluid_vertices = mesh.vertices_of(FLUID_ID)
        writer = SeriesWriter(out / "Visualization", "pressure", mesh.coordinates, mesh.cells, 1)
        writer.pad(padding)
        p_written = []
        for p_path, steps in p_plan:
            if not steps:
                continue
            if not p_path.exists():
                raise FileNotFoundError(f"No pressure file {p_path}; give it with --p, or --p none")
            vtkhdf = p_path.suffix == VTKHDF_SUFFIX
            # VTKHDF stores p at every P2 node, with zeros outside the fluid. VTX stores only fluid vertices.
            p_targets = p2_points if vtkhdf else mesh.coordinates
            p_num_written = len(mesh.coordinates) if vtkhdf else None

            def p_coverage(src, vtkhdf=vtkhdf, p_path=p_path):
                if vtkhdf and np.any(src < 0):
                    raise ValueError(f"{np.count_nonzero(src < 0)} P2 nodes of the mesh have no point in {p_path}")
                if not vtkhdf and not np.array_equal(np.flatnonzero(src >= 0), fluid_vertices):
                    raise ValueError(f"The points of {p_path} are not the vertices of the fluid cells")

            p_written.extend(
                convert_series([(p_path, steps)], ["p"], {"p": writer}, p_targets, 0.0, p_coverage, p_num_written)
            )
        writer.close()
        if len(p_written) != len(written) or not np.allclose(p_written, written, rtol=0, atol=1e-9):
            raise ValueError(f"The pressure output does not have the times of {uv_path}")

    variables = default_variables(interval, written[-1], run_info, fsi_region, save_deg)
    (out / "Checkpoint" / "default_variables.json").write_text(json.dumps(variables, indent=2) + "\n")
    print(
        f"Wrote {len(written)} steps, t = {written[0]:g} to {written[-1]:g} every {interval:g}"
        + (f", after {len(padding)} padding steps from t = {padding[0]:g}," if padding else ",")
        + f" of {len(points)} points (save_deg = {save_deg}) to {out}"
    )
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="run directory of jobs/fsi/aneurismFSI.sh, or its .vtkhdf or (u, v) .bp file")
    parser.add_argument("mesh", help="legacy mesh.h5 the run's mesh was made from")
    parser.add_argument("out", help="VaSP run folder to write")
    parser.add_argument(
        "--p", help="pressure file (default: the .vtkhdf file itself, or <stem>_p.bp next to a .bp file), or none"
    )
    parser.add_argument("--t-min", type=float, default=-np.inf)
    parser.add_argument("--t-max", type=float, default=np.inf)
    parser.add_argument("--stride", type=int, default=1, help="write every stride-th step")
    parser.add_argument("--no-pad", action="store_true", help="no padding steps before a late first step")
    parser.add_argument(
        "--fsi-region", type=float, nargs=4, default=None, metavar=("X", "Y", "Z", "R"),
        help="aneurysm sphere for VaSP's fsi_region (default: from the tags of the tagged mesh)",
    )  # fmt: skip
    parser.add_argument(
        "--tagged-mesh", help="tagged XDMF mesh of the run, whose _tags.json gives fsi_region "
        "(default: mesh_path of the run record)",
    )  # fmt: skip
    parser.add_argument(
        "--save-deg", type=int, choices=(1, 2), default=2,
        help="2: v and u on the P2 nodes (default); 1: on the vertices of the mesh, for vasp-predeform-mesh",
    )  # fmt: skip
    args = parser.parse_args()
    export(
        args.source,
        args.mesh,
        args.out,
        args.p,
        args.t_min,
        args.t_max,
        args.stride,
        not args.no_pad,
        args.fsi_region,
        args.tagged_mesh,
        args.save_deg,
    )
