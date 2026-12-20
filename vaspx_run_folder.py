"""Make a run folder for VaSP's FEniCSx post-processing (the ``vaspx-*`` tools) from the VTKHDF output of an
aneurismFSI.py run, without copying the output.

The ``vaspx-*`` tools of VaSP's ``fenicsx-refactor`` read ``<run>/fsi.vtkhdf`` and ``<run>/parameters.json`` (VaSP's
``docs/fenicsx.md``, "The run folder"): io4dolfinx VTKHDF with the point data ``displacement``, ``velocity`` and
``pressure`` and the mesh tags ``domains`` and ``boundaries``. Our output holds ``u``, ``v`` and ``p`` and the cell
data ``cell_tags``, and no facet tags. For each output file this script writes a small VTKHDF file whose large
datasets (points, cells, point and cell data) are HDF5 external links into the output file, under VaSP's names, so
the output is read in place and never changed:

    <out>/fsi.vtkhdf                    the first output file, with the tags
    <out>/fsi_from_t<t>.vtkhdf          each restart segment
    <out>/parameters.json               rho_f, mu_f, the tags and the wall material
    <out>/inputs.txt                    the files above in time order, for the tools' --input

The tags go into ``fsi.vtkhdf`` only, the file the tools read the mesh and tags from:
- ``domains`` is ``cell_tags``, linked;
- ``boundaries`` are the facet tags of the run's tagged mesh (XDMF, as make_tagged_mesh.py writes it). Each tagged
  triangle is found among the output's P2 nodes by the coordinates of its vertices and edge midpoints, so the mesh
  must be the one the run started from (its reference configuration), which ``mesh_path`` of the run record names.

The wrapper files hold the absolute paths of the output files: moving the output breaks them, and moving the run
folder does not. Usage, with h5py, numpy and scipy (VaSP's legacy ``vasp`` environment on eX3 has them):

    python vaspx_run_folder.py <run_dir> <out>
    python vaspx_run_folder.py <run_dir> <out> --tagged-mesh new_meshes/<mesh>.xdmf
    mpirun -n 16 vaspx-compute-hemo --folder <out> --input $(cat <out>/inputs.txt) -st 0.951 -et 1.902
    vaspx-create-spectrograms-chromagrams --folder <out> --input $(cat <out>/inputs.txt) -q v --fsi-region x y z r

Always pass ``--input``: without it the tools read ``<out>/fsi.vtkhdf`` alone, which is only the first output file
of a restarted run. The tools don't take the sampling sphere from ``parameters.json``: give its ``fsi_region``
(x y z r) as ``--fsi-region``.

``<run_dir>`` is a run directory of jobs/fsi/aneurismFSI.sh (``pv/``, ``run_info.txt``, ``vasp_logs/``). The fluid
and wall parameters come from the parameter dict at the top of the run's VaSP log, which aneurismFSI.solve writes
with the values it used (``vasp_log.format_parameters``), else from the run record and the defaults of solve.
"""

import argparse
import ast
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from vasp_export import find_output_files, read_fsi_region

# The tags of boundary_tags.py (CellTag, FacetTag, OUTLET_TAG_OFFSET), which imports dolfinx; tests check they agree
FLUID, SOLID = 1, 2
INLET, OUTLET_1, OUTLET_2, FSI, NO_SLIP, RIGID, OUTER_FREE = 1, 2, 3, 4, 5, 6, 7
OUTLET_TAG_OFFSET = 100
# Our point data and VaSP's names for them
FIELD_NAMES = {"u": "displacement", "v": "velocity", "p": "pressure"}
CELL_TAGS = "cell_tags"
DOMAINS, BOUNDARIES = "domains", "boundaries"
# Datasets of an unstructured grid that are linked, not copied: those that grow with the mesh or the steps
LINKED = ("Points", "Offsets", "Connectivity", "Types")
MESH = "VTKHDF/mesh"
# VTK's Lagrange triangle of degree 2: vertices 0, 1, 2, then the edges (0, 1), (1, 2), (2, 0)
VTK_LAGRANGE_TRIANGLE = 69
TRIANGLE_EDGES = ((0, 1), (1, 2), (2, 0))
# aneurismFSI.solve's defaults, for runs without a VaSP log
RHO_S = 1.0e3
MU_S = 1.0e6 / (2.0 * (1.0 + 0.45))
NU_S = 0.45


# --- The tagged mesh ------------------------------------------------------------------------------------------


def _xdmf_data(xdmf, item):
    """The array of an XDMF ``DataItem`` that points into an HDF5 file (``file.h5:/path``)."""
    filename, path = item.text.strip().split(":", 1)
    with h5py.File(Path(xdmf).parent / filename, "r") as f:
        return f[path][:]


def read_facet_tags(xdmf):
    """(vertex coordinates, facet vertices, facet values) of a tagged mesh written by make_tagged_mesh.py."""
    xdmf = Path(xdmf).expanduser()
    grids = {g.get("Name"): g for g in ET.parse(xdmf).getroot().iter("Grid")}
    if "mesh" not in grids or "facet_tags" not in grids:
        raise ValueError(f"{xdmf} has no grids 'mesh' and 'facet_tags'")
    geometry = _xdmf_data(xdmf, grids["mesh"].find("Geometry/DataItem"))
    facets = _xdmf_data(xdmf, grids["facet_tags"].find("Topology/DataItem"))
    values = _xdmf_data(xdmf, grids["facet_tags"].find("Attribute/DataItem")).ravel()
    return geometry, facets.astype(np.int64), values.astype(np.int32)


def boundary_cells(points, geometry, facets, rtol=1e-9):
    """The P2 triangle of each facet as indices into ``points``, shape (facets, 6), in VTK's node order.

    ``facets`` are vertex indices into ``geometry``. The vertices and the edge midpoints are found among
    ``points`` by their coordinates; raises if one is not there within ``rtol`` times the size of the mesh."""
    corners = geometry[facets]
    mids = np.stack([(corners[:, a] + corners[:, b]) / 2 for a, b in TRIANGLE_EDGES], axis=1)
    nodes = np.concatenate([corners, mids], axis=1).reshape(-1, 3)
    distance, index = cKDTree(points).query(nodes)
    tol = rtol * np.linalg.norm(points.max(axis=0) - points.min(axis=0))
    if len(distance) and distance.max() > tol:
        raise ValueError(
            f"{np.count_nonzero(distance > tol)} facet nodes of the tagged mesh are not output points (largest "
            f"distance {distance.max():.3g}, tolerance {tol:.3g}): is it the mesh the run started from?"
        )
    return index.reshape(-1, 6).astype(np.int64)


# --- Wrapper files --------------------------------------------------------------------------------------------


def _copy_attrs(source, target):
    for key, value in source.attrs.items():
        target.attrs[key] = value


def _copy_steps(source, target_parent, renames):
    """Copy a Steps group, renaming its PointDataOffsets."""
    target_parent.copy(source, "Steps")
    offsets = target_parent["Steps"].get("PointDataOffsets")
    if offsets is not None:
        for old, new in renames.items():
            if old in offsets:
                offsets.move(old, new)


def _link_grid_from_mesh(group, src, num_steps):
    """Points, NumberOfPoints and the per-step offsets of a tag grid, shared with the mesh: io4dolfinx writes
    mesh tags as a grid on the mesh's points, whose steps are the mesh's."""
    group["Points"] = h5py.ExternalLink(src, f"/{MESH}/Points")
    group["NumberOfPoints"] = group.file[f"/{MESH}/NumberOfPoints"][:]
    steps = group.create_group("Steps")
    steps.attrs["NSteps"] = num_steps
    for key in ("NumberOfParts", "PartOffsets", "Values", "PointOffsets"):
        steps[key] = h5py.SoftLink(f"/{MESH}/Steps/{key}")
    for key in ("CellOffsets", "ConnectivityIdOffsets"):
        steps[key] = np.zeros(num_steps, dtype=np.int64)
    return steps


def _tag_group(root, name):
    group = root.create_group(f"mesh_{name}")
    group.attrs["Type"] = np.bytes_("UnstructuredGrid")
    group.attrs["Version"] = root["mesh"].attrs["Version"]
    root["Assembly/mesh"][name] = h5py.SoftLink(f"/VTKHDF/mesh_{name}")
    return group


def _write_domains(root, src, num_steps):
    """The cell tags as io4dolfinx's mesh tags ``domains``: the mesh's cells, with ``cell_tags``, all linked."""
    group = _tag_group(root, DOMAINS)
    for key in ("NumberOfCells", "NumberOfConnectivityIds"):
        group[key] = root[f"mesh/{key}"][:]
    for key in ("Offsets", "Connectivity", "Types"):
        group[key] = h5py.ExternalLink(src, f"/{MESH}/{key}")
    group.create_group("CellData")[DOMAINS] = h5py.ExternalLink(src, f"/{MESH}/CellData/{CELL_TAGS}")
    steps = _link_grid_from_mesh(group, src, num_steps)
    steps.create_group("CellDataOffsets")[DOMAINS] = np.zeros(num_steps, dtype=np.int64)


def _write_boundaries(root, src, num_steps, cells, values):
    """The facet tags as io4dolfinx's mesh tags ``boundaries``: P2 triangles on the mesh's points."""
    group = _tag_group(root, BOUNDARIES)
    group["NumberOfCells"] = np.full(num_steps, len(cells), dtype=np.int64)
    group["NumberOfConnectivityIds"] = np.full(num_steps, cells.size, dtype=np.int64)
    group["Offsets"] = np.arange(len(cells) + 1, dtype=np.int64) * cells.shape[1]
    group["Connectivity"] = cells.ravel()
    group["Types"] = np.full(len(cells), VTK_LAGRANGE_TRIANGLE, dtype=np.uint8)
    group.create_group("CellData")[BOUNDARIES] = values.astype(np.int32)
    steps = _link_grid_from_mesh(group, src, num_steps)
    steps.create_group("CellDataOffsets")[BOUNDARIES] = np.zeros(num_steps, dtype=np.int64)


def write_wrapper(src, dst, boundaries=None):
    """Write ``dst``, which reads as the output file ``src`` with VaSP's names. ``boundaries`` = (cells, values)
    adds the mesh tags ``domains`` and ``boundaries``."""
    src = str(Path(src).resolve())
    with h5py.File(src, "r") as s, h5py.File(dst, "w") as d:
        if s["VTKHDF"].attrs.get("Type") not in (b"MultiBlockDataSet", "MultiBlockDataSet") or MESH not in s:
            raise ValueError(f"{src} is not an io4dolfinx VTKHDF file with a grid 'mesh'")
        source_mesh = s[MESH]
        missing = [name for name in FIELD_NAMES if name not in source_mesh.get("PointData", {})]
        if missing:
            raise ValueError(f"{src} has no point data {', '.join(missing)}")
        _copy_attrs(s, d)
        root = d.create_group("VTKHDF")
        _copy_attrs(s["VTKHDF"], root)
        mesh = root.create_group("mesh")
        _copy_attrs(source_mesh, mesh)
        for key, item in source_mesh.items():
            if key in LINKED:
                mesh[key] = h5py.ExternalLink(src, f"/{MESH}/{key}")
            elif key in ("PointData", "CellData"):
                group = mesh.create_group(key)
                for name in item:
                    target = FIELD_NAMES.get(name, name) if key == "PointData" else name
                    group[target] = h5py.ExternalLink(src, f"/{MESH}/{key}/{name}")
            elif key == "Steps":
                _copy_steps(item, mesh, FIELD_NAMES)
            else:
                mesh.copy(item, key)
        if "Steps" in s["VTKHDF"]:
            _copy_steps(s["VTKHDF/Steps"], root, FIELD_NAMES)
        root.create_group("Assembly/mesh")["mesh"] = h5py.SoftLink(f"/{MESH}")
        # io4dolfinx's own metadata (Lagrange variant, value shapes), with the fields renamed
        if "io4dolfinx" in s:
            d.copy(s["io4dolfinx"], "io4dolfinx")
            point_data = d.get("io4dolfinx/mesh/PointData")
            for old, new in FIELD_NAMES.items():
                if point_data is not None and old in point_data:
                    point_data.move(old, new)
        if boundaries is not None:
            num_steps = int(mesh["Steps"].attrs["NSteps"])
            _write_domains(root, src, num_steps)
            _write_boundaries(root, src, num_steps, *boundaries)


def check_wrapper(src, dst):
    """Raise unless each field and the cell tags of ``dst`` read as those of ``src`` at the first and last step."""
    with h5py.File(src, "r") as s, h5py.File(dst, "r") as d:
        steps = s[f"{MESH}/Steps"]
        for old, new in FIELD_NAMES.items():
            for step in (0, int(steps.attrs["NSteps"]) - 1):
                start = steps["PointDataOffsets"][old][step]
                if d[f"{MESH}/Steps/PointDataOffsets/{new}"][step] != start:
                    raise RuntimeError(f"{dst}: the offset of {new} at step {step} differs from that of {old}")
                rows = slice(start, start + min(1000, s[f"{MESH}/NumberOfPoints"][step]))
                if not np.array_equal(s[f"{MESH}/PointData/{old}"][rows], d[f"{MESH}/PointData/{new}"][rows]):
                    raise RuntimeError(f"{dst}: {new} at step {step} differs from {old} of {src}")
        if f"VTKHDF/mesh_{DOMAINS}" in d:
            if not np.array_equal(
                s[f"{MESH}/CellData/{CELL_TAGS}"][:1000], d[f"VTKHDF/mesh_{DOMAINS}/CellData/{DOMAINS}"][:1000]
            ):
                raise RuntimeError(f"{dst}: domains differ from the cell tags of {src}")


# --- parameters.json ------------------------------------------------------------------------------------------


def read_log_parameters(path):
    """The parameter dict at the top of a VaSP log of aneurismFSI.solve (``vasp_log.format_parameters``)."""
    text = Path(path).read_text()
    found = re.search(r"^\{\n.*?^\}$", text, flags=re.MULTILINE | re.DOTALL)
    if found is None:
        raise ValueError(f"No parameter dict at the top of {path}")
    return ast.literal_eval(found[0])


def solid_material(parameters):
    """The entry of ``solid_materials`` for the wall, in VaSP's form (``postprocessing_fenicsx/materials.py``).

    The solver's three-term Mooney-Rivlin has the bulk modulus 2 / D1 where VaSP's has lambda_s + 2 mu_s / 3, so
    lambda_s is chosen to give the run's D1, and mu_s, which VaSP's MooneyRivlin uses only there, is kept."""
    rho_s = float(parameters.get("rho_s", RHO_S))
    mu_s = float(parameters.get("mu_s", MU_S))
    lambda_s = parameters.get("lambda_s")
    lambda_s = float(lambda_s) if lambda_s is not None else 2 * mu_s * NU_S / (1 - 2 * NU_S)
    entry = {"cell_tag": SOLID, "rho_s": rho_s}
    if parameters.get("solid_material") == "mooney_rivlin_3":
        coefficients = parameters["mooney_rivlin_3"]
        if "D1" in coefficients:
            lambda_s = 2.0 / coefficients["D1"] - 2.0 * mu_s / 3.0
        entry.update(
            model="MooneyRivlin",
            mu_s=mu_s,
            lambda_s=lambda_s,
            **{c: float(coefficients[c]) for c in ("C01", "C10", "C11")},
        )
    else:
        entry.update(model="StVenantKirchhoff", mu_s=mu_s, lambda_s=lambda_s)
    return entry


def facet_tag_names(present, outlet_tags=None):
    """VaSP's facet tag names for our tags in ``present``. The interface takes FSI and NO_SLIP, the whole lumen,
    rigid or not; the solid ends are RIGID, which on meshes with an FSI sphere also holds the rigid outer wall."""
    present = {int(t) for t in present}
    outlets = (
        sorted(outlet_tags)
        if outlet_tags
        else sorted(t for t in present if t in (OUTLET_1, OUTLET_2) or t >= OUTLET_TAG_OFFSET)
    )
    names = {
        "inlet": INLET,
        "outlets": [int(t) for t in outlets],
        "fsi": [int(t) for t in (FSI, NO_SLIP) if t in present],
        "solid_ends": RIGID,
        "outer_wall": OUTER_FREE,
    }
    return {k: v for k, v in names.items() if (v if isinstance(v, list) else v in present)}


def run_parameters(log_parameters, run_info, facet_values, tagged_mesh):
    """parameters.json: what VaSP reads (rho_f, mu_f, cell_tags, facet_tags, solid_materials), and, for our own
    drivers, the aneurysm sphere and probe points of the tagged mesh's _tags.json and the output times."""
    p = dict(log_parameters)
    if "rho_f" not in p and isinstance(run_info.get("rho_f"), float):
        p["rho_f"] = run_info["rho_f"]
    if "mu_f" not in p and isinstance(run_info.get("nu_f"), float):
        p["mu_f"] = p["rho_f"] * run_info["nu_f"]
    for key in ("solid_material", "mooney_rivlin_3"):
        if key not in p and key in run_info:
            p[key] = run_info[key]
    if "rho_f" not in p or "mu_f" not in p:
        raise ValueError("No rho_f and mu_f in the VaSP log or the run record")
    parameters = {
        "rho_f": float(p["rho_f"]),
        "mu_f": float(p["mu_f"]),
        "cell_tags": {"fluid": FLUID, "solid": SOLID},
        "facet_tags": facet_tag_names(np.unique(facet_values), p.get("outlet_tags")),
        "solid_materials": [solid_material(p)],
    }
    tags_json = Path(tagged_mesh).with_name(Path(tagged_mesh).stem + "_tags.json")
    if tags_json.exists():
        info = json.loads(tags_json.read_text())
        parameters["fsi_region"] = read_fsi_region(tagged_mesh)
        for key in ("dome_point", "probe_points"):
            if key in info:
                parameters[key] = info[key]
    parameters["made_by"] = "aneurism-fsi vaspx_run_folder.py"
    return parameters


# --- Main -----------------------------------------------------------------------------------------------------


def first_time(path):
    with h5py.File(path, "r") as f:
        return float(f[f"{MESH}/Steps/Values"][0])


def wrapper_name(source, first):
    """``fsi.vtkhdf`` for the first file, ``fsi<restart suffix>.vtkhdf`` for a restart segment."""
    if first:
        return "fsi.vtkhdf"
    restart = re.search(r"_from_t[0-9.eE+-]+$", Path(source).stem)
    return f"fsi{restart[0] if restart else '_' + Path(source).stem}.vtkhdf"


def make_run_folder(run_dir, out, tagged_mesh=None, vasp_log=None):
    run_dir, out = Path(run_dir).expanduser(), Path(out).expanduser()
    _, files, run_info = find_output_files(run_dir)
    files = sorted((f for f in files if f.suffix == ".vtkhdf"), key=first_time)
    if not files:
        raise FileNotFoundError(f"No VTKHDF output in {run_dir}")
    tagged_mesh = Path(tagged_mesh or run_info.get("mesh_path", "")).expanduser()
    if not tagged_mesh.is_file():
        raise FileNotFoundError(f"Tagged mesh {tagged_mesh} not found: give it with --tagged-mesh")
    logs = [Path(vasp_log)] if vasp_log else sorted((run_dir / "vasp_logs").glob("*.txt"))
    log_parameters = read_log_parameters(logs[0]) if logs else {}

    geometry, facets, values = read_facet_tags(tagged_mesh)
    with h5py.File(files[0], "r") as f:
        points = f[f"{MESH}/Points"][: f[f"{MESH}/NumberOfPoints"][0]]
    cells = boundary_cells(points, geometry, facets)

    out.mkdir(parents=True, exist_ok=True)
    wrappers = []
    for k, source in enumerate(files):
        target = out / wrapper_name(source, k == 0)
        write_wrapper(source, target, (cells, values) if k == 0 else None)
        check_wrapper(source, target)
        wrappers.append(target)
        print(f"{target} -> {source}")
    parameters = run_parameters(log_parameters, run_info, values, tagged_mesh)
    parameters["sources"] = {
        "run": str(run_dir.resolve()),
        "tagged_mesh": str(tagged_mesh.resolve()),
        "vasp_log": str(logs[0].resolve()) if logs else None,
    }
    (out / "parameters.json").write_text(json.dumps(parameters, indent=4) + "\n")
    (out / "inputs.txt").write_text("".join(f"{w.resolve()}\n" for w in wrappers))
    print(f"{out / 'parameters.json'}: facet tags {parameters['facet_tags']}")
    print(f"material {parameters['solid_materials'][0]}")
    region = " ".join(map(str, parameters.get("fsi_region", []))) or "x y z r"
    print(f"Run the vaspx tools with --folder {out} --input $(cat {out / 'inputs.txt'}) (and --fsi-region {region})")
    return wrappers


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", help="run directory of jobs/fsi/aneurismFSI.sh, with VTKHDF output in pv/")
    parser.add_argument("out", help="the run folder to write")
    parser.add_argument("--tagged-mesh", help="the run's tagged XDMF mesh (default: mesh_path of run_info.txt)")
    parser.add_argument("--vasp-log", help="VaSP log of the run (default: the first in <run_dir>/vasp_logs)")
    args = parser.parse_args()
    make_run_folder(args.run_dir, args.out, args.tagged_mesh, args.vasp_log)


if __name__ == "__main__":
    main()
