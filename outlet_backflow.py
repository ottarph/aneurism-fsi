"""Backflow at the outlets of saved aneurismFSI states.

Usage: mpirun -n N python outlet_backflow.py MESH_XDMF STATE_DIR [STATE_DIR ...]
(on eX3: sbatch jobs/post/outlet_backflow.sh states MESH_XDMF STATE_DIR [STATE_DIR ...])

MESH_XDMF is the tagged mesh the run used. Each STATE_DIR is a checkpoint directory or a snapshot directory of
the run; every complete checkpoint_<i>.bp in it is read (a checkpoint directory holds the latest two). For each
state, per opening (the inlet and each outlet), with n the outward normal and v.n the outward velocity:
  Q        net outflow, int v.n ds [ml/s]
  Q_back   inflow through the opening, int min(v.n, 0) ds [ml/s]
  A_back   share of the opening's area where v.n < 0
  min v.n  the most negative v.n at the P2 dofs, against the opening's mean normal [m/s]
  E_back   kinetic energy carried in by the backflow, int rho/2 |v|^2 min(v.n, 0) ds [mW]: the energy that a
           traction-free (do-nothing) outlet lets in, which no term of the outlet condition removes.
The outlets are rigid, so the reference geometry is the current one there. For every step of a run's VTX
output, see outlet_backflow_vtx.py.

First written as diagnostics/qg/backflow.py (681d184, branch vasp/08-qg-diagnostics) for io4dolfinx 1.x; with
io4dolfinx 2.x the .bp backend must be named, as xfsi_solver.tools.checkpoint does.
"""

import sys
from pathlib import Path

import dolfinx
import dolfinx.fem
import io4dolfinx
import numpy as np
import ufl
from mpi4py import MPI
from xfsi_solver.tools.checkpoint import BP_BACKEND, _read_complete_attributes

from boundary_tags import OUTLET_TAG_OFFSET, FacetTag

RHO_F = 1000.0
comm = MPI.COMM_WORLD
mesh_path, state_dirs = sys.argv[1], sys.argv[2:]

with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
    mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    facet_tags = infile.read_meshtags(mesh, name="facet_tags")

V = dolfinx.fem.functionspace(mesh, ("P", 2, (3,)))
v = dolfinx.fem.Function(V, name="v")
n = ufl.FacetNormal(mesh)
ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags, metadata={"quadrature_degree": 6})
vn = ufl.dot(v, n)
vn_in = ufl.conditional(ufl.lt(vn, 0.0), vn, 0.0)
back = ufl.conditional(ufl.lt(vn, 0.0), 1.0, 0.0)

local_tags = np.unique(facet_tags.values)
all_tags = sorted(set(np.concatenate(comm.allgather(local_tags)).tolist()))
openings = [(FacetTag.INLET, "inlet")]
for tag in all_tags:
    if tag in (FacetTag.OUTLET_1, FacetTag.OUTLET_2):
        openings.append((tag, f"outlet {tag - FacetTag.OUTLET_1 + 1}"))
    elif tag >= OUTLET_TAG_OFFSET:
        openings.append((tag, f"outlet {tag - OUTLET_TAG_OFFSET + 1}"))


forms = {}
for tag, _ in openings:
    forms[tag] = {
        "A": dolfinx.fem.form(1.0 * ds(tag)),
        "Q": dolfinx.fem.form(vn * ds(tag)),
        "Q_back": dolfinx.fem.form(vn_in * ds(tag)),
        "A_back": dolfinx.fem.form(back * ds(tag)),
        "E_back": dolfinx.fem.form(0.5 * RHO_F * ufl.dot(v, v) * vn_in * ds(tag)),
    }

# The most negative v.n on each opening, at the facet midpoints and vertices of its facets (P2 dofs)
facet_dofs = {}
for tag, _ in openings:
    facets = facet_tags.find(tag)
    facet_dofs[tag] = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim - 1, facets)
mean_normal = {}
for tag, _ in openings:
    nn = [comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(n[i] * ds(tag))), op=MPI.SUM) for i in range(3)]
    nn = np.array(nn)
    mean_normal[tag] = nn / np.linalg.norm(nn)

if comm.rank == 0:
    print(
        f"{'state':42s} {'opening':9s} {'Q':>9s} {'Q_back':>9s} {'back/Q':>7s} {'A_back':>7s} {'min v.n':>8s} "
        f"{'E_back':>8s}"
    )
for state_dir in state_dirs:
    for path in sorted(Path(state_dir).glob("checkpoint_*.bp")):
        attrs = _read_complete_attributes(path, comm)
        if attrs is None:
            continue
        t = float(attrs["t"][0])
        io4dolfinx.read_function(path, v, time=t, name="v", backend=BP_BACKEND)
        v.x.scatter_forward()
        label = f"{Path(state_dir).parent.name}/{Path(state_dir).name} t={t:.4f}"
        for tag, name in openings:
            f = forms[tag]
            A = comm.allreduce(dolfinx.fem.assemble_scalar(f["A"]), op=MPI.SUM)
            Q = comm.allreduce(dolfinx.fem.assemble_scalar(f["Q"]), op=MPI.SUM)
            Q_back = comm.allreduce(dolfinx.fem.assemble_scalar(f["Q_back"]), op=MPI.SUM)
            A_back = comm.allreduce(dolfinx.fem.assemble_scalar(f["A_back"]), op=MPI.SUM)
            E_back = comm.allreduce(dolfinx.fem.assemble_scalar(f["E_back"]), op=MPI.SUM)
            values = v.x.array.reshape(-1, 3)[facet_dofs[tag]] @ mean_normal[tag]
            vn_min = comm.allreduce(float(values.min()) if values.size else np.inf, op=MPI.MIN)
            if comm.rank == 0:
                ratio = Q_back / Q if Q != 0 else np.nan
                print(
                    f"{label:42s} {name:9s} {Q * 1e6:9.4f} {Q_back * 1e6:9.4f} {ratio:7.3f} {A_back / A:7.3f} "
                    f"{vn_min:8.3f} {E_back * 1e3:8.4f}",
                    flush=True,
                )
