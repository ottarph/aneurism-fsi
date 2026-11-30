"""Backflow at the openings at every VTX step of an aneurismFSI run (serial).

Usage: python outlet_backflow_vtx.py MESH_XDMF VTX_BP OUT_CSV [STRIDE]
(on eX3: sbatch jobs/post/outlet_backflow.sh vtx MESH_XDMF VTX_BP OUT_CSV [STRIDE])

The VTX file holds v on the P2 dofs of the reference mesh, split into one block per writing rank. Each dof of
the openings' facets in a serial P2 space on MESH_XDMF is matched to its VTX point by position, only the blocks
that hold such points are read, and the same quantities as outlet_backflow.py are integrated per opening
(Q, Q_back, A_back, E_back, min nodal v.n against the opening's mean normal). The openings are rigid, so the
reference geometry is the current one there. The CSV has one row per step: t, then per opening Q, Q_back
[ml/s], A_back, vn_min [m/s] and E_back [mW]. About 30 s for the 952 steps of an 800k cycle on eX3.
"""

import sys

import adios2
import dolfinx
import dolfinx.fem
import numpy as np
import ufl
from mpi4py import MPI
from scipy.spatial import cKDTree

from boundary_tags import OUTLET_TAG_OFFSET, FacetTag

RHO_F = 1000.0
comm = MPI.COMM_SELF
mesh_path, bp_path, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
stride = int(sys.argv[4]) if len(sys.argv) > 4 else 1

with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
    mesh = infile.read_mesh(name="mesh")
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    facet_tags = infile.read_meshtags(mesh, name="facet_tags")

V = dolfinx.fem.functionspace(mesh, ("P", 2, (3,)))
v = dolfinx.fem.Function(V, name="v")
n = ufl.FacetNormal(mesh)
ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags, metadata={"quadrature_degree": 6})
vn = ufl.dot(v, n)
vn_in = ufl.conditional(ufl.lt(vn, 0.0), vn, 0.0)
back = ufl.conditional(ufl.lt(vn, 0.0), 1.0, 0.0)

openings = [(int(FacetTag.INLET), "inlet")]
for tag in sorted(set(facet_tags.values.tolist())):
    if tag in (FacetTag.OUTLET_1, FacetTag.OUTLET_2):
        openings.append((int(tag), f"outlet{tag - FacetTag.OUTLET_1 + 1}"))
    elif tag >= OUTLET_TAG_OFFSET:
        openings.append((int(tag), f"outlet{tag - OUTLET_TAG_OFFSET + 1}"))

forms, dofs, normals, areas = {}, {}, {}, {}
for tag, _ in openings:
    forms[tag] = {
        "Q": dolfinx.fem.form(vn * ds(tag)),
        "Q_back": dolfinx.fem.form(vn_in * ds(tag)),
        "A_back": dolfinx.fem.form(back * ds(tag)),
        "E_back": dolfinx.fem.form(0.5 * RHO_F * ufl.dot(v, v) * vn_in * ds(tag)),
    }
    areas[tag] = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ds(tag)))
    dofs[tag] = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim - 1, facet_tags.find(tag))
    nn = np.array([dolfinx.fem.assemble_scalar(dolfinx.fem.form(n[i] * ds(tag))) for i in range(3)])
    normals[tag] = nn / np.linalg.norm(nn)

all_dofs = np.unique(np.concatenate(list(dofs.values())))
coords = V.tabulate_dof_coordinates()[all_dofs]

engine_file = adios2.FileReader(bp_path)
nblocks = len(np.atleast_1d(engine_file.read("NumberOfNodes")))
geometry = [engine_file.read("geometry", block_id=b) for b in range(nblocks)]
block_of = np.concatenate([np.full(len(g), b) for b, g in enumerate(geometry)])
local_of = np.concatenate([np.arange(len(g)) for g in geometry])
dist, idx = cKDTree(np.vstack(geometry)).query(coords)
if dist.max() > 1e-9:
    raise RuntimeError(f"unmatched dof: max distance {dist.max():.3e} m")
blocks = np.unique(block_of[idx])
times = np.asarray(engine_file.read("step", step_selection=[0, engine_file.num_steps()])).ravel()
print(
    f"{len(all_dofs)} opening dofs matched (max distance {dist.max():.2e} m) in {len(blocks)} of {nblocks} "
    f"blocks; {len(times)} steps, t = {times[0]:.4f} to {times[-1]:.4f}",
    flush=True,
)

header = ["t"] + [f"{name}_{q}" for _, name in openings for q in ("Q", "Q_back", "A_back", "vn_min", "E_back")]
with open(out_csv, "w") as out:
    out.write(",".join(header) + "\n")
    for s in range(0, len(times), stride):
        data = {b: engine_file.read("v", block_id=int(b), step_selection=[s, 1]).reshape(-1, 3) for b in blocks}
        vals = np.array([data[b][i] for b, i in zip(block_of[idx], local_of[idx], strict=True)])
        v.x.array[:] = 0.0
        arr = v.x.array.reshape(-1, 3)
        arr[all_dofs] = vals
        row = [times[s]]
        for tag, _ in openings:
            f = forms[tag]
            Q, Q_back, A_back, E_back = (dolfinx.fem.assemble_scalar(f[k]) for k in ("Q", "Q_back", "A_back", "E_back"))
            vn_min = float((arr[dofs[tag]] @ normals[tag]).min())
            row += [Q * 1e6, Q_back * 1e6, A_back / areas[tag], vn_min, E_back * 1e3]
        out.write(",".join(f"{x:.6e}" for x in row) + "\n")
        out.flush()
        if s % 100 == 0:
            print(f"step {s} t = {times[s]:.4f}", flush=True)
engine_file.close()
