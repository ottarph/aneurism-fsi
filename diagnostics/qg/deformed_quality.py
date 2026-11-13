"""How much the mesh motion degrades the shape of the cells around a point of an aneurismFSI mesh.

Usage: mpirun -n N python deformed_quality.py MESH_XDMF CHECKPOINT_DIR X Y Z RADIUS

X, Y, Z, RADIUS in mm. For every complete checkpoint in CHECKPOINT_DIR (a run keeps its latest two), the cells are
measured on the reference mesh and with their vertices moved by the displacement u of the checkpoint (straight
tetrahedra through the moved vertices): mean ratio q = 12 (3V)^(2/3) / sum l^2 (1 regular, 0 flat), aspect
L_max / (2 sqrt(6) r_in) (1 regular), min and max dihedral angle. Since u is P2, the moved cells are curved; the
smallest and largest det(I + grad u) over the four vertices and the midpoint of each cell measure that.
Prints the fluid cells whose midpoint is within RADIUS of the point, and how they rank among the fluid cells that
touch the FSI interface, on the reference mesh and moved.
"""

import sys
from pathlib import Path

import dolfinx
import io4dolfinx
import numpy as np
import ufl
from mpi4py import MPI
from xfsi_solver.tools.checkpoint import _read_complete_attributes

from boundary_tags import CellTag, FacetTag

comm = MPI.COMM_WORLD
mesh_path, ckpt_dir = sys.argv[1], sys.argv[2]
point = np.array([float(s) for s in sys.argv[3:6]]) * 1e-3
radius = float(sys.argv[6]) * 1e-3

with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
    mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    cell_tags = infile.read_meshtags(mesh, name="cell_tags")
    mesh.topology.create_connectivity(mesh.topology.dim - 1, 0)
    mesh.topology.create_connectivity(mesh.topology.dim, 0)
    facet_tags = infile.read_meshtags(mesh, name="facet_tags")

tdim = mesh.topology.dim
num_cells = mesh.topology.index_map(tdim).size_local
cells = np.arange(num_cells, dtype=np.int32)
X0 = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, tdim, cells)]  # (n, 4, 3), in the cell's vertex order
EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
FACES = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]  # face k opposite vertex k


def shape(X):
    """Mean ratio, aspect, min and max dihedral angle [deg] of the straight tetrahedra with vertices X."""
    L = np.stack([np.linalg.norm(X[:, a] - X[:, b], axis=1) for a, b in EDGES], axis=1)
    V = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))) / 6.0
    q = 12.0 * (3.0 * V) ** (2.0 / 3.0) / np.sum(L**2, axis=1)
    normals, area = [], 0.0
    for k, (a, b, c) in enumerate(FACES):
        n = np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a])
        norm = np.linalg.norm(n, axis=1)
        n = n / norm[:, None]
        n *= np.sign(np.einsum("ij,ij->i", n, X[:, a] - X[:, k]))[:, None]
        normals.append(n)
        area = area + 0.5 * norm
    r_in = 3.0 * V / area
    aspect = L.max(axis=1) / (2.0 * np.sqrt(6.0) * r_in)
    dih = np.degrees(np.stack([np.pi - np.arccos(np.clip(np.einsum("ij,ij->i", normals[k], normals[m]), -1, 1))
                               for k in range(4) for m in range(k + 1, 4)], axis=1))
    return {"q": q, "aspect": aspect, "dmin": dih.min(axis=1), "dmax": dih.max(axis=1), "V": V}


mid = X0.mean(axis=1)
is_fluid = np.zeros(num_cells, dtype=bool)
fc = cell_tags.find(CellTag.FLUID)
is_fluid[fc[fc < num_cells]] = True
f2v, c2v = mesh.topology.connectivity(tdim - 1, 0), mesh.topology.connectivity(tdim, 0)
on_fsi = np.zeros(mesh.topology.index_map(0).size_local + mesh.topology.index_map(0).num_ghosts, dtype=bool)
for f in facet_tags.find(FacetTag.FSI):
    on_fsi[f2v.links(f)] = True
n_fsi = np.array([on_fsi[c2v.links(c)].sum() for c in cells])
touch = is_fluid & (n_fsi > 0)
near = is_fluid & (np.linalg.norm(mid - point, axis=1) <= radius)

U = dolfinx.fem.functionspace(mesh, ("P", 2, (3,)))
u = dolfinx.fem.Function(U, name="u")
ref_vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
ref_points = np.vstack([ref_vertices, [[0.25, 0.25, 0.25]]])
u_expr = dolfinx.fem.Expression(u, ref_vertices)
J_expr = dolfinx.fem.Expression(ufl.det(ufl.Identity(3) + ufl.grad(u)), ref_points)

states = [("reference", None)]
for path in sorted(Path(ckpt_dir).glob("checkpoint_*.bp")):
    attrs = _read_complete_attributes(path, comm)
    if attrs is not None:
        states.append((float(attrs["t"][0]), path))
states = [states[0]] + sorted(states[1:], key=lambda s: s[0])

results = {}
for t, path in states:
    if path is None:
        X, Jmin, Jmax = X0, np.ones(num_cells), np.ones(num_cells)
    else:
        io4dolfinx.read_function(path, u, time=t, name="u")
        u.x.scatter_forward()
        X = X0 + u_expr.eval(mesh, cells).reshape(num_cells, 4, 3)
        J = J_expr.eval(mesh, cells).reshape(num_cells, 5)
        Jmin, Jmax = J.min(axis=1), J.max(axis=1)
    s = shape(X)
    s["Jmin"], s["Jratio"] = Jmin, Jmin / Jmax
    results[t] = s


def gather(a):
    parts = comm.gather(a, root=0)
    return np.concatenate(parts) if comm.rank == 0 else None


near_ids = np.flatnonzero(near)
rows = comm.gather([(float(np.linalg.norm(mid[c] - point)) * 1e3, int(n_fsi[c]),
                     [(results[t]["q"][c], results[t]["aspect"][c], results[t]["dmin"][c], results[t]["dmax"][c],
                       results[t]["Jmin"][c], results[t]["Jratio"][c], results[t]["V"][c] / results["reference"]["V"][c])
                      for t, _ in states]) for c in near_ids], root=0)
touch_stats = {t: {k: gather(results[t][k][touch]) for k in ("q", "aspect", "dmin", "dmax", "Jratio")} for t, _ in states}
# The worst moved FSI-touching fluid cells anywhere, by mean ratio, at the latest state
t_last = states[-1][0]
order = np.argsort(np.where(touch, results[t_last]["q"], np.inf))[:5]
worst = comm.gather([(float(results[t_last]["q"][c]), float(results["reference"]["q"][c]),
                      float(np.linalg.norm(mid[c] - point)) * 1e3, *(mid[c] * 1e3)) for c in order if touch[c]], root=0)

if comm.rank == 0:
    rows = sorted((r for part in rows for r in part), key=lambda r: r[2][0][0])  # by reference mean ratio
    labels = ["ref" if t == "reference" else f"t={t:.3f}" for t, _ in states]
    print(f"fluid cells with midpoint within {radius * 1e3:g} mm of {point * 1e3} mm: {len(rows)}; "
          f"states: {', '.join(labels)}")
    print("worst 15 by reference mean ratio; per state q / aspect / min, max dihedral / min det F, min/max det F / volume ratio")
    for dist, nf, per_state in rows[:15]:
        print(f"{dist:4.2f} mm, {nf} FSI vertices: " + " | ".join(
            f"{lab}: {qq:.2f} {a:5.2f} {dmn:4.1f} {dmx:5.1f} {jm:.2f} {jr:.2f} {vr:.2f}"
            for lab, (qq, a, dmn, dmx, jm, jr, vr) in zip(labels, per_state)))
    pct = [0.1, 1, 50]
    print("FSI-touching fluid cells, percentiles " + "/".join(map(str, pct)) + " (worst side), per state:")
    for (t, _), lab in zip(states, labels):
        st = touch_stats[t]
        print(f"  {lab:9s} q " + "/".join(f"{x:.3f}" for x in np.percentile(st["q"], pct))
              + "  aspect " + "/".join(f"{x:.2f}" for x in np.percentile(st["aspect"], [100 - p for p in pct]))
              + "  dmin " + "/".join(f"{x:.1f}" for x in np.percentile(st["dmin"], pct))
              + "  dmax " + "/".join(f"{x:.1f}" for x in np.percentile(st["dmax"], [100 - p for p in pct]))
              + "  Jmin/Jmax " + "/".join(f"{x:.3f}" for x in np.percentile(st["Jratio"], pct)))
    for (t, _), lab in zip(states, labels):
        st = touch_stats[t]
        q_near = min(r[2][labels.index(lab)][0] for r in rows)
        dmax_near = max(r[2][labels.index(lab)][3] for r in rows)
        print(f"  {lab:9s} worst near cell: q {q_near:.3f} ({100 * np.mean(st['q'] < q_near):.3f}% of FSI-touching "
              f"fluid cells worse), max dihedral {dmax_near:.1f} ({100 * np.mean(st['dmax'] > dmax_near):.3f}% worse)")
    worst = sorted((w for part in worst for w in part), key=lambda w: w[0])[:5]
    print(f"worst moved FSI-touching fluid cells anywhere at t = {t_last:.3f}:")
    for qm, q0, dist, x, y, z in worst:
        print(f"  q {qm:.3f} (reference {q0:.3f}), {dist:.2f} mm from the point, at ({x:.2f}, {y:.2f}, {z:.2f}) mm")

# Cells whose moved (P2) map folds or nearly folds: min det(I + grad u) over the vertices and midpoint
for t, _ in states[1:]:
    Jmin = results[t]["Jmin"]
    counts = [comm.allreduce(int(np.sum(is_fluid & (Jmin <= lim))), op=MPI.SUM) for lim in (0.0, 0.2, 0.5)]
    order = np.argsort(np.where(is_fluid, Jmin, np.inf))[:4]
    low = comm.gather([(float(Jmin[c]), float(np.linalg.norm(mid[c] - point)) * 1e3, int(n_fsi[c]), *(mid[c] * 1e3))
                       for c in order if is_fluid[c]], root=0)
    if comm.rank == 0:
        print(f"t = {t:.3f}: fluid cells with min det F <= 0 / 0.2 / 0.5: {counts[0]} / {counts[1]} / {counts[2]}; lowest:")
        for jm, dist, nf, x, y, z in sorted((w for part in low for w in part), key=lambda w: w[0])[:6]:
            print(f"  min det F {jm:.3f}, {nf} FSI vertices, {dist:.2f} mm from the point, at ({x:.2f}, {y:.2f}, {z:.2f}) mm")
