"""Shape and flow of the cells around a point of an aneurismFSI mesh, against the rest of the mesh.

Usage: mpirun -n N python cell_quality.py MESH_XDMF CHECKPOINT_DIR X Y Z RADIUS DT

X, Y, Z, RADIUS in mm. Reads u and v from the latest complete checkpoint in CHECKPOINT_DIR. For every owned
cell: volume, edge lengths, mean ratio q = 12 (3V)^(2/3) / sum l^2 (1 for the regular tetrahedron, 0 when flat),
aspect L_max / (2 sqrt(6) r_in) (1 when regular), min and max dihedral angle, the number of its vertices on the
FSI interface and on the rigid fluid wall, and at its midpoint |v|, the cell CFL |v| DT / L_max, the cell
Reynolds number |v| L_max / nu and det(I + grad u) of the mesh motion. Prints the cells whose midpoint is within
RADIUS of the point, the percentiles of the shape measures over the fluid cells that touch the FSI interface and
over all fluid cells, and the fluid cells with the largest cell CFL.
"""

import sys

import dolfinx
import io4dolfinx
import numpy as np
import ufl
from mpi4py import MPI
from xfsi_solver.tools.checkpoint import _read_complete_attributes

from boundary_tags import CellTag, FacetTag

NU = 3.5e-3 / 1000.0
comm = MPI.COMM_WORLD
mesh_path, ckpt_dir = sys.argv[1], sys.argv[2]
point = np.array([float(s) for s in sys.argv[3:6]]) * 1e-3
radius = float(sys.argv[6]) * 1e-3
dt = float(sys.argv[7])

with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
    mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    cell_tags = infile.read_meshtags(mesh, name="cell_tags")
    mesh.topology.create_connectivity(mesh.topology.dim - 1, 0)
    mesh.topology.create_connectivity(mesh.topology.dim, 0)
    facet_tags = infile.read_meshtags(mesh, name="facet_tags")

tdim = mesh.topology.dim
num_cells = mesh.topology.index_map(tdim).size_local
cells = np.arange(num_cells, dtype=np.int32)
xg = mesh.geometry.x
geom = dolfinx.mesh.entities_to_geometry(mesh, tdim, cells)
X = xg[geom]  # (n, 4, 3)

# Shape measures
edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
L = np.stack([np.linalg.norm(X[:, a] - X[:, b], axis=1) for a, b in edges], axis=1)
V = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))) / 6.0
q = 12.0 * (3.0 * V) ** (2.0 / 3.0) / np.sum(L**2, axis=1)
faces = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]  # face k is opposite vertex k
normals, areas = [], []
for k, (a, b, c) in enumerate(faces):
    nk = np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a])
    area = np.linalg.norm(nk, axis=1)
    nk = nk / area[:, None]
    # outward: away from the opposite vertex
    sign = np.sign(np.einsum("ij,ij->i", nk, X[:, a] - X[:, k]))
    normals.append(nk * sign[:, None])
    areas.append(0.5 * area)
r_in = 3.0 * V / np.sum(areas, axis=0)
aspect = L.max(axis=1) / (2.0 * np.sqrt(6.0) * r_in)
dihedral = np.stack(
    [np.pi - np.arccos(np.clip(np.einsum("ij,ij->i", normals[k], normals[m]), -1, 1)) for k in range(4) for m in range(k + 1, 4)],
    axis=1,
)
dih_min, dih_max = np.degrees(dihedral.min(axis=1)), np.degrees(dihedral.max(axis=1))
mid = X.mean(axis=1)

# Region and vertices on the FSI interface and the rigid fluid wall
is_fluid = np.zeros(num_cells, dtype=bool)
fluid_cells = cell_tags.find(CellTag.FLUID)
is_fluid[fluid_cells[fluid_cells < num_cells]] = True
f2v = mesh.topology.connectivity(tdim - 1, 0)
c2v = mesh.topology.connectivity(tdim, 0)
num_vertices = mesh.topology.index_map(0).size_local + mesh.topology.index_map(0).num_ghosts


def vertex_flag(tag):
    flag = np.zeros(num_vertices, dtype=bool)
    for f in facet_tags.find(tag):
        flag[f2v.links(f)] = True
    return flag


on_fsi, on_wall = vertex_flag(FacetTag.FSI), vertex_flag(FacetTag.NO_SLIP)
cell_vertices = np.array([c2v.links(c) for c in cells])
n_fsi = on_fsi[cell_vertices].sum(axis=1)
n_wall = on_wall[cell_vertices].sum(axis=1)

# Flow and mesh motion at the latest checkpoint
U = dolfinx.fem.functionspace(mesh, ("P", 2, (3,)))
u, v = dolfinx.fem.Function(U, name="u"), dolfinx.fem.Function(U, name="v")
t_ckpt = None
for i in (0, 1):
    path = __import__("pathlib").Path(ckpt_dir) / f"checkpoint_{i}.bp"
    attrs = _read_complete_attributes(path, comm)
    if attrs is not None and (t_ckpt is None or float(attrs["t"][0]) > t_ckpt[0]):
        t_ckpt = (float(attrs["t"][0]), path)
for f in (u, v):
    io4dolfinx.read_function(t_ckpt[1], f, time=t_ckpt[0], name=f.name)
    f.x.scatter_forward()
ref_mid = np.array([[0.25, 0.25, 0.25]])
speed = dolfinx.fem.Expression(ufl.sqrt(ufl.dot(v, v)), ref_mid).eval(mesh, cells).ravel()
detF = dolfinx.fem.Expression(ufl.det(ufl.Identity(3) + ufl.grad(u)), ref_mid).eval(mesh, cells).ravel()
h = L.max(axis=1)
cfl = speed * dt / h
re_cell = speed * h / NU

# Cells near the point
near = np.linalg.norm(mid - point, axis=1) <= radius
rows = [
    (
        float(np.linalg.norm(mid[c] - point)) * 1e3,
        "fluid" if is_fluid[c] else "solid",
        int(n_fsi[c]),
        int(n_wall[c]),
        float(V[c]) * 1e9,
        float(L[c].min()) * 1e3,
        float(L[c].max()) * 1e3,
        float(q[c]),
        float(aspect[c]),
        float(dih_min[c]),
        float(dih_max[c]),
        float(speed[c]),
        float(cfl[c]),
        float(re_cell[c]),
        float(detF[c]),
    )
    for c in np.flatnonzero(near)
]
rows = comm.gather(rows, root=0)


def gather_all(a):
    parts = comm.gather(a, root=0)
    return np.concatenate(parts) if comm.rank == 0 else None


touch = is_fluid & (n_fsi > 0)
stats = {name: (gather_all(arr[touch]), gather_all(arr[is_fluid])) for name, arr in
         (("q", q), ("aspect", aspect), ("dih_min", dih_min), ("dih_max", dih_max), ("cfl", cfl), ("re_cell", re_cell),
          ("detF", detF))}
top = np.argsort(np.where(is_fluid, cfl, -1.0))[-5:]
top_rows = comm.gather([(float(cfl[c]), float(speed[c]), float(h[c]) * 1e3, float(np.linalg.norm(mid[c] - point)) * 1e3,
                         int(n_fsi[c]), *(mid[c] * 1e3)) for c in top], root=0)

if comm.rank == 0:
    rows = sorted((r for part in rows for r in part), key=lambda r: r[0])
    print(f"checkpoint t = {t_ckpt[0]:.4f}; cells with midpoint within {radius * 1e3:g} mm of {point * 1e3} mm: {len(rows)}")
    print(f"{'dist':>5s} {'region':6s} {'fsi':>3s} {'wall':>4s} {'V[mm3]':>9s} {'lmin':>6s} {'lmax':>6s} {'q':>5s} "
          f"{'aspect':>6s} {'dmin':>5s} {'dmax':>5s} {'|v|':>5s} {'CFL':>5s} {'Re_h':>6s} {'detF':>6s}")
    for r in rows:
        print(f"{r[0]:5.2f} {r[1]:6s} {r[2]:3d} {r[3]:4d} {r[4]:9.2e} {r[5]:6.3f} {r[6]:6.3f} {r[7]:5.2f} {r[8]:6.2f} "
              f"{r[9]:5.1f} {r[10]:5.1f} {r[11]:5.2f} {r[12]:5.2f} {r[13]:6.0f} {r[14]:6.3f}")
    pct = [0.1, 1, 5, 50, 95, 99, 99.9]
    print("percentiles " + "/".join(f"{p:g}" for p in pct) + ": fluid cells touching the FSI interface | all fluid cells")
    for name, (a_touch, a_all) in stats.items():
        print(f"  {name:8s} " + " ".join(f"{x:8.3g}" for x in np.percentile(a_touch, pct)) + "  | "
              + " ".join(f"{x:8.3g}" for x in np.percentile(a_all, pct)))
    near_rows = [r for r in rows if r[1] == "fluid"]
    if near_rows:
        for name, idx in (("q", 7), ("aspect", 8), ("dih_min", 9), ("dih_max", 10), ("cfl", 12)):
            worst = min(r[idx] for r in near_rows) if name in ("q", "dih_min") else max(r[idx] for r in near_rows)
            worse = stats[name][0] < worst if name in ("q", "dih_min") else stats[name][0] > worst
            print(f"  worst {name} of the near fluid cells {worst:.3g}: {100.0 * np.mean(worse):.2f}% of the "
                  "FSI-touching fluid cells are worse")
    top_rows = sorted((r for part in top_rows for r in part), key=lambda r: -r[0])[:8]
    print("fluid cells with the largest cell CFL:")
    for r in top_rows:
        print(f"  CFL {r[0]:.2f} |v| {r[1]:.2f} m/s h {r[2]:.3f} mm, {r[3]:.2f} mm from the point, {r[4]} FSI vertices, "
              f"at ({r[5]:.2f}, {r[6]:.2f}, {r[7]:.2f}) mm")
