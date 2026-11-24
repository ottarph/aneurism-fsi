"""Check VaSP's post-processing of a run converted by vasp_export.py against the QoIs of aneurysm_qoi.py.

    python vasp_crosscheck.py <VaSP run folder> <tagged mesh .xdmf> <QoI file> [--figure f.png --json f.json]

Run it after jobs/post/vasp_postprocess.sh (the hemo and spectrum steps). It compares:

- the wall shear stress: VaSP's WSS (Hemodynamic_indices/WSS.h5, DG1 on the boundary of the fluid mesh)
  averaged over the FSI facets of the tagged mesh, with ``wss_mean`` of the QoIs, at every step, and VaSP's
  TAWSS averaged over the same facets with the mean of ``wss_mean``;
- the displacement of the dome, the P2 node on the FSI wall nearest the dome point, as aneurysm_qoi.py
  takes it: in the converted Visualization/displacement.h5 and in the matrix VaSP's spectral tools built
  from it (npz_*/d_{x,y,z}.npz), with ``u_x``, ``u_y``, ``u_z`` and ``u_n`` of the QoIs;
- the spectrum of the dome displacement: the periodogram VaSP takes (Blackman-Harris window) of the series
  sampled at the VTX steps, with that of ``u_n`` of the QoIs at the same steps, and the part of ``u_n``,
  sampled every solver step, above the Nyquist frequency of the VTX steps.

A disagreement in the displacement means the converter's node order or units are wrong. The WSS differs
by design: vasp-compute-hemo takes the velocity gradient on the reference fluid mesh, and aneurysm_qoi.py
on the current one, F = I + grad(u_f). ``--wss-configurations k ...`` computes our WSS both ways from the
converted P2 fields of steps k, with dolfinx (serial), to show that this is the whole difference.

Needs h5py, numpy, scipy and matplotlib; dolfinx only for ``--wss-configurations``. Runs in our environment.
"""

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import periodogram
from scipy.spatial import cKDTree

# FacetTag.FSI of boundary_tags.py
FSI_TAG = 4
# DOME_POINT and DOME_NORMAL of aneurysm_qoi.py, for tagged meshes without a dome in their _tags.json
DOME_POINT = np.array([0.0287731, 0.0206753, 0.0286068])
DOME_NORMAL = np.array([0.403, 0.880, -0.251]) / np.linalg.norm([0.403, 0.880, -0.251])


def read_qoi(path):
    """The columns of a QoI file of aneurysm_qoi.py, by name."""
    with open(path) as f:
        names = f.readline().lstrip("#").split()
    data = np.loadtxt(path, comments="#", ndmin=2)
    return {name: data[:, i] for i, name in enumerate(names)}


def at_times(qoi, times, tol=5e-6):
    """Row indices of the QoIs at ``times``."""
    rows = np.searchsorted(qoi["t"], np.asarray(times) - tol)
    rows = np.minimum(rows, len(qoi["t"]) - 1)
    if np.any(np.abs(qoi["t"][rows] - times) > tol):
        raise ValueError("The QoI file has no row at some of the times")
    return rows


def fsi_triangles(tagged_xdmf):
    """Vertex coordinates (n, 3, 3) of the FSI facets of a tagged mesh of make_tagged_mesh.py, and the dome."""
    tagged_xdmf = Path(tagged_xdmf)
    with h5py.File(tagged_xdmf.with_suffix(".h5"), "r") as f:
        x = f["Mesh/mesh/geometry"][:]
        facets = f["MeshTags/facet_tags/topology"][:]
        values = f["MeshTags/facet_tags/Values"][:].ravel()
    tags = tagged_xdmf.with_name(tagged_xdmf.stem + "_tags.json")
    dome_point, dome_normal = DOME_POINT, DOME_NORMAL
    if tags.exists():
        info = json.loads(tags.read_text())
        if info.get("dome_point") is not None:
            dome_point = np.array(info["dome_point"])
            dome_normal = np.array(info["dome_normal"]) / np.linalg.norm(info["dome_normal"])
    return x[facets[values == FSI_TAG]], dome_point, dome_normal


def xdmf_steps(path):
    """(t, h5 file, index) of each step of an XDMF file of vasp_export.py, without the padding."""
    text = Path(path).read_text()
    steps = re.findall(r'<Time Value="(.+?)".*?"HDF">(.+?):/VisualisationVector/(\d+)<', text, re.S)
    return [(float(t), h5, int(i)) for t, h5, i in steps if not h5.endswith("_padding.h5")]


def triangle_areas(triangles):
    """Areas of the triangles (n, 3, 3)."""
    return 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)


def dg1_on_triangles(group, triangles, n_comp):
    """The cells of a dolfin checkpoint group of a DG1 field on the boundary mesh (Hemodynamic_indices/*.h5)
    at ``triangles``, in their order, as vertex coordinates (n, 3, 3), and the field's values there
    (n, 3 vertices, n_comp)."""
    x = group["mesh/geometry"][:]
    topology = group["mesh/topology"][:]
    cells = group["cells"][:].ravel().astype(np.int64)
    offsets = group["x_cell_dofs"][:].ravel().astype(np.int64)
    dofs = group["cell_dofs"][:].ravel()
    vector = group["vector"][:].ravel()
    distance, found = cKDTree(x[topology[cells]].mean(axis=1)).query(triangles.mean(axis=1))
    if np.any(distance > 1e-9):
        raise ValueError(f"{np.count_nonzero(distance > 1e-9)} FSI facets are not on the boundary mesh")
    # In each cell, the dofs of component c at its 3 vertices are dofs[offset + 3 c + j]
    local = offsets[found][:, None] + np.arange(3 * n_comp)[None, :]
    values = vector[dofs[local]].reshape(len(found), n_comp, 3).transpose(0, 2, 1)  # (cell, vertex, comp)
    return x[topology[cells[found]]], values


def wss_on_fsi(hemo, triangles):
    """Times and the mean of |WSS| over ``triangles``, of each step of Hemodynamic_indices/WSS.h5, and the
    mean of TAWSS over them. The DG1 fields are integrated with the edge-midpoint rule."""
    times = [float(t) for t in re.findall(r'<Time Value="(.+?)"', (hemo / "WSS.xdmf").read_text())]
    areas = triangle_areas(triangles)

    def cells_and_values(group, n_comp):
        return dg1_on_triangles(group, triangles, n_comp)

    def mean_norm(values):
        midpoints = (values + np.roll(values, -1, axis=1)) / 2
        return np.sum(np.linalg.norm(midpoints, axis=2).mean(axis=1) * areas) / areas.sum()

    means = []
    with h5py.File(hemo / "WSS.h5", "r") as f:
        for k in range(len(times)):
            vertices, tau = cells_and_values(f[f"WSS/WSS_{k}"], 3)
            if k == 0:
                # The WSS is tangential to its facet: a check that the values are on the right cells
                normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                normal_part = np.abs(np.einsum("cvi,ci->cv", tau, normals)).max()
                print(f"WSS: largest normal component {normal_part:.3g} Pa, of |WSS| up to "
                      f"{np.linalg.norm(tau, axis=2).max():.3g} Pa")  # fmt: skip
            means.append(mean_norm(tau))
    with h5py.File(hemo / "TAWSS.h5", "r") as f:
        _, tawss = cells_and_values(f["TAWSS/TAWSS_0"], 1)
    tawss_mean = np.sum(tawss[:, :, 0].mean(axis=1) * areas) / areas.sum()
    return np.array(times), np.array(means), float(tawss_mean)


def dome_node(geometry, triangles, dome_point):
    """Index in ``geometry`` of the P2 node of the FSI facets nearest ``dome_point``, as aneurysm_qoi.py."""
    nodes = np.concatenate([triangles, (triangles + np.roll(triangles, -1, axis=1)) / 2], axis=1).reshape(-1, 3)
    node = nodes[np.argmin(np.linalg.norm(nodes - dome_point, axis=1))]
    distance, index = cKDTree(geometry).query(node)
    if distance > 1e-12:
        raise ValueError(f"The dome node {node} is not a point of displacement.h5")
    return int(index), node


def converted_series(out, index):
    """Times and the displacement (n, 3) at point ``index`` of the converted displacement.h5."""
    steps = xdmf_steps(out / "Visualization" / "displacement.xdmf")
    with h5py.File(out / "Visualization" / "displacement.h5", "r") as f:
        u = np.array([f[f"VisualisationVector/{i}"][index] for _, _, i in steps])
    return np.array([t for t, _, _ in steps]), u


def vasp_series(out, index):
    """Times and the displacement (n, 3) at node ``index`` in the matrices of VaSP's spectral tools, or None.
    Their columns are the steps i of the XDMF list from round(t0 / dt) to round(t1 / dt) - 2 (see
    create_transformed_matrix in VaSP's postprocessing_h5py_common.py), at t = (i + 1) dt."""
    folders = sorted(out.glob("npz_*_save_deg_2"))
    if not folders or not (folders[0] / "d_x.npz").exists():
        return None
    t0, t1 = (float(s) for s in re.match(r"npz_(.+?)s_to_(.+?)s_", folders[0].name).groups())
    dt = json.loads((out / "Checkpoint" / "default_variables.json").read_text())["dt"]
    u = np.stack([np.load(folders[0] / f"d_{c}.npz")["component"][index] for c in "xyz"], axis=1)
    start = round(t0 / dt)
    times = (np.arange(start, start + u.shape[0]) + 1) * dt
    return times, u


def wss_both_configurations(out, legacy_mesh, triangles, steps, mu_f):
    """The mean |WSS| over ``triangles`` (the FSI facets) of the converted P2 fields of each of ``steps``, as
    aneurysm_qoi.py computes it, on the current configuration, F = I + grad(u), and on the reference one, F = I,
    as vasp-compute-hemo does. Serial, with dolfinx."""
    import basix.ufl
    import dolfinx
    import ufl
    from mpi4py import MPI

    with h5py.File(legacy_mesh, "r") as f:
        x = f["mesh/coordinates"][:]
        fluid_cells = f["mesh/topology"][:].astype(np.int64)[f["domains/values"][:] == 1]
    element = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    mesh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, fluid_cells, element, x)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (3,)))
    v, u = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
    with h5py.File(out / "Visualization" / "velocity.h5", "r") as f:
        distance, points = cKDTree(f["Mesh/0/mesh/geometry"][:]).query(V.tabulate_dof_coordinates())
    if distance.max() > 1e-12:
        raise ValueError("The P2 nodes of the legacy mesh are not the points of velocity.h5")

    # The FSI facets, exterior on the fluid mesh
    mesh.topology.create_connectivity(2, 3)
    exterior = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    centroids = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, 2, exterior)].mean(axis=1)
    distance, _ = cKDTree(triangles.mean(axis=1)).query(centroids)
    fsi = np.sort(exterior[distance < 1e-12]).astype(np.int32)
    if len(fsi) != len(triangles):
        raise ValueError(f"{len(fsi)} of the {len(triangles)} FSI facets found on the fluid mesh")
    tags = dolfinx.mesh.meshtags(mesh, 2, fsi, np.full(len(fsi), FSI_TAG, dtype=np.int32))
    ds = ufl.Measure("ds", mesh, subdomain_data=tags, metadata={"quadrature_degree": 6})(FSI_TAG)
    N = ufl.FacetNormal(mesh)

    def wss_form(F):
        # The tangential Cauchy traction on the current configuration, as in aneurysm_qoi.py
        F_inv = ufl.inv(F)
        m = ufl.dot(F_inv.T, N)
        scale = ufl.sqrt(ufl.dot(m, m))
        sigma = mu_f * (ufl.grad(v) * F_inv + F_inv.T * ufl.grad(v).T)
        t, n = ufl.dot(sigma, m) / scale, m / scale
        tau = t - ufl.dot(t, n) * n
        return dolfinx.fem.form(ufl.sqrt(ufl.dot(tau, tau)) * ds)

    area = dolfinx.fem.assemble_scalar(dolfinx.fem.form(dolfinx.fem.Constant(mesh, 1.0) * ds))
    forms = [wss_form(ufl.Identity(3) + ufl.grad(u)), wss_form(ufl.Identity(3))]
    steps_xdmf = xdmf_steps(out / "Visualization" / "velocity.xdmf")
    results = []
    with (
        h5py.File(out / "Visualization" / "velocity.h5", "r") as fv,
        h5py.File(out / "Visualization" / "displacement.h5", "r") as fu,
    ):
        for k in steps:
            t, _, index = steps_xdmf[k]
            v.x.array[:] = fv[f"VisualisationVector/{index}"][:][points].ravel()
            u.x.array[:] = fu[f"VisualisationVector/{index}"][:][points].ravel()
            results.append((t, *(dolfinx.fem.assemble_scalar(form) / area for form in forms)))
    return results


def psd(signal, fs):
    """The periodogram of VaSP's get_psd, of the signal less its mean."""
    return periodogram(signal - signal.mean(), fs=fs, window="blackmanharris", scaling="spectrum")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="VaSP run folder of vasp_export.py, post-processed")
    parser.add_argument("tagged_mesh", type=Path, help="tagged XDMF mesh of the run")
    parser.add_argument("qoi", type=Path, help="QoI file of the run (aneurysm_qoi.py)")
    parser.add_argument("--figure", type=Path, help="write a figure of the comparison here")
    parser.add_argument("--json", type=Path, help="write the numbers here")
    parser.add_argument(
        "--wss-configurations", type=int, nargs="+", metavar="K",
        help="steps (from 0) at which to compute our WSS on the current and the reference configuration",
    )  # fmt: skip
    parser.add_argument("--legacy-mesh", type=Path, help="legacy mesh.h5 (default: <folder>/Mesh/mesh.h5)")
    args = parser.parse_args()
    out = args.folder.expanduser()
    qoi = read_qoi(args.qoi)
    triangles, dome_point, dome_normal = fsi_triangles(args.tagged_mesh)
    summary = {"folder": str(out), "fsi_facets": len(triangles)}

    # Wall shear stress
    t_wss, wss, tawss_mean = wss_on_fsi(out / "Hemodynamic_indices", triangles)
    wss_qoi = qoi["wss_mean"][at_times(qoi, t_wss)]
    relative = np.abs(wss - wss_qoi) / wss_qoi
    summary["wss"] = {
        "times": [t_wss[0], t_wss[-1], len(t_wss)],
        "relative_difference_max": float(relative.max()),
        "relative_difference_min": float(relative.min()),
        "relative_difference_mean": float(relative.mean()),
        "vasp_tawss_on_fsi": tawss_mean,
        "qoi_wss_mean_time_mean": float(wss_qoi.mean()),
    }
    print(f"WSS mean over the {len(triangles)} FSI facets, {len(t_wss)} steps: VaSP / QoI - 1 from "
          f"{(wss / wss_qoi - 1).min():+.3%} to {(wss / wss_qoi - 1).max():+.3%}")  # fmt: skip
    for k in np.linspace(0, len(t_wss) - 1, 5).astype(int):
        print(f"  t = {t_wss[k]:.3f}: VaSP {wss[k]:.6g} Pa, QoI {wss_qoi[k]:.6g} Pa")
    print(f"TAWSS mean over the FSI facets: VaSP {tawss_mean:.6g} Pa, mean of wss_mean {wss_qoi.mean():.6g} Pa")
    if args.wss_configurations:
        mu_f = json.loads((out / "Checkpoint" / "default_variables.json").read_text())["mu_f"]
        legacy = args.legacy_mesh or out / "Mesh" / "mesh.h5"
        summary["wss"]["configurations"] = []
        for t, current, reference in wss_both_configurations(out, legacy, triangles, args.wss_configurations, mu_f):
            k = int(np.argmin(np.abs(t_wss - t)))
            summary["wss"]["configurations"].append(
                {"t": t, "current": current, "reference": reference, "vasp": wss[k], "qoi": wss_qoi[k]}
            )
            print(f"  t = {t:.3f}: ours on the current configuration {current:.6g} Pa (QoI {wss_qoi[k]:.6g}), "
                  f"on the reference one {reference:.6g} Pa (VaSP {wss[k]:.6g})")  # fmt: skip

    # Dome displacement
    with h5py.File(out / "Visualization" / "displacement.h5", "r") as f:
        geometry = f["Mesh/0/mesh/geometry"][:]
    index, node = dome_node(geometry, triangles, dome_point)
    print(f"Dome node {index} at {node}, {np.linalg.norm(node - dome_point) * 1e6:.1f} um from the dome point")
    summary["dome"] = {"index": index, "node": node.tolist()}
    series = {"converted": converted_series(out, index)}
    vasp = vasp_series(out, index)
    if vasp is not None:
        series["VaSP matrix"] = vasp
    u_qoi = np.stack([qoi[c] for c in ("u_x", "u_y", "u_z")], axis=1)
    for name, (times, u) in series.items():
        reference = u_qoi[at_times(qoi, times)]
        error = np.abs(u - reference).max() / np.abs(reference).max()
        summary["dome"][f"{name}_relative_difference"] = float(error)
        print(f"Dome displacement, {name} ({len(times)} steps): max |u - u_QoI| / max |u_QoI| = {error:.3g}")

    # Spectra of the normal displacement of the dome
    times, u = series.get("VaSP matrix", series["converted"])
    dt = times[1] - times[0]
    f_vasp, p_vasp = psd(u @ dome_normal, 1 / dt)
    f_qoi, p_qoi = psd(qoi["u_n"][at_times(qoi, times)], 1 / dt)
    window = (qoi["t"] >= times[0] - 1e-9) & (qoi["t"] <= times[-1] + 1e-9)
    dt_qoi = np.median(np.diff(qoi["t"][window]))
    f_full, p_full = psd(qoi["u_n"][window], 1 / dt_qoi)
    nyquist = 1 / (2 * dt)
    above = p_full[f_full > nyquist].sum() / p_full[f_full > 0].sum()
    peak = f_vasp[1:][np.argmax(p_vasp[1:])]
    summary["spectrum"] = {
        "nyquist_hz": nyquist,
        "resolution_hz": 1 / (times[-1] - times[0] + dt),
        "relative_difference_max": float(np.abs(p_vasp - p_qoi).max() / p_qoi.max()),
        "peak_hz": float(peak),
        "u_n_power_above_nyquist": float(above),
    }
    print(f"Dome u_n spectrum, {len(times)} steps at {1 / dt:g} Hz: max |P - P_QoI| / max P_QoI = "
          f"{summary['spectrum']['relative_difference_max']:.3g}, peak at {peak:g} Hz; of u_n sampled every "
          f"{dt_qoi:g} s, {above:.3%} of the power is above {nyquist:g} Hz")  # fmt: skip

    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    if args.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)
        axes[0].plot(qoi["t"][window], qoi["wss_mean"][window], "k-", lw=0.8, label="QoI wss_mean")
        axes[0].plot(t_wss, wss, "C1.", ms=3, label="VaSP WSS on FSI")
        axes[0].set(xlabel="t [s]", ylabel="mean WSS on the sac [Pa]")
        axes[0].legend(fontsize=8)
        axes[1].plot(qoi["t"][window], qoi["u_n"][window] * 1e6, "k-", lw=0.8, label="QoI u_n")
        axes[1].plot(times, u @ dome_normal * 1e6, "C1.", ms=3, label="VaSP, dome node")
        axes[1].set(xlabel="t [s]", ylabel="normal displacement of the dome [um]")
        axes[1].legend(fontsize=8)
        axes[2].semilogy(f_full[1:], p_full[1:], "k-", lw=0.8, label=f"QoI u_n, {1 / dt_qoi:g} Hz")
        axes[2].semilogy(f_qoi[1:], p_qoi[1:], "C0--", lw=1, label=f"QoI u_n, {1 / dt:g} Hz")
        axes[2].semilogy(f_vasp[1:], p_vasp[1:], "C1.", ms=3, label="VaSP, dome node")
        axes[2].axvline(nyquist, color="grey", lw=0.5)
        axes[2].set(xlabel="f [Hz]", ylabel="power [m$^2$]", xlim=(0, 4 * nyquist))
        axes[2].legend(fontsize=8)
        fig.suptitle(f"{out.name}: VaSP post-processing against our QoIs, t in [{times[0]:g}, {times[-1]:g}]")
        fig.savefig(args.figure, dpi=90)


if __name__ == "__main__":
    main()
