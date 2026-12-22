"""Peak 50 ms RMS of the strain above 25 Hz against the pulsatile swing of the largest principal strain, per solid cell.

``python strain_swing.py <postprocessing folder>`` reads ``stress_strain.vtkhdf`` and
``hi_pass/GreenLagrangeStrain_25_to_1000.vtkhdf`` of VaSP's vaspx tools. The two files hold the same cells in different
orders (each tool partitions the mesh again), so the cells are matched by their midpoints.
"""

import json, sys, h5py, numpy as np
from scipy.spatial import cKDTree
F = sys.argv[1]
with h5py.File(F + "/stress_strain.vtkhdf") as f:
    g = f["VTKHDF/mesh"]; n = int(g["NumberOfCells"][0]); off = g["Steps/CellDataOffsets/MaxPrincipalStrain"][:]
    d = g["CellData/MaxPrincipalStrain"]
    lo = np.full(n, np.inf); hi = np.full(n, -np.inf)
    for o in off:
        e = d[o:o+n, 0]; np.minimum(lo, e, out=lo); np.maximum(hi, e, out=hi)
    pts = g["Points"][:]; conn = g["Connectivity"][:].reshape(n, -1); mid = pts[conn[:, :4]].mean(axis=1)
with h5py.File(F + "/hi_pass/GreenLagrangeStrain_25_to_1000.vtkhdf") as f:
    g = f["VTKHDF/mesh"]
    m2 = g["Points"][:][g["Connectivity"][:].reshape(n, -1)[:, :4]].mean(axis=1)
    # cell k of the stress file is cell perm[k] of the hi-pass file
    dist, perm = cKDTree(m2).query(mid); assert dist.max() < 1e-9 and len(np.unique(perm)) == n, dist.max()
    print(f"cells in the same place in both files: {(perm == np.arange(n)).mean():.1%}")
    off = g["Steps/CellDataOffsets/MaxPrincipalStrain_amplitude"][:]; Th = g["Steps/Values"][:]
    amp = np.zeros(n)
    for k, o in enumerate(off):
        if 1.0 <= Th[k] <= 1.85: np.maximum(amp, g["CellData/MaxPrincipalStrain_amplitude"][o:o+n, 0], out=amp)
amp = amp[perm]
swing = hi - lo
c = json.load(open(F + "/../parameters.json"))["fsi_region"]; sac = np.linalg.norm(mid - np.array(c[:3]), axis=1) < c[3]
dome = np.linalg.norm(mid - [0.0287731, 0.0206753, 0.0286068], axis=1) < 0.003
for label, m in (("all", np.ones(n, bool)), ("sac sphere", sac), ("3 mm of dome", dome)):
    r = amp[m] / swing[m]
    print(f"{label} ({m.sum()}): swing p50 {np.median(swing[m]):.2e} p99 {np.percentile(swing[m],99):.2e}; peak RMS p50 {np.median(amp[m]):.2e} p99 {np.percentile(amp[m],99):.2e}; ratio p50 {np.median(r):.3f} p99 {np.percentile(r,99):.3f}")
np.savez(F + "/strain_swing_and_peak_rms.npz", swing=swing, peak_rms=amp, midpoints=mid)
