"""Summarize VaSP's post-processing of a run converted by vasp_export.py: the hemodynamic indices on the FSI wall
and the peaks of the spectra.

    python vasp_indices_summary.py <VaSP run folder> <tagged mesh .xdmf> [--json f.json]

Run it after jobs/post/vasp_postprocess.sh (the hemo, spectrum and spectrograms steps). It prints, and writes to
``--json``:

- for each of TAWSS, OSI, RRT, ECAP and TWSSG of Hemodynamic_indices/ (DG1 on the boundary of the fluid mesh): the
  area mean over the FSI facets of the tagged mesh (edge-midpoint rule, as vasp_crosscheck.py) and the largest
  nodal value on them;
- for each spectrum VaSP wrote (Spectrograms/*_psd_no_filter_*.csv: the mean power over its random points in
  fsi_region, as its natural log: create_spectrum.py writes np.log, not log10): the frequency of the largest power
  above ``--f-min`` (25 Hz, VaSP's high-pass), and the largest local maxima above it.

Needs h5py, numpy and scipy. Runs in our environment or VaSP's.
"""

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np

from vasp_crosscheck import dg1_on_triangles, fsi_triangles, triangle_areas

INDICES = ("TAWSS", "OSI", "RRT", "ECAP", "TWSSG")


def indices_on_fsi(hemo, triangles):
    """Area mean and maximum over ``triangles`` of each index of ``hemo`` that exists."""
    areas = triangle_areas(triangles)
    summary = {}
    for name in INDICES:
        path = hemo / f"{name}.h5"
        if not path.exists():
            continue
        with h5py.File(path, "r") as f:
            _, values = dg1_on_triangles(f[f"{name}/{name}_0"], triangles, 1)
        values = values[:, :, 0]
        midpoints = (values + np.roll(values, -1, axis=1)) / 2
        finite = np.all(np.isfinite(midpoints), axis=1)
        summary[name] = {
            "area_mean": float(np.sum(midpoints[finite].mean(axis=1) * areas[finite]) / areas[finite].sum()),
            "max": float(np.nanmax(values[np.isfinite(values)])),
            "nonfinite_facets": int(np.count_nonzero(~finite)),
        }
    return summary


def spectral_peaks(spectrograms, f_min, num_peaks=3):
    """The largest power above ``f_min`` and the largest local maxima above it, of each PSD csv of VaSP."""
    summary = {}
    for path in sorted(spectrograms.glob("*_psd_no_filter_*.csv")):
        quantity = re.match(r"(.+?)_n_samples", path.name).group(1)
        f, log_power = np.loadtxt(path, delimiter=",", comments="#", unpack=True)
        above = f >= f_min
        interior = np.flatnonzero(above)[1:-1]
        maxima = [i for i in interior if log_power[i] >= max(log_power[i - 1], log_power[i + 1])]
        maxima = sorted(maxima, key=lambda i: -log_power[i])[:num_peaks]
        summary[quantity] = {
            "resolution_hz": float(f[1] - f[0]),
            "f_max_hz": float(f[-1]),
            "peak_hz": float(f[above][np.argmax(log_power[above])]),
            "local_maxima_hz": [float(f[i]) for i in maxima],
            "local_maxima_ln_power": [float(log_power[i]) for i in maxima],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="VaSP run folder of vasp_export.py, post-processed")
    parser.add_argument("tagged_mesh", type=Path, help="tagged XDMF mesh of the run")
    parser.add_argument("--f-min", type=float, default=25.0, help="lowest frequency of a peak (Hz)")
    parser.add_argument("--json", type=Path, help="write the numbers here")
    args = parser.parse_args()
    out = args.folder.expanduser()
    triangles, _, _ = fsi_triangles(args.tagged_mesh)
    summary = {
        "folder": str(out),
        "fsi_facets": len(triangles),
        "fsi_area_mm2": float(triangle_areas(triangles).sum() * 1e6),
        "indices": indices_on_fsi(out / "Hemodynamic_indices", triangles),
        "spectra": spectral_peaks(out / "Spectrograms", args.f_min),
    }
    print(f"{out}: {len(triangles)} FSI facets, {summary['fsi_area_mm2']:.1f} mm^2")
    for name, s in summary["indices"].items():
        print(f"  {name}: area mean {s['area_mean']:.4g}, max {s['max']:.4g}"
              + (f" ({s['nonfinite_facets']} facets not finite)" if s["nonfinite_facets"] else ""))  # fmt: skip
    for quantity, s in summary["spectra"].items():
        maxima = ", ".join(f"{f:.4g}" for f in s["local_maxima_hz"])
        print(f"  {quantity} PSD: peak above {args.f_min:g} Hz at {s['peak_hz']:.4g} Hz, local maxima at {maxima} Hz "
              f"(bins {s['resolution_hz']:.3g} Hz)")  # fmt: skip
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
