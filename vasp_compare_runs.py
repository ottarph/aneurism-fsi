"""Compare VaSP's post-processing of several runs over one window: the dome displacement and VaSP's spectra.

    python vasp_compare_runs.py --run <label> <VaSP run folder> <QoI file> [--run ...] --t-min 0.951 --t-max 1.902 \
        --figure compare.png

Only reads small files, so it runs on a copy of them (the folder needs Spectrograms/*_psd_no_filter_*.csv and,
optionally, indices_summary.json of vasp_indices_summary.py; the QoI file is that of aneurysm_qoi.py). The figure
has three panels:

- the normal displacement u_n of the dome (QoIs) over the window;
- VaSP's PSD of the wall displacement d (the mean over its random points in fsi_region; VaSP writes the natural
  log of the power);
- VaSP's PSD of the fluid velocity v, the same.

With ``--table`` it prints a markdown table of the indices on the FSI wall and the spectral peaks of each run.
Needs numpy and matplotlib.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from vasp_crosscheck import read_qoi


def psd_file(folder, quantity):
    """VaSP's PSD csv of ``quantity`` (d_all, v_all or p_mag) in ``folder``/Spectrograms, as (f, ln power)."""
    files = sorted((folder / "Spectrograms").glob(f"{quantity}_n_samples_*_psd_no_filter_*.csv"))
    if not files:
        return None
    return np.loadtxt(files[0], delimiter=",", comments="#", unpack=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs=3, action="append", metavar=("LABEL", "FOLDER", "QOI"), required=True)
    parser.add_argument("--t-min", type=float, default=-np.inf)
    parser.add_argument("--t-max", type=float, default=np.inf)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--table", action="store_true", help="print a markdown table of the summaries")
    args = parser.parse_args()
    runs = [(label, Path(folder).expanduser(), Path(qoi).expanduser()) for label, folder, qoi in args.run]

    if args.table:
        rows = {}
        for label, folder, _ in runs:
            path = folder / "indices_summary.json"
            rows[label] = json.loads(path.read_text()) if path.exists() else None
        print("| On the FSI wall | " + " | ".join(rows) + " |")
        print("|---" * (len(rows) + 1) + "|")
        for name in ("TAWSS", "OSI", "RRT", "ECAP", "TWSSG"):
            cells = [
                f"{s['indices'][name]['area_mean']:.3g} ({s['indices'][name]['max']:.3g})" if s else ""
                for s in rows.values()
            ]
            print(f"| {name}, area mean (max) | " + " | ".join(cells) + " |")
        for quantity in ("d_all", "v_all", "p_mag"):
            cells = [
                ", ".join(f"{f:.0f}" for f in s["spectra"][quantity]["local_maxima_hz"]) if s else ""
                for s in rows.values()
            ]
            print(f"| {quantity} PSD peaks > 25 Hz [Hz] | " + " | ".join(cells) + " |")

    if args.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), constrained_layout=True)
        for k, (label, folder, qoi_path) in enumerate(runs):
            qoi = read_qoi(qoi_path)
            window = (qoi["t"] >= args.t_min - 1e-9) & (qoi["t"] <= args.t_max + 1e-9)
            axes[0].plot(qoi["t"][window], qoi["u_n"][window] * 1e6, f"C{k}-", lw=0.8, label=label)
            for ax, quantity in zip(axes[1:], ("d_all", "v_all"), strict=True):
                psd = psd_file(folder, quantity)
                if psd is not None:
                    ax.plot(psd[0][1:], psd[1][1:], f"C{k}-", lw=0.8, label=label)
        axes[0].set(xlabel="t [s]", ylabel="normal displacement of the dome u_n [um]")
        axes[1].set(xlabel="f [Hz]", ylabel="ln PSD of d [m^2] (VaSP, fsi_region)", xscale="log")
        axes[2].set(xlabel="f [Hz]", ylabel="ln PSD of v [m^2/s^2] (VaSP, fsi_region)", xscale="log")
        for ax in axes:
            ax.legend(fontsize=7)
        fig.savefig(args.figure, dpi=110)


if __name__ == "__main__":
    main()
