# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""VTU files of the solid wall near the aneurysm for the figures of sub-project 09 (h5py and pyvista).

    python docs/vasp-integration/figures/inverse_predeform_vtu.py <out dir> meshes/final_mesh_100k.h5 \\
        <name>:<legacy mesh of X>[:<save_deg=1 export of its inflation>] ...

writes ``imaged.vtu`` (the imaged wall x) and, per case, ``<name>_X.vtu`` (X, with |X - x| in mm) and, with an
export, ``<name>_loaded.vtu`` (X + u, with |X + u - x| and |u| in mm). Only the solid cells in the FSI sphere,
the wall that deforms, are kept. Render them with inverse_predeform_render.py in ParaView's pvbatch, then put
the three images of a case side by side with

    python docs/vasp-integration/figures/inverse_predeform_vtu.py --compose <png dir> <case> <out.png> "<title>"
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from predeform_check import SOLID_ID, last_displacement, read_mesh  # noqa: E402
from vasp_export import FSI_REGION  # noqa: E402

KEEP_RADIUS = FSI_REGION[3]  # the deforming wall


def grid(points, cells, **fields):
    g = pv.UnstructuredGrid({pv.CellType.TETRA: cells}, points * 1e3)  # in mm
    for name, values in fields.items():
        g.point_data[name] = values
    return g


def compose(png, case, out, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = (("X", "before loading: X, coloured by |X - x|"),
              ("loaded", "after loading: X + u, coloured by |X + u - x|"),
              ("slice", "cut through the sac and the fold"))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, (kind, label) in zip(axes, panels, strict=True):
        image = plt.imread(Path(png) / f"{case}_{kind}.png")
        rows = np.flatnonzero((image[..., :3] < 0.99).any(axis=(1, 2)))
        cols = np.flatnonzero((image[..., :3] < 0.99).any(axis=(0, 2)))
        ax.imshow(image[max(rows[0] - 10, 0):rows[-1] + 10, max(cols[0] - 10, 0):cols[-1] + 10])
        ax.set_title(label, fontsize=12)
        ax.axis("off")
    axes[2].legend(
        handles=[Line2D([], [], color=c, lw=6) for c in ("black", (0.1, 0.3, 0.9), (0.85, 0.1, 0.1))],
        labels=["x, imaged", "X, pre-deformed", "X + u, inflated"], loc="lower center", fontsize=11, frameon=False,
        bbox_to_anchor=(0.5, -0.08), ncol=3,
    )
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main():
    if sys.argv[1] == "--compose":
        compose(*sys.argv[2:6])
        return
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    x, cells, domains = read_mesh(sys.argv[2])
    solid = cells[domains == SOLID_ID]
    keep = np.linalg.norm(x[solid].mean(axis=1) - np.asarray(FSI_REGION[:3]), axis=1) < KEEP_RADIUS
    solid = solid[keep]
    grid(x, solid).save(out / "imaged.vtu")
    for case in sys.argv[3:]:
        name, mesh, *export = case.split(":")
        X, _, _ = read_mesh(mesh)
        grid(X, solid, shift=np.linalg.norm(X - x, axis=1) * 1e3).save(out / f"{name}_X.vtu")
        if export:
            u = last_displacement(export[0])
            grid(X + u, solid, error=np.linalg.norm(X + u - x, axis=1) * 1e3,
                 u=np.linalg.norm(u, axis=1) * 1e3).save(out / f"{name}_loaded.vtu")
        print(f"{name}: max |X - x| = {np.linalg.norm(X - x, axis=1).max() * 1e3:.3f} mm")


if __name__ == "__main__":
    main()
