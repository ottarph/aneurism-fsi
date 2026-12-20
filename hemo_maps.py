# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Wall maps of the hemodynamic indices of VaSP's ``vaspx-compute-hemodynamic-indices`` (ParaView):

    pvbatch hemo_maps.py <vaspx run folder> <hemodynamic_indices.vtkhdf> <out dir> [--views 1 0 0 -1 0 0]

One image per index and view, ``<index>_view<k>.png``, of the wall coloured per cell on a fixed range (TAWSS
0–20 Pa, OSI 0–0.3 by default). The camera is that of iso_animation.py: from each view direction towards the sac
centre (``fsi_region`` of the run folder's ``parameters.json``), ``--distance`` sac radii away.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from paraview.simple import (
    CreateView,
    GetColorTransferFunction,
    GetScalarBar,
    Hide,
    OpenDataFile,
    SaveScreenshot,
    Show,
    _DisableFirstRenderCameraReset,
)

# index: (colour range, colour bar title, preset, whether to invert it so that low values are light)
INDICES = {
    "TAWSS": ((0.0, 20.0), "TAWSS [Pa]", "Viridis", False),
    "OSI": ((0.0, 0.3), "OSI", "Purples", True),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="run folder of vaspx_run_folder.py")
    parser.add_argument("hemo", type=Path, help="hemodynamic_indices.vtkhdf")
    parser.add_argument("out", type=Path)
    parser.add_argument("--views", type=float, nargs="+", default=[1, 0, 0, -1, 0, 0], help="view directions, x y z")
    parser.add_argument("--up", type=float, nargs=3, default=(0.0, 0.0, 1.0))
    parser.add_argument("--distance", type=float, default=5.5, help="camera distance in sac radii")
    parser.add_argument("--size", type=int, nargs=2, default=(1200, 900))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    region = json.loads((args.folder / "parameters.json").read_text())["fsi_region"]
    centre, radius = np.array(region[:3]), float(region[3])

    _DisableFirstRenderCameraReset()
    view = CreateView("RenderView")
    view.ViewSize = list(args.size)
    view.OrientationAxesVisibility = 0
    view.UseColorPaletteForBackground = 0
    view.Background = [1.0, 1.0, 1.0]
    view.CameraViewAngle = 30
    reader = OpenDataFile(str(args.hemo.resolve()))
    display = Show(reader, view)
    display.Representation = "Surface"
    directions = np.reshape(args.views, (-1, 3))
    for index, (span, title, preset, invert) in INDICES.items():
        display.ColorArrayName = ["CELLS", index]
        lut = GetColorTransferFunction(index)
        lut.ApplyPreset(preset, True)
        if invert:
            lut.InvertTransferFunction()
        lut.AutomaticRescaleRangeMode = "Never"
        lut.RescaleTransferFunction(*span)
        display.LookupTable = lut
        display.SetScalarBarVisibility(view, True)
        bar = GetScalarBar(lut, view)
        bar.Title = title
        bar.ComponentTitle = ""
        bar.TitleColor = bar.LabelColor = [0.1, 0.1, 0.1]
        bar.TitleFontSize = 20
        bar.LabelFontSize = 18
        bar.ScalarBarLength = 0.4
        bar.RangeLabelFormat = "%-#.3g"
        bar.WindowLocation = "Lower Right Corner"
        for k, direction in enumerate(directions):
            direction = direction / np.linalg.norm(direction)
            view.CameraFocalPoint = list(centre)
            view.CameraPosition = list(centre + args.distance * radius * direction)
            view.CameraViewUp = list(args.up)
            SaveScreenshot(str(args.out / f"{index}_view{k}.png"), view, ImageResolution=list(args.size))
        display.SetScalarBarVisibility(view, False)
    Hide(reader, view)
    print(f"wrote {len(INDICES) * len(directions)} images to {args.out}")


if __name__ == "__main__":
    main()
