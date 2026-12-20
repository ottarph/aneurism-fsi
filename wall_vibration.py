# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Frames of the aneurysm wall's vibration, from the output of VaSP's ``vaspx-create-hi-pass-viz -q d --amplitude``
(ParaView):

    pvbatch wall_vibration.py <vaspx run folder> <hi-pass file> <frames dir> [--start 0.951 --end 1.902] [--stride 2]
    pvbatch wall_vibration.py <vaspx run folder> <hi-pass file> <frames dir> --times 1.06 1.15 1.26 1.4

The hi-pass file (``postprocessing/hi_pass/displacement_<low>_to_<high>.vtkhdf``) holds, on the solid's P2 nodes,
the band-passed displacement and the magnitude of its moving RMS. Each frame shows the wall's surface (the solid's
boundary, outer surface towards the camera):

- coloured by the moving RMS of the band-passed displacement [µm], on a fixed range ``--range``;
- in the reference configuration (the predeformed mesh) moved by ``--scale`` times the band-passed displacement,
  so that the shape of the vibration shows. The pulsatile displacement (the inflation, about 0.8 mm at the dome) is
  left out.

The camera is that of iso_animation.py: from ``--view`` towards the sac centre (``fsi_region`` of the run folder's
``parameters.json``), ``--distance`` sac radii away. With ``--times``, one image per time (the nearest step), named
``frame.NNNN.png`` in the order given.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from paraview.simple import (
    Calculator,
    CreateView,
    ExtractSurface,
    GetColorTransferFunction,
    GetScalarBar,
    OpenDataFile,
    SaveScreenshot,
    Show,
    Text,
    WarpByVector,
    _DisableFirstRenderCameraReset,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="run folder of vaspx_run_folder.py")
    parser.add_argument("hi_pass", type=Path, help="output file of vaspx-create-hi-pass-viz -q d --amplitude")
    parser.add_argument("frames", type=Path, help="folder for frame.NNNN.png")
    parser.add_argument("--start", type=float, default=-np.inf)
    parser.add_argument("--end", type=float, default=np.inf)
    parser.add_argument("--stride", type=int, default=1, help="every stride-th step")
    parser.add_argument("--times", type=float, nargs="+", help="render only the steps nearest these times")
    parser.add_argument("--scale", type=float, default=20.0, help="factor of the band-passed displacement")
    parser.add_argument("--range", type=float, nargs=2, default=(0.0, 100.0), help="colour range of the RMS [µm]")
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    parser.add_argument("--view", type=float, nargs=3, default=(1.0, 0.0, 0.0))
    parser.add_argument("--up", type=float, nargs=3, default=(0.0, 0.0, 1.0))
    parser.add_argument("--distance", type=float, default=5.5, help="camera distance in sac radii")
    args = parser.parse_args()
    args.frames.mkdir(parents=True, exist_ok=True)
    region = json.loads((args.folder / "parameters.json").read_text())["fsi_region"]
    centre, radius = np.array(region[:3]), float(region[3])

    reader = OpenDataFile(str(args.hi_pass.resolve()))
    names = reader.PointData.keys()
    band = "displacement"
    rms = "displacement_amplitude_magnitude"
    if band not in names or rms not in names:
        parser.error(f"{args.hi_pass} has {names}: run vaspx-create-hi-pass-viz with -q d --amplitude")
    times = np.array(reader.TimestepValues)
    if args.times:
        frames = [float(times[np.argmin(np.abs(times - t))]) for t in args.times]
    else:
        frames = [float(t) for t in times if args.start - 1e-9 <= t <= args.end + 1e-9][:: args.stride]
    print(f"{len(frames)} frames from {frames[0]:.4f} to {frames[-1]:.4f} s", flush=True)

    _DisableFirstRenderCameraReset()
    view = CreateView("RenderView")
    view.ViewSize = list(args.size)
    view.OrientationAxesVisibility = 0
    view.UseColorPaletteForBackground = 0
    view.Background = [1.0, 1.0, 1.0]
    direction = np.array(args.view) / np.linalg.norm(args.view)
    view.CameraFocalPoint = list(centre)
    view.CameraPosition = list(centre + args.distance * radius * direction)
    view.CameraViewUp = list(args.up)
    view.CameraViewAngle = 30

    warped = WarpByVector(Input=reader, Vectors=["POINTS", band], ScaleFactor=args.scale)
    micro = Calculator(Input=warped, ResultArrayName="rms_um", Function=f"{rms}*1e6")
    surface = ExtractSurface(Input=micro, NonlinearSubdivisionLevel=2)
    display = Show(surface, view)
    display.Representation = "Surface"
    display.ColorArrayName = ["POINTS", "rms_um"]
    lut = GetColorTransferFunction("rms_um")
    lut.ApplyPreset("Reds", True)
    lut.InvertTransferFunction()  # the preset runs from dark to light: make low amplitude light
    lut.RescaleTransferFunction(*args.range)
    lut.AutomaticRescaleRangeMode = "Never"
    display.LookupTable = lut
    display.SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title = "RMS over the window [µm]"
    bar.ComponentTitle = ""
    bar.TitleColor = bar.LabelColor = [0.1, 0.1, 0.1]
    bar.TitleFontSize = 20
    bar.LabelFontSize = 18
    bar.ScalarBarLength = 0.4
    bar.RangeLabelFormat = "%.0f"
    bar.WindowLocation = "Lower Right Corner"
    label = Text(Text="")
    label_display = Show(label, view)
    label_display.WindowLocation = "Upper Left Corner"
    label_display.FontSize = 28
    label_display.Color = [0.1, 0.1, 0.1]
    stem = args.hi_pass.stem.replace("displacement_", "").replace("_to_", " to ")

    t0 = time.time()
    for i, t in enumerate(frames):
        label.Text = f"t = {t:.4f} s    displacement {stem} Hz, shape x{args.scale:g}"
        view.ViewTime = t
        SaveScreenshot(
            str(args.frames / f"frame.{args.first_frame + i:04d}.png"), view, ImageResolution=list(args.size)
        )
        if i % 50 == 0 or i == len(frames) - 1:
            print(
                f"frame {args.first_frame + i}: t = {t:.4f}, {(time.time() - t0) / (i + 1):.2f} s per frame", flush=True
            )


if __name__ == "__main__":
    main()
