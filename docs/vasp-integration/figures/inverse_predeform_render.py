# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Screenshots of the pre-deformed walls of sub-project 09, in ParaView's pvbatch:

    pvbatch --force-offscreen-rendering docs/vasp-integration/figures/inverse_predeform_render.py <vtu dir> \\
        <png dir> <case> X|loaded|slice

for the VTU files of inverse_predeform_vtu.py, one image per call (pvbatch keeps its
view between sessions). With the camera looking along the normal of the plane
through the centre of the FSI sphere, the dome point and the point ``--fold x y z`` (in mm; default: the
fold of the dead-load inverse problem):

- ``<case>_X.png``: the wall of X, coloured by |X - x|, with the imaged wall x as a translucent surface;
- ``<case>_loaded.png``: the wall of X + u after the inflation, coloured by |X + u - x|, with x as before;
- ``<case>_slice.png``: the cut of the walls by that plane: x black, X blue, X + u red.
"""

import sys
from pathlib import Path

import numpy as np
from paraview.simple import (
    ColorBy,
    GetActiveViewOrCreate,
    GetColorTransferFunction,
    GetScalarBar,
    Render,
    SaveScreenshot,
    Show,
    Slice,
    XMLUnstructuredGridReader,
)

CENTRE = np.array([24.0, 20.0, 30.0])  # mm, the FSI sphere
DOME = np.array([28.7731, 20.6753, 28.6068])
FOLD = np.array([24.74, 19.33, 30.42])  # where the singular mode of the dead-load inverse problem is largest
RESOLUTION = [1200, 1000]


def view_setup(normal):
    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = RESOLUTION
    view.OrientationAxesVisibility = 1
    view.Background = [1.0, 1.0, 1.0]
    view.UseColorPaletteForBackground = 0
    view.CameraFocalPoint = list(CENTRE + 0.25 * (DOME - CENTRE))
    view.CameraPosition = list(CENTRE + 0.25 * (DOME - CENTRE) + 60.0 * normal)
    up = (DOME - CENTRE) / np.linalg.norm(DOME - CENTRE)
    view.CameraViewUp = list(up)
    view.CameraParallelProjection = 1
    view.CameraParallelScale = 8.5
    return view


def surface(path, view, color=None, opacity=1.0, field=None, range_=None, title=None):
    reader = XMLUnstructuredGridReader(FileName=[str(path)])
    display = Show(reader, view)
    display.SetRepresentationType("Surface")
    display.Opacity = opacity
    if field is None:
        display.ColorArrayName = ["POINTS", ""]
        display.AmbientColor = display.DiffuseColor = color
    else:
        ColorBy(display, ("POINTS", field))
        lut = GetColorTransferFunction(field)
        lut.ApplyPreset("Viridis", True)
        lut.RescaleTransferFunction(*range_)
        bar = GetScalarBar(lut, view)
        bar.Title = title
        bar.ComponentTitle = ""
        bar.TitleColor = bar.LabelColor = [0.0, 0.0, 0.0]
        bar.TitleFontSize = bar.LabelFontSize = 22
        bar.ScalarBarLength = 0.4
        display.SetScalarBarVisibility(view, True)
    return reader, display


def cut(reader, view, normal, color, width):
    s = Slice(Input=reader)
    s.SliceType = "Plane"
    s.SliceType.Origin = list(CENTRE)
    s.SliceType.Normal = list(normal)
    d = Show(s, view)
    d.ColorArrayName = ["POINTS", ""]
    d.AmbientColor = d.DiffuseColor = color
    d.LineWidth = width
    d.RenderLinesAsTubes = 0
    return s


def main():
    args = sys.argv[1:]
    fold = FOLD
    if "--fold" in args:
        i = args.index("--fold")
        fold = np.array([float(a) for a in args[i + 1:i + 4]])
        del args[i:i + 4]
    vtu, png, case, kind = Path(args[0]), Path(args[1]), args[2], args[3]
    png.mkdir(parents=True, exist_ok=True)
    normal = np.cross(DOME - CENTRE, fold - CENTRE)
    normal /= np.linalg.norm(normal)
    view = view_setup(normal)
    if kind in ("X", "loaded"):
        field, title = {"X": ("shift", "|X - x| [mm]"), "loaded": ("error", "|X + u - x| [mm]")}[kind]
        # The colour scale of |X - x| for both, so that the error after loading compares with the shift
        probe = XMLUnstructuredGridReader(FileName=[str(vtu / f"{case}_X.vtu")])
        probe.UpdatePipeline()
        top = probe.PointData["shift"].GetRange()[1]
        surface(vtu / f"{case}_{kind}.vtu", view, field=field, range_=(0.0, top), title=title)
        surface(vtu / "imaged.vtu", view, color=[0.85, 0.85, 0.85], opacity=0.25)
    else:
        for name, color, width in (("imaged", [0, 0, 0], 4), (f"{case}_X", [0.1, 0.3, 0.9], 3),
                                   (f"{case}_loaded", [0.85, 0.1, 0.1], 2)):
            path = vtu / f"{name}.vtu"
            if path.exists():
                cut(XMLUnstructuredGridReader(FileName=[str(path)]), view, normal, color, width)
    Render(view)
    SaveScreenshot(str(png / f"{case}_{kind}.png"), view, ImageResolution=RESOLUTION)


if __name__ == "__main__":
    main()
