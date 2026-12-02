"""Render the wall's two-step velocity oscillation from follower_nan_extract.py's npz, with pvpython.

Usage: pvpython follower_sawtooth.py <extract.npz> <output prefix>

Writes <prefix>_overview.png (the whole elastic wall, outside view, the spot marked) and <prefix>_closeup.png and
<prefix>_lumen.png (the spot from outside and from the lumen side), coloured by the sawtooth amplitude
|v_n - v_{n-1}| / 2 in mm/s on a log scale.
"""

import sys

import numpy as np
from paraview import simple
from vtkmodules.numpy_interface import dataset_adapter as dsa
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid

VTK_LAGRANGE_TETRAHEDRON = 71


def grid(data):
    points = vtkPoints()
    points.SetData(numpy_to_vtk(data["points"] * 1e3, deep=True))  # mm
    tets = data["tets"]
    cells = vtkCellArray()
    offsets = np.arange(0, tets.size + 1, tets.shape[1], dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(tets.ravel(), deep=True))
    ugrid = vtkUnstructuredGrid()
    ugrid.SetPoints(points)
    ugrid.SetCells(VTK_LAGRANGE_TETRAHEDRON, cells)
    wrapped = dsa.WrapDataObject(ugrid)
    wrapped.PointData.append(data["sawtooth"] * 1e3, "sawtooth (mm/s)")
    wrapped.PointData.append(data["mean_v"] * 1e3, "mean v (mm/s)")
    return ugrid


def main():
    source, prefix = sys.argv[1], sys.argv[2]
    data = np.load(source)
    hot = data["hot_coords"][0] * 1e3
    points = data["points"] * 1e3
    # Local wall normal at the spot: the direction of least spread of the wall nodes within 1.2 mm, pointing
    # from the spot (on the interface) into the wall, i.e. outwards.
    near = points[np.linalg.norm(points - hot, axis=1) < 1.2]
    centred = near - near.mean(axis=0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    if np.dot(near.mean(axis=0) - hot, normal) < 0:
        normal = -normal

    producer = simple.PVTrivialProducer()
    producer.GetClientSideObject().SetOutput(grid(data))
    surface = simple.ExtractSurface(Input=producer)
    surface.NonlinearSubdivisionLevel = 2

    view = simple.CreateView("RenderView")
    view.ViewSize = [1600, 1200]
    view.OrientationAxesVisibility = 1
    view.Background = [1, 1, 1]
    view.UseColorPaletteForBackground = 0
    display = simple.Show(surface, view)
    simple.ColorBy(display, ("POINTS", "sawtooth (mm/s)"))
    lut = simple.GetColorTransferFunction("sawtoothmms")
    lut.ApplyPreset("Inferno", True)
    top = float(np.nanmax(data["sawtooth"])) * 1e3
    lut.UseLogScale = 1
    lut.RescaleTransferFunction(max(top * 1e-3, 1e-3), top)
    bar = simple.GetScalarBar(lut, view)
    bar.Title = "|v_n - v_(n-1)| / 2 (mm/s)"
    bar.ComponentTitle = ""
    bar.TitleColor = bar.LabelColor = [0, 0, 0]
    bar.Visibility = 1

    marker = simple.Sphere(Center=list(hot), Radius=0.35, ThetaResolution=24, PhiResolution=24)
    marker_display = simple.Show(marker, view)
    marker_display.AmbientColor = marker_display.DiffuseColor = [0.1, 0.8, 0.2]
    marker_display.Opacity = 0.5

    times = data["times"]
    label = simple.Text(
        Text=f"Two-step velocity oscillation, steps t = {times[0]:.4f} and {times[1]:.4f}; "
        f"spot at ({hot[0]:.2f}, {hot[1]:.2f}, {hot[2]:.2f}) mm"
    )
    label_display = simple.Show(label, view)
    label_display.Color = [0, 0, 0]
    label_display.FontSize = 14
    label_display.WindowLocation = "Upper Center"

    camera = view.GetActiveCamera()
    simple.ResetCamera(view)
    view.CameraFocalPoint = list(hot)
    view.CameraPosition = list(hot + 40.0 * normal)
    view.CameraViewUp = [0, 0, 1]
    simple.ResetCamera(view)
    camera.SetFocalPoint(*hot)
    simple.SaveScreenshot(f"{prefix}_overview.png", view, ImageResolution=[1600, 1200])

    marker_display.Visibility = 0
    view.CameraFocalPoint = list(hot)
    view.CameraPosition = list(hot + 6.0 * normal)
    view.CameraViewUp = [0, 0, 1]
    camera.SetViewAngle(30)
    simple.SaveScreenshot(f"{prefix}_closeup.png", view, ImageResolution=[1600, 1200])

    view.CameraPosition = list(hot - 1.5 * normal)
    view.CameraFocalPoint = list(hot)
    camera.SetViewAngle(70)
    view.CameraParallelProjection = 0
    simple.SaveScreenshot(f"{prefix}_lumen.png", view, ImageResolution=[1600, 1200])
    print("normal", normal, "spot", hot, "max sawtooth mm/s", top)


if __name__ == "__main__":
    main()
