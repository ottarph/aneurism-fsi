"""Render the wall's two-step velocity oscillation from follower_nan_extract.py's npz, with pvpython.

Usage: pvpython follower_sawtooth.py <extract.npz> <output prefix>

Writes <prefix>_overview.png (the whole wall, translucent, with the rigid end rings grey and the wall where the
sawtooth amplitude exceeds 1 mm/s opaque, the spot marked) and <prefix>_cutaway.png (the wall around the spot, the
far side of the vessel cut away, seen from inside the lumen), coloured by the sawtooth amplitude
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
    wrapped.PointData.append(np.linalg.norm(data["u"], axis=1) * 1e3, "|u| (mm)")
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
    top = float(np.nanmax(data["sawtooth"])) * 1e3
    times = data["times"]

    view = simple.CreateView("RenderView")
    view.ViewSize = [1600, 1200]
    view.OrientationAxesVisibility = 1
    view.Background = [1, 1, 1]
    view.UseColorPaletteForBackground = 0
    lut = simple.GetColorTransferFunction("sawtoothmms")
    lut.ApplyPreset("Inferno", True)
    lut.UseLogScale = 1
    lut.RescaleTransferFunction(max(top * 1e-3, 1e-3), top)
    bar = simple.GetScalarBar(lut, view)
    bar.Title = "|v_n - v_(n-1)| / 2 (mm/s)"
    bar.ComponentTitle = ""
    bar.TitleColor = bar.LabelColor = [0, 0, 0]

    def colour(display):
        simple.ColorBy(display, ("POINTS", "sawtooth (mm/s)"))
        display.LookupTable = lut
        display.SetScalarBarVisibility(view, True)

    def title(text):
        label = simple.Text(Text=text)
        label_display = simple.Show(label, view)
        label_display.Color = [0, 0, 0]
        label_display.FontSize = 14
        label_display.WindowLocation = "Upper Center"
        return label

    # Overview: translucent wall, rigid rings (u = 0) grey, the oscillating patch opaque, the spot marked.
    wall = simple.Show(surface, view)
    wall.DiffuseColor = wall.AmbientColor = [0.75, 0.75, 0.75]
    wall.ColorArrayName = ["POINTS", ""]
    wall.Opacity = 0.15
    rigid = simple.Threshold(Input=surface, Scalars=["POINTS", "|u| (mm)"], LowerThreshold=-1, UpperThreshold=1e-9)
    rigid_display = simple.Show(rigid, view)
    rigid_display.ColorArrayName = ["POINTS", ""]
    rigid_display.DiffuseColor = rigid_display.AmbientColor = [0.35, 0.35, 0.35]
    rigid_display.Opacity = 0.6
    patch = simple.Threshold(
        Input=surface, Scalars=["POINTS", "sawtooth (mm/s)"], LowerThreshold=1.0, UpperThreshold=1e9
    )
    patch_display = simple.Show(patch, view)
    colour(patch_display)
    marker = simple.Sphere(Center=list(hot), Radius=1.2, ThetaResolution=24, PhiResolution=24)
    marker_display = simple.Show(marker, view)
    marker_display.DiffuseColor = marker_display.AmbientColor = [0.1, 0.7, 0.2]
    marker_display.Opacity = 0.6
    label = title(
        f"Wall velocity flipping sign every step (t = {times[0]:.4f}, {times[1]:.4f}): opaque where > 1 mm/s; "
        f"grey = rigid end rings; green = spot at ({hot[0]:.2f}, {hot[1]:.2f}, {hot[2]:.2f}) mm"
    )
    view.CameraFocalPoint = list(hot)
    view.CameraPosition = list(hot + 40.0 * normal)
    view.CameraViewUp = [0, 0, 1]
    simple.ResetCamera(view)
    simple.SaveScreenshot(f"{prefix}_overview.png", view, ImageResolution=[1600, 1200])
    for proxy in (surface, rigid, patch, marker, label):
        simple.Hide(proxy, view)

    # Cut-away: keep the wall within 6 mm of the spot, on the spot's side of a plane 1 mm into the lumen,
    # and look at it from inside the lumen.
    box = simple.Clip(Input=surface, ClipType="Sphere")
    box.ClipType.Center = list(hot)
    box.ClipType.Radius = 6.0
    box.Invert = 1
    cut = simple.Clip(Input=box, ClipType="Plane")
    cut.ClipType.Origin = list(hot - 1.0 * normal)
    cut.ClipType.Normal = list(normal)
    cut.Invert = 0
    elastic_cut = simple.Threshold(Input=cut, Scalars=["POINTS", "|u| (mm)"], LowerThreshold=1e-9, UpperThreshold=1e9)
    elastic_cut.ThresholdMethod = "Between"
    cut_display = simple.Show(elastic_cut, view)
    colour(cut_display)
    rigid_cut = simple.Threshold(Input=cut, Scalars=["POINTS", "|u| (mm)"], LowerThreshold=-1, UpperThreshold=1e-9)
    rigid_cut_display = simple.Show(rigid_cut, view)
    rigid_cut_display.ColorArrayName = ["POINTS", ""]
    rigid_cut_display.DiffuseColor = rigid_cut_display.AmbientColor = [0.45, 0.45, 0.45]
    title(
        f"Seen from inside the lumen, far wall cut away: |v_n - v_(n-1)| / 2 at t = {times[1]:.4f} "
        f"(max {top:.0f} mm/s); grey = rigid end ring of outlet 1"
    )
    view.CameraFocalPoint = list(hot)
    view.CameraPosition = list(hot - 9.0 * normal)
    view.CameraViewUp = [0, 0, 1]
    view.CameraViewAngle = 40
    simple.SaveScreenshot(f"{prefix}_cutaway.png", view, ImageResolution=[1600, 1200])
    print("normal", normal, "spot", hot, "max sawtooth mm/s", top)


if __name__ == "__main__":
    main()
