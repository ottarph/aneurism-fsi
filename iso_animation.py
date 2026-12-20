# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Frames of an animation of a velocity isosurface in the aneurysm, with the translucent lumen wall, from the VTKHDF
output of an aneurismFSI.py run (ParaView; a port of the earlier VTX script isosurfaces.py):

    pvbatch iso_animation.py <vaspx run folder> <frames dir> [--iso 0.8] [--start 0.951 --end 1.902] [--stride 4]
    ffmpeg -framerate 30 -i <frames dir>/frame.%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 iso.mp4

``<vaspx run folder>`` is a folder of vaspx_run_folder.py. The script reads from it the output files (the targets of
its wrappers' links, in the order of ``inputs.txt``), the lumen wall (the FSI and NO_SLIP facets of ``boundaries``)
and the sac sphere (``fsi_region`` of ``parameters.json``). ParaView's VTKHDF reader can't open the wrappers
themselves, but it reads the output files.

Each frame shows, in the deformed configuration:

- the isosurface |v| = ``--iso`` [m/s] of the fluid within ``--crop`` sac radii of the sac centre (P2 cells,
  displaced by u);
- the lumen wall, the P2 triangles of the FSI facets, displaced by u. Its nodes are output points, so it is moved
  with u at those points each frame, not resampled;
- the time.

Where two files overlap in time, the later one takes over from its first step, as in VaSP's reader. Frames are
numbered from 0 in time order; rerun with ``--first-frame`` and a later ``--start`` to continue a stopped render.
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
from paraview.simple import (
    Calculator,
    Contour,
    CreateView,
    ExtractCellsByRegion,
    OpenDataFile,
    PVTrivialProducer,
    SaveScreenshot,
    Show,
    Text,
    Threshold,
    WarpByVector,
    _DisableFirstRenderCameraReset,
)
from vtkmodules.numpy_interface import dataset_adapter as dsa
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import VTK_QUADRATIC_TRIANGLE, vtkCellArray, vtkUnstructuredGrid

FLUID = 1
WALL_TAGS = (4, 5)  # FSI, NO_SLIP (boundary_tags.FacetTag)


def output_files(folder):
    """The output files behind the wrappers of ``inputs.txt``, in its order."""
    files = []
    for line in (folder / "inputs.txt").read_text().split():
        with h5py.File(line, "r") as f:
            link = f["VTKHDF/mesh"].get("Points", getlink=True)
        files.append(Path(link.filename))
    return files


def wall_triangles(folder):
    """(point indices (n, 6) in VTK order, reference points) of the lumen wall's P2 triangles."""
    with h5py.File(folder / "fsi.vtkhdf", "r") as f:
        b = f["VTKHDF/mesh_boundaries"]
        n = int(b["NumberOfCells"][0])
        cells = b["Connectivity"][: int(b["NumberOfConnectivityIds"][0])].reshape(n, -1)
        tags = b["CellData/boundaries"][:n].ravel()
        points = f["VTKHDF/mesh/Points"][:]
    return cells[np.isin(tags, WALL_TAGS)], points


def wall_grid(cells, points):
    """An unstructured grid of quadratic triangles on the wall's own points (renumbered)."""
    nodes, local = np.unique(cells, return_inverse=True)
    local = local.reshape(cells.shape)
    grid = vtkUnstructuredGrid()
    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points[nodes].copy(), deep=True))
    grid.SetPoints(vtk_points)
    offsets = np.arange(0, local.size + 1, local.shape[1], dtype=np.int64)
    array = vtkCellArray()
    array.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(local.ravel().astype(np.int64), deep=True)
    )
    grid.SetCells(VTK_QUADRATIC_TRIANGLE, array)
    return grid, nodes


def schedule(files, readers, start, end, stride):
    """(file index, time) of each frame: the steps in [start, end], each from the last file that has it, every
    ``stride``-th step."""
    starts = [r.TimestepValues[0] for r in readers]
    steps = []
    for k, r in enumerate(readers):
        later = starts[k + 1] if k + 1 < len(readers) else np.inf
        steps += [(k, t) for t in r.TimestepValues if t < later - 1e-9 and start - 1e-9 <= t <= end + 1e-9]
    return steps[::stride]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="run folder of vaspx_run_folder.py")
    parser.add_argument("frames", type=Path, help="folder for frame.NNNN.png")
    parser.add_argument("--iso", type=float, default=0.8, help="|v| of the isosurface [m/s]")
    parser.add_argument("--start", type=float, default=-np.inf)
    parser.add_argument("--end", type=float, default=np.inf)
    parser.add_argument("--stride", type=int, default=1, help="every stride-th output step")
    parser.add_argument("--crop", type=float, default=2.5, help="radius of the fluid kept, in sac radii")
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, help="stop after this many frames (for a test)")
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    parser.add_argument(
        "--view", type=float, nargs=3, default=(1.0, 0.0, 0.0), help="direction from the sac centre to the camera"
    )
    parser.add_argument("--up", type=float, nargs=3, default=(0.0, 0.0, 1.0))
    parser.add_argument("--distance", type=float, default=5.5, help="camera distance in sac radii")
    args = parser.parse_args()
    folder = args.folder.resolve()
    args.frames.mkdir(parents=True, exist_ok=True)
    region = json.loads((folder / "parameters.json").read_text())["fsi_region"]
    centre, radius = np.array(region[:3]), float(region[3])

    files = output_files(folder)
    readers = [OpenDataFile(str(p)) for p in files]
    for r in readers:
        r.PointArrayStatus = ["u", "v"]
    frames = schedule(files, readers, args.start, args.end, args.stride)
    if args.max_frames:
        frames = frames[: args.max_frames]
    print(f"{len(frames)} frames from {frames[0][1]:.4f} to {frames[-1][1]:.4f} s, from {len(files)} files", flush=True)

    _DisableFirstRenderCameraReset()
    view = CreateView("RenderView")
    view.ViewSize = list(args.size)
    view.OrientationAxesVisibility = 0
    view.Background = [1.0, 1.0, 1.0]
    view.UseColorPaletteForBackground = 0
    direction = np.array(args.view) / np.linalg.norm(args.view)
    view.CameraFocalPoint = list(centre)
    view.CameraPosition = list(centre + args.distance * radius * direction)
    view.CameraViewUp = list(args.up)
    view.CameraViewAngle = 30

    # The isosurface: one pipeline per file, shown only while its file is current
    contours = []
    for r in readers:
        crop = ExtractCellsByRegion(Input=r, IntersectWith="Sphere", Extractintersected=1)
        crop.IntersectWith.Center = list(centre)
        crop.IntersectWith.Radius = args.crop * radius
        fluid = Threshold(Input=crop, Scalars=["CELLS", "cell_tags"], LowerThreshold=FLUID, UpperThreshold=FLUID)
        warped = WarpByVector(Input=fluid, Vectors=["POINTS", "u"])
        speed = Calculator(Input=warped, ResultArrayName="speed", Function="mag(v)")
        iso = Contour(Input=speed, ContourBy=["POINTS", "speed"], Isosurfaces=[args.iso], ComputeNormals=1)
        display = Show(iso, view)
        display.ColorArrayName = [None, ""]
        display.DiffuseColor = [0.85, 0.1, 0.1]
        display.AmbientColor = [0.85, 0.1, 0.1]
        display.Specular = 0.3
        display.Visibility = 0
        contours.append(display)

    cells, points = wall_triangles(folder)
    grid, nodes = wall_grid(cells, points)
    reference = points[nodes]
    wall = PVTrivialProducer()
    wall.GetClientSideObject().SetOutput(grid)
    wall_display = Show(wall, view)
    wall_display.Representation = "Surface"
    wall_display.ColorArrayName = [None, ""]
    wall_display.DiffuseColor = [0.75, 0.75, 0.78]
    wall_display.Opacity = 0.35
    label = Text(Text="")
    label_display = Show(label, view)
    label_display.WindowLocation = "Upper Left Corner"
    label_display.FontSize = 28
    label_display.Color = [0.1, 0.1, 0.1]

    t0 = time.time()
    current = None
    for i, (k, t) in enumerate(frames):
        if k != current:
            for j, display in enumerate(contours):
                display.Visibility = int(j == k)
            current = k
        readers[k].UpdatePipeline(t)
        mesh = dsa.WrapDataObject(readers[k].GetClientSideObject().GetOutputDataObject(0))
        u = mesh.PointData["u"]
        u = np.asarray(u.Arrays[0] if hasattr(u, "Arrays") else u)
        grid.GetPoints().SetData(numpy_to_vtk(reference + u[nodes], deep=True))
        grid.Modified()
        wall.MarkModified(wall)
        label.Text = f"t = {t:.4f} s    speed = {args.iso:g} m/s"
        view.ViewTime = t
        SaveScreenshot(
            str(args.frames / f"frame.{args.first_frame + i:04d}.png"), view, ImageResolution=list(args.size)
        )
        if i % 25 == 0 or i == len(frames) - 1:
            print(
                f"frame {args.first_frame + i}: t = {t:.4f}, {(time.time() - t0) / (i + 1):.2f} s per frame", flush=True
            )


if __name__ == "__main__":
    main()
