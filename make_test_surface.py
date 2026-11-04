# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Write a synthetic vessel surface for testing the VaSP mesh input: a parent vessel with a sidewall sac that
splits into three daughter branches, as an open STL surface in mm with flat openings.

    python make_test_surface.py meshes/vasp/trifurcation/trifurcation.stl

Run it in the VaSP environment (it needs vtk and vmtk), then mesh the surface there with, for example,

    vasp-generate-mesh -i trifurcation.stl -m diameter -c 2.5 -viz False -sch5 0.001 -nbf 1 -nbs 1

The surface is the zero level set of a smooth union of capsules (the vessels) and a sphere (the sac), sampled on
a grid and cut flat at the openings. The inlet is the largest opening, along -z from the origin.
"""

import argparse

import numpy as np
import vtk
from vmtk import vmtkscripts
from vtk.util import numpy_support

# Vessels as (start, end, radius) in mm. The parent runs up the z-axis and splits at z = 20.
PARENT = ((0.0, 0.0, -2.0), (0.0, 0.0, 20.0), 2.0)
BRANCHES = (
    ((0.0, 0.0, 20.0), (12.0, 0.0, 32.0), 1.5),
    ((0.0, 0.0, 20.0), (-6.0, 10.4, 32.0), 1.3),
    ((0.0, 0.0, 20.0), (-6.0, -10.4, 32.0), 1.1),
)
# The sidewall sac on the parent, in mm
SAC_CENTER = (3.2, 0.0, 10.0)
SAC_RADIUS = 2.6
# Blending width of the smooth union, in mm
BLEND = 0.6
# The openings are cut this far (in mm) inside the end of each vessel, where the vessel is a straight tube.
CUT_INSET = 1.5


def capsule_distance(points, start, end, radius):
    start, end = np.asarray(start), np.asarray(end)
    axis = end - start
    s = np.clip((points - start) @ axis / (axis @ axis), 0.0, 1.0)
    return np.linalg.norm(points - (start + s[:, None] * axis), axis=1) - radius


def smooth_min(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def openings():
    """(point, outward normal) of the cut plane of each opening, the inlet first."""
    start, end, _ = PARENT
    cuts = [(np.asarray(start) + CUT_INSET * np.array([0, 0, 1.0]), np.array([0, 0, -1.0]))]
    for b_start, b_end, _ in BRANCHES:
        direction = np.asarray(b_end) - np.asarray(b_start)
        direction /= np.linalg.norm(direction)
        cuts.append((np.asarray(b_end) - CUT_INSET * direction, direction))
    return cuts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outfile", help="output .stl file")
    parser.add_argument("--spacing", type=float, default=0.1, help="grid spacing of the level set in mm")
    parser.add_argument("--edge-length", type=float, default=0.3, help="edge length of the surface in mm")
    args = parser.parse_args()

    lo, hi = np.array([-12.0, -15.0, -5.0]), np.array([16.0, 15.0, 36.0])
    shape = np.ceil((hi - lo) / args.spacing).astype(int) + 1
    axes = [lo[i] + args.spacing * np.arange(shape[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    dist = capsule_distance(grid, *PARENT)
    for branch in BRANCHES:
        dist = smooth_min(dist, capsule_distance(grid, *branch), BLEND)
    dist = smooth_min(dist, np.linalg.norm(grid - np.asarray(SAC_CENTER), axis=1) - SAC_RADIUS, BLEND)
    # Cut the vessels flat at the openings, which closes them with flat caps
    for point, normal in openings():
        dist = np.maximum(dist, (grid - point) @ normal)

    image = vtk.vtkImageData()
    image.SetDimensions(*shape)
    image.SetOrigin(*lo)
    image.SetSpacing(args.spacing, args.spacing, args.spacing)
    # vtkImageData is x-fastest, the grid above is z-fastest
    values = dist.reshape(shape).transpose(2, 1, 0).ravel()
    image.GetPointData().SetScalars(numpy_support.numpy_to_vtk(values, deep=True))

    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, 0.0)
    contour.Update()

    # The level set has grid-aligned, partly degenerate triangles, on which VMTK's centerlines fail, so the
    # closed surface is remeshed to near-equilateral triangles
    remesh = vmtkscripts.vmtkSurfaceRemeshing()
    remesh.Surface = contour.GetOutput()
    remesh.ElementSizeMode = "edgelength"
    remesh.TargetEdgeLength = args.edge_length
    remesh.Execute()
    closed = remesh.Surface

    # Open the vessels by removing the cap triangles: those near a cut plane and facing along its normal
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(closed)
    normals.ComputeCellNormalsOn()
    normals.ComputePointNormalsOff()
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()
    normals.Update()
    with_normals = normals.GetOutput()
    cell_normals = numpy_support.vtk_to_numpy(with_normals.GetCellData().GetNormals())
    centers = vtk.vtkCellCenters()
    centers.SetInputData(with_normals)
    centers.Update()
    cell_centers = numpy_support.vtk_to_numpy(centers.GetOutput().GetPoints().GetData())
    cap = np.zeros(len(cell_normals), dtype=bool)
    for point, normal in openings():
        cap |= (np.abs((cell_centers - point) @ normal) < 0.5 * args.edge_length) & (cell_normals @ normal > 0.9)
    keep = vtk.vtkIdTypeArray()
    for i in np.flatnonzero(~cap):
        keep.InsertNextValue(int(i))
    selection_node = vtk.vtkSelectionNode()
    selection_node.SetFieldType(vtk.vtkSelectionNode.CELL)
    selection_node.SetContentType(vtk.vtkSelectionNode.INDICES)
    selection_node.SetSelectionList(keep)
    selection = vtk.vtkSelection()
    selection.AddNode(selection_node)
    extract = vtk.vtkExtractSelection()
    extract.SetInputData(0, with_normals)
    extract.SetInputData(1, selection)
    geometry = vtk.vtkGeometryFilter()
    geometry.SetInputConnection(extract.GetOutputPort())
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(geometry.GetOutputPort())
    clean.Update()
    out = clean.GetOutput()

    writer = vtk.vtkSTLWriter()
    writer.SetInputData(out)
    writer.SetFileName(args.outfile)
    writer.SetFileTypeToBinary()
    writer.Write()

    quality = vtk.vtkMeshQuality()
    quality.SetInputData(out)
    quality.SetTriangleQualityMeasureToAspectRatio()
    quality.Update()
    max_aspect = quality.GetOutput().GetCellData().GetArray("Quality").GetRange()[1]
    non_manifold = vtk.vtkFeatureEdges()
    non_manifold.SetInputData(out)
    non_manifold.BoundaryEdgesOff()
    non_manifold.FeatureEdgesOff()
    non_manifold.ManifoldEdgesOff()
    non_manifold.NonManifoldEdgesOn()
    non_manifold.Update()

    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(out)
    edges.BoundaryEdgesOn()
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.NonManifoldEdgesOff()
    loops = vtk.vtkPolyDataConnectivityFilter()
    loops.SetInputConnection(edges.GetOutputPort())
    loops.SetExtractionModeToAllRegions()
    loops.Update()
    print(
        f"Wrote {args.outfile}: {out.GetNumberOfCells()} triangles, {loops.GetNumberOfExtractedRegions()} openings, "
        f"maximum aspect ratio {max_aspect:.2f}, {non_manifold.GetOutput().GetNumberOfCells()} non-manifold edges"
    )


if __name__ == "__main__":
    main()
