# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of transfer_displacement.py on box meshes split into a fluid half (x < 1/2) and a solid half."""

import dolfinx
import h5py
import numpy as np
import pytest
from mpi4py import MPI

from predeform_check import FLUID_ID, SOLID_ID, last_displacement, read_mesh
from transfer_displacement import transfer


def write_box(path, n, scale=1.0):
    """A legacy mesh of the unit box with n cells per side (scaled by ``scale`` about its centre): fluid where
    the cell's centroid has x < 1/2, solid elsewhere."""
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_SELF, n, n, n)
    x = mesh.geometry.x.copy()
    cells = mesh.geometry.dofmaps[0].astype(np.int64)
    domains = np.where(x[cells].mean(axis=1)[:, 0] < 0.5, FLUID_ID, SOLID_ID).astype(np.uint64)
    x = 0.5 + scale * (x - 0.5)
    with h5py.File(path, "w") as f:
        f["mesh/coordinates"] = x
        f["mesh/topology"] = cells
        f["domains/values"] = domains
    return path


def linear(x):
    return 1e-3 * (x @ np.array([[1.0, 0.5, 0.0], [0.0, 2.0, -1.0], [0.3, 0.0, 1.0]]) + [0.1, -0.2, 0.3])


def coarse_inflation(tmp_path):
    coarse = write_box(tmp_path / "coarse.h5", 4)
    x, _, _ = read_mesh(coarse)
    folder = tmp_path / "coarse_export" / "Visualization"
    folder.mkdir(parents=True)
    with h5py.File(folder / "displacement.h5", "w") as f:
        f["VisualisationVector/0"] = np.zeros_like(x)
        f["VisualisationVector/1"] = linear(x)
    return coarse, tmp_path / "coarse_export"


def parts(path):
    x, cells, domains = read_mesh(path)
    solid = np.unique(cells[domains == SOLID_ID])
    fluid = np.unique(cells[domains == FLUID_ID])
    return x, solid, np.intersect1d(solid, fluid), np.setdiff1d(fluid, solid)


def test_linear_displacement_is_transferred_exactly(tmp_path, capsys):
    """A displacement linear on the coarse solid is reproduced at every fine solid vertex, and the fluid extension
    takes it on the interface and 0 on the rest of the fluid boundary."""
    coarse, export = coarse_inflation(tmp_path)
    fine = write_box(tmp_path / "fine.h5", 8)
    u = transfer(coarse, export, fine, tmp_path / "fine_export")
    x, solid, interface, fluid_only = parts(fine)
    np.testing.assert_allclose(u[solid], linear(x[solid]), atol=1e-14)
    # The export holds the same field, read as the predeformation reads it
    np.testing.assert_array_equal(last_displacement(tmp_path / "fine_export"), u)
    # The fluid boundary away from the interface (the box faces of the fluid half) is fixed
    on_box = np.any(np.isclose(x[fluid_only], 0.0) | np.isclose(x[fluid_only], 1.0), axis=1)
    assert np.count_nonzero(on_box) > 0
    np.testing.assert_allclose(u[fluid_only[on_box]], 0.0, atol=1e-14)
    # Inside, the harmonic extension stays between the boundary values, component by component
    inner = fluid_only[~on_box]
    bound = np.abs(linear(x[interface])).max(axis=0)
    assert np.all(np.abs(u[inner]) <= bound + 1e-12)
    assert "0 outside the coarse solid" in capsys.readouterr().out


def test_vertices_outside_the_coarse_solid(tmp_path, capsys):
    """Fine solid vertices outside the coarse solid take the linear extension of the nearest cell, which is exact for
    a linear field; ``max_outside`` stops the transfer if one is too far out."""
    coarse, export = coarse_inflation(tmp_path)
    fine = write_box(tmp_path / "fine.h5", 6, scale=1.01)
    u = transfer(coarse, export, fine, tmp_path / "fine_export")
    x, solid, _, _ = parts(fine)
    np.testing.assert_allclose(u[solid], linear(x[solid]), atol=1e-12)
    out = capsys.readouterr().out
    # Every fine vertex on the outer box faces is out; the farthest, a corner, by 0.005 sqrt(3), printed as if in metres
    assert "121 outside the coarse solid, at most 8660.25 µm" in out
    with pytest.raises(ValueError, match="outside the coarse solid"):
        transfer(coarse, export, fine, tmp_path / "again", max_outside=1e-3)
