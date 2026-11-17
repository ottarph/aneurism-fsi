# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of predeform_iterate.py on the unit-cube mesh of test_predeform_check.py, with h5py only."""

import h5py
import numpy as np
import pytest

from predeform_check import read_mesh
from predeform_iterate import (
    COORDINATE_DATASETS,
    fsi_facets,
    relaxed_update,
    residual_norms,
    update,
    write_coordinates,
)
from test_predeform_check import mesh, write_displacement  # noqa: F401 (the fixture)

REGION = [0.5, 0.5, 0.5, 10.0]


def with_all_coordinates(path):
    """The mesh as VaSP writes it, with the coordinates in all three groups."""
    with h5py.File(path, "r+") as f:
        f["boundaries/coordinates"] = f["mesh/coordinates"][:]
    return path


def coordinates(path):
    with h5py.File(path, "r") as f:
        return {name: f[name][:] for name in COORDINATE_DATASETS}


def test_relaxed_update():
    rng = np.random.default_rng(0)
    x, X_k, u_k = (rng.standard_normal((5, 3)) for _ in range(3))
    # omega = 1 is vasp-predeform-mesh's x - u_k, whatever X_k is
    np.testing.assert_allclose(relaxed_update(x, X_k, u_k), x - u_k, atol=1e-15)
    # omega = 0 keeps X_k; in between, a convex combination of the two
    np.testing.assert_array_equal(relaxed_update(x, X_k, u_k, 0.0), X_k)
    np.testing.assert_allclose(relaxed_update(x, X_k, u_k, 0.25), 0.75 * X_k + 0.25 * (x - u_k), atol=1e-15)
    # A fixed point, X + u(X) = x, stays put for any omega, with no residual
    np.testing.assert_allclose(relaxed_update(x, x - u_k, u_k, 0.6), x - u_k, atol=1e-15)
    np.testing.assert_allclose(residual_norms(x, x - u_k, u_k), 0.0, atol=1e-15)


def test_update_files(tmp_path, mesh, capsys):  # noqa: F811
    """The update writes X_k + omega (x - X_k - u_k) in all three coordinate datasets of a copy of the imaged
    mesh, keeps everything else, and prints the residual of X_k relative to max |u_0|."""
    imaged = with_all_coordinates(mesh)
    x, _, _ = read_mesh(imaged)
    u_0 = 1e-3 * np.stack([np.sin(x[:, 1]), x[:, 0] * x[:, 2], np.ones(len(x))], axis=1)
    write_displacement(tmp_path / "first", u_0)

    # Iteration 0 from the imaged mesh with omega = 1: vasp-predeform-mesh's result, x - u_0
    X_1 = tmp_path / "X_1.h5"
    max_error, mean_error = update(imaged, imaged, tmp_path / "first", X_1, 1.0, tmp_path / "first", REGION)
    # The residual of X_0 = x is u_0 itself, here over the FSI wall, the vertices on the plane x = 1/3
    on_wall = np.linalg.norm(u_0[np.isclose(x[:, 0], 1.0 / 3.0)], axis=1)
    max_u_0 = np.linalg.norm(u_0, axis=1).max()
    assert max_error == pytest.approx(on_wall.max() / max_u_0)
    assert mean_error == pytest.approx(on_wall.mean() / max_u_0)
    for name, value in coordinates(X_1).items():
        np.testing.assert_allclose(value, x - u_0, atol=1e-15, err_msg=name)
    with h5py.File(imaged, "r") as a, h5py.File(X_1, "r") as b:
        for name in ("mesh/topology", "domains/topology", "domains/values", "boundaries/topology", "boundaries/values"):
            np.testing.assert_array_equal(a[name][:], b[name][:])

    # Iteration 1, relaxed: X_1 inflates by 1.2 u_0, 0.2 u_0 too far
    write_displacement(tmp_path / "second", 1.2 * u_0)
    X_2 = tmp_path / "X_2.h5"
    capsys.readouterr()
    max_error, _ = update(imaged, X_1, tmp_path / "second", X_2, 0.5, tmp_path / "first", REGION)
    out = capsys.readouterr().out
    assert max_error == pytest.approx(0.2 * on_wall.max() / max_u_0)
    assert "omega = 0.5" in out and "FSI facets" in out
    for name, value in coordinates(X_2).items():
        np.testing.assert_allclose(value, (x - u_0) + 0.5 * (-0.2 * u_0), atol=1e-15, err_msg=name)


def test_update_checks(tmp_path, mesh):  # noqa: F811
    x, _, _ = read_mesh(mesh)
    write_displacement(tmp_path / "p2", np.zeros((len(x) + 1, 3)))
    with pytest.raises(ValueError, match="save-deg 1"):
        update(mesh, mesh, tmp_path / "p2", tmp_path / "out.h5", fsi_region=REGION)

    other = tmp_path / "other.h5"
    with h5py.File(mesh, "r") as src, h5py.File(other, "w") as dst:
        for name in src:
            src.copy(src[name], dst, name=name)
        cells = dst["mesh/topology"][:]
        cells[0, [0, 1]] = cells[0, [1, 0]]
        dst["mesh/topology"][...] = cells
    write_displacement(tmp_path / "u", np.zeros_like(x))
    with pytest.raises(ValueError, match="cells"):
        update(mesh, other, tmp_path / "u", tmp_path / "out.h5", fsi_region=REGION)


def test_fsi_facets(tmp_path, mesh):  # noqa: F811
    """A facet leaves the FSI region when its midpoint moves out of the sphere."""
    x, _, _ = read_mesh(mesh)
    with h5py.File(mesh, "r") as f:
        facets = f["boundaries/topology"][:]
    # The interface plane x = 1/3, cut by a sphere around (1/3, 0, 0) through the midpoints of the second
    # nearest facets
    on_plane = fsi_facets(mesh, REGION)
    assert np.count_nonzero(on_plane) > 0
    centre = np.array([1.0 / 3.0, 0.0, 0.0])
    distance = np.linalg.norm(x[facets].mean(axis=1) - centre, axis=1)
    nearest, second = np.unique(distance[on_plane])[:2]
    region = [*centre, second]
    np.testing.assert_array_equal(fsi_facets(mesh, region), on_plane & (distance <= second))

    # Move every vertex 1e-6 away from the centre: the facets on the sphere leave, the nearest ones stay
    moved = tmp_path / "moved.h5"
    offset = x - centre
    write_coordinates(mesh, moved, x + 1e-6 * offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-12))
    np.testing.assert_array_equal(fsi_facets(moved, region), on_plane & (distance <= nearest))
