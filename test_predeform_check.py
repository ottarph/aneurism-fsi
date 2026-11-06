# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of predeform_check.py on the unit-cube mesh of test_vasp_export.py, with h5py only."""

import shutil

import h5py
import numpy as np
import pytest

from predeform_check import (
    INTERFACE_ID,
    inverse,
    mean_ratio_quality,
    quality,
    signed_volumes,
    volume_shift,
    wall_vertices,
)
from test_vasp_export import write_legacy_mesh


def regular_tetrahedron():
    x = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    return x, np.array([[0, 1, 2, 3]])


def test_mean_ratio_quality():
    x, cells = regular_tetrahedron()
    volume = signed_volumes(x, cells)
    assert mean_ratio_quality(x, cells, volume)[0] == pytest.approx(1.0)
    # Flattened towards a plane, the quality goes to 0; mirrored, the volume changes sign, not the quality
    flat = x * [1.0, 1.0, 1e-6]
    assert mean_ratio_quality(flat, cells, signed_volumes(flat, cells))[0] < 0.01
    mirrored = x * [1.0, 1.0, -1.0]
    assert signed_volumes(mirrored, cells)[0] == pytest.approx(-volume[0])


def moved_copy(path, out, displacement):
    shutil.copyfile(path, out)
    with h5py.File(out, "r+") as f:
        f["mesh/coordinates"][...] = f["mesh/coordinates"][:] + displacement(f["mesh/coordinates"][:])


@pytest.fixture
def mesh(tmp_path):
    path = tmp_path / "mesh.h5"
    write_legacy_mesh(path)
    with h5py.File(path, "r+") as f:
        # Boundary facets: the faces on the plane x = 1/3, as interface (any facet set will do)
        cells = f["mesh/topology"][:]
        x = f["mesh/coordinates"][:]
        faces = np.concatenate([cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]])
        faces = np.unique(np.sort(faces, axis=1), axis=0)
        on_plane = np.all(np.isclose(x[faces, 0], 1.0 / 3.0), axis=1)
        f["boundaries/topology"] = faces
        f["boundaries/values"] = np.where(on_plane, INTERFACE_ID, 0).astype(np.uint64)
    return path


def test_quality(tmp_path, mesh):
    small = tmp_path / "small_predeformed.h5"
    moved_copy(mesh, small, lambda x: 1e-3 * np.sin(x))
    assert quality(mesh, small)
    # Swap two vertices' coordinates: some cells turn inside out
    inverted = tmp_path / "inverted_predeformed.h5"
    shutil.copyfile(mesh, inverted)
    with h5py.File(inverted, "r+") as f:
        x = f["mesh/coordinates"][:]
        x[[0, 1]] = x[[1, 0]]
        f["mesh/coordinates"][...] = x
    assert not quality(mesh, inverted)


def write_displacement(folder, u):
    (folder / "Visualization").mkdir(parents=True)
    with h5py.File(folder / "Visualization" / "displacement.h5", "w") as f:
        f["VisualisationVector/0"] = np.zeros_like(u)
        f["VisualisationVector/1"] = u


def test_inverse(tmp_path, mesh, capsys):
    """With u_2 = u_1 at the same vertices, the predeformed mesh inflates back to the imaged one exactly,
    and with u_2 = 1.1 u_1 the error is 0.1 |u_1|."""
    with h5py.File(mesh, "r") as f:
        x = f["mesh/coordinates"][:]
    u_1 = 1e-3 * np.stack([np.sin(x[:, 1]), x[:, 0] * x[:, 2], np.ones(len(x))], axis=1)
    write_displacement(tmp_path / "first", u_1)
    predeformed = tmp_path / "mesh_predeformed.h5"
    moved_copy(mesh, predeformed, lambda x: -u_1)
    region = [0.5, 0.5, 0.5, 10.0]
    interface = wall_vertices(mesh, region)["FSI"]
    assert len(interface) > 0 and np.allclose(x[interface, 0], 1.0 / 3.0)

    write_displacement(tmp_path / "exact", u_1)
    inverse(mesh, predeformed, tmp_path / "exact", tmp_path / "first", region)
    out = capsys.readouterr().out
    assert "Warning" not in out
    assert "FSI    (" in out and "max 0.0000e+00 m" in out

    write_displacement(tmp_path / "longer", 1.1 * u_1)
    inverse(mesh, predeformed, tmp_path / "longer", tmp_path / "first", region)
    line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("solid"))
    max_u = np.linalg.norm(u_1, axis=1).max()
    assert f"max {0.1 * max_u:.4e} m" in line


def test_volume_shift(tmp_path):
    """The unit cube with n = 2: fluid for x < 1/2, and the plane x = 1/2 as the FSI wall (area 1, N = +x).
    Moving every vertex by (e, 0, 0) shifts the wall by e out of the fluid; a shear along the wall does not."""
    path = tmp_path / "mesh.h5"
    write_legacy_mesh(path, n=2)
    with h5py.File(path, "r+") as f:
        cells, x = f["mesh/topology"][:], f["mesh/coordinates"][:]
        faces = np.concatenate([cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]])
        faces = np.unique(np.sort(faces, axis=1), axis=0)
        on_plane = np.all(np.isclose(x[faces, 0], 0.5), axis=1)
        f["boundaries/topology"] = faces
        f["boundaries/values"] = np.where(on_plane, INTERFACE_ID, 0).astype(np.uint64)
    region = (0.5, 0.5, 0.5, 2.0)
    shifted = tmp_path / "shifted_predeformed.h5"
    moved_copy(path, shifted, lambda x: np.column_stack([np.full(len(x), -0.01), 0 * x[:, 1], 0 * x[:, 2]]))
    shift, area = volume_shift(path, shifted, region)
    assert area == pytest.approx(1.0)
    assert shift == pytest.approx(-0.01)
    sheared = tmp_path / "sheared_predeformed.h5"
    moved_copy(path, sheared, lambda x: np.column_stack([0 * x[:, 0], 0.05 * x[:, 2], 0.02 * x[:, 1]]))
    assert volume_shift(path, sheared, region)[0] == pytest.approx(0.0, abs=1e-15)
