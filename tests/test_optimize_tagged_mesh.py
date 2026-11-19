# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of optimize_tagged_mesh.py on the two-domain box of test_refine_tagged_mesh.py, with its interior vertices
moved at random to make poor cells. Serial, as the script."""

import json
import subprocess
import sys
from pathlib import Path

import dolfinx
import numpy as np
import pytest
from mpi4py import MPI

from boundary_tags import CellTag, FacetTag, tag_info_path
from meshread import write_xdmf
from optimize_tagged_mesh import angle_summary, check_optimized, dihedral_angles, optimize, tagged_triangles
from refine_tagged_mesh import read_tagged_mesh
from test_refine_tagged_mesh import two_domain_box

ROOT = Path(__file__).resolve().parent.parent


def distorted_box(n=4, amplitude=0.4, seed=1):
    """The two-domain box with every vertex off the boundary and off the interface x = 1/2 moved by up to
    ``amplitude`` times the grid spacing in each direction."""
    mesh, ct, ft = two_domain_box(n)
    x = mesh.geometry.x
    inside = np.all((x > 1e-12) & (x < 1 - 1e-12), axis=1) & ~np.isclose(x[:, 0], 0.5)
    rng = np.random.default_rng(seed)
    x[inside] += rng.uniform(-amplitude, amplitude, size=(inside.sum(), 3)) / n
    return mesh, ct, ft


def test_dihedral_angles_of_known_tetrahedra():
    regular = np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    low, high = dihedral_angles(regular, np.array([[0, 1, 2, 3]]))
    assert low[0] == pytest.approx(np.degrees(np.arccos(1 / 3)))
    assert high[0] == pytest.approx(low[0])
    corner = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    low, high = dihedral_angles(corner, np.array([[0, 1, 2, 3]]))
    assert low[0] == pytest.approx(np.degrees(np.arccos(1 / np.sqrt(3))))
    assert high[0] == pytest.approx(90.0)


def test_optimize_improves_angles_and_keeps_surfaces():
    mesh, ct, ft = distorted_box()
    before = angle_summary(mesh, ct)
    assert all(s["degenerate"] == 0 for s in before.values())
    # Both domains start with cells below 15 degrees (11.9 and 3.5 degrees at the smallest)
    assert all(s["<15"] > 0 for s in before.values())
    new_mesh, new_ct, new_ft = optimize(mesh, ct, ft, verbosity=0)
    after = angle_summary(new_mesh, new_ct)
    for tag in (CellTag.FLUID, CellTag.SOLID):
        assert after[tag]["<15"] == 0
        assert after[tag]["min_angle"] > before[tag]["min_angle"]
        assert after[tag]["volume"] == pytest.approx(before[tag]["volume"], rel=1e-12)
    assert check_optimized(mesh, ct, ft, new_mesh, new_ct, new_ft) == []
    # The interface is still tagged and still lies between the domains
    for tag in (FacetTag.FSI, FacetTag.NO_SLIP):
        assert (new_ft.values == tag).sum() == (ft.values == tag).sum()


def test_check_catches_changed_surface():
    mesh, ct, ft = distorted_box()
    new_mesh, new_ct, new_ft = optimize(mesh, ct, ft, verbosity=0)
    # Move one vertex of the inlet (x = 0) inward: an inlet triangle changes and a volume changes
    x = new_mesh.geometry.x
    on_inlet = np.flatnonzero(np.isclose(x[:, 0], 0.0) & np.all((x[:, 1:] > 0.1) & (x[:, 1:] < 0.9), axis=1))
    x[on_inlet[0], 0] = 0.05
    failures = check_optimized(mesh, ct, ft, new_mesh, new_ct, new_ft)
    assert any(f.startswith(f"facet tag {int(FacetTag.INLET)}") for f in failures)
    assert any("volume" in f for f in failures)


def test_tagged_triangles_ignores_numbering():
    mesh, ct, ft = two_domain_box()
    new_mesh, new_ct, new_ft = optimize(mesh, ct, ft, methods=(), verbosity=0)
    assert tagged_triangles(new_mesh, new_ft) == tagged_triangles(mesh, ft)


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="the script runs on one process")
def test_script_writes_and_checks(tmp_path):
    mesh, ct, ft = distorted_box()
    source, optimized = tmp_path / "box_tagged.xdmf", tmp_path / "box_opt_tagged.xdmf"
    write_xdmf(str(source), mesh, ft, ct)
    tag_info_path(source).write_text(json.dumps({"fsi_center": [0.5, 0.25, 0.5]}))
    out = subprocess.run(
        [sys.executable, str(ROOT / "optimize_tagged_mesh.py"), str(source), str(optimized)],
        check=True, capture_output=True, text=True, cwd=ROOT,
    ).stdout
    assert "checked: tagged surfaces unchanged" in out
    assert json.loads(tag_info_path(optimized).read_text()) == {"fsi_center": [0.5, 0.25, 0.5]}
    new_mesh, new_ct, new_ft = read_tagged_mesh(optimized)
    assert check_optimized(mesh, ct, ft, new_mesh, new_ct, new_ft) == []
    assert np.array_equal(np.unique(new_ct.values), [CellTag.FLUID, CellTag.SOLID])
    assert dolfinx.mesh.exterior_facet_indices(new_mesh.topology).size > 0
