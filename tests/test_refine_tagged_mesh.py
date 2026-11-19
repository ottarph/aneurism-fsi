# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of refine_tagged_mesh.py on a two-domain box: fluid for x < 1/2, solid for x > 1/2, the facets between
them tagged FSI (y < 1/2) and no-slip, the inlet at x = 0 and the outer wall at x = 1. Serial, as the script."""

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
from refine_tagged_mesh import (
    check_refined,
    domain_volumes,
    interface_facet_tags,
    quality_summary,
    read_tagged_mesh,
    refine_domain,
)

ROOT = Path(__file__).resolve().parent.parent


def two_domain_box(n=4):
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_SELF, n, n, n)
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(n_cells, dtype=np.int32))
    cell_values = np.where(midpoints[:, 0] < 0.5, CellTag.FLUID, CellTag.SOLID).astype(np.int32)
    cell_tags = dolfinx.mesh.meshtags(mesh, tdim, np.arange(n_cells, dtype=np.int32), cell_values)
    cell_tags.name = "cell_tags"

    mesh.topology.create_connectivity(tdim - 1, tdim)
    fluid = dolfinx.mesh.compute_incident_entities(mesh.topology, cell_tags.find(CellTag.FLUID), tdim, tdim - 1)
    solid = dolfinx.mesh.compute_incident_entities(mesh.topology, cell_tags.find(CellTag.SOLID), tdim, tdim - 1)
    interface = np.intersect1d(fluid, solid)
    y = dolfinx.mesh.compute_midpoints(mesh, tdim - 1, interface)[:, 1]
    inlet = dolfinx.mesh.locate_entities_boundary(mesh, tdim - 1, lambda x: np.isclose(x[0], 0.0))
    outer = dolfinx.mesh.locate_entities_boundary(mesh, tdim - 1, lambda x: np.isclose(x[0], 1.0))
    facets = np.concatenate([interface, inlet, outer])
    values = np.concatenate(
        [
            np.where(y < 0.5, FacetTag.FSI, FacetTag.NO_SLIP),
            np.full(len(inlet), FacetTag.INLET),
            np.full(len(outer), FacetTag.OUTER_FREE),
        ]
    ).astype(np.int32)
    order = np.argsort(facets)
    facet_tags = dolfinx.mesh.meshtags(mesh, tdim - 1, facets[order], values[order])
    facet_tags.name = "facet_tags"
    return mesh, cell_tags, facet_tags


def count(tags, value):
    return int((tags.values == value).sum())


def test_refine_fluid_splits_fluid_cells_and_wall_facets():
    mesh, ct, ft = two_domain_box()
    refined, rct, rft = refine_domain(mesh, ct, ft)
    # Every fluid edge is split, so each fluid cell becomes 8 and each facet with all its edges split becomes 4
    assert count(rct, CellTag.FLUID) == 8 * count(ct, CellTag.FLUID)
    assert count(rct, CellTag.SOLID) > count(ct, CellTag.SOLID)
    for tag in (FacetTag.INLET, FacetTag.FSI, FacetTag.NO_SLIP):
        assert count(rft, tag) == 4 * count(ft, tag)
    # No fluid edge reaches x = 1, but Plaza may split outer facets to keep the mesh conforming
    assert count(rft, FacetTag.OUTER_FREE) >= count(ft, FacetTag.OUTER_FREE)
    assert check_refined(mesh, ct, ft, refined, rct, rft) == []


def test_refine_solid_domain():
    mesh, ct, ft = two_domain_box()
    refined, rct, rft = refine_domain(mesh, ct, ft, domain=CellTag.SOLID)
    assert count(rct, CellTag.SOLID) == 8 * count(ct, CellTag.SOLID)
    assert count(rft, FacetTag.OUTER_FREE) == 4 * count(ft, FacetTag.OUTER_FREE)
    assert check_refined(mesh, ct, ft, refined, rct, rft) == []


def test_quality_and_volumes():
    mesh, ct, ft = two_domain_box()
    volumes = domain_volumes(mesh, ct)
    assert volumes == pytest.approx({CellTag.FLUID: 0.5, CellTag.SOLID: 0.5})
    summary = quality_summary(mesh, ct)
    assert set(summary) == {CellTag.FLUID, CellTag.SOLID}
    for s in summary.values():
        assert 0 < s["q_min"] <= s["q_median"] <= 1
        assert s["q<0.1"] == 0
    assert interface_facet_tags(mesh, ct, ft) == {FacetTag.FSI: 16, FacetTag.NO_SLIP: 16}


def test_check_catches_wrong_tags():
    mesh, ct, ft = two_domain_box()
    refined, rct, rft = refine_domain(mesh, ct, ft)
    # Swap the tags of a fluid and a solid cell next to the interface
    swapped = rct.values.copy()
    fluid, solid = rct.find(CellTag.FLUID)[0], rct.find(CellTag.SOLID)[0]
    swapped[fluid], swapped[solid] = CellTag.SOLID, CellTag.FLUID
    bad_ct = dolfinx.mesh.meshtags(refined, 3, rct.indices, swapped)
    failures = check_refined(mesh, ct, ft, refined, bad_ct, rft)
    assert any("another cell tag" in f for f in failures)
    # Drop the tag of an FSI facet
    keep = rft.indices != rft.find(FacetTag.FSI)[0]
    bad_ft = dolfinx.mesh.meshtags(refined, 2, rft.indices[keep], rft.values[keep])
    assert any("not only FSI and no-slip" in f for f in check_refined(mesh, ct, ft, refined, rct, bad_ft))


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="the script runs on one process")
def test_script_writes_and_checks(tmp_path):
    mesh, ct, ft = two_domain_box()
    source, refined = tmp_path / "box_tagged.xdmf", tmp_path / "box_rfluid_tagged.xdmf"
    write_xdmf(str(source), mesh, ft, ct)
    tag_info_path(source).write_text(json.dumps({"fsi_center": [0.5, 0.25, 0.5]}))

    run = [sys.executable, str(ROOT / "refine_tagged_mesh.py"), str(source), str(refined)]
    out = subprocess.run(run, check=True, capture_output=True, text=True, cwd=ROOT).stdout
    assert "tags checked" in out
    assert json.loads(tag_info_path(refined).read_text()) == {"fsi_center": [0.5, 0.25, 0.5]}

    new, nct, nft = read_tagged_mesh(refined)
    assert count(nct, CellTag.FLUID) == 8 * count(ct, CellTag.FLUID)
    assert count(nft, FacetTag.FSI) == 4 * count(ft, FacetTag.FSI)
    out = subprocess.run(run + ["--check-only"], check=True, capture_output=True, text=True, cwd=ROOT).stdout
    assert "tags checked" in out
