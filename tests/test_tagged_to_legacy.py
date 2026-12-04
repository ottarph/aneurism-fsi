# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""tagged_to_legacy.py inverts make_tagged_mesh.py: legacy mesh -> make_tagged_mesh.py -> tagged_to_legacy.py gives
the same cells, cell markers and boundary ids, on a synthetic tube and on final_mesh_100k (if present)."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from tagged_to_legacy import FACES, write_legacy_mesh

ROOT = Path(__file__).resolve().parent.parent
LEGACY_100K = ROOT / "meshes" / "final_mesh_100k.h5"
# VaSP's ids as in aneurysm_5M_sac_c063_info.json: the inlet is 4, the outlets 2 and 3
INFO = {"inlet_id": [4], "outlet_ids": [2, 3], "solid_side_wall_id": 11, "interface_fsi_id": 22,
        "solid_outer_wall_id": 33, "fluid_volume_id": 0, "solid_volume_id": 1}


def box_tube(path, n=(4, 8, 8), length=0.01):
    """A legacy mesh of a square tube along x in a box of side ``length`` (in metres): fluid where |y - L/2| and
    |z - L/2| < L/4, solid around it. The inlet is the fluid face at x = 0, outlets 2 and 3 the halves of the one at
    x = L (y below and above L/2), the end rings the solid faces at x = 0 and L, the interface the fluid-solid faces
    and the outer wall the faces on y, z = 0, L. Its VaSP _info.json is written next to it."""
    nx, ny, nz = n
    grid = np.stack(np.meshgrid(*(np.linspace(0, 1, k + 1) for k in n), indexing="ij"), axis=-1).reshape(-1, 3)
    x = length * grid
    index = np.arange(len(grid)).reshape(nx + 1, ny + 1, nz + 1)
    cells = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = index[i:i + 2, j:j + 2, k:k + 2].reshape(-1)  # the 8 corners, (i, j, k) bits
                # Kuhn's six tetrahedra along the diagonal from corner 0 to corner 7
                for a, b in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):
                    cells.append([v[0], v[a], v[a | b], v[7]])
    cells = np.sort(np.array(cells), axis=1)
    mid = x[cells].mean(axis=1)
    fluid = np.all(np.abs(mid[:, 1:] - length / 2) < length / 4, axis=1)
    domains = np.where(fluid, 1, 2)

    faces = np.sort(cells[:, FACES].reshape(-1, 3), axis=1)
    face_cell = np.repeat(np.arange(len(cells)), 4)
    faces, inverse, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    fluid_count = np.bincount(inverse, weights=fluid[face_cell], minlength=len(faces))
    fm = x[faces].mean(axis=1)
    exterior = counts == 1
    on = lambda d, c: np.all(np.isclose(x[faces][:, :, d], c), axis=1)  # noqa: E731
    values = np.zeros(len(faces), dtype=np.int64)
    values[(counts == 2) & (fluid_count == 1)] = 22
    values[exterior & (on(1, 0) | on(1, length) | on(2, 0) | on(2, length))] = 33
    ends = exterior & (on(0, 0) | on(0, length))
    values[ends & (fluid_count == 0)] = 11
    values[ends & (fluid_count == 1) & on(0, 0)] = 4
    values[ends & (fluid_count == 1) & on(0, length) & (fm[:, 1] < length / 2)] = 2
    values[ends & (fluid_count == 1) & on(0, length) & (fm[:, 1] > length / 2)] = 3
    write_legacy_mesh(path, x, cells, domains, faces, values)
    path.with_name(path.stem + "_info.json").write_text(json.dumps(INFO))
    return path


def entity_values(path, group, x_ref):
    """{sorted vertex coordinates of each entity: value} of a legacy mesh, by coordinates so that the vertex
    order does not matter (the coordinates of the tagged mesh are those of the legacy one, unchanged)."""
    with h5py.File(path, "r") as f:
        x = f["mesh/coordinates"][:]
        topology = f[f"{group}/topology"][:]
        values = f[f"{group}/values"][:].astype(int)
    order = {tuple(p): i for i, p in enumerate(x_ref)}
    vertex = np.array([order[tuple(p)] for p in x])
    keys = np.sort(vertex[topology], axis=1)
    return {tuple(k): v for k, v in zip(keys, values, strict=True)}


def round_trip(legacy, tmp_path, *tag_args):
    tagged = tmp_path / "tagged.xdmf"
    out = tmp_path / "legacy.h5"
    run = dict(cwd=ROOT, check=True, capture_output=True, text=True)
    subprocess.run([sys.executable, "make_tagged_mesh.py", str(legacy), str(tagged), *tag_args], **run)
    subprocess.run([sys.executable, "tagged_to_legacy.py", str(tagged), str(out)], **run)
    with h5py.File(legacy, "r") as f:
        x_ref = f["mesh/coordinates"][:]
    for group in ("domains", "boundaries"):
        original, converted = entity_values(legacy, group, x_ref), entity_values(out, group, x_ref)
        assert original.keys() == converted.keys(), group
        # VaSP's id 1, a surface inside the fluid, is not in the tagged mesh
        changed = {(v, converted[k]) for k, v in original.items() if converted[k] != v}
        assert changed <= {(1, 0)}, (group, changed)
    return out


# The tube's FSI sphere (r = 6 mm about its centre) takes in the middle of the outer wall but not its corners, so that
# without plane ends RIGID holds both the end rings (192 facets) and outer wall (184), and OUTER_FREE the rest (72)
TUBE_REGION = ["0.005", "0.005", "0.005", "0.006"]


@pytest.mark.parametrize("plane_ends", ["--plane-ends", "--no-plane-ends"])
def test_round_trip_tube(tmp_path, plane_ends):
    legacy = box_tube(tmp_path / "tube.h5")
    out = round_trip(legacy, tmp_path, plane_ends, "--fsi-region", *TUBE_REGION)
    with h5py.File(out, "r") as f:
        assert f["mesh/topology"].attrs["celltype"] == b"tetrahedron"
        assert f["boundaries/topology"].attrs["celltype"] == b"triangle"
        assert np.array_equal(f["domains/topology"][:], f["mesh/topology"][:])  # as vasp_export.py requires
        assert set(np.unique(f["boundaries/values"][:])) == {0, 2, 3, 4, 11, 22, 33}


@pytest.mark.skipif(not LEGACY_100K.exists(), reason=f"{LEGACY_100K} not found")
@pytest.mark.parametrize("plane_ends", ["--plane-ends", "--no-plane-ends"])
def test_round_trip_100k(tmp_path, plane_ends):
    round_trip(LEGACY_100K, tmp_path, plane_ends)
