# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
#
# SPDX-License-Identifier: MIT
"""Tests of trim_vtkhdf.py, on tiny VTKHDF output of xfsi_solver's VTKHDFWriter (written in a subprocess by
tests/test_vasp_export.py) and on a hand-made file whose chunks are smaller than a step."""

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import trim_vtkhdf  # noqa: E402
from test_vasp_export import run_writer, write_legacy_mesh  # noqa: E402

TIMES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def assert_same_steps(src, dst, k0):
    """Every step of ``dst`` has the point data of step ``k0 + k`` of ``src``, bit for bit."""
    with h5py.File(src, "r") as s, h5py.File(dst, "r") as d:
        td = d["VTKHDF/mesh/Steps/Values"][:]
        np.testing.assert_array_equal(td, s["VTKHDF/mesh/Steps/Values"][k0 : k0 + len(td)])
        assert d["VTKHDF/mesh/Steps"].attrs["NSteps"] == len(td)
        n = int(s["VTKHDF/mesh/NumberOfPoints"][0])
        for name in s["VTKHDF/mesh/PointData"]:
            so = s[f"VTKHDF/mesh/Steps/PointDataOffsets/{name}"]
            do = d[f"VTKHDF/mesh/Steps/PointDataOffsets/{name}"]
            if "VTKHDF/Steps" in d:
                np.testing.assert_array_equal(d[f"VTKHDF/Steps/PointDataOffsets/{name}"][:], do[:])
            for k in range(len(td)):
                a = s[f"VTKHDF/mesh/PointData/{name}"][so[k0 + k] : so[k0 + k] + n]
                b = d[f"VTKHDF/mesh/PointData/{name}"][do[k] : do[k] + n]
                np.testing.assert_array_equal(a, b)
        for key in ("Points", "Connectivity", "Offsets", "Types"):
            np.testing.assert_array_equal(s[f"VTKHDF/mesh/{key}"][:], d[f"VTKHDF/mesh/{key}"][:])
        return td


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("trim")
    mesh_path = root / "mesh.h5"
    write_legacy_mesh(mesh_path)
    out = root / "tiny.vtkhdf"
    run_writer(mesh_path, out, None, TIMES, 1)
    return out


@pytest.mark.parametrize("window, k0, k1", [((0.25, 0.45), 2, 3), ((0.1, 0.6), 0, 5), ((0.6, 1.0), 5, 5)])
def test_trim_writer_output(output, tmp_path, window, k0, k1):
    dst = tmp_path / "trimmed.vtkhdf"
    times = trim_vtkhdf.trim(output, dst, *window)
    np.testing.assert_allclose(times, TIMES[k0 : k1 + 1])
    assert_same_steps(output, dst, k0)
    with h5py.File(dst, "r") as d:
        assert d["VTKHDF/Steps"].attrs["NSteps"] == k1 - k0 + 1
        np.testing.assert_array_equal(d["io4dolfinx/mesh/PointData/u/Steps"][:], np.arange(k1 - k0 + 1))


def test_no_step_in_window(output, tmp_path):
    with pytest.raises(ValueError, match="No step"):
        trim_vtkhdf.trim(output, tmp_path / "t.vtkhdf", 0.7, 0.8)


def write_chunked(path, num_points, num_steps, rows):
    """A file of the writer's layout with gzip chunks of ``rows`` rows, which straddle the steps."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        m = f.create_group("VTKHDF/mesh")
        m["Points"] = rng.random((num_points, 3))
        m["Connectivity"] = np.arange(num_points)
        m["Offsets"] = np.array([0, num_points])
        m["Types"] = np.array([1], dtype=np.uint8)
        m["NumberOfPoints"] = np.full(num_steps, num_points)
        m["NumberOfCells"] = np.ones(num_steps, dtype=int)
        m["NumberOfConnectivityIds"] = np.full(num_steps, num_points)
        steps = m.create_group("Steps")
        steps.attrs["NSteps"] = num_steps
        steps["Values"] = np.arange(num_steps) * 0.5
        steps["PartOffsets"] = np.zeros(num_steps, dtype=int)
        steps.create_group("PointDataOffsets")["u"] = np.arange(num_steps) * num_points
        data = rng.random((num_steps * num_points, 3))
        m.create_group("PointData").create_dataset("u", data=data, chunks=(rows, 3), compression="gzip", shuffle=True)


@pytest.mark.parametrize("rows", [3, 7, 10, 64])
def test_chunks_straddle_steps(tmp_path, rows):
    src, dst = tmp_path / "src.vtkhdf", tmp_path / "dst.vtkhdf"
    write_chunked(src, 10, 8, rows)
    times = trim_vtkhdf.trim(src, dst, 1.0, 2.5)
    np.testing.assert_array_equal(times, [1.0, 1.5, 2.0, 2.5])
    assert_same_steps(src, dst, 2)
    with h5py.File(src, "r") as s, h5py.File(dst, "r") as d:
        u = d["VTKHDF/mesh/PointData/u"]
        assert (u.chunks, u.compression) == (s["VTKHDF/mesh/PointData/u"].chunks, "gzip")
        # Only the chunks that hold the window are copied
        assert u.shape[0] <= 4 * 10 + 2 * rows


def group_orders(f):
    """{group path: whether it tracks link creation order} of every group of an open file, the root included."""
    orders = {"/": trim_vtkhdf.tracks_order(f)}
    f.visititems(
        lambda name, item: (
            orders.update({name: trim_vtkhdf.tracks_order(item)}) if isinstance(item, h5py.Group) else None
        )
    )
    return orders


def test_creation_order_kept(output, tmp_path):
    """ParaView's VTKHDF reader reads no point data from groups that don't track creation order, as the writer's
    groups do."""
    dst = tmp_path / "trimmed.vtkhdf"
    trim_vtkhdf.trim(output, dst, 0.25, 0.45)
    with h5py.File(output, "r") as s, h5py.File(dst, "r") as d:
        source, target = group_orders(s), group_orders(d)
    assert any(source.values())
    common = source.keys() & target.keys()
    assert {k: source[k] for k in common} == {k: target[k] for k in common}
    # The source's VTKHDF/mesh/Steps is a link to VTKHDF/Steps; the copy's is a group of its own, ordered too
    assert all(target[k] for k in target.keys() - source.keys())
