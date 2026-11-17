# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

from aneurysm_qoi import DOME_NORMAL, DOME_POINT
from qoi_compare import compare, dome_offset, newton_stats, read_qoi

NAMES = ("t", "F_x", "F_y", "F_z", "p_mean", "wss_mean", "wss_max", "u_x", "u_y", "u_z", "u_n", "dV")


def write_qoi(path, t, scale=1.0):
    columns = [t] + [scale * (2.0 + np.sin(2 * np.pi * t + k)) for k in range(len(NAMES) - 1)]
    np.savetxt(path, np.column_stack(columns), header="\t".join(NAMES))
    return path


def test_compare_scaled_and_coarser_run(tmp_path):
    t_fine = np.linspace(0.0, 2.0, 2001)
    t_coarse = t_fine[::10]
    runs = {
        "ref": read_qoi(write_qoi(tmp_path / "ref.txt", t_fine)),
        "same_coarse": read_qoi(write_qoi(tmp_path / "coarse.txt", t_coarse)),
        "scaled": read_qoi(write_qoi(tmp_path / "scaled.txt", t_fine, scale=1.01)),
    }
    assert np.allclose(runs["ref"]["F"], np.linalg.norm([runs["ref"][c] for c in ("F_x", "F_y", "F_z")], axis=0))
    result = compare(runs, "ref", (1.0, 2.0))
    for q, rows in result.items():
        assert rows["ref"][3] == 0.0 and rows["ref"][4] == 0.0
        # A sine on a 10 times coarser grid, interpolated linearly: error of (dt 2 pi)^2 / 8 of its amplitude
        assert rows["same_coarse"][3] < 0.01**2 * (2 * np.pi) ** 2 / 8 + 1e-12, q
        assert rows["scaled"][3] == pytest.approx(0.01, rel=1e-9)
        assert rows["scaled"][4] == pytest.approx(0.01, rel=1e-9)
    mean, lo, hi, _, _ = result["u_n"]["ref"]
    assert lo <= mean <= hi


def test_newton_stats(tmp_path):
    # t, it, assembled: step 0.1 takes 2 iterations with one assembly, step 0.2 takes 1 iteration with a reused
    # Jacobian, step 0.3 is outside the window
    rows = [
        (0.1, 0, 0),
        (0.1, 1, 1),
        (0.1, 2, 0),
        (0.2, 0, 0),
        (0.2, 1, 0),
        (0.3, 0, 0),
        (0.3, 1, 1),
    ]
    path = tmp_path / "run_newton.txt"
    np.savetxt(path, np.array(rows, dtype=float), header="t it assembled")
    assert newton_stats(path, (0.1, 0.2)) == (2, 1.5, 2, 1)


def test_dome_offset():
    assert dome_offset(DOME_POINT) == 0.0
    assert dome_offset(DOME_POINT + 1e-4 * DOME_NORMAL) == pytest.approx(1e-4)
    tangent = np.cross(DOME_NORMAL, [1.0, 0.0, 0.0])
    assert dome_offset(DOME_POINT + 1e-4 * tangent) == pytest.approx(0.0, abs=1e-15)
