"""The option handling of aneurismFSI.solve that needs no mesh: the dt scaling of the absolute tolerances and the
checks of the interface Jacobian options, which raise before the mesh is read."""

import pytest

from aneurismFSI import (
    DEFAULT_DIRECT_SOLVER_OPTIONS,
    DEFAULT_ITERATIVE_SOLVER_OPTIONS,
    MUMPS_ON_SOLID,
    scale_absolute_tolerances,
    solve,
)


@pytest.mark.parametrize("options", [DEFAULT_DIRECT_SOLVER_OPTIONS, DEFAULT_ITERATIVE_SOLVER_OPTIONS, MUMPS_ON_SOLID])
def test_scale_absolute_tolerances(options):
    scaled = scale_absolute_tolerances(options, 1e-4)
    for key in ("snes_atol", "ksp_atol"):
        if key in options:
            assert scaled[key] == pytest.approx(options[key] * 1e-4, rel=1e-15)
    assert {k: v for k, v in scaled.items() if k not in ("snes_atol", "ksp_atol")} == {
        k: v for k, v in options.items() if k not in ("snes_atol", "ksp_atol")
    }
    assert options["snes_atol"] == 1e-6  # the option set itself is unchanged


def test_option_sets_have_the_aneurysm_tolerances():
    assert DEFAULT_DIRECT_SOLVER_OPTIONS["snes_atol"] == 1e-6
    for options in (DEFAULT_ITERATIVE_SOLVER_OPTIONS, MUMPS_ON_SOLID):
        assert (options["snes_atol"], options["ksp_atol"]) == (1e-6, 1e-7)
    assert MUMPS_ON_SOLID["fieldsplit_v_0_fieldsplit_r_sub_pc_type"] == "ilu"


def test_scale_absolute_tolerances_without_ksp_atol():
    assert "ksp_atol" not in scale_absolute_tolerances(DEFAULT_DIRECT_SOLVER_OPTIONS, 1e-3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interface_ale": True, "interface_pressure_traction_jacobian": True},
        {"interface_ale": True, "interface_ale_rows": ()},
        {"interface_ale": True, "interface_ale_rows": "momentum"},
        {"interface_ale": True, "interface_ale_rows": ("momentum", "momentum")},
        {"interface_ale": True, "interface_ale_rows": ("energy",)},
        {"interface_pressure_traction_jacobian": True, "interface_pressure_traction_quadrature_degree": -1},
    ],
)
def test_interface_options_are_checked_before_the_mesh_is_read(kwargs, tmp_path):
    with pytest.raises(ValueError, match="interface"):
        solve(str(tmp_path / "no_such_mesh.xdmf"), 1e-3, 1e-4, output_path=None, qoi_path=None, **kwargs)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"snes_atol_v": 1e-6}, "together"),
        ({"snes_atol_p": 1e-11}, "together"),
        ({"interface_load": "normal"}, "interface_load"),
        ({"snes_atol_dimensionless": 1e-7, "snes_atol_v": 1e-6, "snes_atol_p": 1e-11}, "one or the other"),
        ({"snes_atol_dimensionless": 0.0}, "positive"),
        ({"ksp_block_convergence": True}, "needs block tolerances"),
        ({"snes_atol_dimensionless": float("nan")}, "positive"),
    ],
)
def test_tolerance_and_load_options_are_checked_before_the_mesh_is_read(kwargs, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        solve(str(tmp_path / "no_such_mesh.xdmf"), 1e-3, 1e-4, output_path=None, qoi_path=None, **kwargs)
