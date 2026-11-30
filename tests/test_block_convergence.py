"""BlockConvergence on a small blocked nonlinear problem: two unknowns whose residuals differ in scale by 1e6."""

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from xfsi_solver.tools.newton_log import field_blocks

from block_convergence import BlockConvergence, BlockKSPConvergence


def problem(kind):
    """-div(grad u) + u + u^3 = 1 and 1e-6 (w + w^3 - 1) = 0 on the unit square, as one blocked problem."""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 6, 6)
    U = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    W = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u, w = dolfinx.fem.Function(U), dolfinx.fem.Function(W)
    du, dw = ufl.TestFunction(U), ufl.TestFunction(W)
    F = [
        (ufl.inner(ufl.grad(u), ufl.grad(du)) + (u + u**3) * du - du) * ufl.dx,
        1e-6 * (w + w**3 - 1.0) * dw * ufl.dx,
    ]
    J = dolfinx.fem.forms.derivative_block(F, [u, w])
    options = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "none",
        "snes_atol": 1e-10,
        "snes_rtol": 1e-14,
        "snes_stol": 0.0,
        "snes_max_it": 20,
        "ksp_type": "preonly",
        "pc_type": "lu",
    }
    if kind == "nest":
        options |= {"pc_factor_mat_solver_type": "mumps"}  # MUMPS factorizes a nest matrix as it is
    p = dolfinx.fem.petsc.NonlinearProblem(
        F, [u, w], J=J, petsc_options_prefix=f"test_block_{kind}_", petsc_options=options, kind=kind
    )
    return p, u, w


@pytest.mark.parametrize("kind", ["mpi", "nest"])
def test_each_block_is_held_to_its_tolerance(kind):
    p, u, w = problem(kind)
    test = BlockConvergence(field_blocks(p, ["u", "w"]), {"u": 1e-10, "w": 1e-17}, MPI.COMM_WORLD)
    p.solver.setConvergenceTest(test)
    p.solve()
    assert p.solver.getConvergedReason() == PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
    assert test.norms["u"] <= 1e-10 and test.norms["w"] <= 1e-17
    # The w block is a millionth of the u block in scale, so its tolerance is set a million times tighter
    w_solution = 0.6823278038280193  # the real root of w + w^3 = 1
    assert np.allclose(w.x.array, w_solution, rtol=1e-10)


def test_max_it_and_rtol():
    p, _, _ = problem("mpi")
    test = BlockConvergence(field_blocks(p, ["u", "w"]), {"u": 0.0, "w": 0.0}, MPI.COMM_WORLD)
    p.solver.setConvergenceTest(test)
    p.solver.setTolerances(rtol=0.0, max_it=2)
    p.solve()
    assert p.solver.getConvergedReason() == PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT
    assert p.solver.getIterationNumber() == 2

    p, _, _ = problem("mpi")
    test = BlockConvergence(field_blocks(p, ["u", "w"]), {"u": 0.0, "w": 0.0}, MPI.COMM_WORLD)
    p.solver.setConvergenceTest(test)
    p.solver.setTolerances(rtol=1e-6)
    p.solve()
    assert p.solver.getConvergedReason() == PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE


def test_tolerances_are_checked():
    blocks = {"u": np.arange(2), "w": np.arange(2, 4)}
    with pytest.raises(ValueError, match="blocks"):
        BlockConvergence(blocks, {"u": 1e-8}, MPI.COMM_WORLD)
    with pytest.raises(ValueError, match="finite"):
        BlockConvergence(blocks, {"u": 1e-8, "w": -1.0}, MPI.COMM_WORLD)


@pytest.mark.parametrize("kind", ["mpi", "nest"])
def test_ksp_reduces_each_block(kind):
    """GMRES with the block-wise test reduces each block of the residual by ksp_rtol relative to its own part of the
    right-hand side, the w block too, which is a millionth of the u block in scale."""
    p, u, w = problem(kind)
    ksp = p.solver.getKSP()
    ksp.setType("gmres")
    ksp.setTolerances(rtol=1e-6, atol=0.0, max_it=500)
    if kind == "mpi":
        ksp.getPC().setType("jacobi")
    else:  # Jacobi on each block of the nest, by an additive fieldsplit on the nest's own index sets
        ksp.getPC().setType("fieldsplit")
        ksp.getPC().setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
        ksp.getPC().setFieldSplitIS(*zip(["u", "w"], p.A.getNestISs()[0], strict=True))
        opts = PETSc.Options(ksp.getOptionsPrefix())
        for name in ("u", "w"):
            opts[f"fieldsplit_{name}_ksp_type"] = "preonly"
            opts[f"fieldsplit_{name}_pc_type"] = "jacobi"
    blocks = field_blocks(p, ["u", "w"])
    newton = BlockConvergence(blocks, {"u": 1e-10, "w": 1e-17}, MPI.COMM_WORLD)
    krylov = BlockKSPConvergence(blocks, {"u": 1e-10, "w": 1e-17}, MPI.COMM_WORLD)
    p.solver.setConvergenceTest(newton)
    p.solver.getKSP().setConvergenceTest(krylov)
    solves = []

    def record(ksp, b, x):
        solves.append((dict(krylov.norms), dict(krylov._rhs_norms), ksp.getConvergedReason()))

    p.solver.getKSP().setPostSolve(record)
    p.solve()
    assert p.solver.getConvergedReason() == PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
    assert solves
    for norms, rhs, reason in solves:
        assert reason > 0
        for name in ("u", "w"):
            assert norms[name] <= max(1e-6 * rhs[name], {"u": 1e-10, "w": 1e-17}[name]) * (1 + 1e-12)
    assert np.allclose(w.x.array, 0.6823278038280193, rtol=1e-10)
