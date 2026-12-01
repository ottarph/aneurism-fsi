# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT
"""A Newton convergence test with an absolute tolerance on each block of the residual.

PETSc's default test compares the l2 norm of the whole residual with ``snes_atol``. The rows of aneurismFSI's
residual are in two units: the momentum rows are forces times dt (N s), the mass rows volume fluxes (m^3 / s). One
norm of both weights them by an accident of the units and of dt: before the momentum equation was multiplied by dt,
the momentum rows set the norm and the mass residual was held to no more than about 1e-10, which limited the QoIs.
``BlockConvergence`` holds each block to its own tolerance instead.
"""

from collections.abc import Mapping

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from xfsi_solver.tools.newton_log import _owned_array


def block_norms(blocks: Mapping[str, np.ndarray], vec: PETSc.Vec, comm: MPI.Comm) -> dict[str, float]:
    """The l2 norm of ``vec`` on the rows of each of ``blocks``, with one reduction over the ranks."""
    values = _owned_array(vec)
    local = np.array([np.dot(values[rows], values[rows]) for rows in blocks.values()])
    return dict(zip(blocks, np.sqrt(comm.allreduce(local, op=MPI.SUM)), strict=True))


def check_tolerances(blocks: Mapping[str, np.ndarray], atol: Mapping[str, float]) -> None:
    """Raise ``ValueError`` unless ``atol`` has a finite, non-negative tolerance for each of ``blocks``."""
    if set(atol) != set(blocks):
        raise ValueError(f"atol has the blocks {sorted(atol)}, the residual {sorted(blocks)}")
    if any(not np.isfinite(value) or value < 0 for value in atol.values()):
        raise ValueError(f"the tolerances must be finite and non-negative, not {dict(atol)}")


class BlockConvergence:
    """A SNES convergence test, set with ``snes.setConvergenceTest(test)``: Newton has converged when the l2 norm
    of the residual on the rows of every block is at most that block's absolute tolerance, or when the norm of the
    whole residual is at most ``snes_rtol`` times that of the initial guess, as in PETSc's default test. It has
    diverged when a norm is not finite, or after ``snes_max_it`` iterations. The other tolerances of the SNES, such
    as ``snes_stol``, are not used.

    Args:
        blocks: the owned rows of each block, as indices into the owned entries of the residual, keyed by name
            (``xfsi_solver.tools.newton_log.field_blocks``).
        atol: the absolute tolerance of each block, keyed as ``blocks``.
        comm: the communicator of the residual.
    """

    def __init__(self, blocks: Mapping[str, np.ndarray], atol: Mapping[str, float], comm: MPI.Comm):
        check_tolerances(blocks, atol)
        self.blocks = dict(blocks)
        self.atol = dict(atol)
        self.comm = comm
        self.initial_norm = None
        #: The norm of each block at the last iterate tested, keyed as ``blocks``.
        self.norms: dict[str, float] = {}

    def block_norms(self, vec: PETSc.Vec) -> dict[str, float]:
        """The l2 norm of ``vec`` on the rows of each block, with one reduction over the ranks."""
        return block_norms(self.blocks, vec, self.comm)

    def __call__(self, snes: PETSc.SNES, it: int, norms: tuple[float, float, float]) -> int:
        fnorm = norms[2]
        rtol, _, _, max_it = snes.getTolerances()
        if it == 0:
            self.initial_norm = fnorm
        if not np.isfinite(fnorm):
            return PETSc.SNES.ConvergedReason.DIVERGED_FNORM_NAN
        self.norms = self.block_norms(snes.getFunction()[0])
        if all(self.norms[name] <= self.atol[name] for name in self.blocks):
            return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
        if it > 0 and fnorm <= rtol * self.initial_norm:
            return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE
        if it >= max_it:
            return PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT
        return PETSc.SNES.ConvergedReason.CONVERGED_ITERATING

    def description(self) -> str:
        """The test, for the summary at the end of a run."""
        tolerances = ", ".join(f"{name} {value:g}" for name, value in self.atol.items())
        return f"per block, ||R_block|| <= atol ({tolerances}), or ||R|| <= snes_rtol ||R_0||"


class BlockKSPConvergence:
    """A KSP convergence test, set with ``ksp.setConvergenceTest(test)``, the block-wise counterpart of the KSP's
    default test: the linear solve has converged when, on the rows of every block, the residual's l2 norm is at most
    ``ksp_rtol`` times that of the right-hand side, or at most the block's absolute tolerance. It has diverged when
    the residual norm is not finite, or after ``ksp_max_it`` iterations.

    PETSc's test compares the norm of the whole residual with ``ksp_rtol`` times that of the whole right-hand side,
    so the block that is largest in the units of the rows decides when the solve stops, and a block a thousand times
    smaller may not be reduced at all. Each iteration builds the residual (``KSPBuildResidual``: the solution so far
    and one product with the operator), since a Krylov method such as FGMRES keeps only its norm.

    Args:
        blocks: the owned rows of each block, as indices into the owned entries of the right-hand side.
        atol: the absolute tolerance of each block, keyed as ``blocks``; at most the Newton tolerance of the block,
            so that a solve started while a block is above its Newton tolerance always gives an update.
        comm: the communicator of the vectors.
    """

    def __init__(self, blocks: Mapping[str, np.ndarray], atol: Mapping[str, float], comm: MPI.Comm):
        check_tolerances(blocks, atol)
        self.blocks = dict(blocks)
        self.atol = dict(atol)
        self.comm = comm
        self._rhs_norms = None
        self._residual = None
        #: The norm of each block of the residual at the last iteration tested, keyed as ``blocks``.
        self.norms: dict[str, float] = {}

    def __call__(self, ksp: PETSc.KSP, it: int, rnorm: float) -> int:
        rtol, _, _, max_it = ksp.getTolerances()
        if not np.isfinite(rnorm):
            return PETSc.KSP.ConvergedReason.DIVERGED_NANORINF
        if it == 0:
            self._rhs_norms = block_norms(self.blocks, ksp.getRhs(), self.comm)
        self._residual = ksp.buildResidual(self._residual)
        self.norms = block_norms(self.blocks, self._residual, self.comm)
        if all(self.norms[name] <= self.atol[name] for name in self.blocks):
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        if all(self.norms[name] <= max(rtol * self._rhs_norms[name], self.atol[name]) for name in self.blocks):
            return PETSc.KSP.ConvergedReason.CONVERGED_RTOL
        if it >= max_it:
            return PETSc.KSP.ConvergedReason.DIVERGED_MAX_IT
        return PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    def description(self) -> str:
        """The test, for the summary at the end of a run."""
        tolerances = ", ".join(f"{name} {value:g}" for name, value in self.atol.items())
        return f"per block, ||r_block|| <= max(ksp_rtol ||b_block||, atol) ({tolerances})"
