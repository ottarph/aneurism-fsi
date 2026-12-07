"""solid_coarse: the coarse basis and the two-level Schwarz preconditioner, serial, on a vector Laplacian of a box."""

import numpy as np
import pytest
from petsc4py import PETSc

import solid_coarse


def vector_laplacian(n: int) -> tuple[PETSc.Mat, np.ndarray]:
    """The 7-point Laplacian on an n^3 grid of the unit cube, for each of 3 components interleaved by node, with
    zero Dirichlet values outside the grid, and the node coordinates."""
    axes = np.linspace(0, 1, n)
    coordinates = np.stack(np.meshgrid(axes, axes, axes, indexing="ij"), axis=-1).reshape(-1, 3)
    index = np.arange(n**3).reshape(n, n, n)
    A = PETSc.Mat().createAIJ((3 * n**3, 3 * n**3), nnz=7, comm=PETSc.COMM_SELF)
    for (i, j, k), node in np.ndenumerate(index):
        neighbours = [
            index[i + di, j + dj, k + dk]
            for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
            if 0 <= i + di < n and 0 <= j + dj < n and 0 <= k + dk < n
        ]
        for c in range(3):
            A.setValue(3 * node + c, 3 * node + c, 6.0)
            for other in neighbours:
                A.setValue(3 * node + c, 3 * other + c, -1.0)
    A.assemble()
    return A, coordinates


@pytest.mark.parametrize(("space", "modes"), [("trans", 3), ("rbm", 6), ("aff", 12)])
def test_coarse_basis_spans_the_modes(space, modes):
    A, coordinates = vector_laplacian(6)
    W = solid_coarse.coarse_basis(A, coordinates, 4, space)
    assert W.getSize() == (A.getSize()[0], 4 * modes)
    dense = W.convert("dense").getDenseArray()
    assert np.linalg.matrix_rank(dense) == 4 * modes
    # The global translations and, for rbm and aff, the rotation about the z axis lie in the span
    targets = [np.tile(np.eye(3)[c], len(coordinates)) for c in range(3)]
    if space != "trans":
        targets.append(np.column_stack([-coordinates[:, 1], coordinates[:, 0], 0 * coordinates[:, 0]]).ravel())
    for target in targets:
        coefficients = np.linalg.lstsq(dense, target, rcond=None)[0]
        assert np.linalg.norm(dense @ coefficients - target) < 1e-10 * np.linalg.norm(target)


def test_parts_too_small_get_translations_only():
    A, coordinates = vector_laplacian(4)  # 64 nodes: 4 parts of 16, under MIN_PART_NODES
    W = solid_coarse.coarse_basis(A, coordinates, 4, "aff")
    assert W.getSize()[1] == 4 * 3


def test_two_level_schwarz_solves_and_follows_new_values():
    A, coordinates = vector_laplacian(10)
    prefix = "test_solid_coarse_"
    solid_coarse.COORDINATES[prefix] = coordinates
    options = PETSc.Options(prefix)
    settings = {
        "ksp_type": "fgmres",
        "ksp_rtol": 1e-8,
        "pc_type": "python",
        "pc_python_type": "solid_coarse.TwoLevelSchwarz",
        "coarse_space": "aff",
        "coarse_space_parts": 8,
        "local_pc_type": "jacobi",
    }
    for key, value in settings.items():
        options[key] = value
    try:
        ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        ksp.setOptionsPrefix(prefix)
        ksp.setOperators(A)
        ksp.setFromOptions()
        b, x = A.createVecs()
        b.set(1.0)
        ksp.solve(b, x)
        assert ksp.getConvergedReason() > 0
        context = ksp.getPC().getPythonContext()
        assert context.W.getSize()[1] == 8 * 12
        coarse_norm = context.A0.norm()
        # A new Jacobian with the same pattern: the coarse matrix follows it, the solution scales
        A.scale(2.0)
        y = x.duplicate()
        ksp.solve(b, y)
        assert ksp.getConvergedReason() > 0
        assert context.A0.norm() == pytest.approx(2 * coarse_norm)
        assert np.allclose(2 * y.getArray(), x.getArray(), rtol=1e-6, atol=1e-10)
    finally:
        for key in settings:
            options.delValue(key)
        del solid_coarse.COORDINATES[prefix]
