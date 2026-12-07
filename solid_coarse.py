"""Two-level Schwarz for the solid velocity block, with a coarse space of rigid-body or affine modes on pieces of
each rank's solid nodes.

On the sac-refined 800k twin, the one-level Schwarz of ASM_ON_SOLID (overlap 2, MUMPS per subdomain) needed 47, 55,
62 and 71 FGMRES iterations to solve the frozen solid block to 1e-8 on 16, 32, 64 and 128 ranks; with the 12 affine
modes on 16 pieces per rank as coarse space (``aff`` on 16 parts, multiplicative) 22, 21, 21 and 21, in about half
the time at 32 and 64 ranks (aneurism-fsi@eab23f8:jobs/experiments/vs_coarse_screen.py, the saved block of the
twin's systole snapshot t = 1.1412).

``TwoLevelSchwarz`` is a petsc4py Python preconditioner (``pc_type python``,
``pc_python_type solid_coarse.TwoLevelSchwarz``). It needs the owned solid node coordinates of each rank, in the
order of the block's rows (3 rows per node), registered in ``COORDINATES`` under the PC's options prefix before
its first set-up; aneurismFSI.solve does that for the solid split ``fieldsplit_v_0_fieldsplit_s_``. Options, under
the PC's prefix:

    coarse_space        trans, rbm or aff (default aff): the 3 translations, the 6 rigid-body modes or the 12
                        affine displacements on each part
    coarse_space_parts  parts per rank, by recursive coordinate bisection of the owned nodes (default 16)
    coarse_             the coarse KSP (default preonly with MUMPS LU) of W^T A W
    local_              the one-level preconditioner (e.g. local_pc_type asm), set by its own options
"""

import numpy as np
from petsc4py import PETSc

#: The owned solid node coordinates (num_owned_nodes, 3) of each two-level PC, by its full options prefix
COORDINATES: dict[str, np.ndarray] = {}
MODES = {"trans": 3, "rbm": 6, "aff": 12}
#: A part with fewer nodes gets the translations only
MIN_PART_NODES = 30

SETUP_EVENT = PETSc.Log.Event("SolidCoarseSetUp")
COARSE_EVENT = PETSc.Log.Event("SolidCoarseApply")
LOCAL_EVENT = PETSc.Log.Event("SolidLocalApply")


def bisect(coordinates: np.ndarray, parts: int) -> tuple[np.ndarray, int]:
    """Labels 0 to parts - 1 of the nodes by recursive coordinate bisection along the longest extent, and the
    number of parts (fewer if there are too few nodes)."""
    labels = np.zeros(len(coordinates), dtype=int)
    groups = [np.arange(len(coordinates))]
    while len(groups) < parts:
        groups.sort(key=len)
        group = groups.pop()
        if len(group) < 2:
            groups.append(group)
            break
        x = coordinates[group]
        axis = np.argmax(x.max(axis=0) - x.min(axis=0))
        order = group[np.argsort(x[:, axis], kind="stable")]
        groups += [order[: len(order) // 2], order[len(order) // 2 :]]
    for label, group in enumerate(groups):
        labels[group] = label
    return labels, len(groups)


def coarse_basis(matrix: PETSc.Mat, coordinates: np.ndarray, parts: int, space: str) -> PETSc.Mat:
    """W: per part of this rank's nodes, the translations (space "trans"), also the rotations about the part's
    centroid (space "rbm"), or all affine displacements (space "aff": the translations and u_i = x_j for each i, j,
    which hold the rotations and the uniform strains), in coordinates about the part's centroid scaled by its size,
    restricted to the part. A part with fewer than MIN_PART_NODES nodes gets the translations only. The rows of W
    are those of ``matrix``, 3 per node of ``coordinates``."""
    if matrix.getLocalSize()[0] != 3 * len(coordinates):
        raise ValueError(f"{matrix.getLocalSize()[0]} local rows of the solid block but {len(coordinates)} solid nodes")
    labels, num_parts = bisect(coordinates, parts) if len(coordinates) else (np.zeros(0, dtype=int), 0)
    modes_of_part = []
    for part in range(num_parts):
        nodes = np.flatnonzero(labels == part)
        modes_of_part.append(MODES[space] if len(nodes) >= MIN_PART_NODES else 3)
    local_columns = int(sum(modes_of_part))
    W = PETSc.Mat().createAIJ(((3 * len(coordinates), None), (local_columns, None)), nnz=(12, 0), comm=matrix.getComm())
    W.setUp()
    row_start, _ = W.getOwnershipRange()
    column_start, _ = W.getOwnershipRangeColumn()
    column = column_start
    for part in range(num_parts):
        nodes = np.flatnonzero(labels == part)
        rows = (row_start + 3 * nodes).astype(PETSc.IntType)
        for c in range(3):
            W.setValues(rows + c, [column + c], np.ones(len(nodes)), addv=PETSc.InsertMode.INSERT_VALUES)
        x = coordinates[nodes] - coordinates[nodes].mean(axis=0)
        x /= max(np.abs(x).max(), 1e-300)
        if modes_of_part[part] == 12:
            for i in range(3):
                for j in range(3):
                    W.setValues(rows + i, [column + 3 + 3 * i + j], x[:, j], addv=PETSc.InsertMode.INSERT_VALUES)
        elif modes_of_part[part] == 6:
            # The rotation about axis a, e_a x x: (e_a x x)_i = -x_j, (e_a x x)_j = x_i for the cyclic (a, i, j)
            for a, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
                for row, value in zip(rows + i, -x[:, j], strict=True):
                    W.setValue(row, column + 3 + a, value)
                for row, value in zip(rows + j, x[:, i], strict=True):
                    W.setValue(row, column + 3 + a, value)
        column += modes_of_part[part]
    W.assemble()
    return W


class TwoLevelSchwarz:
    """Multiplicative two-level Schwarz: z = Q r, then z += M (r - A z), then z += Q (r - A z), with
    Q = W (W^T A W)^-1 W^T and M the one-level preconditioner of the ``local_`` options. W is built at the first
    set-up; each later one (a new Jacobian) recomputes W^T A W and sets the coarse and local solvers up again on
    the new values."""

    def __init__(self):
        self.W = None
        self.space, self.parts = "aff", 16

    def setFromOptions(self, pc):
        options = PETSc.Options(pc.getOptionsPrefix())
        self.space = options.getString("coarse_space", self.space)
        self.parts = options.getInt("coarse_space_parts", self.parts)
        if self.space not in MODES:
            raise ValueError(f"coarse_space must be one of {', '.join(MODES)}, not {self.space}")

    def setUp(self, pc):
        SETUP_EVENT.begin()
        A, _ = pc.getOperators()
        self.A = A
        prefix = pc.getOptionsPrefix() or ""
        if self.W is None:
            if prefix not in COORDINATES:
                raise RuntimeError(f"No solid node coordinates registered in solid_coarse.COORDINATES for {prefix}")
            self.W = coarse_basis(A, COORDINATES[prefix], self.parts, self.space)
            self.A0 = A.ptap(self.W)
            self.coarse = PETSc.KSP().create(A.getComm())
            self.coarse.setOptionsPrefix(prefix + "coarse_")
            self.coarse.setType("preonly")
            self.coarse.getPC().setType("lu")
            self.coarse.getPC().setFactorSolverType("mumps")
            self.coarse.setOperators(self.A0)
            self.coarse.setFromOptions()
            self.local = PETSc.PC().create(A.getComm())
            self.local.setOptionsPrefix(prefix + "local_")
            self.local.setOperators(A)
            self.local.setFromOptions()
            self.r, self.z = A.createVecLeft(), A.createVecLeft()
            self.c, self.cz = self.A0.createVecLeft(), self.A0.createVecLeft()
        else:
            A.ptap(self.W, result=self.A0)
        self.coarse.setUp()
        self.local.setUp()
        SETUP_EVENT.end()

    def correct(self, r, z):
        """z += Q r."""
        COARSE_EVENT.begin()
        self.W.multTranspose(r, self.c)
        self.coarse.solve(self.c, self.cz)
        self.W.multAdd(self.cz, z, z)
        COARSE_EVENT.end()

    def apply(self, pc, x, y):
        y.set(0)
        self.correct(x, y)
        self.A.mult(y, self.r)
        self.r.aypx(-1, x)
        LOCAL_EVENT.begin()
        self.local.apply(self.r, self.z)
        LOCAL_EVENT.end()
        y.axpy(1, self.z)
        self.A.mult(y, self.r)
        self.r.aypx(-1, x)
        self.correct(self.r, y)

    def view(self, pc, viewer):
        if self.W is None:
            return
        viewer.printfASCII(
            f"two-level Schwarz, multiplicative: coarse space {self.space} on {self.parts} parts per rank, "
            f"dimension {self.W.getSize()[1]}\n"
        )
        viewer.pushASCIITab()
        self.coarse.view(viewer)
        self.local.view(viewer)
        viewer.popASCIITab()
