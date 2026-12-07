"""Screen preconditioners of a frozen solid velocity block for a coarse space: one-level Schwarz against two-level
methods, on a block saved by aneurismFSI.solve(solid_block_save_dir=...) (jobs/experiments/pc_block_swap_twin.sh,
variant capture).

    srun -n <ranks of the capture> python jobs/experiments/vs_coarse_screen.py <solid_block dir> [--pc NAME ...]

The block keeps the capture run's row distribution, so the subdomains of Schwarz are that run's ranks; run on the
same number of ranks. Each preconditioner is set up on the block and FGMRES (right preconditioned, restart 300)
solves it with the saved residual rows as right-hand side to a relative residual of 1e-8. Reported: the iterations
to each decade, the median iterations per decade, the set-up time, the time of one application and the coarse
dimension. In the coupled solve the block gets one application per FGMRES iteration (ksp_type preonly), so the
iterations per decade here rank the preconditioners, not the coupled counts.

Preconditioners (``PCS``):
  mumps          one MUMPS LU of the whole block (the s_mumps variant): the floor
  asm2/4/6       additive Schwarz with overlap 2, 4 or 6, one MUMPS LU per subdomain (asm2 is ASM_ON_SOLID's)
  rbmP_asm2      asm2 with a coarse space of the 6 rigid-body modes (3 translations, 3 rotations about the part's
                 centroid) on each of P = 1, 4, 16 or 64 parts of every rank's rows (recursive coordinate bisection
                 of the owned nodes; P = 1 is the Nicolaides-type space of one part per subdomain), applied
                 multiplicatively: coarse, Schwarz on the remaining residual, coarse again. The coarse matrix
                 W^T A W is factored by MUMPS
  transP_asm2    the same with the 3 translations only
  affP_asm2      the same with the 12 affine displacements (translations, rotations and uniform strains)
  gamg_asm2      smoothed-aggregation GAMG with the rigid-body modes as near-nullspace and one Richardson step of
                 asm2 as smoother on every level
  geneo_harmK    PCHPDDM, a spectral (GenEO-type) coarse space of K eigenvectors per subdomain from the assembled
                 block: harmonic extensions of the overlap-2 subdomains (-pc_hpddm_harmonic_overlap 2); geneo_svdK
                 by singular values instead, for nonsymmetric blocks; geneo_dirK from the overlapping Dirichlet
                 matrices (-pc_hpddm_levels_1_st_pc_type mat), the weakest form. K = 6, 12, 24 or 48. MUMPS on the
                 subdomains and the coarse level. Needs PETSc with HPDDM and SLEPc's libhpddm_petsc plugin
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

COMM = MPI.COMM_WORLD
MUMPS = {"pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


def schwarz(overlap):
    return {"pc_type": "asm", "pc_asm_overlap": overlap, "sub_pc_type": "lu", "sub_pc_factor_mat_solver_type": "mumps"}


GAMG_ASM = {
    "pc_type": "gamg",
    "pc_gamg_type": "agg",
    "mg_levels_ksp_type": "richardson",
    "mg_levels_ksp_max_it": 1,
} | {f"mg_levels_{key}": value for key, value in schwarz(2).items()}
PCS = {"mumps": MUMPS, "asm2": schwarz(2), "asm4": schwarz(4), "asm6": schwarz(6), "gamg_asm2": GAMG_ASM}
for parts in (1, 4, 16, 64):
    for space in ("rbm", "trans", "aff"):
        PCS[f"{space}{parts}_asm2"] = {"two_level": space, "parts": parts}
# GenEO-type spectral coarse spaces by PCHPDDM, from the assembled block alone (the capture has no unassembled
# Neumann matrices). Needs a PETSc with HPDDM and SLEPc's libhpddm_petsc plugin, and a petsc4py built against that
# PETSc (the workstation's conda env fenicsx-hpddm; eX3's PETSc 3.24.1 has no SLEPc).
HPDDM = {
    "pc_type": "hpddm",
    "pc_hpddm_define_subdomains": True,
    "pc_hpddm_levels_1_sub_pc_type": "lu",
    "pc_hpddm_levels_1_sub_pc_factor_mat_solver_type": "mumps",
    "pc_hpddm_coarse_pc_type": "lu",
    "pc_hpddm_coarse_pc_factor_mat_solver_type": "mumps",
}
for nev in (6, 12, 24, 48):
    # harmonic: local eigenproblem of the harmonic extensions of an overlap-2 subdomain (Al Daas, Jolivet and Rees
    # 2023); svd: the same by singular values, for nonsymmetric blocks; dir: the overlapping Dirichlet matrix
    PCS[f"geneo_harm{nev}"] = HPDDM | {"pc_hpddm_harmonic_overlap": 2, "pc_hpddm_levels_1_eps_nev": nev}
    PCS[f"geneo_svd{nev}"] = HPDDM | {"pc_hpddm_harmonic_overlap": 2, "pc_hpddm_levels_1_svd_nsv": nev}
    PCS[f"geneo_dir{nev}"] = HPDDM | {"pc_hpddm_levels_1_st_pc_type": "mat", "pc_hpddm_levels_1_eps_nev": nev}
# The settings of DOLFINx's demo_dd-solvers (main, 0.12): harmonic overlap 1 with direct solves in the eigensolver,
# an overlap-2 ASM smoother and the balanced (symmetric) coarse correction; the block is symmetric to 1e-9
HPDDM_DEMO = {
    "pc_type": "hpddm",
    "pc_hpddm_harmonic_overlap": 1,
    "pc_hpddm_levels_1_st_pc_type": "lu",
    "pc_hpddm_levels_1_st_pc_factor_mat_solver_type": "mumps",
    "pc_hpddm_define_subdomains": False,
    "pc_hpddm_levels_1_pc_type": "asm",
    "pc_hpddm_levels_1_pc_asm_overlap": 2,
    "pc_hpddm_levels_1_pc_asm_type": "basic",
    "pc_hpddm_levels_1_sub_pc_type": "lu",
    "pc_hpddm_levels_1_sub_pc_factor_mat_solver_type": "mumps",
    "pc_hpddm_coarse_pc_type": "lu",
    "pc_hpddm_coarse_pc_factor_mat_solver_type": "mumps",
    "pc_hpddm_coarse_correction": "balanced",
}
for nev in (6, 12, 24, 48):
    PCS[f"geneo_demo{nev}"] = HPDDM_DEMO | {"pc_hpddm_levels_1_eps_nev": nev}
for threshold in (10, 100):
    PCS[f"geneo_demo_t{threshold}"] = HPDDM_DEMO | {"pc_hpddm_levels_1_eps_threshold_relative": threshold}


def mumps_for(prefix):
    return {f"{prefix}_pc_type": "lu", f"{prefix}_pc_factor_mat_solver_type": "mumps"}


# From the unassembled (Neumann) matrices of the capture (neumann-<rank>.npz, aneurismFSI.save_solid_block_neumann):
# BDDC on the MATIS, with the rigid-body modes as near-nullspace and MUMPS for its local and coarse solves, and
# GenEO by PCHPDDM with each rank's Neumann matrix as the auxiliary matrix of its subdomain (the rank's cells,
# whose dofs it holds; minimal overlap). The Krylov operator stays the assembled block.
BDDC = (
    {"matis": True, "pc_type": "bddc", "pc_bddc_use_change_of_basis": True}
    | mumps_for("pc_bddc_dirichlet")
    | mumps_for("pc_bddc_neumann")
    | mumps_for("pc_bddc_coarse")
)
PCS["bddc"] = BDDC
PCS["bddc_nocob"] = BDDC | {"pc_bddc_use_change_of_basis": False}
PCS["bddc_faces"] = BDDC | {"pc_bddc_use_faces": True}
PCS["bddc_deluxe"] = BDDC | {"pc_bddc_use_deluxe_scaling": True}
for threshold in (2, 5, 20):
    PCS[f"bddc_adapt{threshold}"] = BDDC | {"pc_bddc_use_deluxe_scaling": True, "pc_bddc_adaptive_threshold": threshold}
for nev in (6, 12, 24, 48):
    PCS[f"geneo_neu{nev}"] = (
        {"neumann": True, "pc_type": "hpddm", "pc_hpddm_has_neumann": True, "pc_hpddm_levels_1_eps_nev": nev}
        | mumps_for("pc_hpddm_levels_1_sub")
        | mumps_for("pc_hpddm_levels_1_st")
        | mumps_for("pc_hpddm_coarse")
    )
DEFAULT_PCS = ["mumps", "asm2", "asm4", "asm6", "rbm1_asm2", "rbm16_asm2", "rbm64_asm2"]
DEFAULT_PCS += ["aff4_asm2", "aff16_asm2", "aff64_asm2", "gamg_asm2"]


def load_block(source):
    rows = json.loads((source / "layout.json").read_text())
    if len(rows) != COMM.size:
        raise SystemExit(f"The block was saved on {len(rows)} ranks; run on as many, not {COMM.size}")
    size = (rows[COMM.rank], sum(rows))
    matrix = PETSc.Mat().create(COMM)
    matrix.setSizes((size, size), bsize=3)
    matrix.setType("aij")
    viewer = PETSc.Viewer().createBinary(str(source / "matrix.petsc"), "r", comm=COMM)
    matrix.load(viewer)
    viewer.destroy()
    with np.load(source / f"rank-{COMM.rank}.npz") as local:
        rhs = matrix.createVecLeft()
        rhs.getArray()[:] = local["rhs"]
        coordinates = np.array(local["coordinates"], dtype=float).reshape(-1, 3)
    if 3 * len(coordinates) != rows[COMM.rank]:
        raise RuntimeError("The coordinates do not match the block's rows")
    return matrix, rhs, coordinates


def load_neumann(source, matrix):
    """The preconditioning matrix of the domain decomposition methods as MATIS, its local dofs in the block's
    numbering (an IS) and its local matrices, or None if the capture has no Neumann matrices.

    The capture splits the block into each rank's Neumann matrix from its solid cells (neumann-<rank>.npz) and an
    assembled rest (rest.petsc): the fluid's contributions to the interface rows and the follower pressure load on
    the interface, whose pieces are not positive semidefinite on their own (aneurismFSI.save_solid_block_neumann).
    The local matrices here are the Neumann matrices plus the rest's diagonal, shared equally among the subdomains
    that hold each dof; the rest's off-diagonal entries are left out of the preconditioner (the Krylov operator
    stays the block). Checks that the Neumann matrices and the rest sum to the block."""
    path = source / f"neumann-{COMM.rank}.npz"
    if not COMM.allreduce(path.exists(), op=MPI.LAND):
        return None
    with np.load(path) as saved:
        rows = saved["rows"].astype(PETSc.IntType)
        local = PETSc.Mat().createAIJ(
            (len(rows), len(rows)),
            csr=(saved["indptr"].astype(PETSc.IntType), saved["indices"].astype(PETSc.IntType), saved["data"]),
            comm=PETSc.COMM_SELF,
        )
    lgmap = PETSc.LGMap().create(rows, comm=COMM)
    local_dofs = PETSc.IS().createGeneral(rows, comm=PETSc.COMM_SELF)

    def matis(local_matrix):
        unassembled = PETSc.Mat().createIS(matrix.getSizes(), lgmapr=lgmap, lgmapc=lgmap, comm=COMM)
        unassembled.setISLocalMat(local_matrix)
        unassembled.assemble()
        return unassembled

    rest = PETSc.Mat().create(COMM)
    rest.setSizes(matrix.getSizes())
    rest.setType("aij")
    viewer = PETSc.Viewer().createBinary(str(source / "rest.petsc"), "r", comm=COMM)
    rest.load(viewer)
    viewer.destroy()
    difference = matis(local).convert("aij", PETSc.Mat())
    difference.axpy(1.0, rest, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    difference.axpy(-1.0, matrix, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    rest_diagonal = rest.getDiagonal()
    off_diagonal = max(rest.norm() ** 2 - rest_diagonal.norm() ** 2, 0.0) ** 0.5
    PETSc.Sys.Print(
        f"Neumann matrices: {COMM.allreduce(len(rows))} local rows in all for {matrix.getSize()[0]} block rows; "
        f"|sum + rest - block|_F / |block|_F = {difference.norm() / matrix.norm():.2e}; "
        f"|rest|_F = {rest.norm() / matrix.norm():.2e} and its off-diagonal part "
        f"{off_diagonal / matrix.norm():.2e} of |block|_F"
    )
    difference.destroy()
    # The rest diagonal over the subdomains holding each dof: scatter to the local dofs, divided by multiplicity
    local_vec = PETSc.Vec().createSeq(len(rows), comm=PETSc.COMM_SELF)
    scatter = PETSc.Scatter().create(rest_diagonal, local_dofs, local_vec, None)
    multiplicity = rest_diagonal.duplicate()
    multiplicity.set(0.0)
    local_vec.set(1.0)
    scatter.scatter(local_vec, multiplicity, addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    rest_diagonal.pointwiseDivide(rest_diagonal, multiplicity)
    scatter.scatter(rest_diagonal, local_vec, addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)
    local.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    local.setDiagonal(local_vec, addv=PETSc.InsertMode.ADD_VALUES)
    rest.destroy()
    return matis(local), local_dofs, local


def bisect(coordinates, parts):
    """Labels 0 to parts - 1 of the nodes by recursive coordinate bisection along the longest extent."""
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


def coarse_basis(matrix, coordinates, parts, space):
    """W: per part of this rank's nodes, the translations (space "trans"), also the rotations about the part's
    centroid (space "rbm"), or all affine displacements (space "aff": the translations and u_i = x_j for each i, j,
    which hold the rotations and the uniform strains), in coordinates about the part's centroid scaled by its size,
    restricted to the part. A part with fewer than 30 nodes gets the translations only."""
    labels, num_parts = bisect(coordinates, parts) if len(coordinates) else (np.zeros(0, dtype=int), 0)
    modes_of_part = []
    for part in range(num_parts):
        nodes = np.flatnonzero(labels == part)
        modes_of_part.append({"trans": 3, "rbm": 6, "aff": 12}[space] if len(nodes) >= 30 else 3)
    local_columns = int(sum(modes_of_part))
    W = PETSc.Mat().createAIJ(((3 * len(coordinates), None), (local_columns, None)), nnz=(12, 0), comm=COMM)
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
            # rotation about axis a: e_a x x; entries per component
            for a, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
                col = column + 3 + a
                # (e_a x x)_i = -x_j, (e_a x x)_j = x_i for the cyclic (a, i, j)
                for row, value in zip(rows + i, -x[:, j], strict=True):
                    W.setValue(row, col, value)
                for row, value in zip(rows + j, x[:, i], strict=True):
                    W.setValue(row, col, value)
        column += modes_of_part[part]
    W.assemble()
    return W


class TwoLevel:
    """Multiplicative two-level Schwarz: z = Q r, then z += M (r - A z), then z += Q (r - A z), with
    Q = W (W^T A W)^-1 W^T and M one-level Schwarz (asm2)."""

    def __init__(self, coordinates, parts, space):
        self.coordinates, self.parts, self.space = coordinates, parts, space
        self.coarse_size = None

    def setUp(self, pc):
        A, _ = pc.getOperators()
        self.A = A
        self.W = coarse_basis(A, self.coordinates, self.parts, self.space)
        self.coarse_size = self.W.getSize()[1]
        self.A0 = A.ptap(self.W)
        self.coarse = PETSc.KSP().create(COMM)
        self.coarse.setOptionsPrefix("coarse_")
        self.coarse.setOperators(self.A0)
        self.coarse.setType("preonly")
        self.coarse.getPC().setType("lu")
        self.coarse.getPC().setFactorSolverType("mumps")
        self.coarse.setUp()
        self.local = PETSc.PC().create(COMM)
        self.local.setOptionsPrefix("local_")
        options = PETSc.Options("local_")
        for key, value in schwarz(2).items():
            options[key] = value
        self.local.setOperators(A)
        self.local.setFromOptions()
        self.local.setUp()
        self.r, self.z = A.createVecLeft(), A.createVecLeft()
        self.c, self.cz = self.A0.createVecLeft(), self.A0.createVecLeft()

    def correct(self, r, z):
        """z += Q r."""
        self.W.multTranspose(r, self.c)
        self.coarse.solve(self.c, self.cz)
        self.W.multAdd(self.cz, z, z)

    def apply(self, pc, x, y):
        y.set(0)
        self.correct(x, y)
        self.A.mult(y, self.r)
        self.r.aypx(-1, x)
        self.local.apply(self.r, self.z)
        y.axpy(1, self.z)
        self.A.mult(y, self.r)
        self.r.aypx(-1, x)
        self.correct(self.r, y)


def timed(function):
    COMM.Barrier()
    start = MPI.Wtime()
    function()
    return COMM.allreduce(MPI.Wtime() - start, op=MPI.MAX)


def run(name, matrix, rhs, coordinates, neumann=None):
    spec = dict(PCS[name])
    uses_matis, uses_neumann = spec.pop("matis", False), spec.pop("neumann", False)
    if (uses_matis or uses_neumann) and neumann is None:
        raise SystemExit(f"{name} needs the capture's Neumann matrices (neumann-<rank>.npz)")
    ksp = PETSc.KSP().create(COMM)
    ksp.setOptionsPrefix(f"{name}_")
    ksp.setOperators(matrix, neumann[0] if uses_matis else matrix)
    if uses_matis:
        coordinate_vec = PETSc.Vec().createWithArray(coordinates.ravel(), bsize=3, comm=COMM)
        neumann[0].setNearNullSpace(PETSc.NullSpace().createRigidBody(coordinate_vec))
        # The Dirichlet rows: zero but for the diagonal (a share of the 1 that assemble_jacobian puts there),
        # so each is a component of its own, which BDDC would otherwise take for interface dofs
        indptr, indices, _ = neumann[2].getValuesCSR()
        single = np.flatnonzero(np.diff(indptr) == 1)
        dirichlet = single[indices[indptr[single]] == single].astype(PETSc.IntType)
        ksp.getPC().setType("bddc")
        ksp.getPC().setBDDCDirichletBoundariesLocal(PETSc.IS().createGeneral(dirichlet, comm=PETSc.COMM_SELF))
    if uses_neumann:
        ksp.getPC().setType("hpddm")
        ksp.getPC().setHPDDMAuxiliaryMat(neumann[1], neumann[2])
    context = None
    options = PETSc.Options(f"{name}_")
    if "two_level" in spec:
        context = TwoLevel(coordinates, spec["parts"], spec["two_level"])
        ksp.getPC().setType("python")
        ksp.getPC().setPythonContext(context)
    else:
        for key, value in spec.items():
            options[key] = value
    if name == "gamg_asm2":
        coordinate_vec = PETSc.Vec().createWithArray(coordinates.ravel(), bsize=3, comm=COMM)
        modes = PETSc.NullSpace().createRigidBody(coordinate_vec)
        matrix.setNearNullSpace(modes)
    options["ksp_type"] = "preonly" if name == "mumps" else "fgmres"
    options["ksp_gmres_restart"] = 300
    options["ksp_rtol"] = 1e-8
    options["ksp_atol"] = 0.0
    options["ksp_max_it"] = 300
    ksp.setFromOptions()
    ksp.setConvergenceHistory(length=400)
    solution = matrix.createVecRight()
    setup = timed(ksp.setUp)
    first_apply = timed(lambda: ksp.getPC().apply(rhs, solution))
    apply = timed(lambda: [ksp.getPC().apply(rhs, solution) for _ in range(3)]) / 3
    solution.set(0)
    solve = timed(lambda: ksp.solve(rhs, solution))
    residual = rhs.duplicate()
    matrix.mult(solution, residual)
    residual.axpy(-1, rhs)
    true_relative = residual.norm() / rhs.norm()
    history = np.asarray(ksp.getConvergenceHistory())
    relative = history / history[0] if len(history) else np.array([1.0])
    to_decade = {k: int(np.argmax(relative <= 10.0**-k)) if np.any(relative <= 10.0**-k) else None for k in range(1, 9)}
    steps = [
        to_decade[k] - to_decade[k - 1]
        for k in range(2, 9)
        if to_decade[k] is not None and to_decade[k - 1] is not None
    ]
    coarse = None
    if context is not None:
        coarse = context.coarse_size
    elif name == "gamg_asm2":
        pc = ksp.getPC()
        coarse = [pc.getMGLevels()]
    elif name.startswith("geneo_"):
        # grid complexity = (fine + coarse rows) / fine rows
        grid, _ = ksp.getPC().getHPDDMComplexities()
        coarse = round((grid - 1) * matrix.getSize()[0])
    result = {
        "pc": name,
        "ranks": COMM.size,
        "dofs": matrix.getSize()[0],
        "reason": int(ksp.getConvergedReason()),
        "iterations": ksp.getIterationNumber(),
        "to_decade": to_decade,
        "its_per_decade_median": float(np.median(steps)) if steps else None,
        "true_relative_residual": true_relative,
        "setup_s": setup,
        "first_apply_s": first_apply,
        "apply_s": apply,
        "solve_s": solve,
        "coarse": coarse,
    }
    ksp.destroy()
    solution.destroy()
    residual.destroy()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the solid_block directory of a capture run")
    parser.add_argument("--pc", nargs="+", choices=PCS, default=DEFAULT_PCS)
    args = parser.parse_args()
    matrix, rhs, coordinates = load_block(args.source)
    PETSc.Sys.Print(f"Solid block {matrix.getSize()[0]} rows on {COMM.size} ranks from {args.source}")
    neumann = load_neumann(args.source, matrix)
    results = []
    for name in args.pc:
        try:
            result = run(name, matrix, rhs, coordinates, neumann)
        except PETSc.Error as error:
            result = {"pc": name, "ranks": COMM.size, "error": str(error).splitlines()[0]}
        results.append(result)
        PETSc.Sys.Print(json.dumps(result), flush=True)
    if COMM.rank == 0:
        out = args.source / f"screen_{COMM.size}.json"
        out.write_text(json.dumps(results, indent=1) + "\n")
        print("| pc | its to 1e-8 | its/decade | to 1e-4 | setup s | 1st apply s | apply s | coarse |")
        print("|---|---|---|---|---|---|---|---|")
        for r in results:
            if "error" in r:
                print(f"| {r['pc']} | error: {r['error']} |||||")
                continue
            print(
                f"| {r['pc']} | {r['iterations']} | {r['its_per_decade_median']} | {r['to_decade'][4]} | "
                f"{r['setup_s']:.2f} | {r['first_apply_s']:.3f} | {r['apply_s']:.4f} | {r['coarse']} |"
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
