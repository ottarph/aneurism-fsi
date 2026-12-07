# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT
#
# Building from threeDfsi_simplified.py, see that file for provenance.

import contextlib
import sys
import warnings
from pathlib import Path
from timeit import default_timer as timer

import dolfinx
import dolfinx.fem.forms
import dolfinx.fem.petsc
import numpy as np
import ufl
from mpi4py import MPI
from mpi4py.MPI import COMM_WORLD as comm
from petsc4py import PETSc
from xfsi_solver.fsi.forms import FSIForms
from xfsi_solver.mesh_motion import (
    biharmonic_c0ip_mesh_motion,
    default_mesh_motion_solver_options,
    harmonic_mesh_motion,
)
from xfsi_solver.petsc_options import fsi3d
from xfsi_solver.scripts.plot_qois import plot_run_qois
from xfsi_solver.tools import skip_dirichlet_lifting as dirichlet_lifting
from xfsi_solver.tools.checkpoint import SnapshotWriter, check_start_options, load_start_state, start_time
from xfsi_solver.tools.convergence import check_converged
from xfsi_solver.tools.interface_ale import InterfaceALE, check_interface_ale_rows, interface_ale_description
from xfsi_solver.tools.interface_pressure_traction import (
    check_interface_pressure_traction_jacobian,
    interface_pressure_traction_description,
    interface_pressure_traction_form,
    jacobian_blocks,
)
from xfsi_solver.tools.newton_log import NewtonLog, field_blocks
from xfsi_solver.tools.parameters import lame_lambda, solid_material_coefficients, theta_value
from xfsi_solver.tools.qoi import DET_F_COLUMNS, deformation_jacobian_range, init_qoi_file
from xfsi_solver.tools.quadrature import fix_quadrature_degree, quadrature_description
from xfsi_solver.tools.rigid_body_modes import rigid_body_modes
from xfsi_solver.tools.submesh import SubmeshComposite, all_cells

import solid_coarse
from aneurysm_qoi import (
    ANEURYSM_QOI_HEADER,
    ANEURYSM_QOI_LABELS,
    DOME_NORMAL,
    DOME_POINT,
    aneurysm_qois,
    append_row,
)
from block_convergence import BlockConvergence, BlockKSPConvergence
from boundary_tags import CellTag, FacetTag, check_facet_tags, opening_region, read_tag_info
from pulsatile_bcs import FourierPressure, WomersleyProfile, cosine_ramp, linear_ramp, read_fourier_coefficients
from vasp_log import NewtonPrinter, VaspLog, format_parameters
from visualization_output import visualization_paths, visualization_writers

# Block Jacobi on v_r, the velocity dofs on the solid cells of the rigid wall (away from the aneurysm sphere, or
# in the slabs at the openings), in MUMPS_ON_SOLID below, one block per rank, with ILU(0) on each block. There
# the wall is clamped on both faces,
# by RIGID on the outer surface and NO_SLIP on the interface, so only the dofs inside the wall, at most a few
# cells from a clamped face, are free, and they couple to no dofs but those of v_s (p lives on the fluid
# only). Their block has no soft modes and needs no coarse grid, but one sweep of pointwise Jacobi, which
# leaves out the coupling of the three components of a node (nu_s = 0.45), was too weak: at a margin of 1 mm
# it took about 45% more FGMRES iterations than MUMPS on all of the solid. With ILU(0), or SOR, every solve
# took as many iterations as with MUMPS on all of the solid, in 10% (100k) and 13% (200k) less time per step,
# on 16 ranks of eX3's rome16q, in 10 steps from the t = 1 checkpoints (jobs/experiments/margin_test.sh). A separate
# MUMPS LU on v_r took as long as MUMPS on all of the solid.
DEFAULT_V_R_OPTIONS = {
    "ksp_type": "preonly",
    "pc_type": "bjacobi",
    "sub_pc_type": "ilu",
}
# MUMPS_ON_SOLID of xfsi_solver.petsc_options.fsi3d, the Schur factor of DEFAULT_ITERATIVE_SOLVER_OPTIONS
# with the velocity block split again, multiplicatively, here into three: the solid dofs (with the
# interface) of the elastic wall (inside the aneurysm sphere, or outside the slabs at the openings), s, solved
# exactly by MUMPS LU, and the other solid dofs, r, and the fluid dofs, f, each by block Jacobi with ILU(0).
# The solid rows of the elastic wall are dominated by the stiffness of the free wall, where the SOR smoothing
# of GAMG, which is Jacobi between ranks, depends on the partition; an exact solve does not. The fluid rows are
# dominated by the mass. Needs requires_v_sub_IS=True in solve, which sets the inner ISes;
# mumps_sphere_margin there sets how far past the elastic wall the exact solve reaches. With ILU(0) on v_r,
# 0.5 mm did as well as the default of 1 mm on 100k and 200k, and 0 mm took 1 or 2 more FGMRES iterations in
# the first solve of each step, where the free wall meets the clamped one.
#
# The absolute tolerances of the option sets below, which solve() multiplies by dt (scale_atol_by_dt), so they
# are given for the momentum residual without the factor dt: snes_atol 1e-6 and ksp_atol 1e-7, ten times looser
# than those of xfsi_solver.petsc_options.fsi3d. On vasp08_800k_ends_tagged, 20 steps of dt = 1e-4 from the
# t = 0.3 snapshot of ends_bf1_pin_vr_t01_800k with MUMPS_ON_SOLID on 28 workstation ranks, they took 1.95 Newton
# iterations and 11.9 s per step, against 2.75 and 18.1 s with fsi3d's 1e-7 and 1e-8 (times dt), and 2.75 and
# 12.8 s before the residual was multiplied by dt, with fsi3d's tolerances unscaled. Against a run with 1e-9 and
# 1e-10 (times dt), the largest QoI error over the 20 steps was 1.2e-2 of the QoI's change over them (F_y), against
# 1.2e-3 with 1e-7 and 1e-8, and 9.6e-2 before the residual was multiplied by dt, when the mass residual was held
# only to about 1e-10. Loosening ksp_atol alone (1e-7 and 1e-7) cost Newton iterations: 2.90 per step, 15.9 s.
# Since snes_atol_dimensionless became the default of solve(), snes_atol is used only with
# snes_atol_dimensionless=None, and ksp_atol is lowered to the tighter block tolerance.
ABSOLUTE_TOLERANCES = {"snes_atol": 1.0e-6, "ksp_atol": 1.0e-7}
# The peak of the tapered end Robin spring on a --plane-ends mesh (solve's end_robin_k_s), over one opening
# diameter: the lowest worst turning score of the tapered Robin inflations of 2026-12-02 on 400k and 800k
# (~/fsi-library, aneurysm/predeformation.md, "Tapered Robin and plane-only ends: the kink at the rigid slabs")
DEFAULT_END_ROBIN_K_S = 1.0e8
DEFAULT_DIRECT_SOLVER_OPTIONS = fsi3d.DEFAULT_DIRECT_SOLVER_OPTIONS | {"snes_atol": ABSOLUTE_TOLERANCES["snes_atol"]}
DEFAULT_ITERATIVE_SOLVER_OPTIONS = fsi3d.DEFAULT_ITERATIVE_SOLVER_OPTIONS | ABSOLUTE_TOLERANCES
MUMPS_ON_SOLID = (
    fsi3d.MUMPS_ON_SOLID
    | {f"fieldsplit_v_0_fieldsplit_r_{k}": v for k, v in DEFAULT_V_R_OPTIONS.items()}
    | ABSOLUTE_TOLERANCES
)
#: MUMPS_ON_SOLID with additive Schwarz of overlap 2 and a local MUMPS LU per subdomain on the solid velocity block
#: instead of one global MUMPS LU: the solid block of the follower-load phase restarts on 800k at a split Newton
#: tolerance of 1e-7 (aneurism-fsi@1b8536e:jobs/experiments/vs_preconditioners.py, "asm-lu"; xeonmaxq jobs 1560117
#: and 1560118, every step of both phases converged). Each Newton iteration then needs no global factorization.
SOLID_BLOCK_PREFIX = "fieldsplit_v_0_fieldsplit_s_"
ASM_ON_SOLID = {key: value for key, value in MUMPS_ON_SOLID.items() if not key.startswith(SOLID_BLOCK_PREFIX)} | {
    f"{SOLID_BLOCK_PREFIX}{key}": value
    for key, value in {
        "ksp_type": "preonly",
        "pc_type": "asm",
        "pc_asm_overlap": 2,
        "sub_pc_type": "lu",
        "sub_pc_factor_mat_solver_type": "mumps",
    }.items()
}
#: ASM_ON_SOLID with a coarse space on the solid velocity block: multiplicative two-level Schwarz
#: (solid_coarse.TwoLevelSchwarz) with the 12 affine modes on each of 16 parts of every rank's solid nodes, factored
#: by MUMPS, around ASM_ON_SOLID's overlap-2 Schwarz (its options moved under ``local_``). On the frozen solid block
#: of the twin at systole, FGMRES to 1e-8 took 21 iterations on 32 to 128 ranks against 55 to 71 with ASM alone
#: (aneurism-fsi@eab23f8:jobs/experiments/vs_coarse_screen.py, aff16_asm2). solve() registers the solid node
#: coordinates the coarse space needs.
TWO_LEVEL_ON_SOLID = (
    {key: value for key, value in ASM_ON_SOLID.items() if not key.startswith(SOLID_BLOCK_PREFIX)}
    | {
        f"{SOLID_BLOCK_PREFIX}ksp_type": "preonly",
        f"{SOLID_BLOCK_PREFIX}pc_type": "python",
        f"{SOLID_BLOCK_PREFIX}pc_python_type": "solid_coarse.TwoLevelSchwarz",
        f"{SOLID_BLOCK_PREFIX}coarse_space": "aff",
        f"{SOLID_BLOCK_PREFIX}coarse_space_parts": 16,
    }
    | {
        f"{SOLID_BLOCK_PREFIX}local_{key.removeprefix(SOLID_BLOCK_PREFIX)}": value
        for key, value in ASM_ON_SOLID.items()
        if key.startswith(SOLID_BLOCK_PREFIX) and key != f"{SOLID_BLOCK_PREFIX}ksp_type"
    }
)


@contextlib.contextmanager
def log_stage(stage: PETSc.Log.Stage):
    """Log the PETSc events in the block under ``stage`` in -log_view. Stages nest: an inner stage takes the
    time of its block from the outer one."""
    stage.push()
    try:
        yield
    finally:
        stage.pop()


def print_rank_balance(comm: MPI.Comm, counts: dict[str, int]) -> None:
    """Print min, mean and max over the ranks of each count of owned entities, with max/mean and the rank of
    the max. A rank with max/mean well above 1 makes the others wait at the next collective operation."""
    gathered = comm.gather(counts, root=0)
    if comm.rank != 0:
        return
    lines = ["Partition over the ranks (min / mean / max, max/mean, rank of the max):"]
    for name in counts:
        values = np.array([c[name] for c in gathered])
        mean = values.mean()
        lines.append(
            f"  {name}: {values.min()} / {mean:.0f} / {values.max()}, "
            f"{values.max() / mean if mean > 0 else np.nan:.2f}, rank {values.argmax()}"
        )
    print("\n".join(lines), flush=True)


def save_solid_block(
    directory: Path, velocity_matrix: PETSc.Mat, residual: PETSc.Vec, is_v_s: PETSc.IS, coordinates: np.ndarray
) -> None:
    """Save the solid velocity block of ``velocity_matrix`` (rows and columns ``is_v_s``) to ``matrix.petsc``,
    the rows ``is_v_s`` of the velocity part of the nest ``residual`` and the coordinates of the owned solid
    nodes to ``rank-<rank>.npz``, and the owned rows per rank to ``layout.json``, all in ``directory``."""
    comm = velocity_matrix.getComm().tompi4py()
    if comm.rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    block = velocity_matrix.createSubMatrix(is_v_s, is_v_s)
    velocity_residual = residual.getNestSubVecs()[0]
    rhs = velocity_residual.getSubVector(is_v_s)
    try:
        np.savez(directory / f"rank-{comm.rank}.npz", rhs=rhs.getArray(readonly=True), coordinates=coordinates)
    finally:
        velocity_residual.restoreSubVector(is_v_s, rhs)
    viewer = PETSc.Viewer().createBinary(str(directory / "matrix.petsc"), "w", comm=comm)
    block.view(viewer)
    viewer.destroy()
    rows = comm.gather(block.getLocalSize()[0], root=0)
    block.destroy()
    if comm.rank == 0:
        (directory / "layout.json").write_text(f"{rows}\n")
    PETSc.Sys.Print(f"Solid velocity block saved to {directory}")


def save_solid_block_neumann(
    directory: Path,
    form: ufl.Form,
    bcs: list,
    V: dolfinx.fem.FunctionSpace,
    is_v_s: PETSc.IS,
    entity_maps: list,
    solid_facet_tags: tuple[int, ...],
) -> None:
    """Save each rank's unassembled (Neumann) matrix of the solid velocity block, for domain decomposition
    methods that need them (BDDC, GenEO), and the rest of the block.

    ``form`` is the UFL (v, v) form of the Jacobian, which without interface ALE terms gives the whole velocity
    block. Its solid cell integrals and its exterior facet integrals with a subdomain id in ``solid_facet_tags``
    (the free outer wall) are assembled as PETSc's MATIS, with ``bcs`` and 1 on the diagonal of their rows, as
    dolfinx's assemble_jacobian does: each rank's matrix covers its own solid cells only. The rest is assembled as
    usual, with 0 on the diagonal of the rows of ``bcs``:
    - the fluid's integrals (the fluid cells and the outlets), which add to the rows of the interface nodes, solid
      dofs, and on a rank without the solid cells there make small pieces that are unsymmetric and indefinite;
    - the interface integrals on the solid side, the follower pressure load. Its stiffness is symmetric only
      summed over the whole interface: on one rank's part it has a skew part along the cut, which made the
      Neumann matrices of 13 of 16 ranks indefinite (2 to 18 negative pivots in MUMPS's LDL^T) on the 800k twin's
      systole block, against none without it, while the block itself has none.
    Both are restricted to the rows and columns ``is_v_s``. Writes ``neumann-<rank>.npz`` (the CSR arrays of the
    local matrix, entries below 1e-14 of the largest dropped, and the index of each local row in the numbering of
    ``matrix.petsc``, save_solid_block, without the rows that none of the rank's solid cells touch) and
    ``rest.petsc``, so that their sum is the block."""
    import scipy.sparse  # only for this diagnostic

    comm = V.mesh.comm
    if comm.rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    index_map, bs = V.dofmap.index_map, V.dofmap.index_map_bs
    # The solid block's numbering: the owned rows of is_v_s, rank after rank, as createSubMatrix numbers them
    owned_solid = is_v_s.getIndices() - bs * index_map.local_range[0]
    block_start = comm.exscan(len(owned_solid)) or 0
    block_index = dolfinx.fem.Function(V)
    block_index.x.array[:] = -1.0
    block_index.x.array[owned_solid] = block_start + np.arange(len(owned_solid))
    block_index.x.scatter_forward()

    def on_solid(integral):
        if integral.integral_type() == "cell":
            return integral.subdomain_id() in (CellTag.SOLID, (CellTag.SOLID,))
        ids = integral.subdomain_id()
        ids = ids if isinstance(ids, tuple) else (ids,)
        if integral.integral_type() == "exterior_facet" and all(i in solid_facet_tags for i in ids):
            return True
        return False

    solid_integrals = [integral for integral in form.integrals() if on_solid(integral)]
    rest_integrals = [integral for integral in form.integrals() if not on_solid(integral)]
    PETSc.Sys.Print(
        "Neumann split of the (v, v) form: unassembled "
        + ", ".join(f"{i.integral_type()} {i.subdomain_id()}" for i in solid_integrals)
        + "; assembled "
        + ", ".join(f"{i.integral_type()} {i.subdomain_id()}" for i in rest_integrals)
    )
    v_bcs = [bc for bc in bcs if V._cpp_object.contains(bc.function_space)]

    solid_form = dolfinx.fem.form(ufl.Form(solid_integrals), entity_maps=entity_maps)
    matrix = dolfinx.fem.petsc.assemble_matrix(solid_form, bcs=v_bcs, diag=1.0, kind="is")
    matrix.assemble()
    local = matrix.getISLocalMat()
    indptr, indices, values = local.getValuesCSR()
    local_matrix = scipy.sparse.csr_matrix((values, indices, indptr), shape=local.getSize())
    # Global velocity dof of each local row, and its position among the rank's owned and ghost dofs of V
    global_dofs = matrix.getLGMap()[0].getIndices()
    local_nodes = index_map.global_to_local(global_dofs // bs)
    rows_block = np.rint(block_index.x.array[bs * local_nodes + global_dofs % bs]).astype(np.int64)
    solid = np.flatnonzero(rows_block >= 0)
    block = local_matrix[solid][:, solid].tocsr()
    largest = comm.allreduce(float(np.abs(block.data).max()) if block.nnz else 0.0, op=MPI.MAX)
    block.data[np.abs(block.data) < 1e-14 * largest] = 0.0
    block.eliminate_zeros()
    touched = (block.getnnz(axis=1) > 0) | (block.getnnz(axis=0) > 0)
    block = block[touched][:, touched].tocsr()
    np.savez(
        directory / f"neumann-{comm.rank}.npz",
        indptr=block.indptr,
        indices=block.indices,
        data=block.data,
        rows=rows_block[solid][touched],
    )
    matrix.destroy()

    rest_form = dolfinx.fem.form(ufl.Form(rest_integrals), entity_maps=entity_maps)
    rest_matrix = dolfinx.fem.petsc.assemble_matrix(rest_form, bcs=v_bcs, diag=0.0)
    rest_matrix.assemble()
    rest_block = rest_matrix.createSubMatrix(is_v_s, is_v_s)
    viewer = PETSc.Viewer().createBinary(str(directory / "rest.petsc"), "w", comm=comm)
    rest_block.view(viewer)
    viewer.destroy()
    rest_block.destroy()
    rest_matrix.destroy()
    PETSc.Sys.Print(f"Unassembled (MATIS) solid velocity block and the assembled rest saved to {directory}")


def abort_on_uncaught_exception() -> None:
    """Make an exception that nothing catches on one rank print its traceback and abort every rank at once.

    Without it the other ranks wait in their next collective until the job's time limit, and the jobs chained after
    it with ``--dependency=afterok`` never start: job 1561202 (800k twin, defq n001, 2026-12-04) stopped at step 88
    when rank 0's write to its VaSP log on D1 raised OSError [Errno 121] Remote I/O error, and its 63 other ranks hung
    at full CPU until cancelled. ``python -m mpi4py`` is not enough: it calls MPI_Abort only at interpreter exit,
    after petsc4py's exit handler has entered the collective PetscFinalize on the failing rank, so that rank hangs
    too (4 workstation ranks, rank 0's VaSP log on /dev/full: still running 4 minutes after the traceback)."""

    def excepthook(exc_type, exc, tb):
        sys.__excepthook__(exc_type, exc, tb)
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        MPI.COMM_WORLD.Abort(1)

    sys.excepthook = excepthook


#: The absolute tolerances of the Newton and linear solvers, which scale_absolute_tolerances multiplies by dt.
ABSOLUTE_TOLERANCE_KEYS = ("snes_atol", "ksp_atol")


def scale_absolute_tolerances(solver_options: dict, dt: float) -> dict:
    """``solver_options`` with the absolute tolerances of the Newton and linear solvers multiplied by ``dt``.

    The momentum equation of the residual is multiplied by dt (``FSIForms.build_residual``), the mass equation is
    not. Tolerances given for the residual without the factor, as aneurismFSI.py had it until its port onto
    xfsi_solver 0a9f64f, then hold the momentum residual as tightly as before, at any dt."""
    return solver_options | {key: solver_options[key] * dt for key in ABSOLUTE_TOLERANCE_KEYS if key in solver_options}


def solve(
    mesh_path,
    T,
    dt_val,
    output_path,
    qoi_path,
    elements={  # noqa: B006
        "U": ("P", 2, (3,)),
        "V": ("P", 2, (3,)),
        "P": ("P", 1),
    },
    solver_options=None,
    mesh_motion_type=None,
    rho_f=1025.0,
    nu_f=3.5e-3 / 1025.0,  # kinematic viscosity, mu_f / rho_f with mu_f = 3.5e-3 Pa s
    rho_s=1.0e3,
    mu_s=1.0e6 / (2.0 * (1.0 + 0.45)),  # E = 1 MPa, nu_s = 0.45
    nu_s=0.45,
    lambda_s=None,
    solid_material="stvk",
    mooney_rivlin_3=None,
    robin_k_s=0.0,
    robin_c_s=0.0,
    backflow_beta=0.0,
    U_in=0.611,  # mean inflow velocity, the flux of the plug inflow of 0.623 m/s used before
    t_ramp_u=0.05,
    p_in_max=5333.0,  # (40 mmHg)
    t_ramp_p=0.05,
    t_start_p=0.0,
    ramp_shape="linear",
    absolute_theta_shift=None,
    relative_theta_shift=None,
    checkpoint_dir=None,
    checkpoint_every=None,
    output_every=None,
    restart=False,
    initial_state_dir=None,
    snapshot_dir=None,
    snapshot_times=(),
    gamma_reassemble=0.1,
    max_quadrature_degree=8,
    mesh_motion_options=None,
    mesh_motion_max_quadrature_degree=8,
    det_F_lattice_degree=4,
    requires_v_sub_IS=None,
    mumps_sphere_margin=1.0e-3,
    pin_v_r=None,
    scale_atol_by_dt=True,
    snes_atol_v=None,
    snes_atol_p=None,
    snes_atol_dimensionless=1e-6,
    ksp_block_convergence=False,
    interface_load="follower",
    interface_ale=False,
    interface_ale_quadrature_degree=None,
    interface_ale_rows=("momentum", "mass"),
    interface_pressure_traction_jacobian=False,
    interface_pressure_traction_quadrature_degree=None,
    predict_displacements=True,
    skip_dirichlet_lifting=True,
    newton_log_path=None,
    vasp_log=True,
    vasp_log_every=1,
    vasp_log_path=None,
    probe_points=None,
    solid_probe_points=None,
    inflow="parabolic",
    interface_pressure="constant",
    flow_coefficients_path=None,
    pressure_coefficients_path=None,
    Q_mean=1.25e-6,
    P_mean=11200.0,
    T_cycle=0.951,
    womersley_nu=3.5e-3,  # VaSP's value: its dynamic viscosity mu_f, see pulsatile_bcs.py
    log_steady_state=False,
    steady_state_window=10,
    snes_converged_reason_on=True,
    *,
    end_robin_k_s=None,
    end_robin_diameters=1.0,
    solid_block_save_dir=None,
):
    """Solve the FSI problem of a sidewall aneurysm on the internal carotid artery, with the set-up of the
    turtleFSI runs of Aneu10a.py and Souche & Valen-Sendstad (J. Biomech. 145, 2022): a St. Venant-Kirchhoff
    wall that deforms only around the aneurysm sac (``FacetTag.FSI``, ``FacetTag.OUTER_FREE``) and is clamped
    elsewhere, driven by a parabolic inflow of mean velocity ``U_in`` along the averaged inlet normal and a
    pressure load ``p_in_max`` on the solid side of the FSI interface, both ramped up linearly from rest over
    ``t_ramp_u`` and ``t_ramp_p``. The outlets are traction free. The turtleFSI runs had a plug inflow
    instead, of the same flux.

    The solver is that of threeDfsi_simplified.py, Newton's method on the velocity and pressure only, with
    the solid displacement from the kinematic relation and the fluid displacement from the mesh motion
    ``mesh_motion_type``, by default ``harmonic_mesh_motion``. The (v, p) solve is set by ``solver_options``:
    ``DEFAULT_DIRECT_SOLVER_OPTIONS``, MUMPS LU; ``DEFAULT_ITERATIVE_SOLVER_OPTIONS``, FGMRES with a Schur
    fieldsplit and one GAMG V-cycle on the velocity block; or ``MUMPS_ON_SOLID`` (the default) with
    ``requires_v_sub_IS=True`` (the default with it: ``requires_v_sub_IS=None`` sets the inner split when the
    options configure it), the same with the velocity block split again into the dofs on solid cells
    within ``mumps_sphere_margin`` (in metres) of the elastic wall (the FSI sphere of the mesh, or the wall
    outside the rigid slabs at the openings on a mesh from retag_rigid_ends.py), by MUMPS LU, and
    the dofs on the other solid cells and the fluid dofs, each by block Jacobi with ILU(0). With the
    default margin of 1 mm, MUMPS gets 40% of the solid dofs of the 800k mesh. The mesh at ``mesh_path`` is
    the XDMF file from make_tagged_mesh.py, with the tags of boundary_tags.py and any number of outlets, from
    any VaSP mesh, or from retag_rigid_ends.py, whose wall is rigid only within about one diameter of each
    opening and elastic elsewhere. The FSI sphere, the rigid region and the dome of the QoIs are read from the
    ``*_tags.json`` file next to it; without one, they are those of the ICA aneurysm. The other
    arguments are those of ``threeDfsi_simplified.solve``.

    As in threeDfsi_simplified, with ``predict_displacements=True``, the default, the displacements are
    predicted from the velocity of the previous step, u_s = u_s_old + dt * v_old and the same on the FSI
    interface for u_f, with its mesh motion, by an initial-guess hook before each Newton solve. With
    ``gamma_reassemble=None``, the Jacobian is reassembled in every Newton iteration instead of reused,
    and with ``newton_log_path``, every Newton iterate is recorded in that file by
    ``xfsi_solver.tools.newton_log.NewtonLog``.

    With ``vasp_log``, the default, the run writes the lines that VaSP's ``vasp-log-plotter`` parses (see
    vasp_log.py): a parameter dict at start-up, a line per Newton iterate, and every ``vasp_log_every`` steps
    the flow statistics, the probe values, the interface pressure and the step time, with the definitions of
    VaSP's turtleFSI problems (see 4778c49:docs/vasp-integration/measurement-caveats.md). The plotter plots the
    per-step lines against the steps that have them. They go to stdout, among the other output, or with
    ``vasp_log_path`` to that file alone, written anew (so give a restart a file of its own, as
    jobs/fsi/aneurismFSI.sh does). The fluid probes ``probe_points`` (v and p) and the
    solid probes ``solid_probe_points`` (u), arrays of points in metres, default to those that
    make_tagged_mesh.py found next to the VaSP mesh, if any.

    The boundary data of VaSP's aneurysm problem (VaSP v1.1, ``src/vasp/simulations/aneurysm.py``) replace the
    steady ones with ``inflow="womersley"`` and ``interface_pressure="fourier"`` (see pulsatile_bcs.py), each
    on its own:

    - ``inflow="womersley"``: the Womersley profile of the flow rate Q_mean Re sum_n C_n exp(i n omega t),
      omega = 2 pi / ``T_cycle``, with C_n from the VaSP coefficient file ``flow_coefficients_path``
      (``FC_MCA_10``), in the circle of the inlet area about the inlet centroid, along the averaged inlet
      normal, with the Womersley numbers of the viscosity ``womersley_nu``. It is ramped up by VaSP's
      cosine ramp over ``t_ramp_u`` (VaSP: 0.25 s), and ``U_in`` is not used.
    - ``interface_pressure="fourier"``: P_mean |sum_n C_n exp(i n omega t)|, with C_n from
      ``pressure_coefficients_path`` (``FC_Pressure``), ramped up by the cosine ramp over ``t_ramp_p``
      (VaSP: 0.2 s), in place of ``p_in_max``.

    The interface pressure load of a step is theta-weighted between its values at t^n and t^{n+1}, as every
    other term of the residual is, so that the scheme stays second order in time while the load changes.

    VaSP's aneurysm problem also has ``rho_f=1000``, ``nu_f=3.5e-6`` and a fixed theta = 0.501, which is
    ``absolute_theta_shift=0.001``. jobs/fsi/aneurismFSI.sh sets all of these with ``BCS=vasp``. The defaults are
    the steady set-up.

    VaSP's pre-deformation (VaSP v1.1, ``src/vasp/simulations/predeform.py``, sub-project 06) inflates the
    imaged mesh to the steady state of a mean load, whose last displacement ``vasp-predeform-mesh`` then
    subtracts from the mesh. Its loads are steady ones with other ramps, and, in place of its own defaults,
    the means of the pulsatile data above:

    - ``ramp_shape="cosine"``: the steady inflow and pressure are ramped by VaSP's cosine ramp, the inflow over
      [0, ``t_ramp_u``] and the pressure over [``t_start_p``, ``t_ramp_p``] (VaSP: [0, 0.2] s and
      [0.2, 0.9] s), in place of the linear ramps of the default ``ramp_shape="linear"``, which also start
      at ``t_start_p`` for the pressure, by default 0.
    - ``U_in=None``: the parabolic inflow carries the flux ``Q_mean``, U_in = Q_mean / A for the inlet area A.
    - ``interface_pressure="fourier_mean"``: a steady interface pressure, the time mean over a cycle of that of
      ``interface_pressure="fourier"`` (``FourierPressure.cycle_mean``, about 1.011 ``P_mean``), in place
      of ``p_in_max``.
    - theta = 1, backward Euler, is ``absolute_theta_shift=0.5``.

    With ``log_steady_state``, every step prints max |u_s| and max |u_s - u_s_old| over the solid nodes, and
    the end of the run the change of u_s over its last ``steady_state_window`` steps, relative to max |u_s|.
    jobs/fsi/aneurismFSI.sh sets all of these with ``BCS=predeform``, from the same variables as ``BCS=vasp``.

    VaSP's ``predeform.py`` also has another wall, which the main run need not share (measurement caveat 16):

    - ``solid_material="mooney_rivlin_3"``: the compressible three-term Mooney-Rivlin solid of
      ``xfsi_solver.fsi.materials.Solid.MR3_piola``, with the coefficients ``mooney_rivlin_3``, a dict of
      ``"C10"``, ``"C01"`` and ``"C11"`` in Pa and optionally ``"D1"`` in 1/Pa. Without ``"D1"``, the bulk
      modulus 2 / D1 is lambda_s + 2 mu_s / 3, as in turtleFSI's ``W_Mooney_Rivlin``, whose energy this is.
      ``predeform.py`` has C10 = 0, C01 = 0.02 MPa and C11 = 1.8 MPa. The default, ``"stvk"``, is the
      St. Venant-Kirchhoff wall of ``mu_s`` and ``lambda_s`` (or ``nu_s``).
    - ``robin_k_s`` and ``robin_c_s``: a Robin condition on the free outer surface of the wall
      (``FacetTag.OUTER_FREE``, which is VaSP's outer wall inside the FSI sphere), the traction
      -(k_s u_s + c_s v) of an elastic and viscous support (Moireau et al., Biomech. Model. Mechanobiol. 11,
      2012), in Pa/m and Pa s/m, with the theta weighting of the solid stress, as in turtleFSI's
      ``solid.py``. ``predeform.py`` has k_s = 1e5 and c_s = 10; the default, 0 and 0, is traction free.
    - ``end_robin_k_s`` and ``end_robin_diameters``: added outer-wall stiffness (Pa/m) at each opening
      tapering linearly with inward distance in the reference mesh, over ``end_robin_diameters`` opening
      diameters. It needs a mesh tagged with ``--plane-ends`` (the default of ``make_tagged_mesh.py``). The
      default, ``None``, is ``DEFAULT_END_ROBIN_K_S`` (1e8 Pa/m, the best of the tapered Robin inflations of
      2026-12-02 at 1 diameter) on such a mesh and 0 on any other; 0 on a plane-ends mesh is plane-only pins.
    - ``backflow_beta``: backflow stabilisation on the outlets (Bazilevs et al., Comput. Methods Appl. Mech.
      Engrg. 198, 2009; Esmaily Moghadam et al., Comput. Mech. 48, 2011), the traction
      beta rho_f / 2 (v . n)_- v with (v . n)_- = min(v . n, 0) and n the outward normal, theta-weighted as the
      convective term is. Where fluid enters through an outlet, the convective term brings in the kinetic
      energy flux rho_f / 2 (v . n) |v|^2 that a traction-free outlet leaves unchecked; beta = 1 cancels it,
      and outflow is untouched. The mesh is fixed on the outlets, so v is the velocity relative to the mesh
      there and the reference normal is the current one. The default, 0, leaves the outlets traction free.

    With ``output_every``, the solver writes u and v to ``output_path`` as VTX BP4 and p to the
    adjacent ``<stem>_p.bp``. The fixed mesh is written once per series and cell tags go to
    ``<stem>_cell_tags.bp``. An explicit ``.vtkhdf`` output path selects the single-file visualization
    writer. A restart adds ``_from_t<t>`` to each output file's stem.

    Restart checkpoints and snapshots are VTKHDF files. The solver also reads older ADIOS2
    ``.bp`` checkpoints.

    With ``snapshot_dir``, the state at the time steps closest to the times ``snapshot_times`` is also
    kept, each in a checkpoint directory ``snapshot_dir/t<t:.4f>`` of its own, by
    ``xfsi_solver.tools.checkpoint.SnapshotWriter``, from which a run starts with ``initial_state_dir``.
    A new run removes the snapshots of an earlier run in ``snapshot_dir``, and a restart keeps those up
    to the step it resumes from.

    ``pin_v_r=None``, the default, is ``False`` on a mesh tagged with ``--plane-ends``, which has no rigid
    wall to pin, and ``True`` on any other. With ``pin_v_r=True``, v = 0 is imposed on every node of the solid cells farther than
    ``mumps_sphere_margin`` from the elastic wall: the dofs of v_r in ``MUMPS_ON_SOLID``, with any solver. That
    wall is clamped on both faces already (RIGID outside, NO_SLIP on the lumen), so the fluid sees v = 0 there
    either way; the condition removes the free dofs inside it, whose block ILU(0) solved badly for the nearly
    incompressible Mooney-Rivlin wall, and the elastic wall is then clamped ``mumps_sphere_margin`` inside the
    rigid region. Their v is set to 0 in the start state too. The condition is homogeneous and spread over the
    volume, so it needs ``skip_dirichlet_lifting=True``: lifting by it would take the Jacobian kernels on
    every cell of the rigid wall in every residual. ``pin_v_r=False`` leaves those dofs free, as before
    the option existed.

    With ``skip_dirichlet_lifting=True``, the default, the residual is assembled without lifting the
    Dirichlet conditions of v, and every Newton iterate holds their values exactly, by
    ``xfsi_solver.tools.skip_dirichlet_lifting``; the lifting by the no-slip condition, exactly zero, cost
    about a Jacobian assembly on the wall in every residual. The iterates differ from those with the
    lifting only in the first Newton step of a time step, and agree to the Newton tolerance.

    The momentum equation of the residual is multiplied by dt, as in ``FSIForms.build_residual``, and the mass
    equation is not. With ``scale_atol_by_dt=True``, the default, the absolute tolerances ``snes_atol`` and
    ``ksp_atol`` of ``solver_options`` are multiplied by dt (``scale_absolute_tolerances``): they are given for
    the momentum residual without the factor, as they were before the factor came in, at any dt, while the mass
    residual is held dt times more tightly than before. The option sets of this module have snes_atol 1e-6 and
    ksp_atol 1e-7 (``ABSOLUTE_TOLERANCES``, where the measurements are). ``scale_atol_by_dt=False`` takes them as
    they are.

    The interface pressure (``p_in_max`` or the Fourier pressure, ramped) is a follower load by default,
    ``interface_load="follower"``: on the deformed area, p cof(F) N dA with F = I + grad u_s (Nanson), as a fluid
    pressure acts, theta-weighted as the pressure term of the fluid is:
    theta p^{n+1} cof(F^{n+1}) N + (1 - theta) p^n cof(F^n) N. With u_s condensed in v, the Jacobian holds its
    derivative exactly. ``interface_load="dead"`` is the force p N dA on the reference area, with the reference
    normal, as in VaSP's code (measurement caveat 14). From rest to t = 0.3 on 800k (eX3, 2026-12-01) the follower
    load took 2.48 Newton iterations and 25 Jacobian assemblies per 3000 steps against 2.85 and 67, 14% less time,
    and gave 35% more dome displacement. Don't switch the load at a state reached under the other one: the large
    transient that follows made Newton fail with Jacobian reuse.

    With ``snes_atol_v`` and ``snes_atol_p``, given together, Newton stops when the residual's norm on the rows of
    v (momentum) is at most ``snes_atol_v`` and that on the rows of p (mass) at most ``snes_atol_p``, each on its
    own (``block_convergence.BlockConvergence``), instead of the norm of the whole residual at most ``snes_atol``;
    ``snes_rtol`` and ``snes_max_it`` still apply. ``snes_atol_v`` is given as ``snes_atol`` is, for the momentum
    residual without the factor dt, and multiplied by dt with ``scale_atol_by_dt``; ``snes_atol_p`` is for the mass
    residual, a volume flux in m^3/s, and is taken as it is. A ``ksp_atol`` above the tighter of the two is lowered
    to it, since a Krylov solve that starts below ``ksp_atol`` returns no update and Newton would stall.

    ``snes_atol_dimensionless``, 1e-6 by default, gives both as one dimensionless number, times the size of each
    equation's largest terms (``snes_atol_v`` and ``snes_atol_p``, when given, take its place, and
    ``snes_atol_dimensionless=None`` without them is PETSc's test of the whole residual with ``snes_atol``): the
    momentum rows (multiplied by dt) are held to ``snes_atol_dimensionless`` times dt P A, with P the interface
    pressure scale (``P_mean`` with ``interface_pressure="fourier"``, otherwise ``p_in_max``) and A the area of the
    FSI interface, and the mass rows to ``snes_atol_dimensionless`` times the flow rate Q (``Q_mean`` with
    ``inflow="womersley"``, otherwise ``U_in`` times the inlet area), so that both are converged to the same
    fraction of their size, as the physical scaling of the FSI2 dimensional analysis does (xfsi_solver PR #28). The
    scales are those at full load, so the ramp is held to the same absolute accuracy. On the 800k rigid-ends mesh at
    P_mean 11.2 kPa and Q_mean 3.58e-6 m^3/s, momentum 1e-6 times dt is about 1.1e-7 and mass 1e-11 about 2.8e-6 of
    their scales. The default 1e-6: on the 800k
    rigid-ends state at full load (t = 0.3, 20 steps, MUMPS_ON_SOLID, 28 workstation ranks) it took 2.80 Newton
    iterations and 16.3 s per step, with QoI errors of at most 4.9e-3 of their change over the 20 steps (F_y),
    against 1.95, 11.9 s and 1.2e-2 for the whole-norm test with snes_atol 1e-6 times dt, and 2.75, 12.8 s and
    9.6e-2 for the residual without the factor dt and snes_atol 1e-7, the setting of the earlier production runs,
    which held the mass residual to only about 1e-5 of Q.

    With ``ksp_block_convergence=True`` the Krylov solve of each Newton iteration stops
    by the same blocks too (``block_convergence.BlockKSPConvergence``): when each block of the linear residual is at
    most ``ksp_rtol`` times that block of the right-hand side, or below the block's Newton tolerance, instead of the
    norm of the whole residual against ``ksp_rtol`` and ``ksp_atol``. It builds the residual in every iteration, one
    product with the Jacobian.

    With ``interface_ale=True``, the Jacobian also holds the derivatives of the momentum and mass equations with
    respect to the interface displacement, through the interface dofs of u_f, by
    ``xfsi_solver.tools.interface_ale.InterfaceALE``, as in threeDfsi_simplified: theta * dt * C K, with C the
    derivative of the residual with respect to u_f, assembled on the fluid cells with a dof on the FSI interface,
    and K the map from v to the interface dofs of u_f. The derivatives through the interior of the fluid mesh are
    still left out. The Jacobian is then a nest matrix with any ``solver_options``. With
    ``interface_ale_quadrature_degree``, C is integrated with that degree instead of that of the residual, an
    approximation of the derivative that is cheaper to assemble. ``interface_ale_rows`` selects the rows that get
    the terms: ``"momentum"`` (the (v, v) block) and ``"mass"`` (the (p, v) block), by default both. On FSI2 and
    the 3D benchmark these terms kept Newton's contraction independent of the mean fluid pressure. Here the mean
    pressure is a load on the solid side of the interface with the normal of the reference configuration, whose
    derivative J_0 holds exactly, so they act only through the fluid's own pressure and stresses.

    With ``interface_pressure_traction_jacobian=True``, the form the Jacobian is derived from also gets the
    derivative of the fluid pressure's force on the interface through the interface's motion,
    dt * theta * (-p) (cof(F(u_interface)) - cof(F(u_f))) N . dv on the fluid side of the interface, with
    u_interface = u_f_old + dt * (theta * v + (1 - theta) * v_old)
    (``xfsi_solver.tools.interface_pressure_traction``). It is zero, so the residual and the solution are
    unchanged, and it is a lighter alternative to ``interface_ale``, whose terms already hold it, so the two do
    not go together. ``interface_pressure_traction_quadrature_degree`` sets its quadrature degree, which by
    default is UFL's estimate, capped at ``max_quadrature_degree``.

    With the velocity sub-split (``requires_v_sub_IS``), ``solid_block_save_dir`` saves the solid velocity
    block of the first assembled Jacobian, the matching rows of the residual at that iterate and the
    reference coordinates of the owned solid nodes, for testing preconditioners of that block on its own
    (``jobs/experiments/vs_coarse_screen.py``). It also saves each rank's unassembled (Neumann) matrix of the
    block, from a MATIS assembly of the (v, v) form, for BDDC and GenEO (not with ``interface_ale``). The block
    keeps the run's row distribution, so it must be loaded on the same number of ranks. The run continues as
    usual.

    Each QoI row ends with the smallest and largest J = det(F) in the solid and on the fluid mesh
    (``xfsi_solver.tools.qoi.DET_F_COLUMNS``), sampled at the points of a lattice of degree
    ``det_F_lattice_degree`` on each cell; a J <= 0 raises ``RuntimeError`` after its row is written.
    ``solve`` returns the Newton statistics of the run and these ranges per step, as
    ``threeDfsi_simplified.solve`` does.
    """
    if inflow not in ("parabolic", "womersley"):
        raise ValueError(f"inflow must be 'parabolic' or 'womersley', not {inflow!r}")
    if interface_pressure not in ("constant", "fourier", "fourier_mean"):
        raise ValueError(
            f"interface_pressure must be 'constant', 'fourier' or 'fourier_mean', not {interface_pressure!r}"
        )
    if ramp_shape not in ("linear", "cosine"):
        raise ValueError(f"ramp_shape must be 'linear' or 'cosine', not {ramp_shape!r}")
    if inflow == "womersley" and flow_coefficients_path is None:
        raise ValueError("inflow='womersley' needs flow_coefficients_path, VaSP's FC_MCA_10")
    if interface_pressure in ("fourier", "fourier_mean") and pressure_coefficients_path is None:
        raise ValueError(
            f"interface_pressure={interface_pressure!r} needs pressure_coefficients_path, VaSP's FC_Pressure"
        )
    if interface_pressure == "fourier" and t_start_p != 0.0:
        raise ValueError("interface_pressure='fourier' ramps from t = 0, so t_start_p must be 0")
    steady_ramp = cosine_ramp if ramp_shape == "cosine" else linear_ramp
    pulsatile = inflow == "womersley" or interface_pressure == "fourier"
    check_start_options(restart, checkpoint_dir, checkpoint_every, initial_state_dir, snapshot_dir, snapshot_times)
    check_interface_ale_rows(interface_ale_rows)
    if not ((end_robin_k_s is None or 0.0 <= end_robin_k_s < np.inf) and 0.0 < end_robin_diameters < np.inf):
        raise ValueError("The end Robin stiffness must be nonnegative and its length positive and finite")
    if interface_load not in ("dead", "follower"):
        raise ValueError(f"interface_load must be 'dead' or 'follower', not {interface_load!r}")
    if (snes_atol_v is None) != (snes_atol_p is None):
        raise ValueError("snes_atol_v and snes_atol_p go together: give both, or neither for PETSc's test")
    if ksp_block_convergence and snes_atol_v is None and snes_atol_dimensionless is None:
        raise ValueError(
            "ksp_block_convergence needs block tolerances: snes_atol_v and snes_atol_p, or snes_atol_dimensionless"
        )
    if snes_atol_dimensionless is not None and not (0 < snes_atol_dimensionless < np.inf):
        raise ValueError(f"snes_atol_dimensionless must be positive and finite, not {snes_atol_dimensionless!r}")
    check_interface_pressure_traction_jacobian(
        interface_pressure_traction_jacobian, interface_ale, interface_pressure_traction_quadrature_degree
    )
    if max_quadrature_degree is None:
        raise ValueError(
            "the 3d solver needs a quadrature cap, so max_quadrature_degree cannot be None: the degrees that "
            "UFL estimates (19 in the residual, 25 in the Jacobian) are far too expensive on tetrahedra"
        )
    if mesh_motion_max_quadrature_degree is None:
        raise ValueError(
            "the 3d solver needs a quadrature cap on the mesh motion, so mesh_motion_max_quadrature_degree cannot "
            "be None: its residual is assembled in every Newton iteration"
        )
    if elements["U"] != elements["V"]:
        raise ValueError(
            f"The nodal update needs the same element for U and V, not {elements['U']} and {elements['V']}"
        )
    theta_val = theta_value(dt_val, absolute_theta_shift, relative_theta_shift, 1.0)
    lambda_s_val = lame_lambda(mu_s, nu_s, lambda_s)
    mooney_rivlin_3 = solid_material_coefficients(solid_material, mooney_rivlin_3, mu_s, lambda_s_val)

    if solver_options is None:
        solver_options = MUMPS_ON_SOLID
    if requires_v_sub_IS is None:
        # The inner split of the velocity block: set by MUMPS_ON_SOLID's options for the split of v_0
        requires_v_sub_IS = any(key.startswith("fieldsplit_v_0_fieldsplit_") for key in solver_options)
    if solid_block_save_dir is not None and not (requires_v_sub_IS and solver_options.get("pc_type") == "fieldsplit"):
        raise ValueError("solid_block_save_dir needs the velocity sub-split (requires_v_sub_IS) of a fieldsplit")
    if solid_block_save_dir is not None and interface_ale:
        # The unassembled copy (save_solid_block_neumann) is assembled from the (v, v) form alone
        raise ValueError("solid_block_save_dir does not hold the interface ALE terms; set interface_ale=False")
    # The option set as given, which the summary at the end names
    given_solver_options = solver_options
    if scale_atol_by_dt:
        solver_options = scale_absolute_tolerances(solver_options, dt_val)
    if mesh_motion_type is None:
        mesh_motion_type = harmonic_mesh_motion

    # load mesh and meshtags

    with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
        mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
        cell_tags = infile.read_meshtags(mesh, name="cell_tags")
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        facet_tags = infile.read_meshtags(mesh, name="facet_tags")

    # Owned cells and facets only, so ghosts are not counted twice
    n_owned_cells = mesh.topology.index_map(cell_tags.dim).size_local
    owned_cell_tag_values = cell_tags.values[cell_tags.indices < n_owned_cells]

    unique_cell_tags_local = np.unique(owned_cell_tag_values)
    unique_cell_tags_gathered = comm.allgather(unique_cell_tags_local)
    unique_cell_tags_global = np.unique(np.concatenate(unique_cell_tags_gathered))
    if not np.array_equal(unique_cell_tags_global, np.array([CellTag.FLUID, CellTag.SOLID])):
        raise RuntimeError(f"Unexpected cell tags: {unique_cell_tags_global}")

    n_owned_facets = mesh.topology.index_map(facet_tags.dim).size_local
    owned_facet_tag_values = facet_tags.values[facet_tags.indices < n_owned_facets]

    unique_facet_tags_local = np.unique(owned_facet_tag_values)
    unique_facet_tags_gathered = comm.allgather(unique_facet_tags_local)
    unique_facet_tags_global = np.unique(np.concatenate(unique_facet_tags_gathered))
    tag_info = read_tag_info(mesh_path)
    plane_ends = tag_info.plane_ends
    # The defaults follow the mesh: plane-end pins with the tapered end Robin on a --plane-ends mesh, the
    # pinned rigid wall on any other
    if pin_v_r is None:
        pin_v_r = not plane_ends
    if end_robin_k_s is None:
        end_robin_k_s = DEFAULT_END_ROBIN_K_S if plane_ends else 0.0
    outlet_tags = check_facet_tags(unique_facet_tags_global, plane_ends=plane_ends)
    rigid_region = tag_info.opening_region()
    if plane_ends:
        if rigid_region is not None or pin_v_r:
            raise ValueError("A plane-ends mesh needs pin_v_r=False and no rigid slabs")
        # The elastic-solid and fluid blocks cover all velocity DOFs in this case.
        solver_options = {
            key: value for key, value in solver_options.items() if not key.startswith("fieldsplit_v_0_fieldsplit_r_")
        }
    if end_robin_k_s and not plane_ends:
        raise ValueError("The tapered end Robin support needs a mesh tagged with --plane-ends")
    end_region = opening_region(mesh, facet_tags, end_robin_diameters) if end_robin_k_s else None
    elastic_name = "elastic wall" if plane_ends or rigid_region else "sphere"

    def near_elastic_wall(coordinates: np.ndarray) -> np.ndarray:
        """Select all solid DOFs with plane pins, or extend the elastic part by mumps_sphere_margin."""
        if plane_ends:
            return np.ones(len(coordinates), dtype=bool)
        if rigid_region is None:
            distance = np.linalg.norm(coordinates - np.asarray(tag_info.fsi_center), axis=1)
            return distance <= tag_info.fsi_radius + mumps_sphere_margin
        return ~rigid_region.contains(coordinates, shrink=mumps_sphere_margin)

    if comm.rank == 0:
        print(
            f"Mesh {mesh_path}: outlets {outlet_tags}, FSI sphere centre {tag_info.fsi_center}, "
            f"radius {tag_info.fsi_radius}"
        )
        if plane_ends:
            print("Wall clamped at the solid end rings; full lumen interface moves")
        if rigid_region is not None:
            slabs = ", ".join(
                f"{o.tag}: {rigid_region.slab_diameters(o) * o.diameter * 1e3:.2f} mm" for o in rigid_region.openings
            )
            print(f"Wall rigid only in slabs at the openings ({slabs}); the sphere only marks the aneurysm")

    # create submesh for fluid

    fluid_mesh, fluid_cell_map, fluid_vertex_map, _ = dolfinx.mesh.create_submesh(
        mesh, mesh.topology.dim, cell_tags.find(CellTag.FLUID)
    )

    # create submesh for solid

    solid_mesh, solid_cell_map, solid_vertex_map, _ = dolfinx.mesh.create_submesh(
        mesh, mesh.topology.dim, cell_tags.find(CellTag.SOLID)
    )

    # create entity maps for mixed mesh integration

    entity_maps = [fluid_cell_map, solid_cell_map]

    # Need facet tags on the fluid and solid mesh
    solid_facet_tags = dolfinx.mesh.transfer_meshtags_to_submesh(
        facet_tags, solid_mesh, solid_vertex_map, solid_cell_map
    )
    fluid_facet_tags = dolfinx.mesh.transfer_meshtags_to_submesh(
        facet_tags, fluid_mesh, fluid_vertex_map, fluid_cell_map
    )

    fluid_mesh.topology.create_connectivity(fluid_mesh.topology.dim - 1, fluid_mesh.topology.dim)
    solid_mesh.topology.create_connectivity(solid_mesh.topology.dim - 1, solid_mesh.topology.dim)

    # Create measure with  meshtags

    dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)

    dx_fluid = dx(CellTag.FLUID)
    dx_solid = dx(CellTag.SOLID)

    # Create measure for interface / solid-fluid boundary

    import scifem

    new_tag_fluid = 101
    new_tag_solid = 102
    fsi_facets = facet_tags.find(FacetTag.FSI)
    idata = scifem.compute_interface_data(cell_tags, fsi_facets)

    # Most ranks own no FSI facets, so check the global count
    if comm.allreduce(idata.shape[0], op=MPI.SUM) == 0:
        raise RuntimeError("No FSI interface facets found")
    # compute_interface_data puts the lower cell tag first: fluid (1), then solid (2)
    fluid_entities, solid_entities = idata[:, :2], idata[:, 2:]

    new_measure_fluid = ufl.Measure("ds", domain=mesh, subdomain_data=[(new_tag_fluid, fluid_entities.flatten())])
    # The exterior facets of the free outer surface of the wall, as (cell, local facet) pairs, for the Robin
    # condition: a form takes the subdomain data of one measure per integral type, so they join the solid
    # side of the interface in one.
    new_tag_outer = 103
    outer_entities = dolfinx.fem.compute_integration_domains(
        dolfinx.fem.IntegralType.exterior_facet, mesh.topology, facet_tags.find(FacetTag.OUTER_FREE)
    )
    # The outlets, for the backflow stabilisation, join that measure for the same reason, and so does the fluid
    # side of the interface, for the interface pressure traction terms, which are added to the momentum row.
    new_tag_outlets = 104
    outlet_entities = dolfinx.fem.compute_integration_domains(
        dolfinx.fem.IntegralType.exterior_facet,
        mesh.topology,
        np.concatenate([facet_tags.find(tag) for tag in outlet_tags]).astype(np.int32),
    )
    new_measure_solid = ufl.Measure(
        "ds",
        domain=mesh,
        subdomain_data=[
            (new_tag_solid, solid_entities.flatten()),
            (new_tag_outer, outer_entities.flatten()),
            (new_tag_outlets, outlet_entities.flatten()),
            (new_tag_fluid, fluid_entities.flatten()),
        ],
    )
    ds_fsi_fluid = new_measure_fluid(new_tag_fluid)
    ds_fsi_solid = new_measure_solid(new_tag_solid)
    ds_outer_free = new_measure_solid(new_tag_outer)
    ds_outlets = new_measure_solid(new_tag_outlets)
    ds_fsi_fluid_momentum = new_measure_solid(new_tag_fluid)

    gdim = mesh.geometry.dim

    rho_f = dolfinx.fem.Constant(mesh, rho_f)
    nu_f = dolfinx.fem.Constant(mesh, nu_f)

    rho_s = dolfinx.fem.Constant(mesh, rho_s)
    mu_s = dolfinx.fem.Constant(mesh, mu_s)
    lambda_s = dolfinx.fem.Constant(mesh, lambda_s_val)
    if mooney_rivlin_3 is not None:
        mooney_rivlin_3_constants = {name: dolfinx.fem.Constant(mesh, value) for name, value in mooney_rivlin_3.items()}
    else:
        mooney_rivlin_3_constants = None
    # The interface pressure at the new and the old time level of a step
    p_in = dolfinx.fem.Constant(mesh, 0.0)
    p_in_old = dolfinx.fem.Constant(mesh, 0.0)

    t0 = start_time(mesh, restart, checkpoint_dir, initial_state_dir)
    dt = dolfinx.fem.Constant(mesh, dt_val)

    theta = dolfinx.fem.Constant(mesh, theta_val)

    num_steps = round((T - t0) / dt_val)
    if output_every is not None and num_steps < output_every:
        warnings.warn(
            f"output_every ({output_every}) is larger than the total number of time "
            f"steps ({num_steps}); at most one time will be written to "
            f"{output_path!r}, which is not a usable time series in ParaView.",
            stacklevel=2,
        )

    # create function spaces
    V = dolfinx.fem.functionspace(mesh, elements["V"])
    P = dolfinx.fem.functionspace(fluid_mesh, elements["P"])
    U_s = dolfinx.fem.functionspace(solid_mesh, elements["U"])
    U_f = dolfinx.fem.functionspace(fluid_mesh, elements["U"])
    W = ufl.MixedFunctionSpace(V, P)

    # create functions

    v, p, u_s, u_f = (
        dolfinx.fem.Function(V, name="v"),
        dolfinx.fem.Function(P, name="p"),
        dolfinx.fem.Function(U_s, name="u_s"),
        dolfinx.fem.Function(U_f, name="u_f"),
    )
    v_old, u_s_old, u_f_old = dolfinx.fem.Function(V), dolfinx.fem.Function(U_s), dolfinx.fem.Function(U_f)

    dv, dp = ufl.TestFunctions(W)

    # The displacement on the parent mesh, u_s on the solid cells and u_f on the fluid cells, which
    # the checkpoints and the output hold in place of u_s and u_f. The checkpoints hold no other
    # field of the mesh motion: every mesh motion solve computes those again from u_s, so the state
    # is (u, v, p) whichever mesh motion is used, as in the other 3d solvers.
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, elements["U"]), name="u")
    checkpoint_fields = (u, v, p)

    displacement = SubmeshComposite(u, [(u_s, solid_cell_map), (u_f, fluid_cell_map)])

    # Set up output, checkpointing, and qoi tracking.

    # (t, step) are the time and number of completed steps of the current state
    submeshes = [(fluid_mesh, fluid_cell_map)]
    t, step, checkpointer, output_paths = load_start_state(
        mesh,
        checkpoint_fields,
        t0=t0,
        T=T,
        dt=dt_val,
        num_steps=num_steps,
        restart=restart,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        initial_state_dir=initial_state_dir,
        submeshes=submeshes,
        output_paths=visualization_paths(output_path) if output_every is not None else (),
        write_vtx=output_every is not None,
        file_format="vtkhdf",
        cell_tags=cell_tags,
    )
    displacement.scatter()  # u_s, u_f <- u, which is 0 on a new run from rest
    snapshots = SnapshotWriter(
        snapshot_dir,
        mesh,
        submeshes,
        snapshot_times,
        t0=t0,
        dt=dt_val,
        num_steps=num_steps,
        step=step,
        restart=restart,
        file_format="vtkhdf",
        cell_tags=cell_tags,
    )

    writers = visualization_writers(output_paths, mesh, checkpoint_fields, submeshes, cell_tags, t)

    # Quantities of interest of the aneurysm sac, see aneurysm_qoi.py
    measure_qois = aneurysm_qois(
        mesh,
        u_f,
        u_s,
        v,
        p,
        nu_f,
        rho_f,
        ds_fsi_fluid,
        ds_fsi_solid,
        fsi_facets,
        fluid_entities,
        entity_maps,
        max_quadrature_degree=max_quadrature_degree,
        dome_point=DOME_POINT if tag_info.dome_point is None else tag_info.dome_point,
        dome_normal=DOME_NORMAL if tag_info.dome_normal is None else tag_info.dome_normal,
        # The force at t^{n+theta}: the pressure of a step approximates that at t^{n+theta}, and with v and u_f of
        # t^{n+1} the force would be only first order in time, so it is taken from the theta averages of v and u_f.
        # v_old and u_f_old hold the previous step when the row of a step is written.
        force_u=theta * u_f + (1.0 - theta) * u_f_old,
        force_v=theta * v + (1.0 - theta) * v_old,
    )

    # The range of det(F) on the solid and on the fluid mesh, sampled at the points of a lattice on each cell
    solid_J_range = deformation_jacobian_range(u_s, all_cells(solid_mesh), det_F_lattice_degree)
    fluid_J_range = deformation_jacobian_range(u_f, all_cells(fluid_mesh), det_F_lattice_degree)

    def write_output(t, step):
        """Write the QoI row, and every output_every steps the output, of the state at time t. Return the
        (minimum, maximum) of det(F) on the solid and on the fluid mesh, which the row holds."""
        if output_every is not None and step % output_every == 0:
            displacement.gather()  # u is written with v
            for writer in writers:
                writer.write(t)

        values = measure_qois()  # on rank 0 only
        J_solid, J_fluid = solid_J_range(), fluid_J_range()
        append_row(qoi_path, comm, t, None if values is None else [*values, *J_solid, *J_fluid])
        return J_solid, J_fluid

    # create Dirichlet boundary condition

    from functools import reduce

    noslip_bc_func = dolfinx.fem.Function(V)
    noslip_bc_func.x.array[:] = 0.0
    noslip_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(FacetTag.NO_SLIP),
            facet_tags.find(FacetTag.RIGID),
        ],
    )
    noslip_bc_dofs = dolfinx.fem.locate_dofs_topological(V, mesh.geometry.dim - 1, noslip_bc_facets)

    noslip_bc = dolfinx.fem.dirichletbc(noslip_bc_func, noslip_bc_dofs)

    inflow_bc_func = dolfinx.fem.Function(V)
    inflow_bc_func.x.array[:] = 0.0
    inflow_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(FacetTag.INLET),
        ],
    )
    inflow_bc_dofs = np.setdiff1d(
        dolfinx.fem.locate_dofs_topological(V, mesh.geometry.dim - 1, inflow_bc_facets), noslip_bc_dofs
    )

    inflow_bc = dolfinx.fem.dirichletbc(inflow_bc_func, inflow_bc_dofs)

    # Parabolic inflow along the averaged inlet normal, with mean velocity U_in over the inlet. The
    # inlet is planar and close to a circle, so the profile is that of Poiseuille flow in the circle
    # of the same area about the inlet centroid, and 0 outside it.
    def integrate_inlet(expr):
        return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * ds(FacetTag.INLET))), op=MPI.SUM)

    x_inlet = ufl.SpatialCoordinate(mesh)
    inlet_area = integrate_inlet(1.0)
    inlet_centroid = np.array([integrate_inlet(x_inlet[i]) for i in range(gdim)]) / inlet_area
    inlet_radius = np.sqrt(inlet_area / np.pi)
    n_int = np.array([integrate_inlet(ufl.FacetNormal(mesh)[i]) for i in range(gdim)])
    n_bar = n_int / np.linalg.norm(n_int)

    def inflow_shape(x: np.ndarray) -> np.ndarray:
        r = x - inlet_centroid[:, None]
        r_squared = np.sum(r**2, axis=0) - (n_bar @ r) ** 2
        return -n_bar[:, None] * np.maximum(1.0 - r_squared / inlet_radius**2, 0.0)

    if inflow == "parabolic":
        if U_in is None:
            U_in = Q_mean / inlet_area
        # The profile at full inflow, scaled so that its flux, with the dofs on the edge of the inlet set
        # to 0 by the no-slip condition, is U_in times the inlet area.
        inflow_profile = dolfinx.fem.Function(V)
        inflow_profile.interpolate(inflow_shape)
        inflow_profile.x.array.reshape(-1, V.dofmap.index_map_bs)[noslip_bc_dofs] = 0.0
        inflow_profile.x.scatter_forward()
        inflow_flux = -integrate_inlet(ufl.dot(inflow_profile, ufl.FacetNormal(mesh)))
        inflow_profile.x.array[:] *= U_in * inlet_area / inflow_flux
        PETSc.Sys.Print(
            f"Parabolic inflow: inlet area {inlet_area:.4e} m^2, radius {inlet_radius:.4e} m, "
            f"flux {U_in * inlet_area:.4e} m^3/s, peak velocity {U_in * inlet_area / inflow_flux:.4f} m/s"
        )
    else:
        # The Womersley profile at the inflow dofs, whose radial parts are computed once here: a time
        # step only combines the Fourier modes. The dofs on the edge of the inlet stay 0 by no-slip.
        womersley = WomersleyProfile(
            Q_mean * read_fourier_coefficients(flow_coefficients_path),
            T_cycle,
            womersley_nu,
            inlet_centroid,
            inlet_radius,
            n_bar,
        )
        womersley_modes = womersley.modes(V.tabulate_dof_coordinates()[inflow_bc_dofs].T)
        cycle = np.linspace(0.0, T_cycle, 1000, endpoint=False)
        flow_rates = [womersley.flow_rate(s) for s in cycle]
        PETSc.Sys.Print(
            f"Womersley inflow: inlet area {inlet_area:.4e} m^2, radius {inlet_radius:.4e} m, flow rate "
            f"{min(flow_rates):.4e} to {max(flow_rates):.4e} m^3/s over the cycle of {T_cycle} s (mean {Q_mean:.4e}), "
            f"Womersley numbers {womersley.alpha[0]:.3g} to {womersley.alpha[-1]:.3g} (nu = {womersley_nu:.3g})"
        )

    if interface_pressure == "fourier":
        fourier_pressure = FourierPressure(
            read_fourier_coefficients(pressure_coefficients_path), T_cycle, P_mean, t_ramp_p
        )
        PETSc.Sys.Print(f"Fourier interface pressure: mean coefficient P_mean = {P_mean} Pa, ramp over {t_ramp_p} s")
    elif interface_pressure == "fourier_mean":
        # Only the time mean of the series over a cycle is used, so its period does not matter
        pressure_coefficients = read_fourier_coefficients(pressure_coefficients_path)
        p_in_max = FourierPressure(pressure_coefficients, T_cycle, P_mean, None).cycle_mean()
        PETSc.Sys.Print(
            f"Steady interface pressure {p_in_max:.6g} Pa, the cycle mean of that of P_mean = {P_mean} Pa and "
            f"{pressure_coefficients_path}"
        )
    load_description = {
        "dead": "dead, p N dA on the reference area with the reference normal (VaSP)",
        "follower": "follower, p cof(F) N dA on the deformed area",
    }
    PETSc.Sys.Print(f"Interface load on the solid: {load_description[interface_load]}")

    def interface_pressure_at(time: float) -> tuple[float, float]:
        """The interface pressure and its ramp factor at the time ``time``."""
        if interface_pressure in ("constant", "fourier_mean"):
            ramp = steady_ramp(time, t_ramp_p, t_start_p)
            return p_in_max * ramp, ramp
        return fourier_pressure(time), fourier_pressure.ramp(time)

    # Create fluid ALE Dirichlet boundary condition

    u_f_bc_func = dolfinx.fem.Function(U_f)
    u_f_bc_func.x.array[:] = 0.0
    u_f_bc_facets = dolfinx.mesh.exterior_facet_indices(fluid_mesh.topology)
    u_f_bc_dofs = dolfinx.fem.locate_dofs_topological(U_f, fluid_mesh.geometry.dim - 1, u_f_bc_facets)
    u_f_bc = dolfinx.fem.dirichletbc(u_f_bc_func, u_f_bc_dofs)

    # Create solid Dirichlet boundary condition

    u_s_bc_func = dolfinx.fem.Function(U_s)
    u_s_bc_func.x.array[:] = 0.0
    u_s_bc_facets = reduce(
        np.union1d,
        [
            solid_facet_tags.find(FacetTag.RIGID),
        ],
    )
    u_s_bc_dofs = dolfinx.fem.locate_dofs_topological(U_s, solid_mesh.geometry.dim - 1, u_s_bc_facets)
    u_s_bc = dolfinx.fem.dirichletbc(u_s_bc_func, u_s_bc_dofs)

    # Collect Dirichlet boundary conditions to pass to NonlinearProblem

    bcs = [inflow_bc, noslip_bc]

    # pin_v_r: v = 0 on the nodes of the solid cells beyond mumps_sphere_margin from the elastic wall (v_r),
    # owned and ghost, as a homogeneous Dirichlet condition spread over the rigid wall. Never lifted: with
    # skip_dirichlet_lifting, every Newton iterate holds v = 0 there and the residual has x - 0 in their rows.
    num_pinned_v_nodes = 0
    if pin_v_r:
        if not skip_dirichlet_lifting:
            raise ValueError(
                "pin_v_r=True (the default without plane ends) needs skip_dirichlet_lifting=True, so that the pinned dofs are not "
                "lifted; pass pin_v_r=False to lift"
            )
        solid_v_nodes = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim, cell_tags.find(CellTag.SOLID))
        pinned_v_nodes = solid_v_nodes[~near_elastic_wall(V.tabulate_dof_coordinates()[solid_v_nodes])]
        bcs.append(dolfinx.fem.dirichletbc(noslip_bc_func, pinned_v_nodes))
        # The start state, from a run with them free, may have v != 0 there; v_old is taken from v.
        bs_v = V.dofmap.index_map_bs
        v.x.array[(bs_v * pinned_v_nodes[:, None] + np.arange(bs_v)).ravel()] = 0.0
        num_owned_v_nodes = V.dofmap.index_map.size_local
        num_pinned_v_nodes = comm.allreduce(int(np.sum(pinned_v_nodes < num_owned_v_nodes)))
        PETSc.Sys.Print(
            f"pin_v_r: v = 0 on {bs_v * num_pinned_v_nodes} solid dofs farther than {mumps_sphere_margin * 1e3:g} mm "
            f"from the {elastic_name}"
        )

    # DESCRIBE FSI PROBLEM
    # FLUID: Parabolic inflow at the inlet, no-slip on the rigid walls, traction free at the outlets
    # SOLID: Homogeneous Dirichlet on the end rings and the outer surface in the rigid region,
    #        pressure load on the FSI interface, traction free on the rest of the outer surface

    # create residual form with u condensed out.
    forms = FSIForms(
        dv=dv,
        dp=dp,
        dx_fluid=dx_fluid,
        dx_solid=dx_solid,
        rho_f=rho_f,
        nu_f=nu_f,
        rho_s=rho_s,
        mu_s=mu_s,
        lambda_s=lambda_s,
        dt=dt,
        theta=theta,
        solid_material=solid_material,
        mooney_rivlin_3=mooney_rivlin_3_constants,
    )
    # The residual of FSIForms.build_residual: the momentum equation is multiplied by dt, the mass equation is
    # not. Every term added below is a momentum term, so it gets the factor dt too. As in build_residual, the mesh
    # transport term (in A_T) and the geometric factor of the pressure term are theta-weighted between the new and
    # old time levels, which makes the scheme second order in time on the moving mesh. The absolute tolerances of
    # the Newton and the linear solver are multiplied by dt to match (solver_tolerances).
    residual = forms.build_residual(v, v_old, p, u_f, u_f_old, u_s_old)
    u_s_condensed = u_s_old + dt * ((1.0 - theta) * v_old + theta * v)

    # Pressure load driving solid, theta-weighted between the new and old time levels as the other terms are.
    # With the load of the new time level only, the scheme is first order in time while the load changes, in
    # the ramp and in pulsatile runs.
    # On the reference normal (a dead load, as VaSP's code), or on the deformed area, by Nanson's formula.
    N = ufl.FacetNormal(mesh)
    if interface_load == "dead":
        p_load = theta * p_in + (1.0 - theta) * p_in_old
        residual += dt * p_load * ufl.inner(N, dv) * ds_fsi_solid
    else:
        identity = ufl.Identity(mesh.geometry.dim)
        cof_new = ufl.cofac(identity + ufl.grad(u_s_condensed))
        cof_old = ufl.cofac(identity + ufl.grad(u_s_old))
        load = theta * p_in * cof_new * N + (1.0 - theta) * p_in_old * cof_old * N
        residual += dt * ufl.inner(load, dv) * ds_fsi_solid

    if robin_k_s != 0.0 or robin_c_s != 0.0 or end_region is not None:
        # VaSP's predeform.py: the support -(k_s u_s + c_s v) on the free outer surface of the wall, weighted
        # by theta as the solid stress is, with u_s condensed in v, as turtleFSI's solid.py writes it with the
        # displacement unknown.
        k_s = dolfinx.fem.Constant(mesh, float(robin_k_s))
        c_s = dolfinx.fem.Constant(mesh, float(robin_c_s))
        if end_region is not None:
            x = ufl.SpatialCoordinate(mesh)
            weight = 0.0
            for opening in end_region.openings:
                offset = x - ufl.as_vector(opening.centroid)
                normal = ufl.as_vector(opening.normal)
                s = ufl.dot(offset, normal)
                radial = offset - s * normal
                length = end_robin_diameters * opening.diameter
                axial_weight = ufl.min_value(1.0, ufl.max_value(0.0, 1.0 - s / length))
                in_branch = ufl.And(
                    ufl.ge(s, -end_region.behind * opening.diameter),
                    ufl.le(ufl.dot(radial, radial), (end_region.lateral * opening.diameter) ** 2),
                )
                weight = ufl.max_value(weight, ufl.conditional(in_branch, axial_weight, 0.0))
            k_s = k_s + end_robin_k_s * weight
        residual += dt * theta * ufl.inner(k_s * u_s_condensed + c_s * v, dv) * ds_outer_free
        residual += dt * (1.0 - theta) * ufl.inner(k_s * u_s_old + c_s * v_old, dv) * ds_outer_free

    if backflow_beta != 0.0:
        # Backflow stabilisation on the outlets: -beta rho_f / 2 (v . n)_- v, with (v . n)_- = min(v . n, 0),
        # theta-weighted as the convective term in A_E_fluid is
        beta = dolfinx.fem.Constant(mesh, float(backflow_beta))
        n_out = ufl.FacetNormal(mesh)

        def backflow(w):
            w_n = ufl.dot(w, n_out)
            return -0.5 * beta * rho_f * 0.5 * (w_n - abs(w_n)) * ufl.inner(w, dv) * ds_outlets

        residual += dt * (theta * backflow(v) + (1.0 - theta) * backflow(v_old))

    residual_blocks = ufl.extract_blocks(residual)
    # Set the quadrature degree before taking derivatives, so that the Jacobian blocks (and the interface ALE
    # terms) are integrated with the quadrature of the residual, and so are its exact derivatives.
    residual_blocks = [fix_quadrature_degree(form, max_quadrature_degree) for form in residual_blocks]

    # The interface pressure traction terms change only the Jacobian, so they are not in the residual.
    traction = None
    if interface_pressure_traction_jacobian:
        traction = interface_pressure_traction_form(
            dv,
            dt,
            theta,
            v,
            v_old,
            p,
            u_f,
            u_f_old,
            ds_fsi_fluid_momentum,
            interface_pressure_traction_quadrature_degree,
        )
    jacobian = jacobian_blocks(residual_blocks, (v, p), traction, max_quadrature_degree)

    # The absolute tolerance of each block of the residual for BlockConvergence, or None for PETSc's test of the
    # whole residual: given (snes_atol_v, snes_atol_p), or snes_atol_dimensionless times the size of each equation's
    # largest terms, the pressure load on the FSI interface for the momentum rows (times dt, as they are) and the
    # flow rate for the mass rows.
    block_atol = None
    block_scales = None
    if snes_atol_v is not None:
        block_atol = {"v": snes_atol_v * (dt_val if scale_atol_by_dt else 1.0), "p": snes_atol_p}
    elif snes_atol_dimensionless is not None:
        fsi_area = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ds_fsi_solid)), op=MPI.SUM)
        pressure_scale = P_mean if interface_pressure == "fourier" else p_in_max
        flow_scale = Q_mean if inflow == "womersley" else U_in * inlet_area
        block_scales = {"v": dt_val * pressure_scale * fsi_area, "p": flow_scale}
        block_atol = {name: snes_atol_dimensionless * scale for name, scale in block_scales.items()}
        PETSc.Sys.Print(
            f"Newton tolerances: {snes_atol_dimensionless:g} times the momentum scale dt P A = {dt_val:g} s x "
            f"{pressure_scale:g} Pa x {fsi_area:.4e} m^2 = {block_scales['v']:.4e} N s and the mass scale Q = "
            f"{flow_scale:.4e} m^3/s: atol v {block_atol['v']:.3e}, p {block_atol['p']:.3e}"
        )
    if block_atol is not None and "ksp_atol" in solver_options:
        # A Krylov solve stops at once when the residual is below ksp_atol already, so Newton would repeat its
        # iterate until snes_max_it once the whole residual is below ksp_atol but a block still above its tolerance
        # (seen with snes_atol_p = 1e-12 against ksp_atol 1e-11 on 800k). With ksp_atol at most the tighter block
        # tolerance, the whole residual is above ksp_atol while Newton iterates, so every solve gives an update; a
        # tenth of it made FGMRES 25% longer for the same iterates.
        tightest = min(block_atol.values())
        if solver_options["ksp_atol"] > tightest:
            solver_options = solver_options | {"ksp_atol": tightest}

    # The fieldsplit preconditioner takes the (v, v) and (p, p) blocks of the Jacobian, which a nest
    # matrix holds as separate matrices, and interface_ale adds to its (v, v) and (p, v) blocks. MUMPS also
    # works on nest matrices.
    use_fieldsplit = solver_options.get("pc_type") == "fieldsplit"
    problem = dolfinx.fem.petsc.NonlinearProblem(
        residual_blocks,
        (v, p),
        J=jacobian,
        bcs=bcs,
        petsc_options_prefix="solver_",
        entity_maps=entity_maps,
        kind="nest" if use_fieldsplit or interface_ale else None,
        petsc_options=solver_options
        if snes_converged_reason_on
        else {key: value for key, value in solver_options.items() if key != "snes_converged_reason"},
    )

    if interface_ale:
        # theta * dt * C K in the (v, v) and (p, v) blocks, added after each assembly of the Jacobian
        interface_ale_terms = InterfaceALE(
            residual_blocks,
            u_f,
            V,
            cell_tags,
            facet_tags,
            CellTag.FLUID,
            FacetTag.FSI,
            entity_maps,
            bcs,
            theta_val,
            dt_val,
            quadrature_degree=interface_ale_quadrature_degree,
            rows=interface_ale_rows,
        )

    opts = PETSc.Options()
    opts["options_left"] = None

    if use_fieldsplit:
        is_v, is_p = problem.A.getNestISs()[0]

        if not requires_v_sub_IS:
            is_v.setBlockSize(V.dofmap.index_map_bs)
            is_v.compose("nearnullspace", rigid_body_modes(V))

        problem.solver.getKSP().getPC().setFieldSplitIS(("v_0", is_v), ("p_1", is_p))

        # The fieldsplit calls setFromOptions on its sub-KSPs in PCSetUp, in the first solve, after
        # dolfinx means to have deleted the options in petsc_options. Its deletion, under a pushed
        # prefix, has no effect with petsc4py 3.25, so they stay; set those of the sub-KSPs again, so
        # that this does not depend on it.
        opts.prefixPush(problem.solver.getOptionsPrefix())
        for key, value in solver_options.items():
            if key.startswith("fieldsplit_"):
                opts[key] = value
        opts.prefixPop()

        # The solid dofs (with the interface) of the elastic wall and within mumps_sphere_margin of it, the
        # other solid dofs and the fluid dofs of v, in the numbering of the v block, which the outer
        # fieldsplit takes from the nest as is: V's own global numbering, not the nest's. The elastic wall is
        # the inside of the FSI sphere, or, on a mesh from retag_rigid_ends.py, the outside of the slabs at
        # the openings, whose far ends the margin moves towards the openings. The nodes are split by their
        # own position; any split gives a valid preconditioner.
        bs = V.dofmap.index_map_bs
        num_owned_nodes = V.dofmap.index_map.size_local
        solid_nodes = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim, cell_tags.find(CellTag.SOLID))
        solid_nodes = solid_nodes[solid_nodes < num_owned_nodes]
        node_coordinates = V.tabulate_dof_coordinates()[:num_owned_nodes]
        near_elastic = near_elastic_wall(node_coordinates)
        solid_split = np.full(num_owned_nodes, "f")
        solid_split[solid_nodes] = np.where(near_elastic[solid_nodes], "s", "r")
        split_of_dof = np.repeat(solid_split, bs)
        offset = bs * V.dofmap.index_map.local_range[0]
        is_v_s, is_v_r, is_v_f = (
            PETSc.IS().createGeneral((offset + np.flatnonzero(split_of_dof == name)).astype(PETSc.IntType), comm=comm)
            for name in ("s", "r", "f")
        )
        if requires_v_sub_IS:
            # For a two-level preconditioner on the solid block (TWO_LEVEL_ON_SOLID): its rows are the owned
            # nodes of is_v_s in this order, 3 per node
            solid_prefix = (problem.solver.getOptionsPrefix() or "") + SOLID_BLOCK_PREFIX
            solid_coarse.COORDINATES[solid_prefix] = node_coordinates[solid_split == "s"]
            PETSc.Sys.Print(
                f"Velocity split: {is_v_s.getSize()} solid dofs within {mumps_sphere_margin * 1e3:g} mm of the "
                f"{elastic_name} (MUMPS), {is_v_r.getSize()} other solid dofs, {is_v_f.getSize()} fluid dofs"
            )
        # With GAMG on v_f (DEFAULT_V_OPTIONS), GAMG aggregates per node, with the translations as
        # near-nullspace.
        is_v_f.setBlockSize(bs)

    # The mesh is partitioned by the number of cells, but a solid cell costs more to assemble than a fluid
    # cell, and only the ranks with dofs in the MUMPS block factorize and solve it.
    rank_counts = {
        "fluid cells": int(np.sum(owned_cell_tag_values == CellTag.FLUID)),
        "solid cells": int(np.sum(owned_cell_tag_values == CellTag.SOLID)),
        "v dofs": V.dofmap.index_map.size_local * V.dofmap.index_map_bs,
        "p dofs": P.dofmap.index_map.size_local,
    }
    if use_fieldsplit and requires_v_sub_IS:
        rank_counts["v dofs in the MUMPS block"] = is_v_s.getLocalSize()
    print_rank_balance(comm, rank_counts)

    # The linear solve for the end-of-run summary, built here so that options without the keys it
    # reads fail before the time loop, not after it
    options = given_solver_options
    if options in (DEFAULT_ITERATIVE_SOLVER_OPTIONS, MUMPS_ON_SOLID):

        def smoothing_description(prefix):
            """The GAMG smoothing of the sub-KSP with the options prefix ``prefix``."""
            description = (
                f"{options[prefix + 'mg_levels_ksp_type']} with {options[prefix + 'mg_levels_pc_type']} smoothing"
            )
            details = []
            if prefix + "mg_levels_ksp_max_it" in options:
                details.append(f"{options[prefix + 'mg_levels_ksp_max_it']} steps")
            if prefix + "mg_levels_pc_sor_omega" in options:
                details.append(f"omega = {options[prefix + 'mg_levels_pc_sor_omega']}")
            return description + (f" ({', '.join(details)})" if details else "")

        if options == DEFAULT_ITERATIVE_SOLVER_OPTIONS:
            v_pc_description = (
                "one V-cycle of GAMG built from A (rigid body modes as near-nullspace),\n"
                f"      {smoothing_description('fieldsplit_v_0_')}"
            )
        else:
            s_prefix, r_prefix, f_prefix = (
                "fieldsplit_v_0_fieldsplit_s_",
                "fieldsplit_v_0_fieldsplit_r_",
                "fieldsplit_v_0_fieldsplit_f_",
            )

            def local_pc_description(prefix):
                pc_type = options[prefix + "pc_type"]
                if pc_type == "bjacobi":
                    return f"block Jacobi with {options[prefix + 'sub_pc_type'].upper()} on each rank"
                if pc_type == "lu":
                    return f"{options[prefix + 'pc_factor_mat_solver_type'].upper()} LU"
                if options.get(prefix + "pc_python_type") == "solid_coarse.TwoLevelSchwarz":
                    return (
                        f"two-level Schwarz ({options.get(prefix + 'coarse_space', 'aff')} modes on "
                        f"{options.get(prefix + 'coarse_space_parts', 16)} parts per rank, MUMPS coarse solve) "
                        f"around {local_pc_description(prefix + 'local_')}"
                    )
                if pc_type == "asm":
                    return f"ASM (overlap {options.get(prefix + 'pc_asm_overlap', 1)}) with " + (
                        f"{options.get(prefix + 'sub_pc_factor_mat_solver_type', 'PETSc').upper()} "
                        f"{options.get(prefix + 'sub_pc_type', 'ilu').upper()}"
                    )
                return pc_type

            if options[f_prefix + "pc_type"] == "gamg":
                f_description = (
                    f"one V-cycle of GAMG\n      (translations as near-nullspace), {smoothing_description(f_prefix)}"
                )
            else:
                f_description = local_pc_description(f_prefix)
            v_pc_description = (
                f"a {options['fieldsplit_v_0_pc_fieldsplit_type']} fieldsplit of A into the velocity dofs on\n"
                f"      solid cells (with the interface) within {mumps_sphere_margin * 1e3:g} mm of the "
                f"{elastic_name}, by {local_pc_description(s_prefix)},\n"
                f"      the other solid dofs, by {local_pc_description(r_prefix)},\n"
                f"      and the fluid dofs, by {f_description}"
            )
        p_pc_description = options["fieldsplit_p_1_pc_type"]
        if p_pc_description == "hypre":
            p_pc_description += f" {options.get('fieldsplit_p_1_pc_hypre_type', 'boomeramg')}"  # the default type
            if "fieldsplit_p_1_pc_hypre_boomeramg_strong_threshold" in options:
                p_pc_description += (
                    f" (strong threshold {options['fieldsplit_p_1_pc_hypre_boomeramg_strong_threshold']})"
                )
        linear_solve_description = (
            f"{options['ksp_type'].upper()} (rtol {options['ksp_rtol']:g}, atol {solver_options['ksp_atol']:g}) "
            "on the nest "
            f"Jacobian, preconditioned by the\n    {options['pc_fieldsplit_schur_fact_type']} Schur factor, "
            f"{v_pc_description}, for A^{{-1}},\n"
            f"    one V-cycle of {p_pc_description} on -B diag(A)^{{-1}} G "
            f"({options['pc_fieldsplit_schur_precondition']}), for S^{{-1}}\n"
        )
    elif options == DEFAULT_DIRECT_SOLVER_OPTIONS:
        linear_solve_description = f"{options['pc_factor_mat_solver_type'].upper()} {options['pc_type'].upper()}\n"
    else:
        linear_solve_description = "custom PETSc options\n" + "".join(f"    {k}: {v}\n" for k, v in options.items())

    # Add extra callbacks to change how residual and jacobian is assembled,
    # to account for test function restriction on the interface.

    solver = problem.solver
    J_mat, P_mat, (fem_jacobian, jac_args, jac_kargs) = solver.getJacobian()

    block_convergence = None
    if block_atol is not None:
        block_convergence = BlockConvergence(field_blocks(problem, ["v", "p"]), block_atol, comm)
        solver.setConvergenceTest(block_convergence)
    ksp_block_test = None
    if ksp_block_convergence:
        if solver_options.get("ksp_type") == "preonly":
            raise ValueError("ksp_block_convergence needs a Krylov solver, not ksp_type preonly")
        ksp_block_test = BlockKSPConvergence(field_blocks(problem, ["v", "p"]), block_atol, comm)
        solver.getKSP().setConvergenceTest(ksp_block_test)

    # PETSc log stages, so that -log_view gives the time of each PETSc event, and its max/min over the ranks,
    # separately for each part of a time step. A VecScatterEnd or VecNorm with a large max/min in a stage is
    # ranks waiting there for the slowest one, so it locates the load imbalance. The time step stage holds
    # SNESSolve; the residual, Jacobian and mesh motion stages are nested in it and take their own time from
    # it, so what is left in it is the linear solve (KSPSolve, with the PCSetUp of a new Jacobian) and the
    # Newton update. The mesh motion runs in the post-solve hook of the KSP, so KSPSolve includes it.
    stages = {
        name: PETSc.Log.Stage(name) for name in ("Time step solve", "Residual", "Jacobian", "Mesh motion", "Output")
    }
    residual_vec, (fem_residual, res_args, res_kargs) = solver.getFunction()

    # Without lifting, the residual runs no Jacobian kernels. dolfinx's assemble_residual lifts it by every
    # Dirichlet condition, J (g - x), on each cell with a dof of one. noslip_bc holds v = 0 on the whole wall
    # outside the sphere (NO_SLIP and RIGID), whose thin solid has such a dof in almost every cell, so the
    # lifting, exactly zero there, cost about a Jacobian assembly on those cells in every residual, on the
    # ranks that hold the wall only, while the others waited: on 100k with 4 ranks, 1.91 s per residual
    # against 0.47 s with the inflow lifted alone, and on 800k (qg) with 56 ranks, 0.50 s against 0.13 s,
    # 30% of the time step, with the same Newton iterates (11b5c89, 0bad80b, which lifted the inflow only, at
    # SNES iteration 0). The hooks hold every iterate at the Dirichlet values, the inflow of the step included,
    # so nothing is lifted. They need dolfinx's residual on the SNES, before the staged wrapper replaces it.
    lifting_hooks = dirichlet_lifting.skip_dirichlet_lifting(problem) if skip_dirichlet_lifting else None
    if lifting_hooks is not None:
        assemble_residual = lifting_hooks["residual"]
    else:

        def assemble_residual(snes: PETSc.SNES, x: PETSc.Vec, b: PETSc.Vec) -> None:
            fem_residual(snes, x, b, *res_args, **res_kargs)

    def staged_residual(snes: PETSc.SNES, x: PETSc.Vec, b: PETSc.Vec) -> None:
        with log_stage(stages["Residual"]):
            assemble_residual(snes, x, b)

    solver.setFunction(staged_residual, residual_vec)

    # State of the Jacobian reuse in wrapped_jacobian_approximate. previous_norm is the
    # residual norm at the previous Newton iterate of the current time step.
    jacobian_state = {
        "assembled": False,
        "previous_norm": None,
        "num_assemblies": 0,
        "inner_split_set": False,
    }

    def wrapped_jacobian(snes: PETSc.SNES, x: PETSc.Vec, J: PETSc.Mat, P: PETSc.Mat) -> None:
        norm = snes.getFunctionNorm()  # residual norm at the current iterate x
        previous_norm = jacobian_state["previous_norm"] if snes.getIterationNumber() > 0 else None
        jacobian_state["previous_norm"] = norm
        # Reuse J if the last Newton iteration converged fast enough, or at the first iteration
        # of a time step, where there is no rate yet. Leaving J unchanged makes PETSc skip
        # PCSetUp, so the fieldsplit submatrices and the factorization of K_c are reused too.
        # With gamma_reassemble=None, J is never reused.
        reuse = gamma_reassemble is not None and jacobian_state["assembled"]
        if reuse and (previous_norm is None or norm <= gamma_reassemble * previous_norm):
            return
        with log_stage(stages["Jacobian"]):
            fem_jacobian(snes, x, J, P, *jac_args, **jac_kargs)
            if interface_ale:
                interface_ale_terms.add(J)
        jacobian_state["assembled"] = True
        jacobian_state["num_assemblies"] += 1

        if use_fieldsplit and requires_v_sub_IS and not jacobian_state["inner_split_set"]:
            if solid_block_save_dir is not None:
                save_solid_block(
                    Path(solid_block_save_dir),
                    J.getNestSubMatrix(0, 0),
                    snes.getFunction()[0],
                    is_v_s,
                    node_coordinates[solid_split == "s"],
                )
                save_solid_block_neumann(
                    Path(solid_block_save_dir),
                    jacobian[0][0],
                    bcs,
                    V,
                    is_v_s,
                    entity_maps,
                    (new_tag_outer,),
                )
            # The sub-KSPs of the outer split exist only after its PCSetUp, which needs the assembled J.
            # PCSetUp, not KSPSetUp, which here leaves FGMRES with nest work vectors that are not set up.
            # Once, in the time step solve stage, where the PCSetUp of later Jacobians runs too.
            ksp = snes.getKSP()
            ksp.setOperators(J, P)
            ksp.getPC().setUp()
            ksp_v, _ = ksp.getPC().getFieldSplitSubKSP()
            velocity_splits = [("s", is_v_s)]
            if not plane_ends:
                velocity_splits.append(("r", is_v_r))
            velocity_splits.append(("f", is_v_f))
            ksp_v.getPC().setFieldSplitIS(*velocity_splits)
            jacobian_state["inner_split_set"] = True

    solver.setJacobian(wrapped_jacobian, J_mat, P_mat)

    # The solid displacement is updated node by node by the kinematic relation. U_s and V have the same
    # element (raises ValueError at start if not), so the dofs of a solid cell are in the same order in both,
    # and the dofmaps of the solid cells give the dof of v at each local dof of u_s.
    solid_cells, fluid_cells = all_cells(solid_mesh), all_cells(fluid_mesh)
    solid_parent_cells = solid_cell_map.sub_topology_to_topology(solid_cells, inverse=False)
    num_u_s_dofs = U_s.dofmap.index_map.size_local + U_s.dofmap.index_map.num_ghosts
    v_dof_of_u_s = np.empty(num_u_s_dofs, dtype=np.int32)
    v_dof_of_u_s[U_s.dofmap.list[solid_cells]] = V.dofmap.list[solid_parent_cells]
    block_size_u = U_s.dofmap.index_map_bs
    v_dof_of_u_s = (block_size_u * v_dof_of_u_s[:, None] + np.arange(block_size_u)).ravel()  # unrolled

    # The mesh motion is linear, with a matrix that is the same for the whole run, so it is assembled
    # once, and by default factorized once, in the first solve. The C0IP matrix is symmetric positive
    # definite, so it is factorized by Cholesky, as in threeDfsi_c0ip.
    mesh_motion_name = mesh_motion_type.__name__.removesuffix("_mesh_motion")
    if mesh_motion_options is None:
        factorization = "LU"
        if mesh_motion_type is biharmonic_c0ip_mesh_motion:
            mesh_motion_options = default_mesh_motion_solver_options(U_f.dofmap.index_map_bs)
            mesh_motion_options["block_pc_type"] = "cholesky"
            factorization = "Cholesky"
        mesh_motion_description = (
            f"{mesh_motion_name}, MUMPS {factorization} on the x component, once for the whole run, for all\n"
            "    three components at once by MatMatSolve"
        )
    else:
        mesh_motion_description = f"{mesh_motion_name}, with the KSP options {mesh_motion_options}"
    mesh_motion = mesh_motion_type(
        u_f, [u_f_bc], solver_options=mesh_motion_options, max_quadrature_degree=mesh_motion_max_quadrature_degree
    )

    num_v = V.dofmap.index_map.size_local * V.dofmap.index_map_bs

    # The Dirichlet values of u_f are 0 on the fluid boundary and, on the movable (FSI) boundary, the
    # displacement of the solid, which follows from the same kinematic relation as u_s: u_f = u_f_old + dt *
    # (theta * v + (1 - theta) * v_old) at the FSI dofs. The other dofs of the fluid boundary stay 0, also
    # those it shares with the solid: on NO_SLIP, u_s = 0 since v vanishes there, and next to the solid end
    # rings u_s = 0 by the RIGID condition. U_f and V have the same element, so the dofmaps of the fluid
    # cells give the dof of v at each local dof of u_f. Every dof of u_f on a rank lies in one of its fluid
    # cells, whose dofs of v the rank holds too, and v is up to date on its ghosts, so the values are set
    # on the owned and ghost dofs alike, without communication. locate_dofs_topological finds the FSI dofs
    # also on ranks that hold them only through fluid cells that touch the interface at a vertex
    # (remote=True), which no FSI facet of the rank would reach.
    fluid_movable_dofs = dolfinx.fem.locate_dofs_topological(
        U_f,
        fluid_mesh.topology.dim - 1,
        fluid_facet_tags.find(FacetTag.FSI),
        remote=True,
    )
    fluid_parent_cells = fluid_cell_map.sub_topology_to_topology(fluid_cells, inverse=False)
    num_u_f_dofs = U_f.dofmap.index_map.size_local + U_f.dofmap.index_map.num_ghosts
    v_dof_of_u_f = np.empty(num_u_f_dofs, dtype=np.int32)
    v_dof_of_u_f[U_f.dofmap.list[fluid_cells]] = V.dofmap.list[fluid_parent_cells]
    interface_u_f = (block_size_u * fluid_movable_dofs[:, None] + np.arange(block_size_u)).ravel()  # unrolled
    interface_v = (block_size_u * v_dof_of_u_f[fluid_movable_dofs][:, None] + np.arange(block_size_u)).ravel()

    def update_displacements() -> None:
        """Set u_s and the interface values of u_f from v by the kinematic relation, node by node, and u_f
        by the mesh motion."""
        with log_stage(stages["Mesh motion"]):
            # u_s = u_s_old + dt * (theta * v + (1 - theta) * v_old), at the owned and ghost dofs. The
            # Dirichlet values hold already, since v and v_old vanish there, and are set again exactly.
            u_s.x.array[:] = u_s_old.x.array + dt_val * (
                theta_val * v.x.array[v_dof_of_u_s] + (1.0 - theta_val) * v_old.x.array[v_dof_of_u_s]
            )
            u_s_bc.set(u_s.x.array)
            u_f_bc_func.x.array[interface_u_f] = u_f_old.x.array[interface_u_f] + dt_val * (
                theta_val * v.x.array[interface_v] + (1.0 - theta_val) * v_old.x.array[interface_v]
            )
            mesh_motion.solve()

    def post_velocity_solve_update(ksp: PETSc.KSP, b: PETSc.Vec, x: PETSc.Vec) -> None:
        """Update the displacements to the next Newton iterate. Called at the end of the linear solve,
        where x is the Newton update Y of (v, p) and v still holds the current iterate, before SNES
        sets the next iterate to v - Y and evaluates the residual there."""
        if lifting_hooks is not None:
            # Zero the update on the Dirichlet dofs before v is updated with it: the line-search pre-check
            # that does so comes after this hook.
            lifting_hooks["set_dirichlet_update"](solver.getSolution(), x)
        # The owned v rows come first in x, or are its first block if x is a nest vector.
        x_v = x.getNestSubVecs()[0] if x.getType() == PETSc.Vec.Type.NEST else x
        v.x.array[:num_v] -= x_v.getArray(readonly=True)[:num_v]
        v.x.scatter_forward()
        update_displacements()

    # A KSP has one post-solve hook, so KSPConvCheck, which sets its own, cannot be attached to this KSP.
    # A failed linear solve of (v, p) makes the SNES stop with DIVERGED_LINEAR_SOLVE, which
    # check_converged reports.
    solver.getKSP().setPostSolve(post_velocity_solve_update)

    if lifting_hooks is not None:
        solver.setLineSearchPreCheck(lifting_hooks["set_dirichlet_update"])

    def initial_guess(snes: PETSc.SNES, x: PETSc.Vec) -> None:
        """SNES calls this once per solve, before it evaluates the residual of the initial guess x, when v
        is still v_old."""
        if lifting_hooks is not None:
            # The Dirichlet values of v of the new step, in x.
            lifting_hooks["set_dirichlet_values"](snes, x)
        if predict_displacements:
            # The displacements become u_s_old + dt * v_old, and the same on the interface.
            update_displacements()

    if lifting_hooks is not None or predict_displacements:
        solver.setInitialGuess(initial_guess)

    # Open qoi file on fresh runs, discard entries after the restart time if a restarted run.
    init_qoi_file(qoi_path, comm, restart, t, dt_val, header=ANEURYSM_QOI_HEADER + DET_F_COLUMNS)
    if newton_log_path is not None:
        newton_log = NewtonLog(newton_log_path, field_blocks(problem, ["v", "p"]), comm, restart, t, dt_val)
        solver.setMonitor(newton_log)

    if vasp_log:
        # The parameter dict that vasp-log-plotter reads. Without pulsatile data, the whole run is one cycle
        mu_f_val = float(rho_f.value * nu_f.value)
        parameters = {
            "T": T,
            "dt": dt_val,
            "cardiac_cycle": T_cycle if pulsatile else T,
            "mesh_path": mesh_path,
            "rho_f": float(rho_f.value),
            "mu_f": mu_f_val,
            "nu_f": float(nu_f.value),
            "rho_s": float(rho_s.value),
            "mu_s": float(mu_s.value),
            "lambda_s": float(lambda_s.value),
            "solid_material": solid_material,
            "mooney_rivlin_3": mooney_rivlin_3,
            "robin_k_s": robin_k_s,
            "robin_c_s": robin_c_s,
            "end_robin_k_s": end_robin_k_s,
            "end_robin_diameters": end_robin_diameters,
            "backflow_beta": backflow_beta,
            "pin_v_r": pin_v_r,
            "scale_atol_by_dt": scale_atol_by_dt,
            "snes_atol_v": snes_atol_v,
            "snes_atol_p": snes_atol_p,
            "snes_atol_dimensionless": snes_atol_dimensionless,
            "ksp_block_convergence": ksp_block_convergence,
            "interface_load": interface_load,
            "interface_ale": interface_ale,
            "interface_ale_quadrature_degree": interface_ale_quadrature_degree,
            "interface_ale_rows": list(interface_ale_rows),
            "interface_pressure_traction_jacobian": interface_pressure_traction_jacobian,
            "interface_pressure_traction_quadrature_degree": interface_pressure_traction_quadrature_degree,
            "U_in": U_in,
            "t_ramp_u": t_ramp_u,
            "p_in_max": p_in_max,
            "t_ramp_p": t_ramp_p,
            "t_start_p": t_start_p,
            "ramp_shape": ramp_shape,
            "theta": theta_val,
            "inlet_area": inlet_area,
            "fsi_region": [*tag_info.fsi_center, tag_info.fsi_radius],
            "outlet_tags": outlet_tags,
            "output_every": output_every,
            "checkpoint_every": checkpoint_every,
            "vasp_log_every": vasp_log_every,
            "num_ranks": comm.size,
            "inflow": inflow,
            "interface_pressure": interface_pressure,
        }
        if pulsatile:
            parameters.update(
                {
                    "T_cycle": T_cycle,
                    "Q_mean": Q_mean,
                    "P_mean": P_mean,
                    "womersley_nu": womersley_nu,
                    "flow_coefficients_path": flow_coefficients_path,
                    "pressure_coefficients_path": pressure_coefficients_path,
                }
            )
        elif interface_pressure == "fourier_mean":
            parameters.update(
                {"Q_mean": Q_mean, "P_mean": P_mean, "pressure_coefficients_path": pressure_coefficients_path}
            )
        # The VaSP lines go to their own file, written on rank 0 only, or to stdout without vasp_log_path
        vasp_log_file = None
        if comm.rank == 0:
            if vasp_log_path is not None:
                Path(vasp_log_path).parent.mkdir(parents=True, exist_ok=True)
                vasp_log_file = open(vasp_log_path, "w")  # noqa: SIM115, closed at the end of solve()
                print(f"VaSP log lines go to {vasp_log_path}", flush=True)
            print(format_parameters(parameters), file=vasp_log_file, flush=True)
        solver.setMonitor(NewtonPrinter(comm, file=vasp_log_file))
        inlet_flux_form = dolfinx.fem.form(ufl.dot(v, ufl.FacetNormal(mesh)) * ds(FacetTag.INLET))
        vasp_logger = VaspLog(
            v,
            p,
            u,
            u_s,
            inlet_flux_form,
            inlet_area,
            dt_val,
            float(nu_f.value),
            probe_points=tag_info.probe_points if probe_points is None else probe_points,
            solid_probe_points=tag_info.solid_probe_points if solid_probe_points is None else solid_probe_points,
            file=vasp_log_file,
        )
    vasp_log_time = 0.0

    if not restart:
        # The start state has no previous step: its force is that of the start state
        v_old.x.array[:] = v.x.array
        u_f_old.x.array[:] = u_f.x.array
        write_output(t, step)
        if snapshots.due(step):
            snapshots.write(checkpoint_fields, t, step, dt_val, t0)  # u holds the start state

    PETSc.Sys.Print()
    mesh.comm.barrier()

    # The steady state of the solid (log_steady_state): max |u_s| over its owned nodes, and u_s at
    # steady_state_window steps before the end, to compare the last step with
    num_owned_u_s = U_s.dofmap.index_map.size_local * block_size_u

    def max_solid_node_norm(values):
        local = np.linalg.norm(values[:num_owned_u_s].reshape(-1, block_size_u), axis=1).max(initial=0.0)
        return comm.allreduce(local, op=MPI.MAX)

    window_start_step = num_steps - steady_state_window
    u_s_window_start = u_s.x.array.copy() if log_steady_state and step == window_start_step else None

    # Decimals of t in the step print: those of dt, so that every step shows a different time
    t_decimals = len(np.format_float_positional(dt_val, trim="-").partition(".")[2])

    first_step = step
    num_newton_iterations = 0
    num_linear_iterations = 0
    # Newton iterations, Jacobian assemblies, linear iterations and wall time of each time step of this run
    iterations_per_step, assemblies_per_step, linear_iterations_per_step, step_times = [], [], [], []
    J_solid_per_step, J_fluid_per_step = [], []
    start = timer()
    while step < num_steps:
        step_start = timer()
        t = t0 + (step + 1) * dt_val

        if inflow == "parabolic":
            inflow_bc_func.x.array[:] = inflow_profile.x.array * steady_ramp(t, t_ramp_u)
        else:
            inflow_bc_func.x.array.reshape(-1, V.dofmap.index_map_bs)[inflow_bc_dofs] = cosine_ramp(
                t, t_ramp_u
            ) * womersley.velocity(womersley_modes, t)
        # From the times of the step, not the values of the previous step, so that a restart needs no state
        p_in_old.value, _ = interface_pressure_at(t - dt_val)
        p_in.value, ramp_p = interface_pressure_at(t)

        v_old.x.array[:] = v.x.array[:]
        u_s_old.x.array[:] = u_s.x.array[:]
        u_f_old.x.array[:] = u_f.x.array[:]

        PETSc.Sys.Print(f"\nt = {t:.{t_decimals}f}")

        if newton_log_path is not None:
            newton_log.start_step(t)
        num_assemblies_before = jacobian_state["num_assemblies"]
        with log_stage(stages["Time step solve"]):
            problem.solve()
        step_newton_iterations = solver.getIterationNumber()
        step_linear_iterations = solver.getLinearSolveIterations()
        num_newton_iterations += step_newton_iterations
        num_linear_iterations += step_linear_iterations
        iterations_per_step.append(step_newton_iterations)
        assemblies_per_step.append(jacobian_state["num_assemblies"] - num_assemblies_before)
        linear_iterations_per_step.append(step_linear_iterations)
        check_converged(problem, f"t = {t:.4f}", writers=writers, ksp_check=None)

        step_times.append(timer() - step_start)
        PETSc.Sys.Print(
            f"  step time {step_times[-1]:.2f} s, linear iterations {step_linear_iterations} in "
            f"{step_newton_iterations} solves ({step_linear_iterations / max(step_newton_iterations, 1):.1f} "
            "per solve)"
        )

        if comm.rank == 0:
            sys.stdout.flush()

        step += 1
        if log_steady_state:
            max_u_s = max_solid_node_norm(u_s.x.array)
            max_change = max_solid_node_norm(u_s.x.array - u_s_old.x.array)
            PETSc.Sys.Print(
                f"  steady state: max |u_s| = {max_u_s:.6e} m, max |u_s - u_s_old| = {max_change:.6e} m "
                f"({max_change / max_u_s if max_u_s > 0 else np.nan:.3e} of max |u_s|)"
            )
            if step == window_start_step:
                u_s_window_start = u_s.x.array.copy()
        with log_stage(stages["Output"]):
            if vasp_log and step % vasp_log_every == 0:
                vasp_log_start = timer()
                displacement.gather()  # u, for the minimum Jacobian
                vasp_logger.print_step(step, t, step_times[-1], float(p_in.value), ramp_p)
                vasp_log_time += timer() - vasp_log_start
            J_solid, J_fluid = write_output(t, step)
            J_solid_per_step.append(J_solid)
            J_fluid_per_step.append(J_fluid)
            if solid_material == "mooney_rivlin_3":
                (J_s_min, J_s_max), (J_f_min, J_f_max) = J_solid, J_fluid
                PETSc.Sys.Print(f"  J: solid [{J_s_min:.6f}, {J_s_max:.6f}], fluid mesh [{J_f_min:.6f}, {J_f_max:.6f}]")
            if J_solid[0] <= 0.0 or J_fluid[0] <= 0.0:
                # A solid with det(F) <= 0 has passed through itself, and a fluid mesh with det(F) <= 0 has
                # inverted cells, on which the ALE terms change sign without failing. Close the output so it
                # stays readable.
                for writer in writers:
                    writer.close()
                raise RuntimeError(
                    f"At t = {t:.4f}, the smallest det(F) is not positive: {J_solid[0]:g} in the solid, "
                    f"{J_fluid[0]:g} on the fluid mesh"
                )

            restart_checkpoint_due = checkpoint_every is not None and step % checkpoint_every == 0
            if snapshots.due(step) or restart_checkpoint_due:
                displacement.gather()
            # The snapshot goes first, so that every snapshot up to the step of a restart checkpoint is complete
            if snapshots.due(step):
                snapshots.write(checkpoint_fields, t, step, dt_val, t0)
            if restart_checkpoint_due:
                checkpointer.write(checkpoint_fields, t, step, dt_val, t0)

    end = timer()
    if log_steady_state:
        if u_s_window_start is None:
            PETSc.Sys.Print(
                f"\nSteady state: no change over the last {steady_state_window} steps, which this run (from step "
                f"{first_step} to {num_steps}) does not cover"
            )
        else:
            max_u_s = max_solid_node_norm(u_s.x.array)
            change = max_solid_node_norm(u_s.x.array - u_s_window_start)
            t_window = t0 + window_start_step * dt_val
            PETSc.Sys.Print(
                f"\nSteady state: max |u_s(t = {t:.{t_decimals}f}) - u_s(t = {t_window:.{t_decimals}f})| = "
                f"{change:.6e} m over the last {steady_state_window} steps, "
                f"{change / max_u_s if max_u_s > 0 else np.nan:.3e} of max |u_s| = {max_u_s:.6e} m"
            )
    if gamma_reassemble is None:
        reuse_description = "none, reassembled in every Newton iteration"
    else:
        reuse_description = f"reassembled when ||R_l|| > gamma_reassemble * ||R_(l-1)||, with {gamma_reassemble = }"
    if predict_displacements:
        initial_guess_description = "the previous step, with the displacements predicted from dt * v_old"
    else:
        initial_guess_description = "the previous step"
    if solid_material == "mooney_rivlin_3":
        solid_description = "compressible three-term Mooney-Rivlin, P = dW/dF by UFL, " + ", ".join(
            f"{name} = {value:g}" for name, value in mooney_rivlin_3.items()
        )
    else:
        solid_description = f"St. Venant-Kirchhoff, mu_s = {float(mu_s.value):g}, lambda_s = {lambda_s_val:g}"
    if robin_k_s != 0.0 or robin_c_s != 0.0:
        solid_description += f"; Robin outer wall, k_s = {robin_k_s:g} Pa/m, c_s = {robin_c_s:g} Pa s/m"
    if end_region is not None:
        solid_description += f"; tapered end spring, peak {end_robin_k_s:g} Pa/m over {end_robin_diameters:g} D"
    outlet_description = (
        f"backflow stabilisation, beta = {backflow_beta:g}" if backflow_beta != 0.0 else "traction free"
    )
    if plane_ends:
        rigid_wall_description = "solid end rings only"
    elif pin_v_r:
        rigid_wall_description = (
            f"v = 0 on its {3 * num_pinned_v_nodes} solid dofs farther than {mumps_sphere_margin * 1e3:g} mm from the "
            f"{elastic_name} (pin_v_r), not lifted"
        )
    else:
        rigid_wall_description = "clamped on both faces, free inside"
    if J_solid_per_step:
        J_description = (
            f"solid [{min(r[0] for r in J_solid_per_step):.6f}, {max(r[1] for r in J_solid_per_step):.6f}], "
            f"fluid mesh [{min(r[0] for r in J_fluid_per_step):.6f}, {max(r[1] for r in J_fluid_per_step):.6f}]"
        )
    else:
        J_description = "no time steps"
    if skip_dirichlet_lifting:
        initial_guess_description += ", with the Dirichlet values of the step set in it"
        dirichlet_description = "skipped, since every Newton iterate holds the values exactly"
    else:
        dirichlet_description = "in every residual evaluation (dolfinx's assemble_residual)"
    tolerance_description = (
        f"atol {solver_options['snes_atol']:g}, rtol {solver_options['snes_rtol']:g}, on the residual with the "
        "momentum equation multiplied by dt"
    )
    if scale_atol_by_dt:
        tolerance_description += f" (atol {given_solver_options['snes_atol']:g} times dt)"
    if block_convergence is not None:
        tolerance_description = (
            f"{block_convergence.description()}, rtol {solver_options['snes_rtol']:g}, on the residual with the "
            "momentum equation multiplied by dt"
        )
        if block_scales is not None:
            tolerance_description += (
                f" ({snes_atol_dimensionless:g} times the scales dt P A = {block_scales['v']:.4e} N s and "
                f"Q = {block_scales['p']:.4e} m^3/s)"
            )
        elif scale_atol_by_dt:
            tolerance_description += f" (v: {snes_atol_v:g} times dt)"
    if ksp_block_test is not None:
        tolerance_description += (
            f"\n  Krylov stopping test: {ksp_block_test.description()}, ksp_rtol {solver_options['ksp_rtol']:g}"
        )
    ale_description = interface_ale_description(interface_ale, interface_ale_quadrature_degree, interface_ale_rows)
    traction_description = interface_pressure_traction_description(
        interface_pressure_traction_jacobian, interface_pressure_traction_quadrature_degree
    )
    if comm.rank == 0:
        print(f"\n{comm.size = }")
        print(f"Elapsed time: {end - start:.3f} s")
        print(f"Time per step: {(end - start) / max(step - first_step, 1):.3f} s")
        if len(step_times) > 1:
            # The first step also sets up the mesh motion factorization and the AMG hierarchies.
            print(f"Time per step after the first: {sum(step_times[1:]) / (len(step_times) - 1):.3f} s")
        if use_fieldsplit and num_newton_iterations > 0:
            print(f"Linear iterations per solve: {num_linear_iterations / num_newton_iterations:.1f}")
        if vasp_log and step > first_step:
            print(f"VaSP log time per step: {vasp_log_time / (step - first_step):.4f} s")
        print(
            "\nSolver setup:\n"
            f"  Quadrature degree: {quadrature_description(max_quadrature_degree)}\n"
            f"  Interface ALE: {ale_description}\n"
            f"  Interface pressure traction Jacobian: {traction_description}\n"
            f"  Solid material: {solid_description}\n"
            f"  Interface pressure: a {interface_load} load\n"
            f"  Outlets: {outlet_description}\n"
            f"  Rigid wall: {rigid_wall_description}\n"
            f"  Range of J = det(F) over the time steps: {J_description}\n"
            "  Solid stress: in terms of v, via u_s = u_s_old + dt * (theta * v + (1 - theta) * v_old)\n"
            "  Newton system: (v, p) only; u_s and the interface values of u_f set from v node by node,\n"
            "    and u_f by the mesh motion, after each linear solve\n"
            f"  Newton tolerances: {tolerance_description}\n"
            f"  Linear solve: {linear_solve_description}"
            f"  Mesh motion: {mesh_motion_description}\n"
            f"  Mesh motion quadrature degree: {quadrature_description(mesh_motion_max_quadrature_degree)}\n"
            f"  Initial guess: {initial_guess_description}\n"
            f"  Lifting of the Dirichlet conditions of v: {dirichlet_description}\n"
            f"  Jacobian reuse: {reuse_description}\n"
            f"  Jacobian assemblies: {jacobian_state['num_assemblies']} in {num_newton_iterations} Newton iterations "
            f"over {step - first_step} time steps\n"
        )

    for writer in writers:
        writer.close()
    if vasp_log and vasp_log_file is not None:
        vasp_log_file.close()

    # Destroying the MUMPS factorization and the AMG hierarchies is collective, so destroy them on
    # all ranks here instead of leaving it to garbage collection, which can run at different points
    # on different ranks.
    solver.destroy()
    mesh_motion.destroy()

    return {
        "elapsed_time": end - start,
        "num_steps": step - first_step,
        "num_newton_iterations": num_newton_iterations,
        "num_linear_iterations": num_linear_iterations,
        "num_assemblies": jacobian_state["num_assemblies"],
        "iterations_per_step": iterations_per_step,
        "assemblies_per_step": assemblies_per_step,
        "linear_iterations_per_step": linear_iterations_per_step,
        "step_times": step_times,
        "J_solid_per_step": J_solid_per_step,
        "J_fluid_per_step": J_fluid_per_step,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run in this directory")
    parser.add_argument(
        "--snapshot-times", type=float, nargs="*", default=[], help="keep the state at the steps closest to these times"
    )
    args = parser.parse_args()

    mesh_path = "new_meshes/final_mesh_100k_tagged.xdmf"
    run_name = "aneurismFSI_final_mesh_100k"
    dt_val = 0.0001
    T = 1.0 + 4 * dt_val
    T = 0.0 + 4 * dt_val
    output_path = f"output/pv/{run_name}.bp"
    qoi_path = f"output/qoi/{run_name}.txt"
    newton_log_path = f"output/qoi/{run_name}_newton.txt"
    vasp_log_path = f"output/qoi/{run_name}_vasp_log.txt"
    checkpoint_dir = f"output/checkpoints/{run_name}"
    # Only with --snapshot-times, since a new run clears the snapshots of an earlier one; a restart
    # needs the same times again to write the snapshots after its checkpoint
    snapshot_times = args.snapshot_times
    snapshot_dir = f"output/snapshots/{run_name}" if snapshot_times else None
    checkpoint_every = 250
    output_every = None
    gamma_reassemble = 0.1  # Default 0.1.
    max_quadrature_degree = 6  # Default 8.
    mesh_motion_max_quadrature_degree = 6  # Default 8.
    # solver_options = DEFAULT_ITERATIVE_SOLVER_OPTIONS
    # solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    solver_options = MUMPS_ON_SOLID
    requires_v_sub_IS = None  # True for MUMPS_ON_SOLID
    solve(
        mesh_path=mesh_path,
        T=T,
        dt_val=dt_val,
        output_path=output_path,
        qoi_path=qoi_path,
        newton_log_path=newton_log_path,
        vasp_log_path=vasp_log_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        snapshot_dir=snapshot_dir,
        snapshot_times=snapshot_times,
        output_every=output_every,
        gamma_reassemble=gamma_reassemble,
        max_quadrature_degree=max_quadrature_degree,
        mesh_motion_max_quadrature_degree=mesh_motion_max_quadrature_degree,
        solver_options=solver_options,
        requires_v_sub_IS=requires_v_sub_IS,
        restart=args.restart,
        initial_state_dir=args.initial_state_dir,
    )

    if MPI.COMM_WORLD.rank == 0:
        plot_run_qois(qoi_path, T, qoi_labels=ANEURYSM_QOI_LABELS, reference_file=None, closeup_interval=(0.9 * T, T))


if __name__ == "__main__":
    abort_on_uncaught_exception()
    main()
