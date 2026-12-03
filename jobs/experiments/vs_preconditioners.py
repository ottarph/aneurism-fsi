"""Workstation benchmarks for the solid-velocity block of aneurismFSI."""

import argparse
import json
import resource
import sys
from pathlib import Path

import basix.ufl
import dolfinx.graph
import dolfinx.mesh
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vs_geometric_multigrid import prolongation  # noqa: E402

from aneurismFSI import MUMPS_ON_SOLID, solve  # noqa: E402

COMM = MPI.COMM_WORLD
SOLID_PREFIX = "fieldsplit_v_0_fieldsplit_s_"
DT = 1e-4
MUMPS = {"pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
SCHWARZ = {"pc_type": "asm", "pc_asm_overlap": 1, "sub_pc_type": "ilu", "sub_pc_factor_levels": 0}
SCHWARZ_LU = {"pc_type": "asm"} | {f"sub_{key}": value for key, value in MUMPS.items()}
GAMG = {"pc_type": "gamg", "pc_gamg_type": "agg", "pc_gamg_repartition": True}
MG_SCHWARZ = {f"mg_levels_{name}": value for name, value in SCHWARZ.items()}
KRYLOV_SMOOTHER = {
    "mg_levels_ksp_type": "gmres",
    "mg_levels_ksp_max_it": 2,
    "mg_levels_sub_pc_factor_levels": 1,
    "mg_levels_sub_pc_factor_shift_type": "nonzero",
}
GMG = {"pc_type": "mg", "pc_mg_galerkin": "both", "mg_coarse_ksp_type": "preonly"} | {
    f"mg_coarse_{key}": val for key, val in MUMPS.items()
}
HPDDM = {
    "pc_type": "hpddm",
    "pc_hpddm_harmonic_overlap": 1,
    "pc_hpddm_define_subdomains": False,
    "pc_hpddm_levels_1_pc_type": "asm",
    "pc_hpddm_levels_1_pc_asm_overlap": 1,
    "pc_hpddm_levels_1_pc_asm_type": "restrict",
    "pc_hpddm_coarse_correction": "deflated",
}
PCS = {
    "mumps": MUMPS,
    "asm": SCHWARZ,
    "asm-lu": SCHWARZ_LU | {"pc_asm_overlap": 2},
    "asm-petsc-lu": SCHWARZ_LU | {"pc_asm_overlap": 2, "sub_pc_factor_mat_solver_type": "petsc"},
    "asm-lu-ov1": SCHWARZ_LU | {"pc_asm_overlap": 1},
    "gamg": GAMG,
    "gamg-asm": GAMG | MG_SCHWARZ | {"mg_levels_ksp_type": "richardson", "mg_levels_ksp_max_it": 1},
    "gamg-asm-krylov": GAMG | MG_SCHWARZ | KRYLOV_SMOOTHER,
    "hpddm-eps": HPDDM
    | {
        "pc_hpddm_levels_1_eps_threshold_relative": 100,
        "pc_hpddm_levels_1_eps_mat_type": "shell",
        "pc_hpddm_levels_1_eps_nev": 12,
    },
    "hpddm-svd": HPDDM | {"pc_hpddm_levels_1_svd_nsv": 12, "pc_hpddm_levels_1_svd_type": "trlanczos"},
    "gmg": GMG | MG_SCHWARZ | KRYLOV_SMOOTHER,
    "gmg-lu": GMG
    | {"mg_levels_ksp_type": "richardson", "mg_levels_ksp_max_it": 1, "mg_levels_pc_asm_overlap": 1}
    | {f"mg_levels_{key}": val for key, val in SCHWARZ_LU.items()},
}
for name in ("hpddm-eps", "hpddm-svd"):
    for prefix in ("st", "eps", "sub"):
        PCS[name].update({f"pc_hpddm_levels_1_{prefix}_{key}": val for key, val in MUMPS.items()})
PCS["hpddm-svd-ov2"] = PCS["hpddm-svd"] | {"pc_hpddm_levels_1_pc_asm_overlap": 2}


def simulation_options(args):
    coefficients = args.coefficients_dir
    solid_pc = PCS[args.pc]
    solid_ksp = (
        {"ksp_type": "fgmres", "ksp_max_it": args.inner_iterations, "ksp_norm_type": "none"}
        if args.inner_iterations > 1
        else {"ksp_type": "preonly"}
    )
    options = MUMPS_ON_SOLID
    if args.pc != "mumps" or args.inner_iterations != 1:
        options = {key: value for key, value in options.items() if not key.startswith(SOLID_PREFIX)}
        options |= {f"{SOLID_PREFIX}{key}": val for key, val in (solid_pc | solid_ksp).items()}
    if args.ksp_rtol is not None:
        options = options | {"ksp_rtol": args.ksp_rtol}
    run = {
        "mesh_path": str(args.mesh),
        "T": round(args.start_time + args.steps * DT, 10),
        "dt_val": DT,
        "output_path": None,
        "qoi_path": str(args.output / "qoi.txt"),
        "newton_log_path": str(args.output / "newton.txt") if args.action == "fsi" else None,
        "vasp_log": False,
        "solver_options": options,
        "snes_atol_dimensionless": args.snes_atol_dimensionless,
        "interface_load": args.interface_load,
        "requires_v_sub_IS": True,
        "mumps_sphere_margin": 1e-3,
        "inflow": "womersley",
        "interface_pressure": "fourier",
        "flow_coefficients_path": str(coefficients / "FC_MCA_10"),
        "pressure_coefficients_path": str(coefficients / "FC_Pressure"),
        "Q_mean": 3.5753e-6,
        "P_mean": 11200.0,
        "T_cycle": 0.951,
        "rho_f": 1000.0,
        "nu_f": 3.5e-6,
        "absolute_theta_shift": 0.001,
        "solid_material": "mooney_rivlin_3",
        "mooney_rivlin_3": {"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6},
        "robin_k_s": 1e5,
        "robin_c_s": 10.0,
        "backflow_beta": 1.0,
        "pin_v_r": True,
        "t_ramp_u": 0.25,
        "t_ramp_p": 0.2,
        "initial_state_dir": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_dir": str(args.output / "checkpoints") if args.checkpoint_every else None,
        "checkpoint_every": args.checkpoint_every,
        "snapshot_dir": str(args.output / "snapshots") if args.snapshot_times else None,
        "snapshot_times": args.snapshot_times,
        "restart": args.restart,
        "predict_displacements": args.predict_displacements,
        "gamma_reassemble": 0.2,
        "max_quadrature_degree": 6,
        "mesh_motion_max_quadrature_degree": 6,
    }
    if args.iterative_mesh_motion:
        run["mesh_motion_options"] = {"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-10}
    return run


def cached_mesh_reader(directory):
    """Replay the same distributed input-cell destinations on each coupled run."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rank-{COMM.rank}.npz"
    existing = COMM.allreduce(path.is_file(), op=MPI.LAND)
    partition_cells = dolfinx.mesh.create_cell_partitioner(dolfinx.mesh.GhostMode.shared_facet, 2)

    def partition(comm, parts, cell_types, cells):
        if existing:
            with np.load(path) as saved:
                return dolfinx.graph.adjacencylist(saved["destinations"], saved["offsets"])._cpp_object
        destinations = partition_cells(comm, parts, cell_types, cells)
        np.savez(path, destinations=destinations.array, offsets=destinations.offsets)
        return destinations

    def read(source):
        name, xpath = "mesh", "/Xdmf/Domain"
        cell, degree = source.read_cell_type(name, xpath)
        cells = source.read_topology_data(name, xpath)
        points = source.read_geometry_data(name, xpath)
        coordinates = basix.ufl.element("Lagrange", cell.name, degree, shape=(points.shape[1],))
        mesh = dolfinx.mesh.create_mesh(COMM, cells, coordinates, points, partitioner=partition)
        mesh.name = name
        return mesh

    return read


class FrozenBlockSaved(Exception):
    """End the simulation once the first Newton system has been captured."""


def save_block(output, matrix, residual, solid_is, coordinates, dirichlet):
    solid = matrix.createSubMatrix(solid_is, solid_is)
    solid.setBlockSize(solid_is.getBlockSize())
    rows = COMM.allgather(solid.getLocalSize()[0])
    rhs = residual.getSubVector(solid_is)
    try:
        np.savez(
            output / f"rank-{COMM.rank}.npz",
            coordinates=coordinates,
            rhs=rhs.getArray(readonly=True),
            dirichlet=dirichlet,
        )
    finally:
        residual.restoreSubVector(solid_is, rhs)
    viewer = PETSc.Viewer().createBinary(str(output / "matrix.petsc"), "w", comm=COMM)
    solid.view(viewer)
    viewer.destroy()
    solid.destroy()
    if COMM.rank == 0:
        (output / "layout.json").write_text(json.dumps(rows) + "\n")
    raise FrozenBlockSaved


def load_block(source):
    rows = json.loads((source / "layout.json").read_text())
    if len(rows) != COMM.size:
        raise ValueError("Run with the MPI size used to capture the block")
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
        coordinates = local["coordinates"]
        dirichlet = local.get("dirichlet")
    return matrix, rhs, coordinates, dirichlet


def skew_ratio(matrix):
    # Diagonal entries on constrained rows can dwarf the off-diagonal momentum terms.
    off_diagonal = matrix.copy()
    diagonal = matrix.getDiagonal()
    diagonal.set(0)
    off_diagonal.setDiagonal(diagonal)
    norm = off_diagonal.norm(PETSc.NormType.FROBENIUS)
    off_diagonal.destroy()
    diagonal.destroy()
    transpose = matrix.copy()
    transpose.transpose()
    transpose.axpy(-1, matrix, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    skew = transpose.norm(PETSc.NormType.FROBENIUS)
    transpose.destroy()
    return skew / norm


def benchmark(args):
    matrix, rhs, coordinates, dirichlet = load_block(args.source)
    if PCS[args.pc]["pc_type"] == "gamg":
        coordinate_vec = PETSc.Vec().createWithArray(coordinates.ravel(), bsize=3, comm=COMM)
        modes = PETSc.NullSpace().createRigidBody(coordinate_vec)
        matrix.setNearNullSpace(modes)
        coordinate_vec.destroy()
        modes.destroy()
    ksp = PETSc.KSP().create(COMM)
    ksp.setOptionsPrefix("block_")
    ksp.setOperators(matrix)
    interpolation_time = None
    coarse_dofs = None
    if PCS[args.pc]["pc_type"] == "mg":
        COMM.Barrier()
        start = MPI.Wtime()
        transfer = prolongation(matrix, coordinates, dirichlet, args.coarse_mesh)
        interpolation_time = COMM.allreduce(MPI.Wtime() - start, op=MPI.MAX)
        coarse_dofs = transfer.getSize()[1]
        pc = ksp.getPC()
        pc.setType("mg")
        pc.setMGLevels(2)
        pc.setMGInterpolation(1, transfer)
        transfer.destroy()
    options = PETSc.Options("block_")
    for key, value in PCS[args.pc].items():
        options[key] = value
    options["ksp_type"] = "preonly" if args.pc == "mumps" else "fgmres"
    options["ksp_rtol"] = 1e-8
    options["ksp_max_it"] = 240
    ksp.setFromOptions()

    def report_iteration(_ksp, iteration, norm):
        if iteration % 40 == 0:
            PETSc.Sys.Print(f"Iteration {iteration:3d} residual {norm:.4e}")

    if args.pc != "mumps":
        ksp.setMonitor(report_iteration)
    solution = matrix.createVecRight()
    COMM.Barrier()
    start = MPI.Wtime()
    ksp.setUp()
    setup_time = COMM.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    PETSc.Sys.Print(f"PC setup completed in {setup_time:.3f} s")
    COMM.Barrier()
    start = MPI.Wtime()
    ksp.getPC().apply(rhs, solution)
    first_apply_time = COMM.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    PETSc.Sys.Print(f"First PC apply completed in {first_apply_time:.3f} s")
    solution.set(0)
    COMM.Barrier()
    start = MPI.Wtime()
    ksp.solve(rhs, solution)
    solve_time = COMM.allreduce(MPI.Wtime() - start, op=MPI.MAX)
    residual = rhs.duplicate()
    matrix.mult(solution, residual)
    residual.axpy(-1, rhs)
    relative_residual = residual.norm() / rhs.norm()
    COMM.Barrier()
    start = MPI.Wtime()
    for _ in range(5):
        ksp.getPC().apply(rhs, solution)
    apply_time = COMM.allreduce(MPI.Wtime() - start, op=MPI.MAX) / 5
    ksp.view()
    reason = int(ksp.getConvergedReason())
    iterations = ksp.getIterationNumber()
    memory = COMM.gather(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, root=0)
    ksp.destroy()
    residual.destroy()
    solution.destroy()
    skew = skew_ratio(matrix) if args.pc == "mumps" else None
    if COMM.rank == 0:
        result = {
            "case": args.source.name,
            "pc": args.pc,
            "ranks": COMM.size,
            "dofs": matrix.getSize()[0],
            "relative_skew": skew,
            "reason": reason,
            "iterations": iterations,
            "true_relative_residual": relative_residual,
            "setup_s": setup_time,
            "first_apply_s": first_apply_time,
            "solve_s": solve_time,
            "apply_s": apply_time,
            "interpolation_s": interpolation_time,
            "coarse_dofs": coarse_dofs,
            "max_rank_rss_kib": max(memory),
            "sum_rank_peaks_kib": sum(memory),
        }
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "block", "fsi"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--mesh", type=Path, default=Path("new_meshes/vasp08_800k_ends_tagged.xdmf"))
    parser.add_argument("--coarse-mesh", type=Path, default=Path("new_meshes/vasp08_800k_opt_tagged.xdmf"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--snapshot-times", nargs="+", type=float, default=())
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--coefficients-dir", type=Path, default=Path.home() / "code/VaSP/src/vasp/simulations")
    parser.add_argument("--partition", type=Path)
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--pc", choices=PCS, default="mumps")
    parser.add_argument("--inner-iterations", type=int, default=1)
    parser.add_argument("--snes-atol-dimensionless", type=float, default=1e-6)
    parser.add_argument("--ksp-rtol", type=float)
    parser.add_argument("--interface-load", choices=("dead", "follower"), default="dead")
    parser.add_argument("--predict-displacements", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--iterative-mesh-motion", action="store_true")
    parser.add_argument("--velocity-only-capture", action="store_true")
    args = parser.parse_args()
    if args.action == "block" and args.source is None:
        parser.error("block requires --source")
    if args.ksp_rtol is not None and not 0 < args.ksp_rtol < 1:
        parser.error("--ksp-rtol must be between zero and one")
    if args.action != "block" and PCS[args.pc]["pc_type"] == "mg":
        parser.error("gmg requires a saved block and its fine-node metadata")
    if args.iterative_mesh_motion and (args.action != "capture" or args.start_time != 0):
        parser.error("iterative mesh motion is for memory-bounded captures from rest")
    if args.velocity_only_capture and args.action != "capture":
        parser.error("velocity-only capture requires the capture action")
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.restart and (args.checkpoint is not None or args.checkpoint_every is None):
        parser.error("--restart requires --checkpoint-every and uses the checkpoint in the output directory")
    if COMM.rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    COMM.Barrier()
    if args.action == "block":
        benchmark(args)
        return
    options = simulation_options(args)
    if args.partition is not None:
        options["mesh_reader"] = cached_mesh_reader(args.partition)
    if args.action == "capture":
        options["solid_block_callback"] = lambda *values: save_block(args.output, *values)
        options["solid_block_only"] = args.velocity_only_capture
        options["snes_atol_dimensionless"] = 1e-12  # Ensure a Jacobian is assembled on the first near-rest step.
    try:
        stats = solve(**options)
    except (FrozenBlockSaved, PETSc.Error) as error:
        if not isinstance(error, FrozenBlockSaved) and not isinstance(error.__cause__, FrozenBlockSaved):
            raise
        PETSc.Sys.Print("Frozen solid block saved")
        return
    if args.action == "capture":
        raise RuntimeError("No solid block was captured because Newton did not assemble a Jacobian")
    if COMM.rank == 0:
        (args.output / "step_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
