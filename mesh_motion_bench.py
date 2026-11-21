# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Benchmark of the mesh motion of aneurismFSI.solve() alone: the harmonic mesh motion on the fluid mesh,
by the direct solve that solve() uses and by variants of CG with algebraic multigrid.

    srun python -u mesh_motion_bench.py MESH CHECKPOINT_DIR [--solves 20] [--rtols 1e-3,1e-6]

The mesh motion is linear, so it needs no flow: its Dirichlet values come from the displacement u of
two checkpoints of an aneurismFSI run on MESH, e.g. the t = 0.05 and 0.06 checkpoints of a warm-up.
On the fluid boundary u is u_s on the FSI interface and 0 elsewhere, as in solve(). Each variant
solves first for the earlier checkpoint from u_f = 0, which sets up its preconditioner, and then
--solves times, each moving the boundary values on by one time step (--dt) towards the later
checkpoint, from the solution of the solve before, as solve() does once per Newton iteration. The
first Newton iteration of a step moves the boundary about that much; the later ones far less.

Each variant is timed for the assembly of the matrix (setup), its first solve, which includes the
factorization or the AMG setup, and the mean of the later solves, the cost per Newton iteration in
solve(). Its error is taken against the direct solution of the same solve, relative to the
displacement and to the change of the displacement over the solve, which is what the mesh velocity
sees. The largest difference from the Dirichlet values on the boundary is reported before setting
them, which an iterative solve satisfies only to its tolerance.
"""

import argparse
from pathlib import Path
from timeit import default_timer as timer

import dolfinx
import dolfinx.fem.petsc
import io4dolfinx
import numpy as np
from mpi4py import MPI
from mpi4py.MPI import COMM_WORLD as comm
from petsc4py import PETSc
from xfsi_solver.mesh_motion import harmonic_mesh_motion
from xfsi_solver.tools import vtkhdf
from xfsi_solver.tools.checkpoint import BP_BACKEND
from xfsi_solver.tools.submesh import all_cells

from boundary_tags import CellTag

ELEMENT_U = ("P", 2, (3,))  # elements["U"] of solve()
IDENTICAL_BLOCKS = {
    "pc_type": "python",
    "pc_python_type": "xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC",
    "identical_interleaved_blocks_num": 3,
}
# The variants of CG, by name, without the tolerances. On the vector system, the matrix holds the 3 x 3
# blocks of the nodes, of which the off-diagonal entries couple the components and are explicit zeros.
# With IdenticalInterleavedBlocksPC, GAMG is set up on the x component only, a scalar Laplacian, and
# runs one V-cycle on all three components at once by PCMatApply. BoomerAMG cannot take its place there:
# the PCMatApply of PETSc 3.24 for it fails in hypre (error code 1) on eX3.
CG_VARIANTS = {
    # GAMG on the vector system, aggregating the nodes, with a constant per component as near-nullspace
    "cg_gamg": {"pc_type": "gamg"},
    "cg_gamg_block": IDENTICAL_BLOCKS | {"block_pc_type": "gamg"},
    "cg_hypre": {"pc_type": "hypre", "pc_hypre_type": "boomeramg"},
}


def max_over_ranks(value):
    return comm.allreduce(value, op=MPI.MAX)


def norm(array):
    return np.sqrt(comm.allreduce(float(np.dot(array, array)), op=MPI.SUM))


def read_checkpoint(path, u):
    """Read u from the checkpoint file at path, at the one time it holds, and return that time. The file is a
    VTKHDF checkpoint (checkpoint_<i>.vtkhdf), or an io4dolfinx one of runs before them (checkpoint_<i>.bp)."""
    if path.suffix == vtkhdf.SUFFIX:
        times = vtkhdf.output_times(path, comm)
    else:
        times = io4dolfinx.read_timestamps(path, comm, u.name, backend=BP_BACKEND)
    if len(times) != 1:
        raise ValueError(f"{path} holds {u.name} at {len(times)} times, not one")
    if path.suffix == vtkhdf.SUFFIX:
        vtkhdf.read_functions(path, [u], float(times[0]), u.function_space.mesh)
    else:
        io4dolfinx.read_function(path, u, time=times[0], name=u.name, backend=BP_BACKEND)
    return float(times[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh")
    parser.add_argument("checkpoint_dir")
    parser.add_argument("--solves", type=int, default=20, help="solves after the first, one time step each")
    parser.add_argument("--dt", type=float, default=1e-4)
    parser.add_argument("--rtols", default="1e-3,1e-6", help="relative tolerances of the CG variants")
    parser.add_argument("--variants", default=",".join(CG_VARIANTS), help="CG variants to run, besides direct")
    parser.add_argument("--max-quadrature-degree", type=int, default=6)
    args = parser.parse_args()
    rtols = [float(r) for r in args.rtols.split(",")]
    variants = [v for v in args.variants.split(",") if v]
    for name in variants:
        if name not in CG_VARIANTS:
            raise ValueError(f"Unknown variant {name}; choose from {', '.join(CG_VARIANTS)}")

    # The mesh and its fluid submesh as solve() reads and creates them, so that the partition is the same
    with dolfinx.io.XDMFFile(comm, args.mesh, "r") as infile:
        mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
        cell_tags = infile.read_meshtags(mesh, name="cell_tags")
    fluid_mesh, fluid_cell_map, _, _ = dolfinx.mesh.create_submesh(
        mesh, mesh.topology.dim, cell_tags.find(CellTag.FLUID)
    )
    fluid_mesh.topology.create_connectivity(fluid_mesh.topology.dim - 1, fluid_mesh.topology.dim)
    U_f = dolfinx.fem.functionspace(fluid_mesh, ELEMENT_U)
    fluid_cells = all_cells(fluid_mesh)
    parent_cells = fluid_cell_map.sub_topology_to_topology(fluid_cells, inverse=False)

    # u_f of the two checkpoints, the mesh motion solve() computed, by interpolation on the fluid cells,
    # which is exact, as in Checkpointer.read
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ELEMENT_U), name="u")
    checkpoints = []
    paths = [p for p in Path(args.checkpoint_dir).glob("checkpoint_*.bp") if p.is_dir()]
    paths += list(Path(args.checkpoint_dir).glob(f"checkpoint_*{vtkhdf.SUFFIX}"))
    for path in sorted(paths):
        t = read_checkpoint(path, u)
        u_f_checkpoint = dolfinx.fem.Function(U_f)
        u_f_checkpoint.interpolate(u, cells0=parent_cells, cells1=fluid_cells)
        checkpoints.append((t, u_f_checkpoint))
    if len(checkpoints) != 2:
        raise ValueError(f"Need two checkpoints in {args.checkpoint_dir}, found {len(checkpoints)}")
    (t_a, u_f_a), (t_b, u_f_b) = sorted(checkpoints, key=lambda c: c[0])
    steps_between = round((t_b - t_a) / args.dt)

    num_owned = U_f.dofmap.index_map.size_local * U_f.dofmap.index_map_bs
    num_dofs = U_f.dofmap.index_map.size_global * U_f.dofmap.index_map_bs
    PETSc.Sys.Print(
        f"Fluid mesh: {fluid_mesh.topology.index_map(fluid_mesh.topology.dim).size_global} cells, {num_dofs} "
        f"mesh motion dofs, on {comm.size} ranks\n"
        f"Dirichlet values of u at t = {t_a:g} and {t_b:g} ({steps_between} steps of {args.dt:g}); "
        f"{args.solves} solves after the first, one step each"
    )

    u_f = dolfinx.fem.Function(U_f, name="u_f")
    bc_func = dolfinx.fem.Function(U_f)
    bc_facets = dolfinx.mesh.exterior_facet_indices(fluid_mesh.topology)
    bc_dofs = dolfinx.fem.locate_dofs_topological(U_f, fluid_mesh.topology.dim - 1, bc_facets)
    bc = dolfinx.fem.dirichletbc(bc_func, bc_dofs)
    bs = U_f.dofmap.index_map_bs
    owned_bc_rows = (bs * bc_dofs[bc_dofs < num_owned // bs][:, None] + np.arange(bs)).ravel()

    def boundary_values(k):
        """The Dirichlet values of solve k: those of t_a, moved on by k steps towards t_b."""
        return u_f_a.x.array + (k / steps_between) * (u_f_b.x.array - u_f_a.x.array)

    def run(name, options):
        """Solve the sequence with the KSP options, None for the direct solve of solve(), and return the
        timings, the iterations and the owned values of u_f after each solve."""
        comm.Barrier()
        start = timer()
        mesh_motion = harmonic_mesh_motion(
            u_f, [bc], solver_options=options, max_quadrature_degree=args.max_quadrature_degree
        )
        comm.Barrier()
        setup = max_over_ranks(timer() - start)
        ksp = mesh_motion.solver.getKSP()

        u_f.x.array[:] = 0.0
        times, iterations, solutions, bc_misfit = [], [], [], 0.0
        for k in range(args.solves + 1):
            bc_func.x.array[:] = boundary_values(k)
            comm.Barrier()
            start = timer()
            mesh_motion.solve()
            comm.Barrier()
            times.append(max_over_ranks(timer() - start))
            iterations.append(ksp.getIterationNumber())
            misfit = np.abs(u_f.x.array[owned_bc_rows] - bc_func.x.array[owned_bc_rows])
            bc_misfit = max(bc_misfit, max_over_ranks(float(np.max(misfit, initial=0.0))))
            reason = ksp.getConvergedReason()
            if reason < 0:
                PETSc.Sys.Print(f"  {name}: solve {k} did not converge, KSP reason {reason}")
            solutions.append(u_f.x.array[:num_owned].copy())
        mesh_motion.destroy()
        return setup, times, iterations, solutions, bc_misfit

    # Compile the form once, untimed, so that the setup time of the first variant does not include it
    harmonic_mesh_motion(u_f, [bc], solver_options=None, max_quadrature_degree=args.max_quadrature_degree).destroy()

    # The direct solve is the reference of the errors, and checks the setup against the checkpoint at t_a
    results = {}
    PETSc.Sys.Print("Running direct")
    results["direct"] = run("direct", None)
    reference = results["direct"][3]
    checkpoint_error = norm(reference[0] - u_f_a.x.array[:num_owned]) / norm(u_f_a.x.array[:num_owned])
    PETSc.Sys.Print(
        f"  direct, first solve against the checkpoint at t = {t_a:g}: relative difference {checkpoint_error:.1e}"
    )

    for name in variants:
        for rtol in rtols:
            label = f"{name} rtol {rtol:g}"
            PETSc.Sys.Print(f"Running {label}")
            options = {"ksp_type": "cg", "ksp_rtol": rtol, "ksp_atol": 0.0, "ksp_max_it": 500} | CG_VARIANTS[name]
            results[label] = run(label, options)

    # The change of the displacement over each solve after the first, for the error the mesh velocity sees
    changes = [norm(reference[k] - reference[k - 1]) for k in range(1, args.solves + 1)]
    PETSc.Sys.Print(
        f"\nMean change of u_f over a solve: {np.mean(changes):.3e}, against |u_f| {norm(reference[-1]):.3e}\n"
        f"Times in s, the largest over the ranks. Errors against direct, the largest over the solves after the "
        f"first,\nrelative to |u_f| and to the change of u_f over the solve; boundary misfit the largest |u_f - g| "
        f"on the\nDirichlet dofs, before setting them.\n"
    )
    header = (
        f"{'variant':<24} {'setup':>7} {'1st solve':>9} {'solve':>7} {'its 1st':>7} {'its':>5} "
        f"{'err/|u|':>8} {'err/du':>8} {'bc misfit':>9}"
    )
    PETSc.Sys.Print(header + "\n" + "-" * len(header))
    for label, (setup, times, iterations, solutions, bc_misfit) in results.items():
        errors = [norm(solutions[k] - reference[k]) for k in range(1, args.solves + 1)]
        error_u = max(e / norm(reference[k]) for k, e in enumerate(errors, start=1))
        error_du = max(e / c for e, c in zip(errors, changes, strict=True))
        PETSc.Sys.Print(
            f"{label:<24} {setup:>7.2f} {times[0]:>9.2f} {np.mean(times[1:]):>7.3f} {iterations[0]:>7d} "
            f"{np.mean(iterations[1:]):>5.1f} {error_u:>8.1e} {error_du:>8.1e} {bc_misfit:>9.1e}"
        )


if __name__ == "__main__":
    main()
