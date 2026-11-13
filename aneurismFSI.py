# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT
#
# Building from threeDfsi_simplified.py, see that file for provenance.

import os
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
from xfsi_solver.mesh_motion import (
    biharmonic_c0ip_mesh_motion,
    default_mesh_motion_solver_options,
    harmonic_mesh_motion,
)
from xfsi_solver.scripts.plot_qois import plot_run_qois
from xfsi_solver.tools.checkpoint import SnapshotWriter, check_start_options, load_start_state, start_time
from xfsi_solver.tools.convergence import check_converged
from xfsi_solver.tools.newton_log import NewtonLog, field_blocks
from xfsi_solver.tools.parameters import lame_lambda, theta_value
from xfsi_solver.tools.qoi import init_qoi_file
from xfsi_solver.tools.quadrature import cap_quadrature_degree, quadrature_description
from xfsi_solver.tools.rigid_body_modes import rigid_body_modes
from xfsi_solver.tools.submesh import SubmeshComposite, all_cells

from aneurysm_qoi import (
    ANEURYSM_QOI_HEADER,
    ANEURYSM_QOI_LABELS,
    DOME_NORMAL,
    DOME_POINT,
    aneurysm_qois,
    append_row,
)
from boundary_tags import CellTag, FacetTag, check_facet_tags, read_tag_info
from pulsatile_bcs import FourierPressure, WomersleyProfile, cosine_ramp, linear_ramp, read_fourier_coefficients
from vasp_log import NewtonPrinter, VaspLog, format_parameters

DEFAULT_SOLVER_OPTIONS = {
    # SNES options
    "snes_linesearch_type": "none",
    "snes_max_it": 20,
    "snes_atol": 1.0e-7,
    "snes_rtol": 1.0e-12,
    "snes_stol": 0.0,
    # Turn off errors, catch manually instead.
    "snes_error_if_not_converged": False,
    "ksp_error_if_not_converged": False,
    # Print to console.
    # "snes_monitor": None,
    "snes_converged_reason": None,
}
DEFAULT_DIRECT_SOLVER_OPTIONS = DEFAULT_SOLVER_OPTIONS | {
    # KSP options
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_cntl_1": 1e-4,
}
DEFAULT_V_OPTIONS = {
    # One GAMG V-cycle on v, with the near-nullspace and block size attached to is_v.
    "ksp_type": "preonly",
    "pc_type": "gamg",
    "pc_gamg_threshold": 0.01,
    "pc_gamg_reuse_interpolation": True,
    # GAMG smoothing with three steps of under-relaxed SOR per level. In parallel, PETSc's SOR is
    # Gauss-Seidel within each rank and Jacobi between ranks, which can diverge where the coupling
    # across a rank boundary is strong, such as in the thin, stiff beam: with omega = 1, GAMG
    # diverged for some partitions of the 3d mesh in threeDfsi_c0ip. There, on the fine mesh with
    # 64 ranks, three steps took a third fewer FGMRES iterations than PETSc's two, and omega = 0.4
    # fewer than 0.3, 0.5 and 0.6 (notes/fsi3d/implementation-log.md).
    "mg_levels_ksp_type": "richardson",
    "mg_levels_ksp_max_it": 3,
    "mg_levels_pc_type": "sor",
    "mg_levels_pc_sor_omega": 0.4,
    # "ksp_converged_reason": None,
}
DEFAULT_P_OPTIONS = {
    # One BoomerAMG V-cycle on \hat S.
    "ksp_type": "preonly",
    "pc_type": "hypre",
    "pc_hypre_type": "boomeramg",
    # hypre's recommendation for 3d problems; its default, 0.25, suits 2d.
    "pc_hypre_boomeramg_strong_threshold": 0.5,
    # "ksp_converged_reason": None,
}
# The K_c options of threeDfsi_c0ip, with a BoomerAMG strong threshold of 0.5.
DEFAULT_ITERATIVE_SOLVER_OPTIONS = (
    DEFAULT_SOLVER_OPTIONS
    | {
        "ksp_converged_reason": None,
        # "ksp_monitor": None,
        "ksp_type": "fgmres",
        # On the medium mesh, rtol 1e-4 kept the Newton iterations of 1e-5 with a fifth fewer FGMRES
        # iterations (notes/fsi3d/implementation-log.md).
        "ksp_rtol": 1e-4,
        "ksp_atol": 1e-8,
        "ksp_max_it": 200,
        #
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": "upper",
        # The pressure Schur complement S = -B A^{-1} G is dense and only applied as an operator, so it
        # is preconditioned by the sparse approximation \hat S = -B diag(A)^{-1} G. The pressure term
        # gives G = -B^T (up to quadrature, by the Piola identity), so \hat S = B diag(A)^{-1} B^T is a
        # divergence of a gradient: close to a pressure Laplacian, scaled by about dt / rho_f, since the
        # inertia term rho_f / dt dominates diag(A) at small time steps.
        "pc_fieldsplit_schur_precondition": "selfp",
    }
    | {f"fieldsplit_v_0_{k}": v for k, v in DEFAULT_V_OPTIONS.items()}
    | {f"fieldsplit_p_1_{k}": v for k, v in DEFAULT_P_OPTIONS.items()}
)
# The velocity block of MUMPS_ON_SOLID, split into the dofs on solid cells (with the interface) near the
# aneurysm sphere, s, the dofs on the other solid cells, r, and the fluid dofs, f.
DEFAULT_V_S_OPTIONS = {
    # MUMPS LU on v_s.
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}
# Block Jacobi on v_r, one block per rank, with ILU(0) on each block. Outside the sphere, the wall is
# clamped on both faces, by RIGID on the outer surface and NO_SLIP on the interface, so only the dofs
# inside the wall, at most a few cells from a clamped face, are free, and they couple to no dofs but
# those of v_s (p lives on the fluid only). Their block has no soft modes and needs no coarse grid, but
# one sweep of pointwise Jacobi, which leaves out the coupling of the three components of a node
# (nu_s = 0.45), was too weak: at a margin of 1 mm it took about 45% more FGMRES iterations than MUMPS on
# all of the solid. With ILU(0), or SOR, every solve took as many iterations as with MUMPS on all of the
# solid, in 10% (100k) and 13% (200k) less time per step, on 16 ranks of eX3's rome16q, in 10 steps from
# the t = 1 checkpoints (jobs/margin_test.sh). A separate MUMPS LU on v_r took as long as MUMPS on all of
# the solid.
DEFAULT_V_R_OPTIONS = {
    "ksp_type": "preonly",
    "pc_type": "bjacobi",
    "sub_pc_type": "ilu",
}
# Block Jacobi on v_f, one block per rank, with ILU(0) on each block. The fluid rows are dominated by
# the mass, rho_f / dt M, and couple only neighbouring dofs, so they need no coarse grid: on the medium
# and the fine mesh with dt = 0.004, block Jacobi took twice the FGMRES iterations of one GAMG V-cycle
# (DEFAULT_V_OPTIONS, with the block size attached to is_v_f), but 17% and 22% less time per step
# (notes/fsi3d/implementation-log.md). Where the viscous term, nu dt / h^2, or the convection, U dt / h,
# outgrows the mass, at larger dt or on finer meshes, use DEFAULT_V_OPTIONS here instead.
DEFAULT_V_F_OPTIONS = {
    "ksp_type": "preonly",
    "pc_type": "bjacobi",
    "sub_pc_type": "ilu",
}
# The Schur factor of DEFAULT_ITERATIVE_SOLVER_OPTIONS, with the velocity block split again,
# multiplicatively, into the solid dofs near the aneurysm sphere, solved exactly, and the other solid
# dofs and the fluid dofs, each by block Jacobi with ILU(0). The solid rows near the sphere are
# dominated by the stiffness of the free wall, where the SOR smoothing of GAMG, which is Jacobi between
# ranks, depends on the partition; an exact solve does not. The fluid rows are dominated by the mass.
# Needs requires_v_sub_IS=True in solve, which sets the inner ISes; mumps_sphere_margin there sets how
# far past the sphere the exact solve reaches. With ILU(0) on v_r, 0.5 mm did as well as the default of
# 1 mm on 100k and 200k, and 0 mm took 1 or 2 more FGMRES iterations in the first solve of each step,
# where the free wall meets the clamped one.
MUMPS_ON_SOLID = (
    DEFAULT_SOLVER_OPTIONS
    | {
        "ksp_converged_reason": None,
        "ksp_type": "fgmres",
        # As in DEFAULT_ITERATIVE_SOLVER_OPTIONS, here with a quarter fewer FGMRES iterations than 1e-5;
        # 1e-3 and looser took more Newton iterations.
        "ksp_rtol": 1e-4,
        "ksp_atol": 1e-8,
        "ksp_max_it": 200,
        #
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": "upper",
        # The selfp approximation of the Schur complement, as in DEFAULT_ITERATIVE_SOLVER_OPTIONS.
        "pc_fieldsplit_schur_precondition": "selfp",
        #
        # v split again, multiplicatively, into its solid dofs (with the interface) near the sphere, its
        # other solid dofs and its fluid dofs.
        "fieldsplit_v_0_ksp_type": "preonly",
        "fieldsplit_v_0_pc_type": "fieldsplit",
        "fieldsplit_v_0_pc_fieldsplit_type": "multiplicative",
    }
    | {f"fieldsplit_v_0_fieldsplit_s_{k}": v for k, v in DEFAULT_V_S_OPTIONS.items()}
    | {f"fieldsplit_v_0_fieldsplit_r_{k}": v for k, v in DEFAULT_V_R_OPTIONS.items()}
    | {f"fieldsplit_v_0_fieldsplit_f_{k}": v for k, v in DEFAULT_V_F_OPTIONS.items()}
    | {f"fieldsplit_p_1_{k}": v for k, v in DEFAULT_P_OPTIONS.items()}
)


def solve(
    mesh_path,
    T,
    dt_val,
    output_path,
    output_path_p,
    qoi_path,
    output_path_cell_tags=None,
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
    vtx_save_every=None,
    restart=False,
    initial_state_dir=None,
    snapshot_dir=None,
    snapshot_times=(),
    gamma_reassemble=0.1,
    max_quadrature_degree=8,
    mesh_motion_options=None,
    mesh_motion_max_quadrature_degree=8,
    requires_v_sub_IS=False,
    mumps_sphere_margin=1.0e-3,
    predict_displacements=True,
    newton_log_path=None,
    vasp_log=True,
    vasp_log_every=1,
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
    fieldsplit and one GAMG V-cycle on the velocity block; or ``MUMPS_ON_SOLID`` with
    ``requires_v_sub_IS=True``, the same with the velocity block split again into the dofs on solid cells
    within ``mumps_sphere_margin`` (in metres) of the FSI sphere of the mesh, by MUMPS LU, and
    the dofs on the other solid cells and the fluid dofs, each by block Jacobi with ILU(0). With the
    default margin of 1 mm, MUMPS gets 40% of the solid dofs of the 800k mesh. The mesh at ``mesh_path`` is
    the XDMF file from make_tagged_mesh.py, with the tags of boundary_tags.py and any number of outlets, from
    any VaSP mesh. The FSI sphere and the dome of the QoIs are read from the ``*_tags.json`` file that
    make_tagged_mesh.py writes next to it; without one, they are those of the ICA aneurysm. With ``vtx_save_every``, the
    cell tags are written once to ``output_path_cell_tags``, by default ``output_path`` with ``_cell_tags``
    added to its name, for splitting the VTX output into fluid and solid in ParaView. The other arguments are
    those of ``threeDfsi_simplified.solve``.

    As in threeDfsi_simplified, with ``predict_displacements=True``, the default, the displacements are
    predicted from the velocity of the previous step, u_s = u_s_old + dt * v_old and the same on the FSI
    interface for u_f, with its mesh motion, by an initial-guess hook before each Newton solve. With
    ``gamma_reassemble=None``, the Jacobian is reassembled in every Newton iteration instead of reused,
    and with ``newton_log_path``, every Newton iterate is recorded in that file by
    ``xfsi_solver.tools.newton_log.NewtonLog``.

    With ``vasp_log``, the default, the run log has the lines that VaSP's ``vasp-log-plotter`` parses (see
    vasp_log.py): a parameter dict at start-up, a line per Newton iterate, and every ``vasp_log_every`` steps
    the flow statistics, the probe values, the interface pressure and the step time, with the definitions of
    VaSP's turtleFSI problems (see docs/vasp-integration/measurement-caveats.md). The plotter plots the
    per-step lines against the steps that have them. The fluid probes ``probe_points`` (v and p) and the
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

    VaSP's aneurysm problem also has ``rho_f=1000``, ``nu_f=3.5e-6`` and a fixed theta = 0.501, which is
    ``absolute_theta_shift=0.001``. jobs/aneurismFSI.sh sets all of these with ``BCS=vasp``. The defaults are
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
    jobs/aneurismFSI.sh sets all of these with ``BCS=predeform``, from the same variables as ``BCS=vasp``.

    With ``snapshot_dir``, the state at the time steps closest to the times ``snapshot_times`` is also
    kept, each in a checkpoint directory ``snapshot_dir/t<t:.4f>`` of its own, by
    ``xfsi_solver.tools.checkpoint.SnapshotWriter``, from which a run starts with ``initial_state_dir``.
    A new run removes the snapshots of an earlier run in ``snapshot_dir``, and a restart keeps those up
    to the step it resumes from. ``solve`` returns the Newton statistics of the run, as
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
    theta_val = theta_value(dt_val, absolute_theta_shift, relative_theta_shift, 1.0)
    lambda_s_val = lame_lambda(mu_s, nu_s, lambda_s)

    if solver_options is None:
        solver_options = DEFAULT_ITERATIVE_SOLVER_OPTIONS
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
    # Every mesh has the tags of REQUIRED_FACET_TAGS, and any number of traction-free outlets
    outlet_tags = check_facet_tags(unique_facet_tags_global)

    # The FSI sphere that make_tagged_mesh.py tagged the mesh with, and the dome of the displacement QoIs
    tag_info = read_tag_info(mesh_path)
    if comm.rank == 0:
        print(
            f"Mesh {mesh_path}: outlets {outlet_tags}, FSI sphere centre {tag_info.fsi_center}, "
            f"radius {tag_info.fsi_radius}"
        )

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

    # Need facet tags on the solid mesh, for its Dirichlet condition
    solid_facet_tags = dolfinx.mesh.transfer_meshtags_to_submesh(
        facet_tags, solid_mesh, solid_vertex_map, solid_cell_map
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
    new_measure_solid = ufl.Measure("ds", domain=mesh, subdomain_data=[(new_tag_solid, solid_entities.flatten())])
    ds_fsi_fluid = new_measure_fluid(new_tag_fluid)
    ds_fsi_solid = new_measure_solid(new_tag_solid)

    gdim = mesh.geometry.dim

    rho_f = dolfinx.fem.Constant(mesh, rho_f)
    nu_f = dolfinx.fem.Constant(mesh, nu_f)

    rho_s = dolfinx.fem.Constant(mesh, rho_s)
    mu_s = dolfinx.fem.Constant(mesh, mu_s)
    lambda_s = dolfinx.fem.Constant(mesh, lambda_s_val)
    p_in = dolfinx.fem.Constant(mesh, 0.0)

    t0 = start_time(mesh, restart, checkpoint_dir, initial_state_dir)
    dt = dolfinx.fem.Constant(mesh, dt_val)

    theta = dolfinx.fem.Constant(mesh, theta_val)

    num_steps = round((T - t0) / dt_val)
    if vtx_save_every is not None and num_steps < vtx_save_every:
        warnings.warn(
            f"vtx_save_every ({vtx_save_every}) is larger than the total number of time "
            f"steps ({num_steps}); at most one VTX snapshot will be written to "
            f"{output_path!r} or {output_path_p!r}, which is not a usable time "
            f"series in ParaView.",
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
    # the checkpoints and the VTX output hold in place of u_s and u_f. The checkpoints hold no other
    # field of the mesh motion: every mesh motion solve computes those again from u_s, so the state
    # is (u, v, p) whichever mesh motion is used, as in the other 3d solvers.
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, elements["U"]), name="u")
    checkpoint_fields = (u, v, p)

    displacement = SubmeshComposite(u, [(u_s, solid_cell_map), (u_f, fluid_cell_map)])

    # Set up output, checkpointing, and qoi tracking.

    # (t, step) are the time and number of completed steps of the current state
    if output_path_cell_tags is None:
        output_path_cell_tags = str(Path(output_path).with_name(f"{Path(output_path).stem}_cell_tags.bp"))
    t, step, checkpointer, (output_path, output_path_p, output_path_cell_tags) = load_start_state(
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
        submeshes=[(fluid_mesh, fluid_cell_map)],
        output_paths=[output_path, output_path_p, output_path_cell_tags],
        write_vtx=vtx_save_every is not None,
    )
    displacement.scatter()  # u_s, u_f <- u, which is 0 on a new run from rest
    snapshots = SnapshotWriter(
        snapshot_dir,
        mesh,
        [(fluid_mesh, fluid_cell_map)],
        snapshot_times,
        t0=t0,
        dt=dt_val,
        num_steps=num_steps,
        step=step,
        restart=restart,
    )

    # The mesh does not move (the displacement is the field u), so it is written once and not in every
    # snapshot, where it took about two thirds of the space. BP4, which the ParaView in use reads.
    writers = []
    if vtx_save_every is not None:
        writers = [
            dolfinx.io.VTXWriter(comm, path, functions, engine="BP4", mesh_policy=dolfinx.io.VTXMeshPolicy.reuse)
            for path, functions in [(output_path, [u, v]), (output_path_p, [p])]
        ]

        # The cell tags as a DG0 function, written once at the start time in a file of their own, which
        # ParaView shows at every time. Its cells are those of the (u, v) file, ghosts included and in the
        # same order, since both come from the same mesh, so Append Attributes joins them for a Threshold.
        tag = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)), name="cell_tags")
        tag.x.array[tag.function_space.dofmap.list[cell_tags.indices, 0]] = cell_tags.values
        tag.x.scatter_forward()
        with dolfinx.io.VTXWriter(comm, output_path_cell_tags, [tag], engine="BP4") as tag_writer:
            tag_writer.write(t)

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
    )

    def write_output(t, step):
        """Write the QoI row, and every vtx_save_every steps the VTX snapshot, of the state at time t."""
        if vtx_save_every is not None and step % vtx_save_every == 0:
            displacement.gather()  # u is written with v
            for writer in writers:
                writer.write(t)

        append_row(qoi_path, comm, t, measure_qois())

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
            Q_mean * read_fourier_coefficients(flow_coefficients_path), T_cycle, womersley_nu, inlet_centroid,
            inlet_radius, n_bar,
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

    # DESCRIBE FSI PROBLEM
    # FLUID: Parabolic inflow at the inlet, no-slip on the rigid walls, traction free at the outlets
    # SOLID: Homogeneous Dirichlet on the end rings and the outer surface outside the aneurysm sphere,
    #        pressure load on the FSI interface, traction free on the rest of the outer surface

    from xfsi_solver.fsi.materials import Fluid, Solid

    # create residual form with u condensed out.

    def A_T_mesh_transport(v, v_old, u_f, u_f_old):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_f)
        J = ufl.det(F)

        residual = -rho_f * J * ufl.inner(ufl.grad(v) * ufl.inv(F) * ((u_f - u_f_old) / dt), dv) * dx_fluid

        return residual

    def A_T_mass(v, v_old, u_f, u_f_old):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_f)
        J = ufl.det(F)
        F_old = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_f_old)
        J_old = ufl.det(F_old)
        J_mid = 0.5 * (J + J_old)

        residual = rho_f * J_mid * ufl.inner((v - v_old) / dt, dv) * dx_fluid

        residual += rho_s * ufl.inner((v - v_old) / dt, dv) * dx_solid

        return residual

    def A_T(v, v_old, u_f, u_f_old):
        return A_T_mass(v, v_old, u_f, u_f_old) + A_T_mesh_transport(v, v_old, u_f, u_f_old)

    def A_I(v, u_f):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_f)
        J = ufl.det(F)

        residual = ufl.div(J * ufl.inv(F) * v) * dp * dx_fluid

        return residual

    def A_E_fluid_viscous(v, u_f):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_f)
        J = ufl.det(F)

        residual = ufl.inner(J * Fluid.NS_velocity(u_f, v, nu_f, rho_f) * ufl.inv(F).T, ufl.grad(dv)) * dx_fluid

        return residual

    def A_E_fluid_transport(v, u_f):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_f)
        J = ufl.det(F)

        residual = rho_f * J * ufl.inner(ufl.grad(v) * ufl.inv(F) * v, dv) * dx_fluid

        return residual

    def A_E_fluid(v, u_f):

        return A_E_fluid_viscous(v, u_f) + A_E_fluid_transport(v, u_f)

    def A_E_solid(u_s):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_s)
        J = ufl.det(F)

        residual = ufl.inner(J * Solid.STVK(u_s, lambda_s, mu_s) * ufl.inv(F).T, ufl.grad(dv)) * dx_solid

        return residual

    def A_P(p, u_f):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_f)
        J = ufl.det(F)

        residual = J * ufl.inner(Fluid.NS_pressure(p) * ufl.inv(F).T, ufl.grad(dv)) * dx_fluid

        return residual

    residual = A_T(v, v_old, u_f, u_f_old)
    residual += A_I(v, u_f)
    residual += A_P(p, u_f)
    residual += theta * A_E_fluid(v, u_f)
    residual += (1.0 - theta) * A_E_fluid(v_old, u_f_old)

    u_s_condensed = u_s_old + dt * ((1.0 - theta) * v_old + theta * v)
    residual += theta * A_E_solid(u_s_condensed)
    residual += (1.0 - theta) * A_E_solid(u_s_old)

    # Pressure load driving solid
    residual += p_in * ufl.inner(ufl.FacetNormal(mesh), dv) * ds_fsi_solid

    residual_blocks = ufl.extract_blocks(residual)
    # Cap the quadrature degree before taking derivatives, so that the Jacobian blocks keep it.
    residual_blocks = [cap_quadrature_degree(form, max_quadrature_degree) for form in residual_blocks]

    jacobian = dolfinx.fem.forms.derivative_block(residual_blocks, (v, p))

    # The fieldsplit preconditioner takes the (v, v) and (p, p) blocks of the Jacobian, which a nest
    # matrix holds as separate matrices. MUMPS also works on nest matrices.
    use_fieldsplit = solver_options.get("pc_type") == "fieldsplit"
    problem = dolfinx.fem.petsc.NonlinearProblem(
        residual_blocks,
        (v, p),
        J=jacobian,
        bcs=bcs,
        petsc_options_prefix="solver_",
        entity_maps=entity_maps,
        kind="nest" if use_fieldsplit else None,
        petsc_options=solver_options
        if snes_converged_reason_on
        else {key: value for key, value in solver_options.items() if key != "snes_converged_reason"},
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

        # The solid dofs (with the interface) within mumps_sphere_margin of the aneurysm sphere, the other
        # solid dofs and the fluid dofs of v, in the numbering of the v block, which the outer fieldsplit
        # takes from the nest as is: V's own global numbering, not the nest's. The nodes are split by
        # their own distance to the sphere center; any split gives a valid preconditioner.
        bs = V.dofmap.index_map_bs
        num_owned_nodes = V.dofmap.index_map.size_local
        solid_nodes = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim, cell_tags.find(CellTag.SOLID))
        solid_nodes = solid_nodes[solid_nodes < num_owned_nodes]
        node_distance = np.linalg.norm(
            V.tabulate_dof_coordinates()[:num_owned_nodes] - np.asarray(tag_info.fsi_center), axis=1
        )
        near_sphere = node_distance <= tag_info.fsi_radius + mumps_sphere_margin
        solid_split = np.full(num_owned_nodes, "f")
        solid_split[solid_nodes] = np.where(near_sphere[solid_nodes], "s", "r")
        split_of_dof = np.repeat(solid_split, bs)
        offset = bs * V.dofmap.index_map.local_range[0]
        is_v_s, is_v_r, is_v_f = (
            PETSc.IS().createGeneral((offset + np.flatnonzero(split_of_dof == name)).astype(PETSc.IntType), comm=comm)
            for name in ("s", "r", "f")
        )
        if requires_v_sub_IS:
            PETSc.Sys.Print(
                f"Velocity split: {is_v_s.getSize()} solid dofs within {mumps_sphere_margin * 1e3:g} mm of the "
                f"sphere (MUMPS), {is_v_r.getSize()} other solid dofs, {is_v_f.getSize()} fluid dofs"
            )
        # With GAMG on v_f (DEFAULT_V_OPTIONS), GAMG aggregates per node, with the translations as
        # near-nullspace.
        is_v_f.setBlockSize(bs)

    # The linear solve for the end-of-run summary, built here so that options without the keys it
    # reads fail before the time loop, not after it
    options = solver_options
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
                return pc_type

            if options[f_prefix + "pc_type"] == "gamg":
                f_description = (
                    f"one V-cycle of GAMG\n      (translations as near-nullspace), {smoothing_description(f_prefix)}"
                )
            else:
                f_description = local_pc_description(f_prefix)
            v_pc_description = (
                f"a {options['fieldsplit_v_0_pc_fieldsplit_type']} fieldsplit of A into the velocity dofs on\n"
                f"      solid cells (with the interface) within {mumps_sphere_margin * 1e3:g} mm of the aneurysm "
                f"sphere, by {local_pc_description(s_prefix)},\n"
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
            f"{options['ksp_type'].upper()} (rtol {options['ksp_rtol']:g}, atol {options['ksp_atol']:g}) on the nest "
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
        fem_jacobian(snes, x, J, P, *jac_args, **jac_kargs)
        jacobian_state["assembled"] = True
        jacobian_state["num_assemblies"] += 1

        if use_fieldsplit and requires_v_sub_IS and not jacobian_state["inner_split_set"]:
            # The sub-KSPs of the outer split exist only after its PCSetUp, which needs the assembled J.
            # PCSetUp, not KSPSetUp, which here leaves FGMRES with nest work vectors that are not set up.
            ksp = snes.getKSP()
            ksp.setOperators(J, P)
            ksp.getPC().setUp()
            ksp_v, _ = ksp.getPC().getFieldSplitSubKSP()
            ksp_v.getPC().setFieldSplitIS(("s", is_v_s), ("r", is_v_r), ("f", is_v_f))
            jacobian_state["inner_split_set"] = True

    solver.setJacobian(wrapped_jacobian, J_mat, P_mat)

    # The solid displacement is updated node by node by the kinematic relation. U_s and V have the same
    # element, so the dofs of a solid cell are in the same order in both, and the dofmaps of the solid
    # cells give the dof of v at each local dof of u_s.
    if elements["U"] != elements["V"]:
        raise ValueError(
            f"The nodal update needs the same element for U and V, not {elements['U']} and {elements['V']}"
        )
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
    fluid_facet_tags = dolfinx.mesh.transfer_meshtags_to_submesh(
        facet_tags, fluid_mesh, fluid_vertex_map, fluid_cell_map
    )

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

    # DEBUG (temporary, not for the repository): with DEBUG_DP_TIMES, write the pressure part of every
    # Newton update at those times to DEBUG_DP_DIR/dp.bp and print where it is large, how much of it G sees,
    # and the null pivots MUMPS found in the factorizations of the fieldsplit blocks.
    debug_dp = None
    if os.environ.get("DEBUG_DP_TIMES"):
        debug_times = [float(s) for s in os.environ["DEBUG_DP_TIMES"].split()]
        dp_fun = dolfinx.fem.Function(P, name="dp")
        dp_writer = dolfinx.io.VTXWriter(comm, os.environ["DEBUG_DP_DIR"] + "/dp.bp", [dp_fun], engine="BP4")
        num_p_owned = P.dofmap.index_map.size_local
        coords_p = P.tabulate_dof_coordinates()[:num_p_owned]
        debug_counter = [0]
        rng = np.random.default_rng(comm.rank)

        def null_pivots(ksp_sub):
            try:
                pc_sub = ksp_sub.getPC()
                if pc_sub.getType() != "lu":
                    return None
                return pc_sub.getFactorMatrix().getMumpsInfog(28)
            except Exception as error:  # noqa: BLE001
                return f"? ({error})"

        def debug_dp(ksp, x):
            if not any(abs(t - s) < 0.5 * dt_val for s in debug_times):
                return
            x_p_vec = x.getNestSubVecs()[1]
            x_p = x_p_vec.getArray(readonly=True)[:num_p_owned]
            dp_fun.x.array[:num_p_owned] = x_p
            dp_fun.x.scatter_forward()
            dp_writer.write(float(debug_counter[0]))
            k = debug_counter[0]
            debug_counter[0] += 1
            a = np.abs(x_p)
            norm2 = comm.allreduce(float(np.sum(x_p**2)))
            amax = comm.allreduce(float(a.max()) if a.size else 0.0, op=MPI.MAX)
            big = a > 0.1 * amax
            n_big = comm.allreduce(int(big.sum()))
            share_big = comm.allreduce(float(np.sum(x_p[big] ** 2))) / max(norm2, 1e-300)
            n_total = comm.allreduce(num_p_owned)
            # How much the momentum equations see of dp: ||G dp|| / ||dp||, against a random pressure vector
            G = ksp.getOperators()[0].getNestSubMatrix(0, 1)
            y = G.createVecLeft()
            G.mult(x_p_vec, y)
            ratio_dp = y.norm() / max(x_p_vec.norm(), 1e-300)
            r = x_p_vec.duplicate()
            r.setArray(rng.standard_normal(r.getLocalSize()))
            G.mult(r, y)
            ratio_rand = y.norm() / r.norm()
            r.set(1.0)
            G.mult(r, y)
            ratio_const = y.norm() / r.norm()
            ksp_v, ksp_p = ksp.getPC().getFieldSplitSubKSP()
            piv_v, piv_p = null_pivots(ksp_v), null_pivots(ksp_p)
            order = np.argsort(a)[-5:]
            top = comm.gather([(float(x_p[i]), *map(float, coords_p[i])) for i in order], root=0)
            if comm.rank == 0:
                top = sorted((e for part in top for e in part), key=lambda e: -abs(e[0]))[:8]
                print(
                    f"DEBUG dp t = {t:.4f} update {k}: ||dp|| = {norm2**0.5:.3e}, max |dp| = {amax:.3e}, "
                    f"{n_big} of {n_total} dofs above 0.1 max hold {100 * share_big:.1f}% of ||dp||^2; "
                    f"||G dp||/||dp|| = {ratio_dp:.3e} (random {ratio_rand:.3e}, constant {ratio_const:.3e}); "
                    f"MUMPS null pivots: v {piv_v}, p {piv_p}",
                    flush=True,
                )
                for value, cx, cy, cz in top:
                    print(f"DEBUG dp   {value:+.3e} at ({cx:.5e}, {cy:.5e}, {cz:.5e})", flush=True)

    # DEBUG (temporary, not for the repository): with DEBUG_FD and DEBUG_DP_TIMES, compare the Jacobian with
    # finite differences of the residual along the Newton step d = -Y of the first DEBUG_FD_UPDATES updates:
    # ||F(x + eps d) - F(x) - eps J d|| / ||eps J d|| for several eps, (a) with the displacements following v as
    # in the solve (u_s, the interface values of u_f and the mesh motion), and (b) with u_f frozen at x, for
    # which the residual depends on (v, p) only through the forms that J differentiates.
    debug_fd = None
    if os.environ.get("DEBUG_FD") and os.environ.get("DEBUG_DP_TIMES"):
        fd_times = [float(s) for s in os.environ["DEBUG_DP_TIMES"].split()]
        fd_max_updates = int(os.environ.get("DEBUG_FD_UPDATES", "6"))
        fd_eps = [float(s) for s in os.environ.get("DEBUG_FD_EPS", "1 0.1 0.01 0.001").split()]
        fd_counter = [0]
        F_vec_snes, (fd_residual, fd_args, fd_kargs) = solver.getFunction()
        # Per term: the derivative with respect to u_f, in the direction w that u_f takes along d through the
        # mesh motion (w = u_f(x + d) - u_f(x), exact since the mesh motion is linear in its boundary values)
        fd_w = dolfinx.fem.Function(U_f, name="w")
        fd_term_forms = {}

        def fd_terms():
            if not fd_term_forms:
                terms = {
                    "mass (J_mid)": (0, A_T_mass(v, v_old, u_f, u_f_old)),
                    "mesh transport": (0, A_T_mesh_transport(v, v_old, u_f, u_f_old)),
                    "pressure": (0, A_P(p, u_f)),
                    "viscous": (0, theta * A_E_fluid_viscous(v, u_f)),
                    "convection": (0, theta * A_E_fluid_transport(v, u_f)),
                    "continuity": (1, A_I(v, u_f)),
                }
                for name, (block, term) in terms.items():
                    term = cap_quadrature_degree(term, max_quadrature_degree)
                    derivative = cap_quadrature_degree(ufl.derivative(term, u_f, fd_w), max_quadrature_degree)
                    fd_term_forms[name] = (block, dolfinx.fem.form(derivative, entity_maps=entity_maps))
            return fd_term_forms

        def fd_assemble(form, block):
            vec = dolfinx.fem.petsc.assemble_vector(form)
            vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            if block == 0:
                dolfinx.fem.petsc.set_bc(vec, bcs, alpha=0.0)
            return vec

        def fd_set_state(state, move_mesh):
            """Set v and p to the nest vector state, and the displacements to follow v if move_mesh."""
            s_v, s_p = state.getNestSubVecs()
            v.x.array[:num_v] = s_v.getArray(readonly=True)[:num_v]
            v.x.scatter_forward()
            num_p_own = P.dofmap.index_map.size_local
            p.x.array[:num_p_own] = s_p.getArray(readonly=True)[:num_p_own]
            p.x.scatter_forward()
            if move_mesh:
                update_displacements()

        def fd_residual_at(state, move_mesh):
            fd_set_state(state, move_mesh)
            out = F_vec_snes.duplicate()
            fd_residual(solver, state, out, *fd_args, **fd_kargs)
            return out

        def debug_fd(ksp, x):
            if not any(abs(t - s) < 0.5 * dt_val for s in fd_times) or fd_counter[0] >= fd_max_updates:
                return
            k = fd_counter[0]
            fd_counter[0] += 1
            x0 = solver.getSolution().copy()
            u_f_saved = u_f.x.array.copy()
            u_f_bc_saved = u_f_bc_func.x.array.copy()
            u_s_saved = u_s.x.array.copy()
            d = x.copy()
            d.scale(-1.0)
            J_mat = ksp.getOperators()[0]
            Jd = F_vec_snes.duplicate()  # nest, like the residual (createVecLeft of the nest J is not)
            J_mat.mult(d, Jd)
            jd_v, jd_p = (w.norm() for w in Jd.getNestSubVecs())
            lines = [
                f"DEBUG fd t = {t:.4f} update {k}: ||d|| = {d.norm():.3e} (v {d.getNestSubVecs()[0].norm():.3e}, "
                f"p {d.getNestSubVecs()[1].norm():.3e}), ||J d|| = {Jd.norm():.3e} (v {jd_v:.3e}, p {jd_p:.3e})"
            ]
            for move_mesh in (True, False):
                u_f.x.array[:] = u_f_saved
                u_f_bc_func.x.array[:] = u_f_bc_saved
                u_s.x.array[:] = u_s_saved
                F0 = fd_residual_at(x0, move_mesh)
                for eps in fd_eps:
                    xe = x0.copy()
                    xe.axpy(eps, d)
                    if not move_mesh:  # u_f frozen at x0
                        u_f.x.array[:] = u_f_saved
                    Fe = fd_residual_at(xe, move_mesh)
                    if not move_mesh:
                        u_f.x.array[:] = u_f_saved
                    err = Fe.copy()
                    err.axpy(-1.0, F0)
                    err.axpy(-eps, Jd)
                    e_v, e_p = (w.norm() for w in err.getNestSubVecs())
                    lines.append(
                        f"DEBUG fd   {'moving u_f' if move_mesh else 'frozen u_f'} eps {eps:g}: "
                        f"||F(x+eps d) - F(x) - eps J d|| / ||eps J d|| = {err.norm() / (eps * Jd.norm()):.3e} "
                        f"(v {e_v / (eps * Jd.norm()):.3e}, p {e_p / (eps * Jd.norm()):.3e}), "
                        f"||F(x+eps d)|| = {Fe.norm():.3e}, ||F(x)|| = {F0.norm():.3e}"
                    )
            if os.environ.get("DEBUG_FD_TERMS"):
                eps_m = 1e-3
                xe = x0.copy()
                xe.axpy(eps_m, d)
                # m = [F(x + eps d, u_f moving) - F(x + eps d, u_f frozen)] / eps: the part of the change of F
                # that comes through u_f, which J leaves out
                u_f.x.array[:] = u_f_saved
                u_f_bc_func.x.array[:] = u_f_bc_saved
                Fm = fd_residual_at(xe, True)
                u_f.x.array[:] = u_f_saved
                Ff = fd_residual_at(xe, False)
                m = Fm.copy()
                m.axpy(-1.0, Ff)
                m.scale(1.0 / eps_m)
                m_v, m_p = m.getNestSubVecs()
                # w along the full step d
                xd = x0.copy()
                xd.axpy(1.0, d)
                fd_set_state(xd, True)
                fd_w.x.array[:] = u_f.x.array - u_f_saved
                # back to x0 with its u_f for the derivatives
                fd_set_state(x0, False)
                u_f.x.array[:] = u_f_saved
                u_f_bc_func.x.array[:] = u_f_bc_saved
                u_s.x.array[:] = u_s_saved
                jdn = Jd.norm()
                sum_v = None
                parts = []
                for name, (block, form) in fd_terms().items():
                    vec = fd_assemble(form, block)
                    parts.append(f"{name} {vec.norm() / jdn:.3e}")
                    if block == 0:
                        if sum_v is None:
                            sum_v = vec.copy()
                        else:
                            sum_v.axpy(1.0, vec)
                    else:
                        cont = vec
                diff_v = sum_v.copy()
                diff_v.axpy(-1.0, m_v)
                diff_p = cont.copy()
                diff_p.axpy(-1.0, m_p)
                lines.append(
                    f"DEBUG fd   d/du_f along w (||w|| = {fd_w.x.petsc_vec.norm():.3e}), relative to ||J d||: "
                    + ", ".join(parts)
                )
                lines.append(
                    f"DEBUG fd   sum of momentum terms {sum_v.norm() / jdn:.3e}; finite difference through u_f: "
                    f"v {m_v.norm() / jdn:.3e}, p {m_p.norm() / jdn:.3e}; "
                    f"||sum - fd|| v {diff_v.norm() / jdn:.3e}, p {diff_p.norm() / jdn:.3e}"
                )
            # Back to the iterate x0 with its displacements, as the solve left them
            fd_set_state(x0, False)
            u_f.x.array[:] = u_f_saved
            u_f_bc_func.x.array[:] = u_f_bc_saved
            u_s.x.array[:] = u_s_saved
            if comm.rank == 0:
                print("\n".join(lines), flush=True)

    # DEBUG (temporary, not for the repository): with DEBUG_RES_TIMES, at every Newton iteration of those
    # time steps, describe where the momentum residual F_v(x_k) (the right-hand side b of the linear solve)
    # is: its share in solid, interface and fluid nodes, how concentrated it is, the largest nodes with
    # their position, and write |F_v| per node to DEBUG_RES_DIR/res.bp.
    debug_res = None
    if os.environ.get("DEBUG_RES_TIMES"):
        res_times = [float(s) for s in os.environ["DEBUG_RES_TIMES"].split()]
        res_bs = V.dofmap.index_map_bs
        res_num_nodes = V.dofmap.index_map.size_local
        res_coords = V.tabulate_dof_coordinates()[:res_num_nodes]
        res_solid = np.zeros(res_num_nodes, dtype=bool)
        res_fluid = np.zeros(res_num_nodes, dtype=bool)
        for flag, tag in ((res_solid, CellTag.SOLID), (res_fluid, CellTag.FLUID)):
            nodes = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim, cell_tags.find(tag))
            flag[nodes[nodes < res_num_nodes]] = True
        res_region = np.where(res_solid & res_fluid, "interface", np.where(res_solid, "solid", "fluid"))
        res_dist = np.linalg.norm(res_coords - np.asarray(tag_info.fsi_center), axis=1)
        res_fun = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("P", 2)), name="res_v")
        res_writer = dolfinx.io.VTXWriter(comm, os.environ["DEBUG_RES_DIR"] + "/res.bp", [res_fun], engine="BP4")
        res_counter = [0]

        def debug_res(b):
            if not any(abs(t - s) < 0.5 * dt_val for s in res_times):
                return
            k = res_counter[0]
            res_counter[0] += 1
            b_v, b_p = b.getNestSubVecs()
            r = b_v.getArray(readonly=True)[: res_num_nodes * res_bs].reshape(-1, res_bs)
            mag = np.linalg.norm(r, axis=1)
            res_fun.x.array[:res_num_nodes] = mag
            res_fun.x.scatter_forward()
            res_writer.write(float(k))
            total = comm.allreduce(float(np.sum(mag**2)))
            shares = {
                name: comm.allreduce(float(np.sum(mag[res_region == name] ** 2))) / max(total, 1e-300)
                for name in ("fluid", "interface", "solid")
            }
            counts = {name: comm.allreduce(int(np.sum(res_region == name))) for name in shares}
            amax = comm.allreduce(float(mag.max()) if mag.size else 0.0, op=MPI.MAX)
            n_total = comm.allreduce(res_num_nodes)
            top_shares = []
            for fraction in (1e-4, 1e-3, 1e-2):
                # share of ||F_v||^2 in the largest fraction of the nodes, by a global threshold on |F_v|
                lo, hi = 0.0, amax
                target = max(1, int(fraction * n_total))
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if comm.allreduce(int(np.sum(mag > mid))) > target:
                        lo = mid
                    else:
                        hi = mid
                top_shares.append(comm.allreduce(float(np.sum(mag[mag > hi] ** 2))) / max(total, 1e-300))
            norm_p = b_p.norm()  # collective, so on every rank
            order = np.argsort(mag)[-6:]
            top = comm.gather(
                [(float(mag[i]), res_region[i], float(res_dist[i]), *map(float, res_coords[i])) for i in order], root=0
            )
            if comm.rank == 0:
                top = sorted((e for part in top for e in part), key=lambda e: -e[0])[:10]
                print(
                    f"DEBUG res t = {t:.4f} it {k}: ||F_v|| = {total**0.5:.3e}, ||F_p|| = {norm_p:.3e}, max |F_v| = "
                    f"{amax:.3e}; share of ||F_v||^2: "
                    + ", ".join(f"{name} {100 * shares[name]:.1f}% ({counts[name]} nodes)" for name in shares)
                    + "; in the largest 0.01%/0.1%/1% of nodes: "
                    + "/".join(f"{100 * s:.1f}%" for s in top_shares),
                    flush=True,
                )
                for value, region, dist, cx, cy, cz in top:
                    print(
                        f"DEBUG res   {value:.3e} {region:9s} {dist * 1e3:6.2f} mm from the FSI centre, at "
                        f"({cx * 1e3:.3f}, {cy * 1e3:.3f}, {cz * 1e3:.3f}) mm",
                        flush=True,
                    )

    def post_velocity_solve_update(ksp: PETSc.KSP, b: PETSc.Vec, x: PETSc.Vec) -> None:
        """Update the displacements to the next Newton iterate. Called at the end of the linear solve,
        where x is the Newton update Y of (v, p) and v still holds the current iterate, before SNES
        sets the next iterate to v - Y and evaluates the residual there."""
        if debug_res is not None:
            debug_res(b)
        if debug_fd is not None:
            debug_fd(ksp, x)
        # The owned v rows come first in x, or are its first block if x is a nest vector.
        x_v = x.getNestSubVecs()[0] if x.getType() == PETSc.Vec.Type.NEST else x
        v.x.array[:num_v] -= x_v.getArray(readonly=True)[:num_v]
        if debug_dp is not None:
            debug_dp(ksp, x)
        v.x.scatter_forward()
        update_displacements()

    # A KSP has one post-solve hook, so KSPConvCheck, which sets its own, cannot be attached to this KSP.
    # A failed linear solve of (v, p) makes the SNES stop with DIVERGED_LINEAR_SOLVE, which
    # check_converged reports.
    # DEBUG (temporary, not for the repository): with DEBUG_EXACT_J ("all" or "two"), the KSP operator is the
    # exact Jacobian of the residual as the solve evaluates it, with the displacements following v:
    #   J_full d = J d + C M R d_v,
    # R d_v = theta dt d_v at the FSI dofs of u_f (0 on the rest of the fluid boundary), M the mesh motion
    # (linear, factorized once), C = dF/du_f of the fluid terms ("all": every term with u_f; "two": mesh
    # transport and pressure). C is assembled whenever J is; the preconditioner is still built from J.
    exact_mode = os.environ.get("DEBUG_EXACT_J")
    exact_stats = {"assemblies": 0, "mults": 0, "time": 0.0}
    if exact_mode:
        du_f = ufl.TrialFunction(U_f)
        momentum_terms = {
            "mesh transport": A_T_mesh_transport(v, v_old, u_f, u_f_old),
            "pressure": A_P(p, u_f),
            "mass (J_mid)": A_T_mass(v, v_old, u_f, u_f_old),
            "viscous": theta * A_E_fluid_viscous(v, u_f),
            "convection": theta * A_E_fluid_transport(v, u_f),
        }
        keep = ["mesh transport", "pressure"] if exact_mode == "two" else list(momentum_terms)
        term_v = sum(momentum_terms[name] for name in keep)

        def exact_form(term):
            term = cap_quadrature_degree(term, max_quadrature_degree)
            return dolfinx.fem.form(
                cap_quadrature_degree(ufl.derivative(term, u_f, du_f), max_quadrature_degree), entity_maps=entity_maps
            )

        C_v_form = exact_form(term_v)
        C_v = dolfinx.fem.petsc.create_matrix(C_v_form)
        C_p_form = exact_form(A_I(v, u_f)) if exact_mode == "all" else None
        C_p = dolfinx.fem.petsc.create_matrix(C_p_form) if C_p_form is not None else None
        exact_w = dolfinx.fem.Function(U_f, name="exact_w")
        exact_dv = dolfinx.fem.Function(V, name="exact_dv")

        def assemble_exact_coupling():
            start = timer()
            C_v.zeroEntries()
            dolfinx.fem.petsc.assemble_matrix(C_v, C_v_form, bcs=bcs)
            C_v.assemble()
            if C_p is not None:
                C_p.zeroEntries()
                dolfinx.fem.petsc.assemble_matrix(C_p, C_p_form)
                C_p.assemble()
            exact_stats["assemblies"] += 1
            exact_stats["time"] += timer() - start

        F_template = solver.getFunction()[0]

        class ExactJacobian:
            def createVecs(self, mat):
                return F_template.duplicate(), F_template.duplicate()

            def mult(self, mat, x, y):
                start = timer()
                J_mat.mult(x, y)
                x_v = x.getNestSubVecs()[0]
                exact_dv.x.array[:num_v] = x_v.getArray(readonly=True)[:num_v]
                exact_dv.x.scatter_forward()
                u_f_keep = u_f.x.array.copy()
                u_f_bc_keep = u_f_bc_func.x.array.copy()
                u_f_bc_func.x.array[:] = 0.0
                u_f_bc_func.x.array[interface_u_f] = theta_val * dt_val * exact_dv.x.array[interface_v]
                mesh_motion.solve()
                exact_w.x.array[:] = u_f.x.array
                u_f.x.array[:] = u_f_keep
                u_f_bc_func.x.array[:] = u_f_bc_keep
                y_v, y_p = y.getNestSubVecs()
                C_v.multAdd(exact_w.x.petsc_vec, y_v, y_v)
                if C_p is not None:
                    C_p.multAdd(exact_w.x.petsc_vec, y_p, y_p)
                exact_stats["mults"] += 1
                exact_stats["time"] += timer() - start

        exact_shell = PETSc.Mat().createPython(J_mat.getSizes(), ExactJacobian(), comm=comm)
        exact_shell.setUp()
        P_use = P_mat if P_mat is not None else J_mat

        def exact_jacobian(snes, x, A, B):
            before = jacobian_state["num_assemblies"]
            wrapped_jacobian(snes, x, J_mat, P_use)
            if jacobian_state["num_assemblies"] != before:
                assemble_exact_coupling()
            exact_shell.assemble()

        solver.setJacobian(exact_jacobian, exact_shell, P_use)
        PETSc.Sys.Print(
            f"DEBUG exact Jacobian product ({exact_mode}: {', '.join(keep)}"
            f"{' + continuity' if C_p is not None else ''}), preconditioned from J"
        )

    solver.getKSP().setPostSolve(post_velocity_solve_update)

    if predict_displacements:
        # SNES calls this once per solve, before it evaluates the residual of the initial guess, when v is
        # still v_old, so the displacements become u_s_old + dt * v_old and the same on the interface.
        solver.setInitialGuess(lambda snes, x: update_displacements())

    # Open qoi file on fresh runs, discard entries after the restart time if a restarted run.
    init_qoi_file(qoi_path, comm, restart, t, dt_val, header=ANEURYSM_QOI_HEADER)
    if newton_log_path is not None:
        newton_log = NewtonLog(newton_log_path, field_blocks(problem, ["v", "p"]), comm, restart, t, dt_val)
        solver.setMonitor(newton_log)

    if vasp_log:
        # The parameter dict that vasp-log-plotter reads. Without pulsatile data, the whole run is one cycle
        mu_f_val = float(rho_f.value * nu_f.value)
        parameters = {
            "T": T, "dt": dt_val, "cardiac_cycle": T_cycle if pulsatile else T, "mesh_path": mesh_path,
            "rho_f": float(rho_f.value), "mu_f": mu_f_val, "nu_f": float(nu_f.value), "rho_s": float(rho_s.value),
            "mu_s": float(mu_s.value), "lambda_s": float(lambda_s.value), "U_in": U_in, "t_ramp_u": t_ramp_u,
            "p_in_max": p_in_max, "t_ramp_p": t_ramp_p, "t_start_p": t_start_p, "ramp_shape": ramp_shape,
            "theta": theta_val, "inlet_area": inlet_area,
            "fsi_region": [*tag_info.fsi_center, tag_info.fsi_radius], "outlet_tags": outlet_tags,
            "vtx_save_every": vtx_save_every, "checkpoint_every": checkpoint_every, "vasp_log_every": vasp_log_every,
            "num_ranks": comm.size, "inflow": inflow, "interface_pressure": interface_pressure,
        }
        if pulsatile:
            parameters.update({
                "T_cycle": T_cycle, "Q_mean": Q_mean, "P_mean": P_mean, "womersley_nu": womersley_nu,
                "flow_coefficients_path": flow_coefficients_path,
                "pressure_coefficients_path": pressure_coefficients_path,
            })
        elif interface_pressure == "fourier_mean":
            parameters.update(
                {"Q_mean": Q_mean, "P_mean": P_mean, "pressure_coefficients_path": pressure_coefficients_path}
            )
        if comm.rank == 0:
            print(format_parameters(parameters), flush=True)
        solver.setMonitor(NewtonPrinter(comm))
        inlet_flux_form = dolfinx.fem.form(ufl.dot(v, ufl.FacetNormal(mesh)) * ds(FacetTag.INLET))
        vasp_logger = VaspLog(
            v, p, u, u_s, inlet_flux_form, inlet_area, dt_val, float(nu_f.value),
            probe_points=tag_info.probe_points if probe_points is None else probe_points,
            solid_probe_points=tag_info.solid_probe_points if solid_probe_points is None else solid_probe_points,
        )
    vasp_log_time = 0.0

    if not restart:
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
        if interface_pressure in ("constant", "fourier_mean"):
            ramp_p = steady_ramp(t, t_ramp_p, t_start_p)
            p_in.value = p_in_max * ramp_p
        else:
            ramp_p = fourier_pressure.ramp(t)
            p_in.value = fourier_pressure(t)

        v_old.x.array[:] = v.x.array[:]
        u_s_old.x.array[:] = u_s.x.array[:]
        u_f_old.x.array[:] = u_f.x.array[:]

        PETSc.Sys.Print(f"\nt = {t:.{t_decimals}f}")

        if newton_log_path is not None:
            newton_log.start_step(t)
        num_assemblies_before = jacobian_state["num_assemblies"]
        problem.solve()
        step_newton_iterations = solver.getIterationNumber()
        step_linear_iterations = solver.getLinearSolveIterations()
        num_newton_iterations += step_newton_iterations
        num_linear_iterations += step_linear_iterations
        iterations_per_step.append(step_newton_iterations)
        assemblies_per_step.append(jacobian_state["num_assemblies"] - num_assemblies_before)
        linear_iterations_per_step.append(step_linear_iterations)
        check_converged(problem, f"t = {t:.4f}", writers=writers, ksp_check=None)
        if exact_mode:
            PETSc.Sys.Print(
                f"  DEBUG exact: {exact_stats['assemblies']} C assemblies, {exact_stats['mults']} operator products, "
                f"{exact_stats['time']:.2f} s so far"
            )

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
        if vasp_log and step % vasp_log_every == 0:
            vasp_log_start = timer()
            displacement.gather()  # u, for the minimum Jacobian
            vasp_logger.print_step(step, t, step_times[-1], float(p_in.value), ramp_p)
            vasp_log_time += timer() - vasp_log_start
        write_output(t, step)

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
            "  Solid stress: in terms of v, via u_s = u_s_old + dt * (theta * v + (1 - theta) * v_old)\n"
            "  Newton system: (v, p) only; u_s and the interface values of u_f set from v node by node,\n"
            "    and u_f by the mesh motion, after each linear solve\n"
            f"  Linear solve: {linear_solve_description}"
            f"  Mesh motion: {mesh_motion_description}\n"
            f"  Mesh motion quadrature degree: {quadrature_description(mesh_motion_max_quadrature_degree)}\n"
            f"  Initial guess: {initial_guess_description}\n"
            f"  Jacobian reuse: {reuse_description}\n"
            f"  Jacobian assemblies: {jacobian_state['num_assemblies']} in {num_newton_iterations} Newton iterations "
            f"over {step - first_step} time steps\n"
        )

    for writer in writers:
        writer.close()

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
    output_path_p = f"output/pv/{run_name}_p.bp"
    qoi_path = f"output/qoi/{run_name}.txt"
    newton_log_path = f"output/qoi/{run_name}_newton.txt"
    checkpoint_dir = f"output/checkpoints/{run_name}"
    # Only with --snapshot-times, since a new run clears the snapshots of an earlier one; a restart
    # needs the same times again to write the snapshots after its checkpoint
    snapshot_times = args.snapshot_times
    snapshot_dir = f"output/snapshots/{run_name}" if snapshot_times else None
    checkpoint_every = 250
    vtx_save_every = None
    gamma_reassemble = 0.1  # Default 0.1.
    max_quadrature_degree = 6  # Default 8.
    mesh_motion_max_quadrature_degree = 6  # Default 8.
    # solver_options = DEFAULT_ITERATIVE_SOLVER_OPTIONS
    # solver_options = MUMPS_ON_SOLID
    # requires_v_sub_IS = True
    solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    requires_v_sub_IS = False
    solve(
        mesh_path=mesh_path,
        T=T,
        dt_val=dt_val,
        output_path=output_path,
        output_path_p=output_path_p,
        qoi_path=qoi_path,
        newton_log_path=newton_log_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        snapshot_dir=snapshot_dir,
        snapshot_times=snapshot_times,
        vtx_save_every=vtx_save_every,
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
    main()
