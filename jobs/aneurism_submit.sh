#!/bin/bash
# Submit the large aneurysm run on eX3: the vasp08 surface at about 5M cells, at the generator's high flow (qg), with
# the three-term Mooney-Rivlin wall (~/fsi-library aneurysm/project-stages.md). This file is a case of
# jobs/pipeline.sh, and runs it on itself when run with bash:
#
#   bash jobs/aneurism_submit.sh                                  # print the sbatch commands only
#   SUBMIT=1 bash jobs/aneurism_submit.sh                         # submit every stage, chained
#   STAGES="fsi vis" SUBMIT=1 bash jobs/aneurism_submit.sh        # some stages (see jobs/pipeline.sh)
#
# Run it on an eX3 login node, in the checkout. jobs/pipeline.sh describes the stages, the variables below and where
# the files go. Sub-project 08's run matrix, which this file replaced, is at ba37221:jobs/vasp08_submit.sh. The
# numbers below are from the inbox of 2026-11-19 (~/fsi-library/inbox, or the pages once merged).
#
# The chain:
#   mesh       skipped: vasp08_800k (meshes/vasp08/vasp08_800k/) is the source. VaSP's generator breaks the 0.25 mm
#              wall at the coarsening that would give 5M cells (c = 0.5: solid cells down to q = 0.002, the wall down
#              to 0.015 mm on the sac; 2026-11-19-vasp-generator-beyond-800k.md).
#   predeform  one step on vasp08_800k, at VaSP's flow with the boosted pressure (PREDEFORM_FLOW=boosted, measured on
#              this mesh) and VaSP's dt = 0.01, with the Mooney-Rivlin wall: X_1 at 800k. 08's inflation of
#              vasp08_800k at VaSP's flow took 31 min on 64 defq ranks (with our StVK wall).
#   refine     X_1 optimized with gmsh and every fluid edge split: about 5.1M cells, as vasp08_800k_opt_rfluid_tagged
#              of the 5M smoke run is from vasp08_800k (2026-11-19-gmsh-optimize-vasp08-800k.md). Pre-deforming
#              before refining is forced: the refined mesh has no legacy mesh.h5, which the pre-deformation needs
#              (2026-11-23-refined-mesh-no-legacy-h5.md).
#   retag      the wall of X_1 refined made rigid only within one diameter of each opening, and elastic elsewhere
#              (retag_rigid_ends.py; 37 s on the workstation for vasp08_800k_opt_rfluid_tagged).
#   fsi        two cycles at dt = 1e-4, on X_1 refined and retagged.
#   post       skipped for now, for want of a legacy mesh.h5 of the refined mesh (set LEGACY_MESH once there is one).
#   vis        the VaSP log plots of the run.
#
# The settings:
#   - Flow: the generator's (FLOW=generator, the default): VaSP's pulsatile inflow and pressure, with the mean flow
#     0.31 m/s times the inlet area of vasp08_800k_info.json (3.575e-6 m^3/s).
#   - Time stepping: theta = 0.5 + dt, and dt = 1e-4, which gives the 5M mesh a peak cell CFL of about 1.0-1.2: the
#     peak cell CFL of the 800k at qg is 5-6 at dt = 1e-3, and refining every fluid edge halves the cell size
#     (2026-11-19-cost-model-5m-run.md). (VaSP's logged max CFL is another measure: 3.6 at dt = 1e-4 on 800k qg.)
#     Two cycles are 19,020 steps. Output every 1 ms (the 1 kHz sampling of VaSP's spectra), checkpoints every 25 ms.
#   - Solver: MUMPS_ON_SOLID with its default ILU(0) on the fluid velocity block.
#   - Mesh motion: CG to rtol 1e-3 with one GAMG V-cycle on the x component, applied to all three
#     (IdenticalInterleavedBlocksPC; the cg_gamg_block of mesh_motion_bench.py), not the default MUMPS LU. On the 5M mesh
#     (xeonmaxq, 112 ranks) it took 1.13 s per solve against 2.0-2.2 s for MUMPS, and 7 s of set-up against 212 s
#     (jobs/experiments/mesh_motion_5m.sh); on 800k at full load it changed neither the Newton nor the FGMRES
#     iterations, and the QoIs by at most 2.4e-5 relative (jobs/experiments/mesh_motion_newton_800k.sh;
#     ~/fsi-library inbox 2026-12-01-mesh-motion-cost-5m.md and 2026-12-01-gamg-mesh-motion-newton-800k.md).
#     The displacement prediction stays on (PREDICT_DISPLACEMENTS=True, the default): on 800k it saved 5.7% of the Newton
#     iterations for one extra mesh-motion solve per step, which the cheaper mesh motion makes worth it.
#   - Wall: the three-term Mooney-Rivlin solid, with the coefficients of VaSP's predeform.py, which are a placeholder
#     (the coefficients are an open question). The pressure boost of the inflation was measured with our StVK wall.
#
#   - Rigid region (RIGID_ENDS=1): a slab at each opening, from its plane one equivalent diameter into the vessel
#     along its normal (3.83, 2.64 and 1.58 mm on vasp08) and 1.5 diameters about its axis; the rest of the wall is
#     elastic. On vasp08_800k_opt_rfluid this makes MUMPS_ON_SOLID's MUMPS block 2.70M solid velocity dofs at the 1 mm
#     margin (608k with the FSI sphere). MUMPS on a block of that size (2.65M dofs) was benchmarked as feasible on one
#     defq node: 46 GB, 15 s per refactorization, 0.35 s per solve against 0.11 s, about 8-12 s more per step
#     (2026-11-19-mumps-elastic-solid-5m.md). The pre-deformation still inflates the wall split at the FSI sphere
#     (predeform_iterate.py finds the FSI wall by the sphere), so outside the sphere X_1 is the imaged wall.
#
# Cost (estimates, nothing measured past t = 0.003 at 5M): 30-35 s per step on one defq node with 64 ranks with
# today's MUMPS block, 40-48 s with the elastic wall: about 7 and 9-10 days for two cycles. xeonmaxq was 1.5 times
# and genoaxq 2.2 times faster than defq at 800k (2026-11-19-cost-model-5m-run.md). The 5M smoke run (job 1530992,
# defq, 64 ranks) peaked at 6.6 GB per rank, about 420 GB on the node; genoaxq's memory is not in the library, so
# the run stays on defq, where that was measured. Output: about 45 MB per output time at 5M, about 90 GB for
# the run.

# As a script: run jobs/pipeline.sh on this file
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    exec bash "$(dirname "$0")/pipeline.sh" "$0"
fi
# shellcheck disable=SC2034

CASE=aneurism_5M_qg
MESH_NAME=vasp08_800k
MESH_ROOT=$REPO/meshes/vasp08
COARSENING=1.04  # only if the mesh stage has to remake vasp08_800k

PREDEFORM_FLOW=boosted
PREDEFORM_P_MEAN=11960.8
PREDEFORM_SBATCH=(-p defq --exclusive --ntasks=64 --ntasks-per-socket=32 -t 0-06:00:00)

REFINE=1
RIGID_ENDS=1
REFINE_SBATCH=(-p defq --ntasks=1 -t 0-02:00:00)

SHARED_VARS=(SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}')
MESH_MOTION_GAMG='{"ksp_type": "cg", "ksp_rtol": 1e-3, "ksp_atol": 0.0, "ksp_max_it": 500, "pc_type": "python", '
MESH_MOTION_GAMG+='"pc_python_type": "xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC", '
MESH_MOTION_GAMG+='"identical_interleaved_blocks_num": 3, "block_pc_type": "gamg"}'
FSI_VARS=(T=1.902 DT=1e-4 OUTPUT_EVERY=10 CHECKPOINT_EVERY=250 PREDICT_DISPLACEMENTS=True
    MESH_MOTION_OPTIONS="$MESH_MOTION_GAMG")
FSI_SBATCH=(-p defq --exclusive --ntasks=64 --ntasks-per-socket=32 -t 14-00:00:00)

# For the post stage, once the refined mesh has a legacy mesh.h5 (LEGACY_MESH): the second cycle, and limits scaled
# from 800k (hemo 3.5-4.3 h, stress 30 min, the spectra up to 50 min each; about 330 GiB per cycle, so about 2 TB here)
EXPORT_VARS=(T_MIN=0.951)
EXPORT_SBATCH=(-p defq --ntasks=1 -t 0-12:00:00)
PREP_SBATCH=(-p defq --ntasks=1 -t 0-12:00:00)
HEMO_SBATCH=(-p defq --exclusive --ntasks=16 -t 3-00:00:00)
STRESS_SBATCH=(-p defq --ntasks=16 -t 1-00:00:00)
SPECTRA_SBATCH=(-p defq --ntasks=1 -t 2-00:00:00)
CHECK_SBATCH=(-p defq --ntasks=1 -t 0-06:00:00)
