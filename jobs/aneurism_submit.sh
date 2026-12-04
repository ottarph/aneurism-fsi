#!/bin/bash
# Submit the large aneurysm run on eX3: the vasp08 surface, subdivided once, at about 5M cells, at the generator's high flow (qg), with
# the three-term Mooney-Rivlin wall (~/fsi-library aneurysm/project-stages.md). This file is a case of
# jobs/pipeline.sh, and runs it on itself when run with bash:
#
#   bash jobs/aneurism_submit.sh                                  # print the sbatch commands only
#   SUBMIT=1 bash jobs/aneurism_submit.sh                         # submit every stage, chained
#   STAGES="fsi vis" SUBMIT=1 bash jobs/aneurism_submit.sh        # some stages (see jobs/pipeline.sh)
#
# Run it on an eX3 login node, in the checkout. jobs/pipeline.sh describes the stages, the variables below and where
# the files go. Sub-project 08's run matrix, which this file replaced, is at ba37221:jobs/vasp08_submit.sh. The
# numbers below are from 2026-11-19 and 2026-12-01; the library page and section of each is in ~/fsi-library, as cited.
#
# The mesh is made and pre-deformed on the workstation, outside the pipeline (FSI_MESH), so the chain on eX3 is:
#   mesh, predeform, refine, retag   skipped (FSI_MESH). How the mesh was made (2026-12-01):
#              - the surface subdivided once (vmtksurfacesubdivision -method butterfly), which lets VaSP's generator
#                mesh it at c = 0.5 with a clean 0.25 mm wall: aneurysm_5M, 5.34M cells (meshes/5M/aneurysm_5M/;
#                ~/fsi-library/aneurysm/full-pipeline.md, "A clean 5M wall from a subdivided surface
#                (2026-12-01)"). On the unsubdivided surface the generator broke
#                the wall at c = 0.5, which is why the earlier 5M mesh was vasp08_800k refined;
#              - pre-deformed from an 800k mesh of the same surface: its inflation (BCS=predeform with the wall of this
#                run, rigid ends and backflow stabilisation, at VaSP's flow with the boosted pressure P_MEAN = 11960.8)
#                moved onto aneurysm_5M by transfer_displacement.py, then X_1 = x - u (predeform_iterate.py update).
#                Moving 400k onto 800k differed from 800k's own inflation by at most 3.4% of max |u| = 1.02 mm
#                (~/fsi-library/aneurysm/predeformation.md, "The 5M mesh: moving an 800k inflation onto it
#                (2026-12-01)");
#              - X_1 optimized with gmsh (optimize_tagged_mesh.py) and retagged with rigid ends of one diameter
#                (retag_rigid_ends.py): aneurysm_5M_predeformed_opt_ends_tagged, 5,183,719 cells, smallest dihedral
#                angle 6.9 degrees in the fluid and 11.9 in the solid.
#   fsi        two cycles at dt = 1e-4 on that mesh.
#   post       skipped: the gmsh optimization changes the cells, so no legacy mesh.h5 matches the mesh of the run
#              (LEGACY_MESH). The unoptimized X_1 (meshes/5M/aneurysm_5M/aneurysm_5M_predeformed.h5) does not.
#   vis        the VaSP log plots of the run.
#
# Before submitting, copy to the checkout on eX3, from the workstation's:
#   new_meshes/aneurysm_5M_predeformed_opt_ends_tagged.{xdmf,h5} and new_meshes/aneurysm_5M_predeformed_opt_ends_tagged_tags.json
#   meshes/5M/aneurysm_5M/aneurysm_5M_info.json   (the inlet area, for the generator's flow)
#
# The settings:
#   - Flow: the generator's (FLOW=generator, the default): VaSP's pulsatile inflow and pressure, with the mean flow
#     0.31 m/s times the inlet area of aneurysm_5M_info.json (11.53 mm^2, 3.575e-6 m^3/s).
#   - Time stepping: theta = 0.5 + dt, and dt = 1e-4. The FSI wall edges of aneurysm_5M (0.17 mm in the mean) are half
#     those of vasp08_800k (0.34 mm), as on the refined mesh this dt was chosen for: a peak cell CFL of about
#     1.0-1.2 (~/fsi-library/aneurysm/full-pipeline-qg.md, "Cost per step of the 800k runs and an estimate for 5M
#     (2026-11-19)"; not measured on this mesh). Two cycles are 19,020 steps. Output every
#     1 ms (the 1 kHz sampling of VaSP's spectra), checkpoints every 25 ms.
#   - Solver: ASM_ON_SOLID (SOLVER=asm_on_solid): the fieldsplit of MUMPS_ON_SOLID, with additive Schwarz of overlap 2
#     and a local MUMPS LU per subdomain on the solid velocity block within 1 mm of the elastic wall, its default ILU(0)
#     on the fluid velocity block, and pin_v_r (the default on this rigid-slab mesh). The Newton test is the split
#     dimensionless one at 1e-7 (SNES_ATOL_DIMENSIONLESS=1e-7, against the default 1e-6). On 800k under the follower
#     load, this solid block at 1e-7 converged every step of 200 in early systole and 200 in late diastole with the
#     displacement prediction, at 2.4 and 1.6 Newton iterations and 3.0 and 2.2 s per step on 112 xeonmaxq ranks
#     (jobs 1560117 and 1560118; aneurism-fsi@1b8536e:jobs/experiments/vs_phase_128.sh, which ran FGMRES at rtol 2e-4
#     rather than the default 1e-4 used here). Not run at 5M.
#   - Mesh motion: CG to rtol 1e-3 with one GAMG V-cycle on the x component, applied to all three
#     (IdenticalInterleavedBlocksPC; the cg_gamg_block of mesh_motion_bench.py), not the default MUMPS LU. On the 5M mesh
#     (xeonmaxq, 112 ranks) it took 1.13 s per solve against 2.0-2.2 s for MUMPS, and 7 s of set-up against 212 s
#     (jobs/experiments/mesh_motion_5m.sh); on 800k at full load it changed neither the Newton nor the FGMRES
#     iterations, and the QoIs by at most 2.4e-5 relative (jobs/experiments/mesh_motion_newton_800k.sh;
#     ~/fsi-library/topics/mesh-motion.md, "The aneurysm's harmonic mesh motion at 5M and 800k, MUMPS against CG with
#     GAMG (2026-12-01)").
#     The displacement prediction stays on (PREDICT_DISPLACEMENTS=True, the default): on 800k at the follower load,
#     with Schwarz on the solid block and Newton at 1e-7, it saved 20% of the Newton iterations and 16-45% of the step
#     time in early systole and late diastole, where without it diastole reassembled the Jacobian in 70% of the steps
#     (xeonmaxq jobs 1560117 and 1560118, aneurism-fsi@1b8536e:jobs/experiments/vs_phase_128.sh, modes
#     follower-predictor-systole and -diastole; tag archive/claude-follower-predictor-1e-7-03691d).
#   - Wall: VaSP's "medium" three-term Mooney-Rivlin solid (C10 = 0, C01 = 0.02 MPa, C11 = 1.8 MPa, the default D1;
#     the user's decision of 2026-12-01) with VaSP's Robin outer wall (k_s = 1e5 Pa/m, c_s = 10 Pa s/m), and outlet
#     backflow stabilisation (beta = 1), which this wall needed to pass t = 0.043 of the ramps on the rigid-ends 800k
#     mesh (~/fsi-library topics/fsi3d-linear-solvers.md, items 8 and 9). The pre-deformation used the same wall.
#   - Rigid region: a slab at each opening, from its plane one equivalent diameter into the vessel along its normal
#     (3.83, 2.65 and 1.60 mm) and 1.5 diameters about its axis; the rest of the wall is elastic. On the old refined
#     mesh this made MUMPS_ON_SOLID's MUMPS block 2.70M solid velocity dofs at the 1 mm margin, the block that
#     ASM_ON_SOLID now splits over the ranks; global MUMPS on a block of that size (2.65M dofs) was benchmarked as
#     feasible on one defq node: 46 GB, 15 s per refactorization
#     (~/fsi-library/topics/fsi3d-linear-solvers.md, "MUMPS_ON_SOLID on the 5M mesh (2026-11-19)"). Not counted on this mesh, which has 686k solid cells against 602k.
#
# Cost (estimates from the old refined mesh with MUMPS_ON_SOLID, not redone for ASM_ON_SOLID; nothing measured past
# t = 0.003 at 5M): 40-48 s per step on one defq
# node with 64 ranks with the elastic wall: about 9-10 days for two cycles. xeonmaxq was 1.5 times and genoaxq 2.2
# times faster than defq at 800k (the same page and section as the time step above). The 5M smoke run (job 1530992, defq, 64 ranks)
# peaked at 6.6 GB per rank, about 420 GB on the node; genoaxq's memory is not in the library, so the run stays on
# defq, where that was measured. Output: about 45 MB per output time at 5M, about 90 GB for the run.

# As a script: run jobs/pipeline.sh on this file
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    exec bash "$(dirname "$0")/pipeline.sh" "$0"
fi
# shellcheck disable=SC2034

CASE=aneurism_5M_qg
MESH_NAME=aneurysm_5M
MESH_ROOT=$REPO/meshes/5M
FSI_MESH=$REPO/new_meshes/aneurysm_5M_predeformed_opt_ends_tagged.xdmf

SHARED_VARS=(SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}'
    ROBIN_K_S=1.0e5 ROBIN_C_S=10.0 BACKFLOW_BETA=1.0)
MESH_MOTION_GAMG='{"ksp_type": "cg", "ksp_rtol": 1e-3, "ksp_atol": 0.0, "ksp_max_it": 500, "pc_type": "python", '
MESH_MOTION_GAMG+='"pc_python_type": "xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC", '
MESH_MOTION_GAMG+='"identical_interleaved_blocks_num": 3, "block_pc_type": "gamg"}'
FSI_VARS=(T=1.902 DT=1e-4 OUTPUT_EVERY=10 CHECKPOINT_EVERY=250 PREDICT_DISPLACEMENTS=True
    MESH_MOTION_OPTIONS="$MESH_MOTION_GAMG" SOLVER=asm_on_solid SNES_ATOL_DIMENSIONLESS=1e-7)
FSI_SBATCH=(-p defq --exclusive --ntasks=64 --ntasks-per-socket=32 -t 14-00:00:00)

# For the post stage, once the mesh of the run has a legacy mesh.h5 (LEGACY_MESH): the second cycle, and limits scaled
# from 800k (hemo 3.5-4.3 h, stress 30 min, the spectra up to 50 min each; about 330 GiB per cycle, so about 2 TB here)
EXPORT_VARS=(T_MIN=0.951)
EXPORT_SBATCH=(-p defq --ntasks=1 -t 0-12:00:00)
PREP_SBATCH=(-p defq --ntasks=1 -t 0-12:00:00)
HEMO_SBATCH=(-p defq --exclusive --ntasks=16 -t 3-00:00:00)
STRESS_SBATCH=(-p defq --ntasks=16 -t 1-00:00:00)
SPECTRA_SBATCH=(-p defq --ntasks=1 -t 2-00:00:00)
CHECK_SBATCH=(-p defq --ntasks=1 -t 0-06:00:00)
