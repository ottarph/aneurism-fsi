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
# numbers below are from 2026-11-19 to 2026-12-04; the library page and section of each is in ~/fsi-library, as cited.
#
# The mesh is made and pre-deformed on the workstation, outside the pipeline (FSI_MESH), so the chain on eX3 is:
#   mesh, predeform, refine, retag   skipped (FSI_MESH). How the mesh was made (2026-12-04; the user's choice of the
#              sac refinement and of plane ends with the tapered end Robin, the defaults on main since that day):
#              - the surface subdivided once (vmtksurfacesubdivision -method butterfly), which lets VaSP's generator
#                mesh it finely with a clean 0.25 mm wall (~/fsi-library/aneurysm/full-pipeline.md, "A clean 5M wall
#                from a subdivided surface (2026-12-01)"), meshed by jobs/mesh/vasp_generate_meshes.sh with its
#                default sac refinement (-m diameter -r -rp at the dome) at c = 0.63: aneurysm_5M_sac_c063, 5,349,710
#                cells (meshes/5M/aneurysm_5M_sac_c063/). Near 5M cells the count goes as about c^-3 (6.44M at
#                c = 0.59, 5.82M at 0.61, 5.09M at 0.64);
#              - tagged by make_tagged_mesh.py with plane ends: only the solid end rings are pinned, the whole lumen
#                is FSI, and solve() then takes pin_v_r=False and the tapered end spring of 1e8 Pa/m over 1 D on the
#                outer wall (~/fsi-library/aneurysm/predeformation.md, "Tapered Robin and plane-only ends: the kink
#                at the rigid slabs (2026-12-02)");
#              - pre-deformed from the sac-refined 800k mesh of the same surface, aneurysm_800k_sac, tagged with plane
#                ends: its inflation (BCS=predeform with the wall of this run, the end spring and backflow
#                stabilisation, at VaSP's flow with the boosted pressure P_MEAN = 11960.8; max |u| = 1.025 mm, 16
#                workstation ranks, 28 min) moved onto aneurysm_5M_sac_c063 by transfer_displacement.py (fine solid
#                vertices at most 33 um outside the coarse solid), then X_1 = x - u (predeform_iterate.py update), no
#                inverted cells. The method is that of ~/fsi-library/aneurysm/predeformation.md, "The 5M mesh: moving
#                an 800k inflation onto it (2026-12-01)", where moving 400k onto 800k differed from 800k's own
#                inflation by at most 3.4% of max |u|;
#              - X_1 tagged with plane ends and optimized with gmsh (optimize_tagged_mesh.py):
#                aneurysm_5M_sac_c063_predeformed_opt_tagged, 5,182,866 cells, smallest dihedral angle 7.7 degrees in
#                the fluid and 14.1 in the solid.
#              The rigid-slab mesh this case ran on until 2026-12-04, aneurysm_5M_predeformed_opt_ends_tagged
#              (5,183,719 cells, rigid ends of one diameter, pin_v_r), was deleted from the workstation's new_meshes/ on
#              2026-12-20 and was never copied to eX3; rebuilding it means redoing the 800k -> 5M transfer
#              (~/fsi-library/aneurysm/predeformation.md, "The 5M mesh: moving an 800k inflation onto it (2026-12-01)").
#   fsi        two cycles at dt = 1e-4 on that mesh, as five chained jobs of about 20% (FSI_STAGES).
#   post       VaSP's post-processing of the second cycle, on LEGACY_MESH: the gmsh optimization changes the cells, so the
#              unoptimized X_1 (meshes/5M/aneurysm_5M_sac_c063/aneurysm_5M_sac_c063_predeformed.h5) does not match the
#              run's mesh; tagged_to_legacy.py wrote the legacy mesh.h5 of the run's mesh instead,
#              aneurysm_5M_sac_c063_predeformed_opt.h5 (30 s, 1.7 GB on the workstation), with VaSP's ids (inlet 4,
#              outlets 2 and 3, rings 11, interface 22, outer wall 33, fluid 1, solid 2) and without VaSP's id 1.
#   vis        the VaSP log plots of the run.
#
# Before submitting, copy to the checkout on eX3, from the workstation's (done for the pilot of 2026-12-04):
#   new_meshes/aneurysm_5M_sac_c063_predeformed_opt_tagged.{xdmf,h5} and new_meshes/aneurysm_5M_sac_c063_predeformed_opt_tagged_tags.json
#   meshes/5M/aneurysm_5M_sac_c063/aneurysm_5M_sac_c063_info.json   (the inlet area, for the generator's flow)
# and, for the post stage, not yet copied:
#   meshes/5M/aneurysm_5M_sac_c063/aneurysm_5M_sac_c063_predeformed_opt.h5   (LEGACY_MESH, 0.85 GB)
#
# The settings:
#   - Flow: the generator's (FLOW=generator, the default): VaSP's pulsatile inflow and pressure, with the mean flow
#     0.31 m/s times the inlet area of aneurysm_5M_sac_c063_info.json (11.53 mm^2, 3.575e-6 m^3/s).
#   - Time stepping: theta = 0.501 (THETA_SHIFT=0.001, VaSP's and turtleFSI's shifted Crank-Nicolson, as in Bruneau et
#     al. 2023 and Yamamoto et al. 2025; the user's decision of 2026-12-04, in place of the pipeline's 0.5 + dt =
#     0.5001), and dt = 1e-4. The FSI wall edges of aneurysm_5M (0.17 mm in the mean, the unrefined c = 0.5 mesh) are half
#     those of vasp08_800k (0.34 mm), as on the refined mesh this dt was chosen for: a peak cell CFL of about
#     1.0-1.2 (~/fsi-library/aneurysm/full-pipeline-qg.md, "Cost per step of the 800k runs and an estimate for 5M
#     (2026-11-19)"; not measured on this mesh). The sac refinement makes the cells near the dome finer still (sac
#     floor 0.2 c = 0.13 mm); on the 800k meshes it raised the cell CFL within 4 mm of the dome 2.3 times, still
#     below the global peak in the ACA (~/fsi-library/aneurysm/full-pipeline-qg.md, "Cell CFL on the sac mesh
#     (2026-12-03)"). Two cycles are 19,020 steps. Output every
#     0.5 ms (OUTPUT_EVERY=5, 2 kHz sampling and a Nyquist frequency of 1 kHz; the user's decision of 2026-12-04, twice
#     the 1 kHz of the 800k runs, whose 500 Hz Nyquist frequency is close to the 360-475 Hz wall modes that Bruneau et
#     al. 2023 and Yamamoto et al. 2025 report; Yamamoto et al. sampled at 5 kHz), checkpoints every 25 ms.
#   - Solver: ASM_ON_SOLID (SOLVER=asm_on_solid): the fieldsplit of MUMPS_ON_SOLID, with additive Schwarz of overlap 2
#     and a local MUMPS LU per subdomain on the solid velocity block, its default ILU(0) on the fluid velocity block.
#     With plane ends the whole solid is elastic, so the Schwarz block holds all 2,975,283 solid velocity dofs and
#     there is no rigid split; pin_v_r is off (the default on a plane-ends mesh). The Newton test is the split
#     dimensionless one at 1e-7 (SNES_ATOL_DIMENSIONLESS=1e-7, against the default 1e-6). On 800k under the follower
#     load, this solid block at 1e-7 converged every step of 200 in early systole and 200 in late diastole with the
#     displacement prediction, at 2.4 and 1.6 Newton iterations and 3.0 and 2.2 s per step on 112 xeonmaxq ranks
#     (jobs 1560117 and 1560118; aneurism-fsi@1b8536e:jobs/experiments/vs_phase_128.sh, which ran FGMRES at rtol 2e-4
#     rather than the default 1e-4 used here). At 5M only from rest (the pilot below).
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
#     the user's decision of 2026-12-01) with a viscous Robin outer wall (k_s = 0, c_s = 10 Pa s/m: the damping of the
#     cerebrospinal fluid with no elastic support, as in Yamamoto et al. 2025, Int J Numer Meth Biomed Eng 41:e70101,
#     section 2.4; the user's decision of 2026-12-04, in place of VaSP's predeform.py k_s = 1e5 Pa/m), and outlet
#     backflow stabilisation (beta = 1), which this wall needed to pass t = 0.043 of the ramps on the rigid-ends 800k
#     mesh (~/fsi-library topics/fsi3d-linear-solvers.md, items 8 and 9). The pre-deformation used the same wall but
#     with k_s = 1e5 Pa/m (about 1% of the wall's stiffness under the mean pressure). Every earlier run of this wall,
#     the rigid-ends 800k runs, had k_s = 1e5, so k_s = 0 is not tested on it; a twin 800k run is to start with
#     this one.
#   - Ends: plane ends (above). The solid end rings are pinned in the opening planes, the fluid mesh is fixed there,
#     and the outer wall has the background Robin plus a spring that tapers from 1e8 Pa/m at each opening to zero one
#     local diameter inward (aneurismFSI.DEFAULT_END_ROBIN_K_S). On 400k and 800k inflations this cut the kink that
#     rigid slabs of one diameter leave at the openings by 71-75% (worst turning 3.24-3.29 against 11.5-12.9
#     degrees), with the dome displacement within 1%. Before 2026-12-04 the case had rigid slabs of one diameter
#     and pin_v_r.
#
# Cost (the pilot of 2026-12-04, jobs/experiments/pilot_5m_sac.sh, milanq jobs 1560943-1560945: 30 steps from rest on
# this mesh with these settings): per residual, mesh-motion solve and FGMRES iteration 0.81, 2.26 and 0.40 s on one
# node (128 ranks), 0.29, 1.14 and 0.22 s on two (256 ranks), 1.85-1.9 times faster; about 2 GB per rank at most.
# With the 800k runs' counts at dt = 1e-4 (2.4-2.6 Newton iterations per step, 21-23 FGMRES per Newton iteration),
# taken as 2.5 and 25, a step takes about 37 s on one node and 19 s on two: about 8 and 4 days for two cycles (6-11
# and 3.2-5.7 days for 2.0-3.0 Newton and 22-30 FGMRES). The counts are not measured at 5M in a loaded state, and
# output is not included. milanq has no time limit; the run is five jobs of 3 days each (below).
#
# Output: one compressed VTKHDF file per job (OUTPUT_FORMAT=vtkhdf, gzip 4 with shuffle; the user's decision of
# 2026-12-04, in place of VTX), with io4dolfinx 2.2.1 from a venv put in front of the Spack env (PYTHONPATH_PREPEND),
# since with 2.2.0 every append got slower. On the 5.19M-cell rigid-slab mesh at 256 milanq ranks writing to home,
# 2.2.1 appended in 10-12 s with no trend over 200 appends, each adding 320 MB (job 1561002,
# ~/aneurismFSI/experiments/io-vtkhdf-221-20261204/ on eX3); VTX adds 464 MB per write (job 1552973,
# ~/aneurismFSI/experiments/io-backends-20261202/). So, at 2 kHz:
#   - size: 3,804 output times of 320 MB, about 1.2 TB, plus 20 snapshots of 0.55 GB and two checkpoint slots of
#     0.58 GB (VTX would be about 1.8 TB);
#   - time: an append every 5 steps is about 2.2 s per step at home's 11 s, 11% of a 19 s step, or about 0.5 days
#     over the run. D1 appended VTKHDF 3-5 times faster than home on n022 (~/fsi-library/infrastructure/ex3.md,
#     "Storage and paths"), which is not measured with 2.2.1 or on milanq.

# As a script: run jobs/pipeline.sh on this file
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    exec bash "$(dirname "$0")/pipeline.sh" "$0"
fi
# shellcheck disable=SC2034

CASE=aneurism_5M_qg
MESH_NAME=aneurysm_5M_sac_c063
MESH_ROOT=$REPO/meshes/5M
FSI_MESH=$REPO/new_meshes/aneurysm_5M_sac_c063_predeformed_opt_tagged.xdmf
# Its legacy mesh.h5, for vasp_export.py and VaSP: python tagged_to_legacy.py $FSI_MESH $LEGACY_MESH
LEGACY_MESH=$REPO/meshes/5M/aneurysm_5M_sac_c063/aneurysm_5M_sac_c063_predeformed_opt.h5
# The run, its pipeline record and the VaSP folder go to D1 (BeeGFS), not home (the user's decision of 2026-12-04);
# the Slurm logs stay in ~/aneurismFSI/logs. D1 is not backed up. In October D1 failed on appends from n003; a
# preflight on n022 on 2026-12-02 (job 1553616) passed, and VTKHDF appends there were 3-5 times faster than on home
# (~/fsi-library/infrastructure/ex3.md, "Storage and paths"). Make the folders before the first submission:
#   mkdir -p /global/D1/homes/hellanottar/aneurismFSI/runs /global/D1/homes/hellanottar/aneurismFSI_vasp
D1=/global/D1/homes/hellanottar
RUNS=$D1/aneurismFSI/runs
VASP_RUNS=$D1/aneurismFSI_vasp

SHARED_VARS=(SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}'
    ROBIN_K_S=0.0 ROBIN_C_S=10.0 BACKFLOW_BETA=1.0)
MESH_MOTION_GAMG='{"ksp_type": "cg", "ksp_rtol": 1e-3, "ksp_atol": 0.0, "ksp_max_it": 500, "pc_type": "python", '
MESH_MOTION_GAMG+='"pc_python_type": "xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC", '
MESH_MOTION_GAMG+='"identical_interleaved_blocks_num": 3, "block_pc_type": "gamg"}'
# Five chained jobs of about 20% each (the user's decision of 2026-12-04), each restarting from the checkpoint the one
# before wrote at its end: steps 3750, 7500, 11250, 15000 and 19020, on the restart checkpoints every 250 steps. The 20
# snapshots are fixed at k T / 20 of the whole run, so the jobs agree on them.
FSI_STAGES=(0.375 0.75 1.125 1.5 1.902)
FSI_VARS=(T=1.902 DT=1e-4 THETA_SHIFT=0.001 OUTPUT_EVERY=5 OUTPUT_FORMAT=vtkhdf
    PYTHONPATH_PREPEND=/home/hellanottar/aneurismFSI/venvs/io4dolfinx-2.2.1/lib/python3.13/site-packages
    CHECKPOINT_EVERY=250 PREDICT_DISPLACEMENTS=True
    MESH_MOTION_OPTIONS="$MESH_MOTION_GAMG" SOLVER=asm_on_solid SNES_ATOL_DIMENSIONLESS=1e-7
    "SNAPSHOT_TIMES=0.0951 0.1902 0.2853 0.3804 0.4755 0.5706 0.6657 0.7608 0.8559 0.951 1.0461 1.1412 1.2363 1.3314 1.4265 1.5216 1.6167 1.7118 1.8069 1.902")
# n015 and n016: the milanq nodes without GPU jobs (n013 and n014 run them). 3 days per job, about 3 times the
# estimate of 0.85 days for 3,804 steps.
FSI_SBATCH=(-p milanq -w n015,n016 --exclusive -N 2 --ntasks=256 --ntasks-per-node=128 --ntasks-per-socket=64
    --hint=nomultithread -t 3-00:00:00)

# For the post stage: the second cycle, and limits scaled
# from 800k (hemo 3.5-4.3 h, stress 30 min, the spectra up to 50 min each; about 330 GiB per cycle at 1 kHz, so about
# 4 TB here at 2 kHz, and the post limits below were set for 1 kHz)
EXPORT_VARS=(T_MIN=0.951)
EXPORT_SBATCH=(-p defq --ntasks=1 -t 0-12:00:00)
PREP_SBATCH=(-p defq --ntasks=1 -t 0-12:00:00)
HEMO_SBATCH=(-p defq --exclusive --ntasks=16 -t 3-00:00:00)
STRESS_SBATCH=(-p defq --ntasks=16 -t 1-00:00:00)
SPECTRA_SBATCH=(-p defq --ntasks=1 -t 2-00:00:00)
CHECK_SBATCH=(-p defq --ntasks=1 -t 0-06:00:00)
