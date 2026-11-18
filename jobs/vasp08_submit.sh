#!/bin/bash -l
# Submit the run matrix of sub-project 08 (4778c49:docs/vasp-integration/08-full-pipeline.md) on eX3: for each of the
# three meshes of jobs/vasp_generate_meshes.sh and each of two flow scales, the one-step pre-deformation
# (jobs/predeform_iterate.sh with its default N_ITER=1, which tags X_1; 08 ran N_ITER=2, inflating X_1 once more to
# measure its error, which now stops where the inflation folds a fluid cell, see jobs/predeform_iterate.sh),
# then the two-cycle BCS=vasp run on X_1 at dt = 1e-3; and the 200k run at the generator's scale at dt = 1e-4.
# Run it on the login node, from the workstation:
#
#   ssh ex3-login1 'bash -l -s' < jobs/vasp08_submit.sh             # DRY_RUN=1 in front of bash to print only
#
# The meshes are expected in the checkout: meshes/vasp08/<name>/<name>.h5 with its _info.json and probe files,
# and new_meshes/<name>_tagged.{xdmf,h5} with _tags.json.
#
# The two scales of the mean flow (4778c49:docs/vasp-integration/measurement-caveats.md, item 23), passed as Q_MEAN
# to both the inflation and the main run:
#   qv: VaSP's aneurysm.py, 1.25e-6 m^3/s.
#   qg: the mesh generator's, 0.31 m/s times the inlet area. vasp-generate-mesh writes inlet_area and
#       mean_flow_rate = 0.31 * inlet_area to _info.json in the units of the surface, mm^2 (so mean_flow_rate
#       is in m/s * mm^2 = 1e-6 m^3/s). The same value is in the _info.json of all three meshes, since it is
#       measured on the surface before meshing; that of vasp08_800k is used, in m^3/s.
#
# The inflations run on defq (2 x 32 cores per node), one node each, so that they run side by side; the main
# runs on xeonmaxq (n022, 2 x 56 cores), each --exclusive and after its inflation (afterok), with 32 ranks for
# 200k and 400k (as job 1482638) and 56 for 800k (the 800k solver tests: 56 ranks ran 20 steps in 132 s, 112
# in 129 s). Checkpoints every 0.025 s (25 or 250 steps), VTX every step at dt = 1e-3 and every 10 steps at
# dt = 1e-4, as in jobs 1482638 and 1482639 on final_mesh_200k. The dt = 1e-4 run, the longest, waits for the other main runs, so that they come first.
# SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}' is passed to the inflations only (07).
#
# At the generator's scale (qg), dt = 0.01 is too large for the inflation: max CFL about 124 and max Re about
# 1200 at t = 0.24. With the Jacobian reused (default GAMMA_REASSEMBLE), job 1484079 failed at t = 0.15 with
# FGMRES at its 200 iterations; with GAMMA_REASSEMBLE=None, job 1484111 failed at t = 0.24 the same way, on
# a fresh Jacobian (FGMRES had grown from 5 to 130 iterations per solve). So the qg inflations run at
# DT=0.0025 (400 steps, CFL about 31), with GAMMA_REASSEMBLE=None, VTX every 40 steps and checkpoints every
# 200, at the times of dt = 0.01 (every 0.1 s and 0.5 s). The ramps are in seconds ([0, 0.2] and
# [0.2, 0.9] s) and are unchanged. The steady-state line of the log covers its last 10 steps, 0.025 s;
# the change over the last 0.1 s is in the export. The qv inflations keep VaSP's dt = 0.01. The qg chain
# was resubmitted alone, after the qv chain:
#
#   ssh ex3-login1 'SCALES=qg AFTER=<the 800k qv main run> bash -l -s' < jobs/vasp08_submit.sh
#
# The inflation of X_1 only measures its residual, but a failure there fails the whole job and so blocks its
# main run (afterok). That happened for 400k qg (job 1484132, FGMRES at t = 0.2525 of the inflation of X_1,
# after X_1 was written and tagged): its main run was resubmitted by hand without a dependency (1484335), and
# that of 800k qg was changed to afterany on its inflation (scontrol update job=<id> dependency=afterany:<id>).
#
# The qg main runs need ILU(1) instead of ILU(0) in the block Jacobi of the fluid velocity block of
# MUMPS_ON_SOLID. The 800k qg run (1484136, on defq) failed at t = 0.204, near peak inflow, with FGMRES at
# its 200 iterations. Restarted from its t = 0.2 checkpoint to t = 0.26, block Jacobi + ILU(0) and ASM(1) +
# ILU(0) failed the same way; block Jacobi + ILU(1) (FGMRES 22 per solve in the mean, 54 at most) and ASM(2) +
# ILU(1) passed; GAMG, BoomerAMG and AIR failed at the first solve; MUMPS LU on v_f took about 12. So the qg
# main runs were (re)submitted by hand with
#   SOLVER_OPTIONS_UPDATE="{'fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels': 1}"
# (exported before sbatch, with --export=ALL): 800k qg continued from its checkpoint with RESTART=True (1484728,
# defq, 56 ranks; VTX output to t = 0.203 in <run>.bp and from t = 0.2 in <run>_from_t0.2000.bp), and 200k
# qg (1484729), 400k qg (1484730) and 200k qg at dt = 1e-4 (1484731, after the other xeonmaxq runs) anew.
# 400k qg failed even so, at t = 1.036 (FGMRES at 200 after a stalled Newton step). At the user's request it
# was restarted once from its t = 1.025 checkpoint with ASM(2) + ILU(1) on v_f (job 1485071, xeonmaxq, 32
# ranks, RESTART=True, otherwise the settings of main_run; ~/aneurismFSI/restart_400k_qg.sh on eX3):
#   F=fieldsplit_v_0_fieldsplit_f_
#   SOLVER_OPTIONS_UPDATE="{'${F}pc_type': 'asm', '${F}pc_asm_overlap': 2, '${F}sub_pc_type': 'ilu', '${F}sub_pc_factor_levels': 1}"
# It failed at t = 1.040 the same way, after a 15-iteration Newton step at t = 1.039: the numerical mode
# that grows at dt = 1e-3 at this flow (4778c49:docs/vasp-integration/measurement-caveats.md, item 28), not the
# preconditioner. A 400k qg result would need dt of about 2.5e-4.
#
# A damping test of that mode on 200k qg, t = 0 to 1.4 (defq, 32 ranks, ILU(1) on v_f;
# ~/aneurismFSI/damptest_submit.sh on eX3), against the dt = 1e-4 run: theta = 0.51 at dt = 1e-3 (1485132)
# keeps the mode at the size of dt = 1e-4 and the means over [0.951, 1.4] within 1.5%; theta = 0.55 (1485133)
# damps it further; theta = 0.501 at dt = 2.5e-4 (1485134) is within 0.7% but took 1.6 times as long. The
# user chose theta = 0.51 at dt = 1e-3, and all three qg main runs were rerun so, with THETA_SHIFT=0.01
# (jobs/aneurismFSI.sh) and otherwise the settings of main_run with ILU(1) on v_f, as
# <name>_qg_th051_dt1e-3: 200k (1489892) and 400k (1489893) on xeonmaxq with 32 ranks, 800k (1489894) on defq
# with 56 (~/aneurismFSI/qg_th051_submit.sh on eX3). The job script there was at 8045369, so these runs also
# write its 20 default snapshots. 800k completed (10 h 43 min, without the mode). 200k failed at t = 1.183
# and 400k at t = 1.038: in each, Newton was converging and one FGMRES solve on a reused Jacobian hit its
# 200 iterations. So the second-cycle failures at this flow are a robustness problem of the linear solver,
# not the mode alone (4778c49:docs/vasp-integration/measurement-caveats.md, item 27). Nothing more was submitted.
#
# SCALES picks the scales to submit; AFTER adds jobs that the dt = 1e-4 run waits for (afterany).
set -euo pipefail
module load slurm

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
VASP_FC_DIR=${VASP_FC_DIR:-/home/hellanottar/aneurismFSI/vasp_fc}
DRY_RUN=${DRY_RUN:-0}
SCALES=${SCALES:-qv qg}
AFTER=${AFTER:-}
cd "$REPO"

Q_GEN=$(python3 -c "import json; print(f\"{0.31 * json.load(open('meshes/vasp08/vasp08_800k/vasp08_800k_info.json'))['inlet_area'] * 1e-6:.5e}\")")
declare -A Q=([qv]=1.25e-6 [qg]=$Q_GEN)
echo "Q_MEAN: qv ${Q[qv]}, qg ${Q[qg]} m^3/s"

submit() {  # sbatch arguments; prints the job id
    if [[ $DRY_RUN == 1 ]]; then
        echo "sbatch $*" >&2
        echo "DRY$RANDOM"
    else
        sbatch --parsable "$@"
    fi
}

declare -A PD_RANKS=([vasp08_200k]=32 [vasp08_400k]=32 [vasp08_800k]=64)
declare -A PD_HOURS=([vasp08_200k]=2 [vasp08_400k]=3 [vasp08_800k]=6)
declare -A RANKS=([vasp08_200k]=32 [vasp08_400k]=32 [vasp08_800k]=56)
declare -A TIME=([vasp08_200k]=0-08:00:00 [vasp08_400k]=0-16:00:00 [vasp08_800k]=1-12:00:00)
declare -A PD_SETTINGS=([qv]=GAMMA_REASSEMBLE=0.2
    [qg]=GAMMA_REASSEMBLE=None,DT=0.0025,OUTPUT_EVERY=40,CHECKPOINT_EVERY=200)
declare -A PD_TIME_FACTOR=([qv]=1 [qg]=3)
declare -A PD MAIN
for scale in $SCALES; do
    for name in vasp08_200k vasp08_400k vasp08_800k; do
        prefix=predeform_${name}_$scale
        n=${PD_RANKS[$name]}
        PD[$name.$scale]=$(SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}' submit -p defq --exclusive \
            --ntasks="$n" --ntasks-per-socket=$((n / 2)) -t "$((PD_HOURS[$name] * PD_TIME_FACTOR[$scale])):00:00" -J "pd08-${name#vasp08_}-$scale" \
            --export=ALL,SOLVER=mumps_on_solid,"${PD_SETTINGS[$scale]}",Q_MEAN="${Q[$scale]}",VASP_FC_DIR="$VASP_FC_DIR",IMAGED="$REPO/meshes/vasp08/$name/$name.h5",IMAGED_TAGGED="$REPO/new_meshes/${name}_tagged.xdmf",RUN_PREFIX="$prefix" \
            jobs/predeform_iterate.sh)
        echo "$prefix: ${PD[$name.$scale]}"
    done
done

main_run() {  # name scale dt output_every checkpoint_every extra sbatch arguments...
    local name=$1 scale=$2 dt=$3 vtx=$4 checkpoint=$5
    shift 5
    local n=${RANKS[$name]} run=${name}_${scale}_dt$dt
    local mesh=$RUNS/predeform_${name}_${scale}_iterations/it1/${name}_predeformed_tagged.xdmf
    local id
    id=$(submit -p xeonmaxq --exclusive --ntasks="$n" --ntasks-per-socket=$((n / 2)) -J "v08-${name#vasp08_}-$scale-$dt" \
        --export=ALL,BCS=vasp,T=1.902,DT="$dt",SOLVER=mumps_on_solid,OUTPUT_EVERY="$vtx",CHECKPOINT_EVERY="$checkpoint",Q_MEAN="${Q[$scale]}",VASP_FC_DIR="$VASP_FC_DIR",MESH="$mesh",RUN_NAME="$run" \
        "$@" jobs/aneurismFSI.sh)
    echo "$run: $id" >&2
    echo "$id"
}

for scale in $SCALES; do
    for name in vasp08_200k vasp08_400k vasp08_800k; do
        MAIN[$name.$scale]=$(main_run "$name" "$scale" 1e-3 1 25 -t "${TIME[$name]}" \
            --dependency=afterok:"${PD[$name.$scale]}")
    done
done
if [[ -n ${PD[vasp08_200k.qg]:-} ]]; then
    after=$AFTER
    for scale in $SCALES; do
        after+=${after:+:}${MAIN[vasp08_800k.$scale]}
    done
    main_run vasp08_200k qg 1e-4 10 250 -t 2-00:00:00 \
        --dependency=afterok:"${PD[vasp08_200k.qg]}",afterany:"$after" > /dev/null
fi

squeue -u "$USER" -o "%.10i %.9P %.22j %.8T %.10l %.20R" 2>/dev/null || true
