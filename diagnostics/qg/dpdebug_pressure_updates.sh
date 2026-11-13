#!/bin/bash -l
# Pressure-update diagnostic of the Newton stall with selfp + MUMPS LU inside (schur_200k_qg_selfp_lu, 1491827):
# one step of 200k qg, theta = 0.51, from the t = 1.175 checkpoint of 1489892, with a debug copy of
# aneurismFSI.py (REPO=~/aneurismFSI/dpdebug/repo: symlinks to the eX3 checkout at 8045369, except
# aneurismFSI.py) that writes and describes the pressure part of every Newton update (DEBUG_DP_TIMES).
#   plain   selfp + LU as in 1491827
#   piv24   the same with MUMPS null-pivot detection (ICNTL(24) = 1) in both LU factorizations
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
LU="pc_factor_mat_solver_type': 'mumps'"
BASE="'ksp_monitor': None, 'fieldsplit_v_0_ksp_type': 'preonly', 'fieldsplit_v_0_pc_type': 'lu', 'fieldsplit_v_0_$LU, 'fieldsplit_p_1_ksp_type': 'preonly', 'pc_fieldsplit_schur_precondition': 'selfp', 'fieldsplit_p_1_pc_type': 'lu', 'fieldsplit_p_1_$LU"
declare -A EXTRA=([plain]="" [piv24]=", 'fieldsplit_v_0_mat_mumps_icntl_24': 1, 'fieldsplit_p_1_mat_mumps_icntl_24': 1")
for v in plain piv24; do
    out=/home/hellanottar/aneurismFSI/dpdebug/out_$v
    mkdir -p "$out"
    id=$(REPO=/home/hellanottar/aneurismFSI/dpdebug/repo DEBUG_DP_TIMES=1.176 DEBUG_DP_DIR=$out \
        SOLVER_OPTIONS_UPDATE="{$BASE${EXTRA[$v]}}" sbatch --parsable -p xeonmaxq --exclusive --ntasks=32 \
        --ntasks-per-socket=16 -J "dp-200k-$v" -t 0-00:30:00 \
        --export=ALL,BCS=vasp,T=1.176,DT=1e-3,THETA_SHIFT=0.01,SOLVER=iterative,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=1000,NUM_SNAPSHOTS=0,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$RUNS/predeform_vasp08_200k_qg_iterations/it1/vasp08_200k_predeformed_tagged.xdmf,INITIAL_STATE_RUN=vasp08_200k_qg_th051_dt1e-3,RUN_NAME=dpdebug_200k_qg_$v \
        jobs/aneurismFSI.sh)
    echo "$v $id"
done
