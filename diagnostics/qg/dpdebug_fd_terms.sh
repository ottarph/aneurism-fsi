#!/bin/bash -l
# Per-term split of the missing mesh derivative, and the directional finite-difference check of the Jacobian (DEBUG_FD in the debug copy of aneurismFSI.py) along the
# Newton steps of the selfp + LU stall: one step of 200k qg, theta = 0.51, from the t = 1.175 checkpoint of
# 1489892, Jacobian assembled in every Newton iteration (GAMMA_REASSEMBLE=None), so that J is J(x) of the
# iterate it is checked at. The pressure-update output of submit.sh is on as well.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
LU="pc_factor_mat_solver_type': 'mumps'"
OPTS="{'ksp_monitor': None, 'fieldsplit_v_0_ksp_type': 'preonly', 'fieldsplit_v_0_pc_type': 'lu', 'fieldsplit_v_0_$LU, 'fieldsplit_p_1_ksp_type': 'preonly', 'pc_fieldsplit_schur_precondition': 'selfp', 'fieldsplit_p_1_pc_type': 'lu', 'fieldsplit_p_1_$LU}"
out=/home/hellanottar/aneurismFSI/dpdebug/out_fd2
mkdir -p "$out"
REPO=/home/hellanottar/aneurismFSI/dpdebug/repo DEBUG_DP_TIMES=1.176 DEBUG_DP_DIR=$out DEBUG_FD=1 DEBUG_FD_TERMS=1 DEBUG_FD_EPS=0.001 DEBUG_FD_UPDATES=4 \
    SOLVER_OPTIONS_UPDATE="$OPTS" sbatch --parsable -p xeonmaxq --exclusive --ntasks=32 --ntasks-per-socket=16 \
    -J dp-200k-fd2 -t 0-00:40:00 \
    --export=ALL,BCS=vasp,T=1.176,DT=1e-3,THETA_SHIFT=0.01,GAMMA_REASSEMBLE=None,SOLVER=iterative,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=1000,NUM_SNAPSHOTS=0,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$RUNS/predeform_vasp08_200k_qg_iterations/it1/vasp08_200k_predeformed_tagged.xdmf,INITIAL_STATE_RUN=vasp08_200k_qg_th051_dt1e-3,RUN_NAME=dpdebug_200k_qg_fd2 \
    jobs/aneurismFSI.sh
