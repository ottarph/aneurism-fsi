#!/bin/bash -l
# Where the 400k residual stays large when Newton stalls at t = 1.041 with the exact Jacobian product
# (DEBUG_EXACT_J=all, as exactj_400k_qg_all, job 1493633): 400k qg, theta = 0.51, from the t = 1.025
# checkpoint of 1489893 to T = 1.041, with the residual-location output (DEBUG_RES_TIMES) at t = 1.040, a
# step that converges, and t = 1.041. On defq while xeonmaxq runs the 800k qg dt = 1e-4 run.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
out=/home/hellanottar/aneurismFSI/dpdebug/out_res400k
mkdir -p "$out"
REPO=/home/hellanottar/aneurismFSI/dpdebug/repo DEBUG_EXACT_J=all DEBUG_RES_TIMES="1.040 1.041" DEBUG_RES_DIR=$out \
    SOLVER_OPTIONS_UPDATE="{'fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels': 1}" \
    sbatch --parsable -p defq --exclusive --ntasks=32 --ntasks-per-socket=16 -J res-400k -t 0-02:00:00 \
    --export=ALL,BCS=vasp,T=1.041,DT=1e-3,THETA_SHIFT=0.01,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=1000,NUM_SNAPSHOTS=0,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$RUNS/predeform_vasp08_400k_qg_iterations/it1/vasp08_400k_predeformed_tagged.xdmf,INITIAL_STATE_RUN=vasp08_400k_qg_th051_dt1e-3,RUN_NAME=dpdebug_400k_qg_res \
    jobs/aneurismFSI.sh
