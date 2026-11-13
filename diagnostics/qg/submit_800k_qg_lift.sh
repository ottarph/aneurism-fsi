#!/bin/bash -l
# The -log_view profile 1496603 of the 800k qg solver at dt = 1e-4 again, with the residual lifted by the inflow
# condition only (11b5c89) and the PETSc log stages (115a0e4): 300 steps, t = 1.0461 -> 1.0761, from the t1.0461
# snapshot of vasp08_800k_qg_dt1e-4 (1494200), same node (xeonmaxq n022), 56 ranks, MUMPS_ON_SOLID, gamma 0.2.
# Outputs cut to the QoIs and the Newton log. The summary goes to the job log, the per-rank detail to a file.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
unset SOLVER_OPTIONS_UPDATE SNAPSHOT_TIMES
R=/home/hellanottar/aneurismFSI/runs
name=vasp08_800k_qg_dt1e-4_logview3_lift
[[ -e $R/$name ]] && { echo "$R/$name exists" >&2; exit 1; }
export MPLCONFIGDIR=$HOME/.cache/matplotlib
export PETSC_OPTIONS="-log_view ::ascii_info,:/home/hellanottar/aneurismFSI/logs/${name}_logview_detail.py:ascii_info_detail"
sbatch --parsable -p xeonmaxq --exclusive --ntasks=56 --ntasks-per-socket=28 -J v08-800k-qg-lift -t 0-02:00:00 \
    --export=ALL,BCS=vasp,T=1.0761,DT=1e-4,THETA_SHIFT=None,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,NUM_SNAPSHOTS=0,CHECKPOINT_EVERY=None,VASP_LOG=False,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$R/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf,INITIAL_STATE_RUN=vasp08_800k_qg_dt1e-4,INITIAL_STATE_SNAPSHOT=t1.0461,RUN_NAME=$name \
    jobs/aneurismFSI.sh
