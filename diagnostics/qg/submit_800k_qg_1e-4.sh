#!/bin/bash -l
# 800k at the generator's flow (qg), dt = 1e-4, theta = 0.5 + dt (THETA_SHIFT=None), MUMPS_ON_SOLID as the qv
# runs (ILU(0) on v_f: no SOLVER_OPTIONS_UPDATE), no VTX output, the default 20 snapshots (t = 0.951, the start
# of the second cycle, is the 10th) and checkpoints every 250 steps. xeonmaxq n022, 56 ranks.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
unset SOLVER_OPTIONS_UPDATE
R=/home/hellanottar/aneurismFSI/runs
[[ -e $R/vasp08_800k_qg_dt1e-4 ]] && { echo "$R/vasp08_800k_qg_dt1e-4 exists" >&2; exit 1; }
sbatch --parsable -p xeonmaxq --exclusive --ntasks=56 --ntasks-per-socket=28 -J v08-800k-qg-1e-4 -t 2-00:00:00 \
    --export=ALL,BCS=vasp,T=1.902,DT=1e-4,THETA_SHIFT=None,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$R/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf,RUN_NAME=vasp08_800k_qg_dt1e-4 \
    jobs/aneurismFSI.sh
