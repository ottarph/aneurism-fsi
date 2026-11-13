#!/bin/bash -l
# Rerun the stretch t = 0.951 -> 1.045 of vasp08_800k_qg_dt1e-4 (1494200, no VTX output) from its t = 0.9510
# snapshot, with the same settings, keeping a snapshot every 1 ms over t = 1.036 - 1.045, around where 400k qg
# failed at dt = 1e-3. xeonmaxq, after 1494200.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
unset SOLVER_OPTIONS_UPDATE
R=/home/hellanottar/aneurismFSI/runs
name=vasp08_800k_qg_dt1e-4_t1.04
[[ -e $R/$name ]] && { echo "$R/$name exists" >&2; exit 1; }
sbatch --parsable -p xeonmaxq --exclusive --ntasks=56 --ntasks-per-socket=28 -J v08-800k-qg-1e-4-t104 -t 0-03:00:00 \
    --dependency=afterany:1494200 \
    --export=ALL,BCS=vasp,T=1.045,DT=1e-4,THETA_SHIFT=None,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$R/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf,INITIAL_STATE_RUN=vasp08_800k_qg_dt1e-4,INITIAL_STATE_SNAPSHOT=t0.9510,SNAPSHOT_TIMES="1.036 1.037 1.038 1.039 1.04 1.041 1.042 1.043 1.044 1.045",RUN_NAME=$name \
    jobs/aneurismFSI.sh
