#!/bin/bash -l
# gamma_reassemble = 0.3 instead of 0.2, otherwise as the -log_view profile 1496603 of the 800k qg solver at dt = 1e-4: 300 steps, t = 1.0461 -> 1.0761, from the t1.0461
# snapshot of vasp08_800k_qg_dt1e-4 (1494200), in early systole, the costliest stretch of that run (about 4.5 s
# per step, a Jacobian rebuild every ~5 steps). Same settings and node as 1494200 (xeonmaxq n022, 56 ranks,
# MUMPS_ON_SOLID, theta = 0.5 + dt). Outputs cut to the QoIs and the Newton log: no VTX, no snapshots, no
# checkpoints, no VaSP log lines. The profile goes to the job log.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
unset SOLVER_OPTIONS_UPDATE SNAPSHOT_TIMES
R=/home/hellanottar/aneurismFSI/runs
name=vasp08_800k_qg_dt1e-4_g0.3
[[ -e $R/$name ]] && { echo "$R/$name exists" >&2; exit 1; }
# The job script points XDG_CACHE_HOME at an empty per-job directory, so matplotlib would build its font cache on
# every rank, running fc-list, which locks files in ~/.fontconfig on NFS: in 1496285 all 56 deadlocked there. Use
# the font cache that already exists in ~/.cache/matplotlib (matplotlib 3.10.7, fontlist-v390.json) instead.
export MPLCONFIGDIR=$HOME/.cache/matplotlib
# -log_view to stdout, so into the job log: with a file, the serial plotting step after the solve (which also
# initialises PETSc) overwrote the solve's profile in 1496341. Its own short profile now follows the solve's in the log.
export PETSC_OPTIONS="-log_view"
sbatch --parsable -p xeonmaxq --exclusive --ntasks=56 --ntasks-per-socket=28 -J v08-800k-qg-g0.3 -t 0-02:00:00 \
    --export=ALL,BCS=vasp,T=1.0761,DT=1e-4,THETA_SHIFT=None,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,NUM_SNAPSHOTS=0,CHECKPOINT_EVERY=None,VASP_LOG=False,GAMMA_REASSEMBLE=0.3,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$R/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf,INITIAL_STATE_RUN=vasp08_800k_qg_dt1e-4,INITIAL_STATE_SNAPSHOT=t1.0461,RUN_NAME=$name \
    jobs/aneurismFSI.sh
