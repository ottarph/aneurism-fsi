#!/bin/bash -l
# Linear-solver test on the theta = 0.51 qg failures (1489892: 200k at t = 1.183, 1489893: 400k at t = 1.038,
# both FGMRES at 200 on a fresh Jacobian). Each starts from the latest checkpoint of the failed run (200k at
# t = 1.175, 400k at t = 1.025) and runs past the failure, with the settings of the failed run (xeonmaxq, 32
# ranks, ILU(1) on v_f, THETA_SHIFT=0.01, GAMMA_REASSEMBLE 0.2) and ksp_monitor:
#   ctrl     as the failed run (does the failure reproduce from the checkpoint?)
#   rst100   ksp_gmres_restart 100 (default 30)
#   lsfail   snes_max_linear_solve_fail 100 (Newton continues from an unconverged linear solve)
# QoIs only, no VTX, no snapshots. Prints the job ids.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
BASE="'fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels': 1, 'ksp_monitor': None"
declare -A EXTRA=([ctrl]="" [rst100]=", 'ksp_gmres_restart': 100" [lsfail]=", 'snes_max_linear_solve_fail': 100")
declare -A T_END=([vasp08_200k]=1.2 [vasp08_400k]=1.06)
declare -A LIMIT=([vasp08_200k]=0-00:45:00 [vasp08_400k]=0-01:00:00)
for name in vasp08_200k vasp08_400k; do
    for v in ctrl rst100 lsfail; do
        id=$(SOLVER_OPTIONS_UPDATE="{$BASE${EXTRA[$v]}}" sbatch --parsable -p xeonmaxq --exclusive --ntasks=32 \
            --ntasks-per-socket=16 -J "kf-${name#vasp08_}-$v" -t "${LIMIT[$name]}" \
            --export=ALL,BCS=vasp,T=${T_END[$name]},DT=1e-3,THETA_SHIFT=0.01,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=1000,NUM_SNAPSHOTS=0,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$RUNS/predeform_${name}_qg_iterations/it1/${name}_predeformed_tagged.xdmf,INITIAL_STATE_RUN=${name}_qg_th051_dt1e-3,RUN_NAME=kspfix_${name#vasp08_}_qg_$v \
            jobs/aneurismFSI.sh)
        echo "$name $v $id"
    done
done
squeue -u "$USER" -o "%.10i %.9P %.20j %.8T %.10l %.20R"
