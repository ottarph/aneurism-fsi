#!/bin/bash -l
# Rerun the three generator-scale (qg) main runs of 08 at theta = 0.51 (THETA_SHIFT=0.01) instead of VaSP's
# 0.501, which lets the ~125 Hz mode grow in the second cycle at dt = 1e-3 (measurement-caveats.md, item 28;
# damping test 1485132-34: theta = 0.51 keeps the mode at the size of dt = 1e-4 and the window means within
# 1.5%). Otherwise the settings of main_run in jobs/vasp08_submit.sh, with ILU(1) on v_f as in 1484728-30.
# 200k and 400k on xeonmaxq (32 ranks, exclusive), 800k on defq (56 ranks, as 1484728). Prints the job ids.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
export SOLVER_OPTIONS_UPDATE="{'fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels': 1}"
sub() {  # name partition ranks time_limit
    local name=$1 part=$2 n=$3 limit=$4
    local id
    id=$(sbatch --parsable -p "$part" --exclusive --ntasks="$n" --ntasks-per-socket=$((n / 2)) \
        -J "v08-${name#vasp08_}-qg-th051" -t "$limit" \
        --export=ALL,BCS=vasp,T=1.902,DT=1e-3,THETA_SHIFT=0.01,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=1,CHECKPOINT_EVERY=25,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$RUNS/predeform_${name}_qg_iterations/it1/${name}_predeformed_tagged.xdmf,RUN_NAME=${name}_qg_th051_dt1e-3 \
        jobs/aneurismFSI.sh)
    echo "$name $id"
}
sub vasp08_200k xeonmaxq 32 0-08:00:00
sub vasp08_400k xeonmaxq 32 0-16:00:00
sub vasp08_800k defq 56 1-08:00:00
squeue -u "$USER" -o "%.10i %.9P %.24j %.8T %.10l %.20R"
