#!/bin/bash -l
# Damping test of the ~125 Hz mode at the generator's flow (caveat 28): vasp08_200k qg from t = 0 to T = 1.4
# (the mode grows from t ~ 1.0 at dt = 1e-3, theta = 0.501), against vasp08_200k_qg_dt1e-3 and _dt1e-4.
# Settings of 08's main_run (ILU(1) on v_f), QoIs only. defq, one node each.
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
export SOLVER_OPTIONS_UPDATE="{'fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels': 1}"
MESH=$RUNS/predeform_vasp08_200k_qg_iterations/it1/vasp08_200k_predeformed_tagged.xdmf
sub() {  # name dt theta_shift time_limit
    sbatch --parsable -p defq --exclusive --ntasks=32 --ntasks-per-socket=16 -J dmp-$1 -t $4 \
        --export=ALL,BCS=vasp,T=1.4,DT=$2,THETA_SHIFT=$3,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=100,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$MESH,RUN_NAME=damptest_200k_qg_$1 \
        jobs/aneurismFSI.sh | sed "s/^/$1 /"
}
sub th051_dt1e-3 1e-3 0.01 0-06:00:00
sub th055_dt1e-3 1e-3 0.05 0-06:00:00
sub th0501_dt2.5e-4 2.5e-4 0.001 0-16:00:00
