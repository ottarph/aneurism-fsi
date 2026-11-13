#!/bin/bash -l
# Exact Jacobian product prototype (DEBUG_EXACT_J in the debug copy of aneurismFSI.py): the KSP operator is
# J d + C M R d_v, which adds the dependence of the fluid terms on u_f through the mesh motion; the
# preconditioner is still built from J. Settings of the theta = 0.51 qg main runs (MUMPS_ON_SOLID, ILU(1) on
# v_f, GAMMA_REASSEMBLE 0.2), from the same checkpoints as the kspfix controls (kspfix_submit.sh): 200k from
# t = 1.175 to 1.2 (failed at 1.183), 400k from t = 1.025 to 1.06 (failed at 1.038).
#   all   every u_f-dependent term, momentum and continuity
#   two   mesh transport and pressure only
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
OPTS="{'fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels': 1, 'ksp_monitor': None}"
declare -A T_END=([vasp08_200k]=1.2 [vasp08_400k]=1.06)
declare -A LIMIT=([vasp08_200k]=0-01:00:00 [vasp08_400k]=0-01:30:00)
for spec in vasp08_200k:all vasp08_400k:all vasp08_200k:two; do
    name=${spec%%:*} mode=${spec##*:}
    id=$(REPO=/home/hellanottar/aneurismFSI/dpdebug/repo DEBUG_EXACT_J=$mode SOLVER_OPTIONS_UPDATE="$OPTS" \
        sbatch --parsable -p xeonmaxq --exclusive --ntasks=32 --ntasks-per-socket=16 \
        -J "ex-${name#vasp08_}-$mode" -t "${LIMIT[$name]}" \
        --export=ALL,BCS=vasp,T=${T_END[$name]},DT=1e-3,THETA_SHIFT=0.01,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=1000,NUM_SNAPSHOTS=0,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$RUNS/predeform_${name}_qg_iterations/it1/${name}_predeformed_tagged.xdmf,INITIAL_STATE_RUN=${name}_qg_th051_dt1e-3,RUN_NAME=exactj_${name#vasp08_}_qg_$mode \
        jobs/aneurismFSI.sh)
    echo "$name $mode $id"
done
