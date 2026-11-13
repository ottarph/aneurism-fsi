#!/bin/bash -l
# Schur-complement approximation test on the theta = 0.51 qg failures, with direct solves inside, so that the
# approximation of S is the only one left in the preconditioner: MUMPS LU on the whole velocity block A, and
# MUMPS LU for the solve inside the S approximation. Outer FGMRES, upper Schur factorization, rtol 1e-4,
# max_it 200, as in MUMPS_ON_SOLID (SOLVER=iterative, so v is not split again). Same starts as the kspfix
# test (kspfix_submit.sh): 200k from t = 1.175 to 1.2 (failure at 1.183), 400k from t = 1.025 to 1.06
# (failure at 1.038). Variants:
#   selfp_lu  S ~ -B diag(A)^-1 G, LU on it
#   lsc_lu    LSC: S^-1 ~ (B G)^-1 B A G (B G)^-1 (pc_fieldsplit_schur_precondition self, fieldsplit_p_1 lsc),
#             LU on B G
#   lscd_lu   scaled LSC (pc_lsc_scale_diag: diag(A)^-1 in the commutator), LU inside
# QoIs only. Prints the job ids.
set -euo pipefail
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
RUNS=/home/hellanottar/aneurismFSI/runs
LU="pc_factor_mat_solver_type': 'mumps'"
V_LU="'fieldsplit_v_0_ksp_type': 'preonly', 'fieldsplit_v_0_pc_type': 'lu', 'fieldsplit_v_0_$LU"
COMMON="'ksp_monitor': None, $V_LU, 'fieldsplit_p_1_ksp_type': 'preonly'"
LSC="'pc_fieldsplit_schur_precondition': 'self', 'fieldsplit_p_1_pc_type': 'lsc', 'fieldsplit_p_1_lsc_ksp_type': 'preonly', 'fieldsplit_p_1_lsc_pc_type': 'lu', 'fieldsplit_p_1_lsc_$LU"
declare -A EXTRA=(
    [selfp_lu]="'pc_fieldsplit_schur_precondition': 'selfp', 'fieldsplit_p_1_pc_type': 'lu', 'fieldsplit_p_1_$LU"
    [lsc_lu]="$LSC"
    [lscd_lu]="$LSC, 'fieldsplit_p_1_pc_lsc_scale_diag': True"
)
declare -A T_END=([vasp08_200k]=1.2 [vasp08_400k]=1.06)
declare -A LIMIT=([vasp08_200k]=0-01:00:00 [vasp08_400k]=0-02:00:00)
for name in vasp08_200k vasp08_400k; do
    for v in selfp_lu lsc_lu lscd_lu; do
        id=$(SOLVER_OPTIONS_UPDATE="{$COMMON, ${EXTRA[$v]}}" sbatch --parsable -p xeonmaxq --exclusive --ntasks=32 \
            --ntasks-per-socket=16 -J "sc-${name#vasp08_}-$v" -t "${LIMIT[$name]}" \
            --export=ALL,BCS=vasp,T=${T_END[$name]},DT=1e-3,THETA_SHIFT=0.01,SOLVER=iterative,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=1000,NUM_SNAPSHOTS=0,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=$RUNS/predeform_${name}_qg_iterations/it1/${name}_predeformed_tagged.xdmf,INITIAL_STATE_RUN=${name}_qg_th051_dt1e-3,RUN_NAME=schur_${name#vasp08_}_qg_$v \
            jobs/aneurismFSI.sh)
        echo "$name $v $id"
    done
done
squeue -u "$USER" -o "%.10i %.9P %.22j %.8T %.10l %.20R"
