#!/bin/bash -l
# v_f preconditioner test: restart the crashed 800k generator-scale main run (vasp08_800k_qg_dt1e-3,
# crashed at t = 0.204 with FGMRES at 200) from its latest checkpoint (t = 0.2) and run to T = 0.26 with
# different preconditioners on the fluid velocity block of MUMPS_ON_SOLID. Same settings as job 1484136
# otherwise. Prints the job ids.
module load slurm >/dev/null 2>&1
cd ~/code/aneurism-fsi
F=fieldsplit_v_0_fieldsplit_f_
declare -A OPTS
OPTS[base]=''
OPTS[lu]="{'${F}pc_type': 'lu', '${F}pc_factor_mat_solver_type': 'mumps'}"
OPTS[asm]="{'${F}pc_type': 'asm', '${F}pc_asm_overlap': 2, '${F}sub_pc_type': 'ilu', '${F}sub_pc_factor_levels': 1}"
OPTS[gamg]="{'${F}' + k: v for k, v in __import__('aneurismFSI').DEFAULT_V_OPTIONS.items()}"
OPTS[hyp]="{'${F}pc_type': 'hypre', '${F}pc_hypre_type': 'boomeramg'}"
OPTS[air]="{'${F}pc_type': 'hypre', '${F}pc_hypre_type': 'boomeramg', '${F}pc_hypre_boomeramg_restriction_type': 1, '${F}pc_hypre_boomeramg_grid_sweeps_down': 0, '${F}pc_hypre_boomeramg_grid_sweeps_up': 3, '${F}pc_hypre_boomeramg_postrelax': 'F,F,C', '${F}pc_hypre_boomeramg_relax_type_all': 'Jacobi', '${F}pc_hypre_boomeramg_strong_threshold': 0.5}"
OPTS[bjilu1]="{'${F}pc_type': 'bjacobi', '${F}sub_pc_type': 'ilu', '${F}sub_pc_factor_levels': 1}"
OPTS[asm1ilu0]="{'${F}pc_type': 'asm', '${F}pc_asm_overlap': 1, '${F}sub_pc_type': 'ilu', '${F}sub_pc_factor_levels': 0}"
for name in ${NAMES:-base asm gamg hyp air lu}; do
    limit=0-02:00:00
    [[ $name == lu ]] && limit=0-06:00:00
    SOLVER_OPTIONS_UPDATE=${OPTS[$name]} sbatch --parsable -p defq --exclusive --ntasks=56 --ntasks-per-socket=28 \
        -J vf-$name -t $limit \
        --export=ALL,BCS=vasp,T=0.26,DT=1e-3,SOLVER=mumps_on_solid,VTX_SAVE_EVERY=None,CHECKPOINT_EVERY=1000,Q_MEAN=3.57526e-06,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,MESH=/home/hellanottar/aneurismFSI/runs/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf,INITIAL_STATE_RUN=vasp08_800k_qg_dt1e-3,RUN_NAME=vftest_800k_qg_${name}${SUFFIX:-} \
        jobs/aneurismFSI.sh | sed "s/^/$name /"
done
