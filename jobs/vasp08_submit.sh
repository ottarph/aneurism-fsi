#!/bin/bash -l
# Submit the run matrix of sub-project 08 (docs/vasp-integration/08-full-pipeline.md) on eX3: for each of the
# three meshes of jobs/vasp_generate_meshes.sh and each of two flow scales, the one-step pre-deformation
# (jobs/predeform_iterate.sh with N_ITER=2, so that X_1 is tagged and inflated once more to measure its error),
# then the two-cycle BCS=vasp run on X_1 at dt = 1e-3; and the 200k run at the generator's scale at dt = 1e-4.
# Run it on the login node, from the workstation:
#
#   ssh ex3-login1 'bash -l -s' < jobs/vasp08_submit.sh             # DRY_RUN=1 in front of bash to print only
#
# The meshes are expected in the checkout: meshes/vasp08/<name>/<name>.h5 with its _info.json and probe files,
# and new_meshes/<name>_tagged.{xdmf,h5} with _tags.json.
#
# The two scales of the mean flow (measurement-caveats.md, item 23), passed as Q_MEAN to both the inflation
# and the main run:
#   qv: VaSP's aneurysm.py, 1.25e-6 m^3/s.
#   qg: the mesh generator's, 0.31 m/s times the inlet area. vasp-generate-mesh writes inlet_area and
#       mean_flow_rate = 0.31 * inlet_area to _info.json in the units of the surface, mm^2 (so mean_flow_rate
#       is in m/s * mm^2 = 1e-6 m^3/s). The same value is in the _info.json of all three meshes, since it is
#       measured on the surface before meshing; that of vasp08_800k is used, in m^3/s.
#
# The inflations run on defq (2 x 32 cores per node), one node each, so that they run side by side; the main
# runs on xeonmaxq (n022, 2 x 56 cores), each --exclusive and after its inflation (afterok), with 32 ranks for
# 200k and 400k (as job 1482638) and 56 for 800k (the 800k solver tests: 56 ranks ran 20 steps in 132 s, 112
# in 129 s). Checkpoints every 0.025 s (25 or 250 steps), VTX every step at dt = 1e-3 and every 10 steps at
# dt = 1e-4, as in jobs 1482638 and 1482639 on final_mesh_200k. The dt = 1e-4 run, the longest, waits for the other main runs, so that they come first.
# SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}' is passed to the inflations only (07).
#
# At the generator's scale, the inflations reassemble the Jacobian in every Newton iteration
# (GAMMA_REASSEMBLE=None): with the default reuse, the inflation of vasp08_200k (job 1484079) failed at
# t = 0.15, before the pressure ramp, with FGMRES at its 200 iterations (max CFL about 98, max Re about 940
# at dt = 0.01), as one inflation of 07 did. The qg chain was then resubmitted alone, after the qv chain:
#
#   ssh ex3-login1 'SCALES=qg AFTER=<the 800k qv main run> bash -l -s' < jobs/vasp08_submit.sh
#
# SCALES picks the scales to submit; AFTER adds jobs that the dt = 1e-4 run waits for (afterany).
set -euo pipefail
module load slurm

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
VASP_FC_DIR=${VASP_FC_DIR:-/home/hellanottar/aneurismFSI/vasp_fc}
DRY_RUN=${DRY_RUN:-0}
SCALES=${SCALES:-qv qg}
AFTER=${AFTER:-}
cd "$REPO"

Q_GEN=$(python3 -c "import json; print(f\"{0.31 * json.load(open('meshes/vasp08/vasp08_800k/vasp08_800k_info.json'))['inlet_area'] * 1e-6:.5e}\")")
declare -A Q=([qv]=1.25e-6 [qg]=$Q_GEN)
echo "Q_MEAN: qv ${Q[qv]}, qg ${Q[qg]} m^3/s"

submit() {  # sbatch arguments; prints the job id
    if [[ $DRY_RUN == 1 ]]; then
        echo "sbatch $*" >&2
        echo "DRY$RANDOM"
    else
        sbatch --parsable "$@"
    fi
}

declare -A PD_RANKS=([vasp08_200k]=32 [vasp08_400k]=32 [vasp08_800k]=64)
declare -A PD_TIME=([vasp08_200k]=0-02:00:00 [vasp08_400k]=0-03:00:00 [vasp08_800k]=0-06:00:00)
declare -A RANKS=([vasp08_200k]=32 [vasp08_400k]=32 [vasp08_800k]=56)
declare -A TIME=([vasp08_200k]=0-08:00:00 [vasp08_400k]=0-16:00:00 [vasp08_800k]=1-12:00:00)
declare -A PD_GAMMA=([qv]=0.2 [qg]=None)
declare -A PD MAIN
for scale in $SCALES; do
    for name in vasp08_200k vasp08_400k vasp08_800k; do
        prefix=predeform_${name}_$scale
        n=${PD_RANKS[$name]}
        PD[$name.$scale]=$(SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}' submit -p defq --exclusive \
            --ntasks="$n" --ntasks-per-socket=$((n / 2)) -t "${PD_TIME[$name]}" -J "pd08-${name#vasp08_}-$scale" \
            --export=ALL,SOLVER=mumps_on_solid,GAMMA_REASSEMBLE="${PD_GAMMA[$scale]}",N_ITER=2,Q_MEAN="${Q[$scale]}",VASP_FC_DIR="$VASP_FC_DIR",IMAGED="$REPO/meshes/vasp08/$name/$name.h5",IMAGED_TAGGED="$REPO/new_meshes/${name}_tagged.xdmf",RUN_PREFIX="$prefix" \
            jobs/predeform_iterate.sh)
        echo "$prefix: ${PD[$name.$scale]}"
    done
done

main_run() {  # name scale dt vtx_save_every checkpoint_every extra sbatch arguments...
    local name=$1 scale=$2 dt=$3 vtx=$4 checkpoint=$5
    shift 5
    local n=${RANKS[$name]} run=${name}_${scale}_dt$dt
    local mesh=$RUNS/predeform_${name}_${scale}_iterations/it1/${name}_predeformed_tagged.xdmf
    local id
    id=$(submit -p xeonmaxq --exclusive --ntasks="$n" --ntasks-per-socket=$((n / 2)) -J "v08-${name#vasp08_}-$scale-$dt" \
        --export=ALL,BCS=vasp,T=1.902,DT="$dt",SOLVER=mumps_on_solid,VTX_SAVE_EVERY="$vtx",CHECKPOINT_EVERY="$checkpoint",Q_MEAN="${Q[$scale]}",VASP_FC_DIR="$VASP_FC_DIR",MESH="$mesh",RUN_NAME="$run" \
        "$@" jobs/aneurismFSI.sh)
    echo "$run: $id" >&2
    echo "$id"
}

for scale in $SCALES; do
    for name in vasp08_200k vasp08_400k vasp08_800k; do
        MAIN[$name.$scale]=$(main_run "$name" "$scale" 1e-3 1 25 -t "${TIME[$name]}" \
            --dependency=afterok:"${PD[$name.$scale]}")
    done
done
if [[ -n ${PD[vasp08_200k.qg]:-} ]]; then
    after=$AFTER
    for scale in $SCALES; do
        after+=${after:+:}${MAIN[vasp08_800k.$scale]}
    done
    main_run vasp08_200k qg 1e-4 10 250 -t 2-00:00:00 \
        --dependency=afterok:"${PD[vasp08_200k.qg]}",afterany:"$after" > /dev/null
fi

squeue -u "$USER" -o "%.10i %.9P %.22j %.8T %.10l %.20R" 2>/dev/null || true
