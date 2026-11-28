#!/bin/bash
# Submit the test of pin_v_r (aneurismFSI.solve; v = 0 on the solid dofs farther than mumps_sphere_margin from the
# elastic wall, v_r of MUMPS_ON_SOLID, never lifted) on eX3, with the "medium" Mooney-Rivlin wall (VaSP's
# predeform.py: C10 = 0, C01 = 0.02 MPa, C11 = 1.8 MPa, default D1) and its Robin outer wall (k_s = 1e5, c_s = 10),
# BCS=vasp on the real ramps (inflow 0.25 s, pressure 0.2 s), dt = 1e-4, 64 ranks on one node. Each run starts from a
# snapshot of an earlier run on eX3 (in ~/aneurismFSI/runs), which is not in git:
#
#   ends20_pin            rigid-ends mesh (vasp08_800k_ends_tagged), backflow beta = 1, 20 steps t = 0.050 -> 0.052
#                         from the t0.0500 snapshot of ends_bf1_800k (job 1540426), pin_v_r with the 1 mm margin.
#                         Reference: ends_bf1_blk_allsolid_newenv_timing{,2}_800k (MUMPS on all of the solid, jobs
#                         1540559 and 1540664, from ~/aneurismFSI/submit_ends_diag.sh on 47b4288, the same variables
#                         but MUMPS_SPHERE_MARGIN=1.0 and no PIN_V_R), and _base_ (ILU(0) on v_r) and _vr_lu_.
#   sphere20_<vrlu|pin|allsolid>
#                         sphere mesh (vasp08_800k_tagged, the wall clamped outside the FSI sphere), no backflow
#                         stabilisation, 20 steps t = 0.100 -> 0.102 from the t0.1000 snapshot of
#                         sphere_mr3_robin_ramp_vrlu_t006_800k (job 1538218): MUMPS LU on v_r (as 1538218), pin_v_r,
#                         or MUMPS on all of the solid (margin 1 m).
#   endsfull_pin          as ends20_pin, from the t0.1000 snapshot of ends_bf1_800k to t = 0.3 (the ramps end at
#                         0.25). Reference: ends_bf1_t01_800k (job 1540624, MUMPS on all of the solid, 47b4288).
#   spherefull_<pin|vrlu> as sphere20_pin or sphere20_vrlu, to t = 0.3. Reference: spherefull_vrlu, on the same code,
#                         env and node type, and sphere_mr3_robin_ramp_vrlu_t006_800k (job 1538218, MUMPS LU on v_r,
#                         3be8b71 on the old Spack env with the io4dolfinx 2.2 overlay), whose difference from
#                         spherefull_vrlu is that of the code and env alone. Both were run on genoaxq n021
#                         (PARTITION_ARGS="-p genoaxq --exclusive").
#
# The timing runs (ends20, sphere20) take a whole defq node (n003 unless PARTITION_ARGS says otherwise), one after
# the other with AFTER, so that they compare. Runs from the worktree ~/code/aneurism-fsi-pin-vr (REPO), whose
# aneurismFSI.py and jobs/fsi/aneurismFSI.sh must be those of 22c1208 (up to whitespace) (solver 3e16011, Spack env
# fenicsx-v011-25112026, through that job script). Summarize the logs with jobs/experiments/pin_v_r_summary.py,
# and check the snapshots (v_r held, how much it moves when free, pin against free) with pin_v_r_check.py.
#
#   bash jobs/experiments/pin_v_r.sh <variant>                       # print the sbatch command
#   SUBMIT=1 [AFTER=<job>] [TAG=<word>] bash jobs/experiments/pin_v_r.sh <variant>
set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
REPO=${REPO:-$HOME/code/aneurism-fsi-pin-vr}
CODE=22c1208
if ! git -C "$REPO" diff --quiet -w --ignore-blank-lines "$CODE" HEAD -- aneurismFSI.py jobs/fsi/aneurismFSI.sh; then
    echo "$REPO differs from $CODE in aneurismFSI.py or jobs/fsi/aneurismFSI.sh" >&2
    exit 1
fi
variant=${1:?give ends20_pin, sphere20_<vrlu|pin|allsolid>, endsfull_pin or spherefull_<pin|vrlu>}

margin=1.0e-3 pin=False update= snapshots=() time_limit=0-01:00:00
partition_default="-p defq -w n003 --exclusive"
case $variant in
    ends20_pin)
        run=ends_bf1_pin_vr${TAG:+_$TAG}_800k start=(ends_bf1_800k t0.0500) T=0.0520 pin=True
        mesh=vasp08_800k_ends_tagged backflow=1.0 ;;
    sphere20_vrlu | sphere20_pin | sphere20_allsolid)
        run=sphere_pin_cmp_${variant#sphere20_}${TAG:+_$TAG}_800k start=(sphere_mr3_robin_ramp_vrlu_t006_800k t0.1000)
        T=0.1020 mesh=vasp08_800k_tagged backflow=0.0 ;;
    endsfull_pin)
        run=ends_bf1_pin_vr_t01${TAG:+_$TAG}_800k start=(ends_bf1_800k t0.1000) T=0.3 pin=True
        mesh=vasp08_800k_ends_tagged backflow=1.0 snapshots=('SNAPSHOT_TIMES=0.15 0.2 0.25 0.3')
        time_limit=0-12:00:00 partition_default="-p milanq --exclusive" ;;
    spherefull_pin | spherefull_vrlu)
        name=sphere_pin_vr_t01
        [[ $variant == spherefull_vrlu ]] && name=sphere_vrlu_t01
        run=$name${TAG:+_$TAG}_800k start=(sphere_mr3_robin_ramp_vrlu_t006_800k t0.1000) T=0.3
        mesh=vasp08_800k_tagged backflow=0.0 snapshots=('SNAPSHOT_TIMES=0.15 0.2 0.25 0.3')
        time_limit=0-08:00:00 partition_default="-p milanq --exclusive" ;;
    *) echo "unknown variant $variant" >&2; exit 1 ;;
esac
case $variant in
    sphere20_vrlu | spherefull_vrlu)
        update='{"fieldsplit_v_0_fieldsplit_r_pc_type": "lu", "fieldsplit_v_0_fieldsplit_r_pc_factor_mat_solver_type": "mumps"}' ;;
    sphere20_pin | spherefull_pin) pin=True ;;
    sphere20_allsolid) margin=1.0 ;;
esac
[[ ${#snapshots[@]} -eq 0 ]] && snapshots=(NUM_SNAPSHOTS=0)

vars=(
    MPLCONFIGDIR="$HOME/.cache/matplotlib"
    REPO="$REPO"
    RUN_NAME="$run" INITIAL_STATE_RUN="${start[0]}" INITIAL_STATE_SNAPSHOT="${start[1]}" T="$T"
    "${snapshots[@]}"
    MESH="$REPO/new_meshes/$mesh.xdmf"
    BCS=vasp
    VASP_FC_DIR="$HOME/aneurismFSI/vasp_fc"
    Q_MEAN=3.5753e-6
    SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}'
    ROBIN_K_S=1.0e5 ROBIN_C_S=10.0
    BACKFLOW_BETA=$backflow
    DT=1e-4 CHECKPOINT_EVERY=250 OUTPUT_EVERY=None
    SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=$margin
    PIN_V_R=$pin
    ${update:+"SOLVER_OPTIONS_UPDATE=$update"}
)
read -r -a partition_args <<< "${PARTITION_ARGS:-$partition_default}"
sbatch_args=(-J "pin_v_r_$variant" "${partition_args[@]}" --ntasks=64 --ntasks-per-socket=32 -t "$time_limit"
             --propagate=NONE)
[[ -n ${AFTER:-} ]] && sbatch_args+=(--dependency="afterany:$AFTER")
cmd=(env "${vars[@]}" sbatch --parsable --export=ALL "${sbatch_args[@]}" "$REPO/jobs/fsi/aneurismFSI.sh")
printf '%q ' "${cmd[@]}" >&2; echo >&2
if [[ ${SUBMIT:-0} == 1 ]]; then
    cd "$REPO"
    "${cmd[@]}"
fi
