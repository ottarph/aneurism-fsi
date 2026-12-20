#!/bin/bash
# The cost of the mesh motion on the 5M mesh: MUMPS LU (the default of aneurismFSI.solve) against CG with GAMG,
# in two chained jobs of about half an hour each on one whole node, before the large run (jobs/aneurism_submit.sh).
# By default the node is xeonmaxq's n022 with all its 112 cores (56 per socket), since defq's four nodes were taken by
# long jobs on 2026-12-01; PARTITION=defq NTASKS=64 NTASKS_PER_SOCKET=32 runs it as the 5M smoke run and the cost
# estimates (all defq, 64 ranks). Both jobs take the same node type and ranks, so that the bench has the partition of
# the FSI run. At 800k, xeonmaxq with 56 ranks was about 1.5 times as fast as defq with 64.
#
#   bash jobs/experiments/mesh_motion_5m.sh            # print the sbatch commands only
#   SUBMIT=1 bash jobs/experiments/mesh_motion_5m.sh   # submit both
#
# 1. fsi    jobs/fsi/aneurismFSI.sh on the 5M mesh from rest, STEPS steps of dt = 1e-4 (default 20, t = 0.002), with
#           the large run's settings (the generator's flow, theta = 0.5 + dt, MUMPS_ON_SOLID, the three-term
#           Mooney-Rivlin wall of jobs/aneurism_submit.sh) and -log_view. Its "Mesh motion" stage gives the MUMPS
#           mesh motion inside the real run: the factorization in the first solve, then the time per solve (one
#           per Newton iteration). The detailed per-rank log goes to RUN_DIR/log_view_detail.txt. The run keeps
#           two snapshots (NUM_SNAPSHOTS=2, at STEPS/2 and STEPS) for the bench. It is also the first FSI run on
#           this mesh. It runs with SNES_ATOL_DIMENSIONLESS=1e-9, not the large run's 1e-6: from rest, the residual
#           at the first Newton iterate stays below the 1e-6 tolerance for many steps (1.5e-12 to 2.0e-11 against
#           2.5e-10 in the first three steps on final_mesh_100k), so Newton does no iteration, no mesh motion is
#           solved and u stays 0 (job 1549325 did no iteration in its first 10 steps on the 5M mesh). At 1e-9 each
#           step does one Newton iteration (checked on final_mesh_100k: 1 iteration and 14-15 FGMRES iterations per
#           step, residual down to about 1e-15), so one mesh-motion solve per step, and u is small (1e-14 m on 100k
#           at t = 3e-4) but not 0, which is all the bench needs.
# 2. bench  jobs/experiments/mesh_motion_bench.sh on the two snapshots, after job 1 succeeds: the mesh motion
#           alone on the same partition, direct against CG with GAMG on the x component (cg_gamg_block) and on the
#           vector system (cg_gamg), at RTOLS; then sacct's peak memory of its ranks.
#
# The mesh motion is linear with a fixed matrix, so the MUMPS solve costs the same at any state, and the iterations
# of CG at a relative tolerance do not depend on the size of the displacement: the steps at the start of the ramp
# measure the cost per solve as well as later ones would. What they do not give is the number of mesh-motion
# solves per step, one per Newton iteration, which at the start of the ramp is 1; take it from the 800k at qg and
# dt = 1e-4 (about 2.6-3.6 per step), or from the first day of the large run. The displacement changes faster
# relative to its size at the start of the ramp than later, which if anything favours the direct solve.
#
# Variables: MESH (default the optimized and retagged 5M mesh of the subdivided surface, new_meshes/
# aneurysm_5M_opt_ends_tagged.xdmf, with its .h5 and _tags.json), MESH_INFO (its _info.json from
# vasp-generate-mesh, for the generator's flow), RUN_NAME (default mmotion_5M), STEPS, RTOLS (default 1e-3,1e-5),
# VARIANTS (default cg_gamg_block,cg_gamg), PARTITION, NTASKS, NTASKS_PER_SOCKET, SUBMIT, REPO, RUNS. The default MESH
# and MESH_INFO (meshes/5M/aneurysm_5M/) are in the eX3 checkout only: they were deleted from the workstation on
# 2026-12-20. The mesh of the large run since 2026-12-04 is MESH=new_meshes/aneurysm_5M_sac_c063_predeformed_opt_tagged.xdmf
# with MESH_INFO=meshes/5M/aneurysm_5M_sac_c063/aneurysm_5M_sac_c063_info.json. Run it on an eX3 login node, in the checkout, with
# the mesh files copied there and the solver at the pinned commit (jobs/fsi/aneurismFSI.sh checks it).
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
RUNS=${RUNS:-$HOME/aneurismFSI/runs}
MESH=${MESH:-$REPO/new_meshes/aneurysm_5M_opt_ends_tagged.xdmf}
MESH_INFO=${MESH_INFO:-$REPO/meshes/5M/aneurysm_5M/aneurysm_5M_info.json}
RUN_NAME=${RUN_NAME:-mmotion_5M}
STEPS=${STEPS:-20}
RTOLS=${RTOLS:-1e-3,1e-5}
VARIANTS=${VARIANTS:-cg_gamg_block,cg_gamg}
PARTITION=${PARTITION:-xeonmaxq}
NTASKS=${NTASKS:-112}
NTASKS_PER_SOCKET=${NTASKS_PER_SOCKET:-56}
SUBMIT=${SUBMIT:-0}

if ((STEPS < 2 || STEPS % 2)); then
    echo "STEPS must be even and at least 2, not $STEPS" >&2
    exit 1
fi
missing=0
for file in "$MESH" "${MESH%.xdmf}.h5" "${MESH%.xdmf}_tags.json" "$MESH_INFO"; do
    if [[ ! -f $file ]]; then
        echo "$file not found" >&2
        missing=1
    fi
done
if [[ -e $RUNS/$RUN_NAME ]]; then
    echo "$RUNS/$RUN_NAME exists: choose another RUN_NAME" >&2
    missing=1
fi
if [[ $SUBMIT == 1 ]] && ((missing)); then
    exit 1
fi

DT=1e-4
T=$(LC_ALL=C awk -v n="$STEPS" -v dt="$DT" 'BEGIN { printf "%.10g", n * dt }')
NODE=(-p "$PARTITION" -N 1 --exclusive --ntasks="$NTASKS" --ntasks-per-socket="$NTASKS_PER_SOCKET" -t 0-01:00:00)

# Submit a job and print its id; in a dry run, print the command and a placeholder id
submit() {  # label, dependency or "", script, VAR=value ..., --, sbatch arguments ...
    local label=$1 dependency=$2 script=$3
    shift 3
    local vars=()
    while [[ $1 != -- ]]; do
        vars+=("$1")
        shift
    done
    shift
    local args=(--parsable --export=ALL -J "$RUN_NAME-$label" "$@")
    [[ -n $dependency ]] && args+=(--dependency="afterok:$dependency")
    local cmd=(env "${vars[@]}" sbatch "${args[@]}" "$REPO/$script")
    local id=$label
    if [[ $SUBMIT == 1 ]]; then
        id=$("${cmd[@]}")
        id=${id%%;*}
    fi
    {
        printf '%-6s %-10s' "$label" "$id"
        printf ' %q' "${cmd[@]}"
        echo
    } >&2
    echo "$id"
}

echo "=== $RUN_NAME: $STEPS steps of $DT on $MESH, then the mesh-motion bench on its snapshots; $PARTITION, $NTASKS ranks" >&2
fsi=$(submit fsi "" jobs/fsi/aneurismFSI.sh \
    REPO="$REPO" RUNS="$RUNS" MESH="$MESH" RUN_NAME="$RUN_NAME" \
    BCS=vasp THETA_SHIFT=None MESH_INFO="$MESH_INFO" VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc \
    SOLVER=mumps_on_solid SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}' \
    T="$T" DT="$DT" OUTPUT_EVERY=None CHECKPOINT_EVERY=None NUM_SNAPSHOTS=2 SNES_ATOL_DIMENSIONLESS=1e-9 \
    PETSC_OPTIONS="-log_view ::ascii_info,:$RUNS/$RUN_NAME/log_view_detail.txt:ascii_info_detail" \
    -- "${NODE[@]}")
submit bench "$fsi" jobs/experiments/mesh_motion_bench.sh \
    REPO="$REPO" RUNS="$RUNS" MESH="$MESH" SNAPSHOT_RUN="$RUN_NAME" SOLVES=$((STEPS / 2)) RTOLS="$RTOLS" \
    VARIANTS="$VARIANTS" \
    -- "${NODE[@]}" > /dev/null
