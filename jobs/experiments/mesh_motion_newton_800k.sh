#!/bin/bash
# Does an inexact mesh motion cost Newton or FGMRES iterations? The 800k rigid-ends mesh at full load, STEPS steps
# (default 100) of dt = 1e-4 from the t = 0.3 snapshot of ends_bf1_follower_rest_800k, once per mesh motion:
#
#   mumps        MUMPS LU on the x component for all three (the default of aneurismFSI.solve)
#   gamg_1e-3    CG with GAMG on the x component, applied to all three (cg_gamg_block of mesh_motion_bench.py),
#                rtol 1e-3: 2.0e-2 of the change of u_f per solve on the 5M mesh, 1.13 s against 1.99 s for MUMPS
#   gamg_1e-5    the same at rtol 1e-5: 1.4e-4, 1.81 s
#   mumps_pred   mumps with the displacement prediction, the reference for turning it off
#
# All but mumps_pred run with PREDICT_DISPLACEMENTS=False, which saves one mesh-motion solve per step (2.2 s on the
# 5M mesh; ~/fsi-library/topics/mesh-motion.md, "The aneurysm's harmonic mesh motion at 5M and 800k, MUMPS
# against CG with GAMG (2026-12-01)"). Each is an exclusive job on one node with
# -log_view, so the Mesh motion stage and the step times compare across them; Slurm runs them one after another.
# Compare the Newton iterations and FGMRES iterations per step, the step time, and the QoIs against mumps.
#
#   bash jobs/experiments/mesh_motion_newton_800k.sh            # print the sbatch commands only
#   SUBMIT=1 bash jobs/experiments/mesh_motion_newton_800k.sh   # submit
#
# The settings are those of the start run (qg, "medium" Mooney-Rivlin wall with VaSP's Robin outer wall, backflow
# beta 1, pin_v_r, follower load) with today's defaults (the block Newton test, snes_atol_dimensionless 1e-6), and
# the large run's theta = 0.5 + dt instead of the start run's 0.501. Variables: VARIANTS (default all four), STEPS,
# PREFIX (default mmnewton_800k), PARTITION, NTASKS, NTASKS_PER_SOCKET (default xeonmaxq, 112, 56), START_RUN,
# START_SNAPSHOT, MESH, SUBMIT, REPO, RUNS.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
RUNS=${RUNS:-$HOME/aneurismFSI/runs}
MESH=${MESH:-$REPO/new_meshes/vasp08_800k_ends_tagged.xdmf}
START_RUN=${START_RUN:-ends_bf1_follower_rest_800k}
START_SNAPSHOT=${START_SNAPSHOT:-t0.3000}
PREFIX=${PREFIX:-mmnewton_800k}
STEPS=${STEPS:-100}
VARIANTS=${VARIANTS:-mumps gamg_1e-3 gamg_1e-5 mumps_pred}
PARTITION=${PARTITION:-xeonmaxq}
NTASKS=${NTASKS:-112}
NTASKS_PER_SOCKET=${NTASKS_PER_SOCKET:-56}
SUBMIT=${SUBMIT:-0}

DT=1e-4
T0=${START_SNAPSHOT#t}
T=$(LC_ALL=C awk -v t0="$T0" -v n="$STEPS" -v dt="$DT" 'BEGIN { printf "%.10g", t0 + n * dt }')
NODE=(-p "$PARTITION" -N 1 --exclusive --ntasks="$NTASKS" --ntasks-per-socket="$NTASKS_PER_SOCKET" -t 0-01:00:00)

gamg_block() {  # rtol
    echo "{\"ksp_type\": \"cg\", \"ksp_rtol\": $1, \"ksp_atol\": 0.0, \"ksp_max_it\": 500, \"pc_type\": \"python\"," \
        "\"pc_python_type\": \"xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC\"," \
        "\"identical_interleaved_blocks_num\": 3, \"block_pc_type\": \"gamg\"}"
}

missing=0
for file in "$MESH" "${MESH%.xdmf}.h5" "${MESH%.xdmf}_tags.json"; do
    [[ -f $file ]] || { echo "$file not found" >&2; missing=1; }
done
[[ -d $RUNS/$START_RUN/snapshots/$START_SNAPSHOT ]] || { echo "$RUNS/$START_RUN/snapshots/$START_SNAPSHOT not found" >&2; missing=1; }
for variant in $VARIANTS; do
    [[ -e $RUNS/${PREFIX}_$variant ]] && { echo "$RUNS/${PREFIX}_$variant exists" >&2; missing=1; }
done
if [[ $SUBMIT == 1 ]] && ((missing)); then
    exit 1
fi

echo "=== $PREFIX: $STEPS steps of $DT from $START_RUN/$START_SNAPSHOT to t = $T; $PARTITION, $NTASKS ranks" >&2
for variant in $VARIANTS; do
    case $variant in
        mumps) vars=(PREDICT_DISPLACEMENTS=False MESH_MOTION_OPTIONS=None) ;;
        mumps_pred) vars=(PREDICT_DISPLACEMENTS=True MESH_MOTION_OPTIONS=None) ;;
        gamg_*) vars=(PREDICT_DISPLACEMENTS=False MESH_MOTION_OPTIONS="$(gamg_block "${variant#gamg_}")") ;;
        *) echo "Unknown variant $variant" >&2; exit 1 ;;
    esac
    run=${PREFIX}_$variant
    cmd=(env REPO="$REPO" RUNS="$RUNS" MESH="$MESH" RUN_NAME="$run"
        INITIAL_STATE_RUN="$START_RUN" INITIAL_STATE_SNAPSHOT="$START_SNAPSHOT"
        BCS=vasp THETA_SHIFT=None Q_MEAN=3.5753e-6 VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc
        SOLVER=mumps_on_solid SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}'
        ROBIN_K_S=1.0e5 ROBIN_C_S=10.0 BACKFLOW_BETA=1 INTERFACE_LOAD=follower PIN_V_R=True
        T="$T" DT="$DT" OUTPUT_EVERY=None CHECKPOINT_EVERY=None NUM_SNAPSHOTS=0 "${vars[@]}"
        PETSC_OPTIONS="-log_view ::ascii_info,:$RUNS/$run/log_view_detail.txt:ascii_info_detail"
        sbatch --parsable --export=ALL -J "$run" "${NODE[@]}" "$REPO/jobs/fsi/aneurismFSI.sh")
    id=$variant
    if [[ $SUBMIT == 1 ]]; then
        id=$("${cmd[@]}")
        id=${id%%;*}
    fi
    printf '%-11s %-10s' "$variant" "$id" >&2
    printf ' %q' "${cmd[@]}" >&2
    echo >&2
done
