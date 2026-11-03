#!/bin/bash
# Submit the test of the Newton contraction of the restricted Jacobian J_0 under mesh refinement: 50
# steps of dt = 1e-4 from the t = 1.0 checkpoints of the full runs on final_mesh_{100k,200k,400k,
# 600k,800k}, with jobs/aneurismFSI.sh, one run per job. The production runs differ in their linear
# solver (MUMPS LU on 100k and 200k, MUMPS_ON_SOLID from 400k) and stop at the absolute tolerance
# snes_atol = 1e-7, which is looser on the finer meshes, and they reuse the Jacobian, so their
# iteration counts and assemblies do not show the contraction of J_0 itself. These runs match
# everything but the mesh:
#
# - MUMPS_ON_SOLID with a margin of 1 mm on every mesh, the FGMRES tolerance tightened to
#   ksp_rtol = 1e-6 so that the inexact solves stay well below the contraction (about 1e-2 in the
#   fresh J_0 iterations of 600k and 800k), and ksp_atol = 1e-20, since the Newton residuals now go
#   far below the default ksp_atol of 1e-8;
# - J_0 reassembled in every Newton iteration (GAMMA_REASSEMBLE=None), so the ratios of residuals are
#   those of J_0 and not of a reused Jacobian;
# - a relative Newton tolerance, snes_rtol = 1e-9 and snes_atol = 0, the same on every mesh;
# - no displacement prediction, as in the production runs, and the inflow speed U_in of each mesh's
#   own run (0.623 on 100k, 0.611 on the others). The first step still meets a jump of the state
#   (the checkpoints come with a plug inflow), and the summary leaves it out;
# - 64 ranks on one defq node for every mesh, as the full runs of 200k to 800k had.
#
#   bash jobs/contraction_test.sh                 # print the sbatch commands
#   SUBMIT=1 bash jobs/contraction_test.sh        # submit them
#   ONLY=100k SUBMIT=1 bash jobs/contraction_test.sh
#
# ONLY selects one mesh; by default all five. STEPS sets the number of steps (50), and PREDICT=True
# starts every step from the displacement prediction instead (to separate the first iteration's
# dependence on the interface increment). A run whose directory exists is skipped. Summarize the
# runs with jobs/contraction_test_summary.py. A test of two steps on 100k on 8 ranks of a workstation
# took about 20 s per step, with 3 and 5 Newton iterations and 22 to 26 FGMRES iterations per solve;
# the time limit of 3 h leaves room for 800k, at an estimated 1 to 1.5 min per step on 64 ranks.
set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
PREFIX=${PREFIX:-ctest}
ONLY=${ONLY:-all}
SUBMIT=${SUBMIT:-0}
PARTITION=${PARTITION:-defq}
NTASKS=${NTASKS:-64}
# Check against how the 64-rank full runs were submitted; aneurismFSI.sh asks for 16 per socket
NTASKS_PER_SOCKET=${NTASKS_PER_SOCKET:-32}
TIME_LIMIT=${TIME_LIMIT:-0-03:00:00}
STEPS=${STEPS:-50}
PREDICT=${PREDICT:-False}
# The end time as a number: aneurismFSI.sh inserts it into Python expressions such as 0.9 * $T
T_END=$(LC_ALL=C awk -v n="$STEPS" 'BEGIN { printf "%.4f", 1.0 + n * 1.0e-4 }')

# J_0 in every iteration, a relative tolerance on every mesh, and linear solves well below the
# contraction
OPTIONS='{"snes_rtol": 1e-9, "snes_atol": 0.0, "ksp_rtol": 1e-6, "ksp_atol": 1e-20}'

# submit MESH U_IN: one run of STEPS steps from the mesh's t = 1.0 checkpoint, named $PREFIX_<mesh>
submit() {
    local mesh=$1 u_in=$2
    local name=${PREFIX}_${mesh}
    if [[ -e $RUNS/$name ]]; then
        echo "# $name exists, skipped"
        return
    fi
    # Through the environment and --export=ALL, since --export=VAR=VALUE splits values at commas
    local vars=(
        RUN_NAME="$name" INITIAL_STATE_RUN=aneurismFSI_final_mesh_$mesh
        MESH="$REPO/new_meshes/final_mesh_${mesh}_tagged.xdmf" T="$T_END" DT=0.0001
        CHECKPOINT_EVERY=None SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 GAMMA_REASSEMBLE=None
        PREDICT_DISPLACEMENTS="$PREDICT" U_IN="$u_in" SOLVER_OPTIONS_UPDATE="$OPTIONS"
    )
    local cmd=(
        env "${vars[@]}" sbatch -J "$name" -p "$PARTITION" -N 1 --ntasks="$NTASKS"
        --ntasks-per-socket="$NTASKS_PER_SOCKET" -t "$TIME_LIMIT" --export=ALL "$REPO/jobs/aneurismFSI.sh"
    )
    if [[ $SUBMIT == 1 ]]; then
        "${cmd[@]}"
    else
        printf '%q ' "${cmd[@]}"
        echo
    fi
}

# U_in of each mesh's full run, from its run_info.txt
declare -A U_IN=([100k]=0.623 [200k]=0.611 [400k]=0.611 [600k]=0.611 [800k]=0.611)

case $ONLY in
    100k | 200k | 400k | 600k | 800k) submit "$ONLY" "${U_IN[$ONLY]}" ;;
    all)
        for mesh in 100k 200k 400k 600k 800k; do
            submit "$mesh" "${U_IN[$mesh]}"
        done
        ;;
    *)
        echo "ONLY must be 100k, 200k, 400k, 600k, 800k or all, not $ONLY" >&2
        exit 1
        ;;
esac
