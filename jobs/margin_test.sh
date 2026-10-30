#!/bin/bash
# Submit the test of mumps_sphere_margin of MUMPS_ON_SOLID: 10 steps of dt = 1e-4 from the t = 1.0
# checkpoints of the 100k and 200k runs, with jobs/aneurismFSI.sh, one run per job. Compares the
# exact solve on all of the solid (a margin of 1 m, which leaves the other solid dofs, v_r, empty)
# with margins of 2, 1, 0.5 and 0 mm, against direct LU, and 1 mm with ksp_atol = snes_atol, all
# with Jacobi on v_r, the default when they ran (2026-10-29); then other preconditioners on v_r,
# after which block Jacobi with ILU(0) became the default. Each job
# takes whole rome16q nodes (one EPYC 7302P, 16 cores, 125 GB), 16 ranks per node, for timings
# undisturbed by other jobs. Summarize the runs with jobs/margin_test_summary.py. The runs predate
# the displacement prediction (2026-10-30), so they are submitted with PREDICT_DISPLACEMENTS=False.
#
#   bash jobs/margin_test.sh                 # print the sbatch commands
#   SUBMIT=1 bash jobs/margin_test.sh        # submit them
#   ONLY=pilot SUBMIT=1 bash jobs/margin_test.sh
#
# ONLY selects a stage: pilot (100k, margin 1 m, which is also a run of the 100k stage), 100k, 200k,
# ranks (200k on 2 nodes, margins 1 m and 1 mm) or r_pc (1 mm with other preconditioners on the
# other solid dofs); by default all but r_pc. A run whose directory exists is skipped, so the pilot
# is not run twice.
set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
PREFIX=${PREFIX:-mtest}
ONLY=${ONLY:-all}
SUBMIT=${SUBMIT:-0}
PARTITION=${PARTITION:-rome16q}
TIME_LIMIT=${TIME_LIMIT:-0-00:45:00}

# Slurm counts each hardware thread of rome16q as a core; CPUs k and k + 16 share a core.
CPU_BIND=map_cpu:$(seq -s, 0 15)

# Options of the other solid dofs, v_r, inside SOLVER_OPTIONS_UPDATE. With Jacobi, PETSc reports the
# sub_pc_type of the default block Jacobi as unused.
R=fieldsplit_v_0_fieldsplit_r_
JACOBI_ON_R="\"${R}pc_type\": \"jacobi\""

# submit MESH VARIANT NODES [VAR=VALUE ...]: one run of 10 steps from the mesh's t = 1.0
# checkpoint, named $PREFIX_<mesh>_<variant>_n<ranks>
submit() {
    local mesh=$1 variant=$2 nodes=$3
    shift 3
    local name=${PREFIX}_${mesh}_${variant}_n$((16 * nodes))
    if [[ -e $RUNS/$name ]]; then
        echo "# $name exists, skipped"
        return
    fi
    # Through the environment and --export=ALL, since --export=VAR=VALUE splits values at commas
    local vars=(
        RUN_NAME="$name" INITIAL_STATE_RUN=aneurismFSI_final_mesh_$mesh
        MESH="$REPO/new_meshes/final_mesh_${mesh}_tagged.xdmf" T=1.001 DT=0.0001 CHECKPOINT_EVERY=None
        CPU_BIND="$CPU_BIND" PREDICT_DISPLACEMENTS=False "$@"
    )
    # --ntasks-per-socket=16 of aneurismFSI.sh admits only n049, the one rome16q node that Slurm
    # describes as one socket of 16 cores; Slurm describes the others as 32 sockets of one core.
    local cmd=(
        env "${vars[@]}" sbatch -J "$name" -p "$PARTITION" --exclusive -N "$nodes" --ntasks=$((16 * nodes))
        --ntasks-per-node=16 --ntasks-per-socket=1 -t "$TIME_LIMIT" --export=ALL "$REPO/jobs/aneurismFSI.sh"
    )
    if [[ $SUBMIT == 1 ]]; then
        "${cmd[@]}"
    else
        printf '%q ' "${cmd[@]}"
        echo
    fi
}

# The margins, in metres, by variant name, with Jacobi on v_r
margin_runs() {
    local mesh=$1 jacobi="SOLVER_OPTIONS_UPDATE={$JACOBI_ON_R}"
    submit "$mesh" direct 1 SOLVER=direct
    submit "$mesh" m1m 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0 "$jacobi"
    submit "$mesh" m2mm 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=2.0e-3 "$jacobi"
    submit "$mesh" m1mm 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 "$jacobi"
    submit "$mesh" m0p5mm 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=5.0e-4 "$jacobi"
    submit "$mesh" m0mm 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=0.0 "$jacobi"
    submit "$mesh" m1mm_atol 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 \
        "SOLVER_OPTIONS_UPDATE={\"ksp_atol\": 1e-7, $JACOBI_ON_R}"
}

# 200k on 2 nodes, with Jacobi on v_r
rank_runs() {
    local jacobi="SOLVER_OPTIONS_UPDATE={$JACOBI_ON_R}"
    submit 200k m1m 2 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0 "$jacobi"
    submit 200k m1mm 2 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 "$jacobi"
}

# 1 mm with other preconditioners than Jacobi on the other solid dofs, v_r: MUMPS LU, the bound on
# what any of them can recover; block Jacobi with ILU(0); and SOR. Then ILU(0) with the smaller
# margins of 0.5 and 0 mm.
r_pc_runs() {
    local mesh=$1 r=$R
    local ilu="SOLVER_OPTIONS_UPDATE={\"${r}pc_type\": \"bjacobi\", \"${r}sub_pc_type\": \"ilu\"}"
    submit "$mesh" m1mm_rlu 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 \
        "SOLVER_OPTIONS_UPDATE={\"${r}pc_type\": \"lu\", \"${r}pc_factor_mat_solver_type\": \"mumps\"}"
    submit "$mesh" m1mm_rilu 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 "$ilu"
    submit "$mesh" m0p5mm_rilu 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=5.0e-4 "$ilu"
    submit "$mesh" m0mm_rilu 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=0.0 "$ilu"
    submit "$mesh" m1mm_rsor 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 \
        "SOLVER_OPTIONS_UPDATE={\"${r}pc_type\": \"sor\"}"
}

case $ONLY in
    pilot) submit 100k m1m 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0 "SOLVER_OPTIONS_UPDATE={$JACOBI_ON_R}" ;;
    100k | 200k) margin_runs "$ONLY" ;;
    r_pc)
        r_pc_runs 100k
        r_pc_runs 200k
        ;;
    ranks) rank_runs ;;
    all)
        margin_runs 100k
        margin_runs 200k
        rank_runs
        ;;
    *)
        echo "ONLY must be pilot, 100k, 200k, ranks, r_pc or all, not $ONLY" >&2
        exit 1
        ;;
esac
