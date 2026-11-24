#!/bin/bash
# Submit the test of mumps_sphere_margin of MUMPS_ON_SOLID: 10 steps of dt = 1e-4 from the t = 1.0
# checkpoints of the 100k and 200k runs, with jobs/fsi/aneurismFSI.sh, one run per job. Compares the
# exact solve on all of the solid (a margin of 1 m, which leaves the other solid dofs, v_r, empty)
# with margins of 2, 1, 0.5 and 0 mm, against direct LU, and 1 mm with ksp_atol = snes_atol, all
# with Jacobi on v_r, the default when they ran (2026-10-29); then other preconditioners on v_r,
# after which block Jacobi with ILU(0) became the default. Each job
# takes whole rome16q nodes (one EPYC 7302P, 16 cores, 125 GB), 16 ranks per node, for timings
# undisturbed by other jobs. Summarize the runs with jobs/experiments/margin_test_summary.py. The runs predate
# the displacement prediction (2026-10-30), so they are submitted with PREDICT_DISPLACEMENTS=False.
#
#   bash jobs/experiments/margin_test.sh                 # print the sbatch commands
#   SUBMIT=1 bash jobs/experiments/margin_test.sh        # submit them
#   ONLY=pilot SUBMIT=1 bash jobs/experiments/margin_test.sh
#
# ONLY selects a stage: pilot (100k, margin 1 m, which is also a run of the 100k stage), 100k, 200k,
# ranks (200k on 2 nodes, margins 1 m and 1 mm) or r_pc (1 mm with other preconditioners on the
# other solid dofs); by default all but r_pc. A run whose directory exists is skipped, so the pilot
# is not run twice.
#
# For the 600k and 800k meshes, which have no t = 1.0 checkpoints, two more stages, which all leaves
# out, with MUMPS_ON_SOLID at a margin of 1 mm:
#   warmup   600k and 800k from rest to t = 0.06, past the ramps of t = 0.05, each with 64 ranks on
#            one node of whichever of WARMUP_PARTITIONS has room first, with a checkpoint at the
#            end. Only the checkpoint is needed, not the timing, so by default (WARMUP_EXCLUSIVE=0)
#            they share their nodes with other jobs. The 400k run took about 37 min for these 600
#            steps on a whole defq node, at about 3.6 s per step during the ramps.
#   scaling  20 steps from each warm-up checkpoint on whole nodes of each partition in
#            SCALING_PARTITIONS, at half and all of its cores, and direct LU on 64 defq ranks as the
#            reference of the QoI differences. Submitted while its warm-up is queued or running,
#            a run waits for it to finish (--dependency=afterok).
#   telescope  as m1mm_defq of the scaling stage on 64 ranks, with the MUMPS solve of the solid dofs
#            near the sphere, v_s, through PCTELESCOPE on 64 / f of them, for f in TELESCOPE_FACTORS.
#            MUMPS spreads its work over all ranks of its communicator, however few of them own the
#            rows of v_s, and with 64 ranks its forward and backward solves, one per FGMRES iteration,
#            may be mostly communication.
#   f_pc     as m1mm_defq of the scaling stage on 64 ranks, with one GAMG V-cycle on the fluid dofs,
#            v_f (DEFAULT_V_OPTIONS), in place of block Jacobi with ILU(0), for each of F_PC_MESHES.
#            Block Jacobi relies on the mass, rho_f / dt, dominating the fluid rows, which the
#            convection, U dt / h, erodes on finer meshes.
# The runs of the scaling, telescope and f_pc stages print PETSc's -log_view at the end. Like the
# margin tests, these stages first ran before the displacement prediction, so they are also submitted
# with PREDICT_DISPLACEMENTS=False.
# Shortly after the ramps, the 400k run took about 10% less time per step than from t = 0.1 on,
# so compare the times of these stages with each other rather than with the full runs.
#   ONLY=warmup SUBMIT=1 bash jobs/experiments/margin_test.sh
#   ONLY=scaling SUBMIT=1 bash jobs/experiments/margin_test.sh
#   ONLY=scaling SCALING_PARTITIONS="defq xeonmaxq" SUBMIT=1 bash jobs/experiments/margin_test.sh
#   ONLY=scaling SCALING_MESHES=600k SUBMIT=1 bash jobs/experiments/margin_test.sh
#   ONLY=telescope SUBMIT=1 bash jobs/experiments/margin_test.sh
#   ONLY=f_pc SUBMIT=1 bash jobs/experiments/margin_test.sh
# With EXCLUSIVE=0 they share their nodes with other jobs, which start sooner on busy partitions
# but time less reliably.
set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
LOGS=${LOGS:-/home/hellanottar/aneurismFSI/logs}
PREFIX=${PREFIX:-mtest}
ONLY=${ONLY:-all}
SUBMIT=${SUBMIT:-0}
PARTITION=${PARTITION:-rome16q}
TIME_LIMIT=${TIME_LIMIT:-0-00:45:00}
# milanq is left out by default, as its nodes were drained on 2026-10-30
SCALING_PARTITIONS=${SCALING_PARTITIONS:-defq xeonmaxq genoaxq}
SCALING_MESHES=${SCALING_MESHES:-600k 800k}
TELESCOPE_MESHES=${TELESCOPE_MESHES:-600k}
TELESCOPE_FACTORS=${TELESCOPE_FACTORS:-4 8 16}
F_PC_MESHES=${F_PC_MESHES:-800k}
# The partitions whose sockets hold 32 ranks each
WARMUP_PARTITIONS=${WARMUP_PARTITIONS:-defq,milanq,xeonmaxq,genoaxq}
WARMUP_EXCLUSIVE=${WARMUP_EXCLUSIVE:-0}
WARMUP_TIME_LIMIT=${WARMUP_TIME_LIMIT:-0-03:00:00}
# Direct LU on 800k may take most of it: 4.8 s per step on 200k, and its factorization grows faster
# than the mesh
SCALING_TIME_LIMIT=${SCALING_TIME_LIMIT:-0-01:30:00}
EXCLUSIVE=${EXCLUSIVE:-1}
WARMUP_T=0.06
SCALING_T=0.062

# Slurm counts each hardware thread of rome16q as a core; CPUs k and k + 16 share a core.
CPU_BIND=map_cpu:$(seq -s, 0 15)

# Options of the other solid dofs, v_r, inside SOLVER_OPTIONS_UPDATE. With Jacobi, PETSc reports the
# sub_pc_type of the default block Jacobi as unused.
R=fieldsplit_v_0_fieldsplit_r_
JACOBI_ON_R="\"${R}pc_type\": \"jacobi\""

# PETSc's -log_view, through the environment, since aneurismFSI.py prefixes the options of
# SOLVER_OPTIONS_UPDATE with solver_. It lumps the events of the MUMPS solve with those of the ILU
# of v_r and v_f, so MatSolve and MatLUFactorNum are of both.
LOG_VIEW=PETSC_OPTIONS=-log_view

# launch NAME COMMAND...: submit the run NAME by COMMAND, or print COMMAND, unless the run exists
launch() {
    local name=$1
    shift
    if [[ -e $RUNS/$name ]]; then
        echo "# $name exists, skipped"
        return
    fi
    if [[ $SUBMIT == 1 ]]; then
        "$@"
    else
        printf '%q ' "$@"
        echo
    fi
}

# submit MESH VARIANT NODES [VAR=VALUE ...]: one run of 10 steps from the mesh's t = 1.0
# checkpoint, named $PREFIX_<mesh>_<variant>_n<ranks>
submit() {
    local mesh=$1 variant=$2 nodes=$3
    shift 3
    local name=${PREFIX}_${mesh}_${variant}_n$((16 * nodes))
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
        --ntasks-per-node=16 --ntasks-per-socket=1 -t "$TIME_LIMIT" --export=ALL "$REPO/jobs/fsi/aneurismFSI.sh"
    )
    launch "$name" "${cmd[@]}"
}

# submit_node MESH VARIANT PARTITION RANKS TIME_LIMIT [VAR=VALUE ...]: one run on one node of a
# two-socket partition, its ranks split evenly over the sockets, named
# $PREFIX_<mesh>_<variant>_n<ranks>. The VAR=VALUE give its start and end, and DEPENDENCY, if set,
# an sbatch --dependency.
DEPENDENCY=
submit_node() {
    local mesh=$1 variant=$2 partition=$3 ranks=$4 time_limit=$5
    shift 5
    local name=${PREFIX}_${mesh}_${variant}_n${ranks}
    local vars=(
        RUN_NAME="$name" MESH="$REPO/new_meshes/final_mesh_${mesh}_tagged.xdmf" DT=0.0001
        PREDICT_DISPLACEMENTS=False "$@"
    )
    local cmd=(
        env "${vars[@]}" sbatch -J "$name" -p "$partition" -N 1 --ntasks="$ranks"
        --ntasks-per-socket=$((ranks / 2)) -t "$time_limit" --export=ALL
    )
    if [[ $EXCLUSIVE == 1 ]]; then
        cmd+=(--exclusive)
    fi
    if [[ -n $DEPENDENCY ]]; then
        cmd+=(--dependency="$DEPENDENCY")
    fi
    launch "$name" "${cmd[@]}" "$REPO/jobs/fsi/aneurismFSI.sh"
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

# From rest to t = 0.06 on one node of WARMUP_PARTITIONS, with checkpoints every 100 steps, the last
# at t = 0.06
warmup_run() {
    EXCLUSIVE=$WARMUP_EXCLUSIVE submit_node "$1" warmup "$WARMUP_PARTITIONS" 64 "$WARMUP_TIME_LIMIT" \
        SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 T=$WARMUP_T CHECKPOINT_EVERY=100
}

# The rank counts of the scaling stage on a partition: half and all of the cores of a node
partition_ranks() {
    case $1 in
        defq) echo 32 64 ;;
        milanq) echo 64 128 ;;
        xeonmaxq) echo 56 112 ;;
        genoaxq) echo 96 192 ;;
        *)
            echo "No rank counts for partition $1; add them to partition_ranks" >&2
            return 1
            ;;
    esac
}

# wait_for_warmup WARMUP: set DEPENDENCY to the job of the warm-up run WARMUP while it is queued or
# running, and fail if it has neither finished nor is in the queue, since the runs from it would
# find no checkpoint at t = 0.06.
wait_for_warmup() {
    local warmup=$1 job
    DEPENDENCY=
    if grep -qs "^Elapsed time:" "$LOGS/${warmup}"_*.txt; then
        return
    fi
    if command -v squeue >/dev/null; then
        job=$(squeue -h -u "$USER" -n "$warmup" -o %i | head -n 1)
        if [[ -n $job ]]; then
            DEPENDENCY=afterok:$job
            return
        fi
    elif [[ $SUBMIT != 1 ]]; then
        echo "# $warmup has not finished, and there is no squeue here to look for its job"
        return
    fi
    echo "$warmup has neither finished nor is it queued; submit it first with ONLY=warmup" >&2
    return 1
}

# 20 steps from the warm-up checkpoint at t = 0.06: direct LU on 64 defq ranks, and MUMPS_ON_SOLID
# at each rank count of each partition in SCALING_PARTITIONS
scaling_runs() {
    local mesh=$1 partition ranks
    local warmup=${PREFIX}_${mesh}_warmup_n64
    wait_for_warmup "$warmup"
    local start=(INITIAL_STATE_RUN="$warmup" T=$SCALING_T CHECKPOINT_EVERY=None "$LOG_VIEW")
    submit_node "$mesh" direct defq 64 "$SCALING_TIME_LIMIT" SOLVER=direct "${start[@]}"
    for partition in $SCALING_PARTITIONS; do
        for ranks in $(partition_ranks "$partition"); do
            submit_node "$mesh" "m1mm_$partition" "$partition" "$ranks" "$SCALING_TIME_LIMIT" \
                SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 "${start[@]}"
        done
    done
    DEPENDENCY=
}

# m1mm_defq of the scaling stage on 64 ranks, with MUMPS on v_s on 64 / f of them for each f in
# TELESCOPE_FACTORS, interlaced over both sockets (PCTELESCOPE's default). PETSc reports the
# pc_factor_mat_solver_type of MUMPS_ON_SOLID's v_s, which the telescope PC does not read, as unused.
telescope_runs() {
    local mesh=$1 factor s=fieldsplit_v_0_fieldsplit_s_
    local warmup=${PREFIX}_${mesh}_warmup_n64
    wait_for_warmup "$warmup"
    local start=(INITIAL_STATE_RUN="$warmup" T=$SCALING_T CHECKPOINT_EVERY=None "$LOG_VIEW")
    for factor in $TELESCOPE_FACTORS; do
        submit_node "$mesh" "m1mm_tele$factor" defq 64 "$SCALING_TIME_LIMIT" \
            SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 "${start[@]}" \
            "SOLVER_OPTIONS_UPDATE={\"${s}pc_type\": \"telescope\", \"${s}pc_telescope_reduction_factor\": $factor, \"${s}telescope_ksp_type\": \"preonly\", \"${s}telescope_pc_type\": \"lu\", \"${s}telescope_pc_factor_mat_solver_type\": \"mumps\"}"
    done
    DEPENDENCY=
}

# m1mm_defq of the scaling stage on 64 ranks, with GAMG on v_f by the options of DEFAULT_V_OPTIONS of
# aneurismFSI.py, which aggregates the nodes of v_f by its block size, with the translations as
# near-nullspace. PETSc reports the sub_pc_type of MUMPS_ON_SOLID's v_f, which GAMG does not read, as
# unused.
f_pc_runs() {
    local mesh=$1 f=fieldsplit_v_0_fieldsplit_f_
    local warmup=${PREFIX}_${mesh}_warmup_n64
    wait_for_warmup "$warmup"
    local start=(INITIAL_STATE_RUN="$warmup" T=$SCALING_T CHECKPOINT_EVERY=None "$LOG_VIEW")
    local gamg="\"${f}pc_type\": \"gamg\", \"${f}pc_gamg_threshold\": 0.01, \"${f}pc_gamg_reuse_interpolation\": True"
    local smoothing="\"${f}mg_levels_ksp_type\": \"richardson\", \"${f}mg_levels_ksp_max_it\": 3, \"${f}mg_levels_pc_type\": \"sor\", \"${f}mg_levels_pc_sor_omega\": 0.4"
    submit_node "$mesh" m1mm_fgamg defq 64 "$SCALING_TIME_LIMIT" \
        SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3 "${start[@]}" "SOLVER_OPTIONS_UPDATE={$gamg, $smoothing}"
    DEPENDENCY=
}

case $ONLY in
    pilot) submit 100k m1m 1 SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0 "SOLVER_OPTIONS_UPDATE={$JACOBI_ON_R}" ;;
    100k | 200k) margin_runs "$ONLY" ;;
    r_pc)
        r_pc_runs 100k
        r_pc_runs 200k
        ;;
    ranks) rank_runs ;;
    warmup)
        warmup_run 600k
        warmup_run 800k
        ;;
    scaling)
        # A partition without rank counts or a missing warm-up fails here, before anything is submitted
        for partition in $SCALING_PARTITIONS; do
            partition_ranks "$partition" >/dev/null
        done
        for mesh in $SCALING_MESHES; do
            wait_for_warmup "${PREFIX}_${mesh}_warmup_n64" >/dev/null
        done
        for mesh in $SCALING_MESHES; do
            scaling_runs "$mesh"
        done
        ;;
    telescope)
        for mesh in $TELESCOPE_MESHES; do
            wait_for_warmup "${PREFIX}_${mesh}_warmup_n64" >/dev/null
        done
        for mesh in $TELESCOPE_MESHES; do
            telescope_runs "$mesh"
        done
        ;;
    f_pc)
        for mesh in $F_PC_MESHES; do
            wait_for_warmup "${PREFIX}_${mesh}_warmup_n64" >/dev/null
        done
        for mesh in $F_PC_MESHES; do
            f_pc_runs "$mesh"
        done
        ;;
    all)
        margin_runs 100k
        margin_runs 200k
        rank_runs
        ;;
    *)
        echo "ONLY must be pilot, 100k, 200k, ranks, r_pc, warmup, scaling, telescope, f_pc or all, not $ONLY" >&2
        exit 1
        ;;
esac
