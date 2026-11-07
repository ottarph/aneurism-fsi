#!/bin/bash -l
# Run the aneurysm FSI problem with aneurismFSI.solve() on final_mesh_100k on one eX3 node, by default
# up to t = 1 with dt = 1e-4 and the direct (MUMPS LU) solver. Based on jobs/threeDfsi_c0ip.sh of
# fenicsx_fsi_solver.
#
#   sbatch jobs/aneurismFSI.sh
#
# The arguments of solve() are set below. Each can be overridden at submission without
# editing this file, e.g. a restart, or a separate short run:
#   sbatch --export=ALL,RESTART=True jobs/aneurismFSI.sh
#   sbatch --export=ALL,RUN_NAME=aneurismFSI_100k_short,T=0.1 -t 0-01:00:00 jobs/aneurismFSI.sh
# Values are inserted as Python expressions: True/False, None, numbers or arithmetic.
#
# With INITIAL_STATE_RUN, a new run starts from the latest checkpoint of that earlier run, with
# its own DT, and only reads from the earlier run's directory. Such a run that stopped is resumed
# with RESTART=True, without INITIAL_STATE_RUN.
#
# SNAPSHOT_TIMES keeps the state at the time steps closest to these times, each in
# RUN_DIR/snapshots/t<t>, named by the time reached (see xfsi_solver.tools.checkpoint.SnapshotWriter),
# besides the restart checkpoints every CHECKPOINT_EVERY steps, which overwrite each other. Separate
# the times by spaces, since sbatch ends a variable of --export at a comma:
#   sbatch --export=ALL,SNAPSHOT_TIMES="0.2 0.4 0.6" jobs/aneurismFSI.sh
# A restart needs the same SNAPSHOT_TIMES to write the snapshots after its checkpoint. With
# INITIAL_STATE_SNAPSHOT, e.g. t0.4000, a new run starts from that snapshot of INITIAL_STATE_RUN
# instead of its latest checkpoint.
#
# SOLVER is direct (DEFAULT_DIRECT_SOLVER_OPTIONS, MUMPS LU), iterative
# (DEFAULT_ITERATIVE_SOLVER_OPTIONS, FGMRES with a Schur fieldsplit), which was slow on this mesh, or
# mumps_on_solid (MUMPS_ON_SOLID, the same with the velocity block split again into the solid dofs
# within MUMPS_SPHERE_MARGIN metres of the aneurysm sphere, by MUMPS LU, and the other solid dofs and
# the fluid dofs, each by block Jacobi with ILU; run with requires_v_sub_IS=True).
#
# PREDICT_DISPLACEMENTS sets the displacements from dt * v_old before each Newton solve, the default
# upstream; on 100k and 200k it saved at most 2 of about 36 Newton iterations in 10 steps at full load.
# GAMMA_REASSEMBLE=None reassembles the Jacobian in every Newton iteration. Its default here stays
# 0.2, as in upstream's job script, although solve() now defaults to 0.1, the best of upstream's
# runs of threeDfsi_simplified.
#
# Each run gets its own directory, RUN_DIR, in ~/aneurismFSI/runs, which holds the QoIs, the Newton
# log (one row per Newton iterate, see xfsi_solver.tools.newton_log), checkpoints, snapshots, VTX
# output, QoI figures and a record of the code version and arguments. The job log goes to
# ~/aneurismFSI/logs, which Slurm does not create: make it before the first submission,
#   mkdir -p ~/aneurismFSI/logs
#
# The mesh is not in git: copy new_meshes/final_mesh_100k_tagged.{xdmf,h5} to the checkout on eX3
# first. fenicsx_fsi_solver is not in git either: clone it to external/fenicsx_fsi_solver and check
# out the commit in external/external_commits.txt. The job refuses to run from another commit.
#
# FEniCSx and PETSc come from the Spack environment fenicsx-v011
# (https://github.com/finsberg/ex3-spack-envs/tree/main/fenicsx-v0.11), as for the 3d benchmark.
# xfsi_solver and the scripts here are imported from the checkouts through PYTHONPATH. The
# environment is built for x86_64_v3 (AVX2), which srl-login3 lacks, so check once on srl-login1
# or on a compute node (srun), after activating the environment as below, that everything it
# needs imports:
#   PYTHONPATH=/home/hellanottar/code/aneurism-fsi:/home/hellanottar/code/aneurism-fsi/external/fenicsx_fsi_solver/src \
#       python -c "import aneurismFSI, xfsi_solver.scripts.plot_qois, io4dolfinx, scifem"
#
# The mesh is small (87k cells), and MUMPS gains little from many ranks on it, so the job takes 32
# ranks, split evenly over the two sockets, and not the whole node. On a workstation, 24 ranks took
# about 1.5 s per step before the ramps end at t = 0.05 and about 2.2 s per step after, with the
# Jacobian reassembled in about 3% of the steps: estimated 5 to 7 h for the 10000 steps to t = 1,
# not yet measured on eX3 or with 32 ranks.
#SBATCH -J aneurism-fsi
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-socket=16
#SBATCH --hint=nomultithread
#SBATCH -t 0-12:00:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

# Before set -u, since the Spack shell setup may read unset variables
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011

set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
XFSI=$REPO/external/fenicsx_fsi_solver
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
RUN_NAME=${RUN_NAME:-aneurismFSI_final_mesh_100k}
RUN_DIR=$RUNS/$RUN_NAME
INITIAL_STATE_RUN=${INITIAL_STATE_RUN:-}
INITIAL_STATE_SNAPSHOT=${INITIAL_STATE_SNAPSHOT:-}
SNAPSHOT_TIMES=${SNAPSHOT_TIMES:-}

# Arguments of solve()
MESH=${MESH:-$REPO/new_meshes/final_mesh_100k_tagged.xdmf}
T=${T:-1.0}
DT=${DT:-0.0001}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-250}
VTX_SAVE_EVERY=${VTX_SAVE_EVERY:-None}
GAMMA_REASSEMBLE=${GAMMA_REASSEMBLE:-0.2}
PREDICT_DISPLACEMENTS=${PREDICT_DISPLACEMENTS:-True}
MAX_QUADRATURE_DEGREE=${MAX_QUADRATURE_DEGREE:-6}
MESH_MOTION_MAX_QUADRATURE_DEGREE=${MESH_MOTION_MAX_QUADRATURE_DEGREE:-6}
SOLVER=${SOLVER:-direct}
MUMPS_SPHERE_MARGIN=${MUMPS_SPHERE_MARGIN:-1.0e-3}
U_IN=${U_IN:-0.611}
P_IN_MAX=${P_IN_MAX:-5333.0}
T_RAMP_U=${T_RAMP_U:-0.05}
T_RAMP_P=${T_RAMP_P:-0.05}
RESTART=${RESTART:-False}
# A dict of PETSc options merged into those of SOLVER, e.g. SOLVER_OPTIONS_UPDATE='{"ksp_atol": 1e-7}'
SOLVER_OPTIONS_UPDATE=${SOLVER_OPTIONS_UPDATE:-}
# srun --cpu-bind. Where Slurm counts each hardware thread as a core (rome16q except n049), "cores"
# may put two ranks on one core; there, with --exclusive, bind to the first thread of each core
# instead, e.g. CPU_BIND=map_cpu:0,1,...,15.
CPU_BIND=${CPU_BIND:-cores}

# Only MUMPS_ON_SOLID splits the velocity block
REQUIRES_V_SUB_IS_ARG=
case $SOLVER in
    direct) SOLVER_OPTIONS=DEFAULT_DIRECT_SOLVER_OPTIONS ;;
    iterative) SOLVER_OPTIONS=DEFAULT_ITERATIVE_SOLVER_OPTIONS ;;
    mumps_on_solid)
        SOLVER_OPTIONS=MUMPS_ON_SOLID
        REQUIRES_V_SUB_IS_ARG="    requires_v_sub_IS=True,
    mumps_sphere_margin=$MUMPS_SPHERE_MARGIN,"
        ;;
    *)
        echo "SOLVER must be direct, iterative or mumps_on_solid, not $SOLVER" >&2
        exit 1
        ;;
esac
SOLVER_OPTIONS_ARG=$SOLVER_OPTIONS${SOLVER_OPTIONS_UPDATE:+ | $SOLVER_OPTIONS_UPDATE}

if [[ ! -f $MESH ]]; then
    echo "Mesh $MESH not found; copy it to the checkout first" >&2
    exit 1
fi

# The solver is tested against the pinned library commit only
PINNED=$(awk '$1 == "fenicsx_fsi_solver" {print $4}' "$REPO/external/external_commits.txt")
if [[ ! -d $XFSI ]] || [[ $(git -C "$XFSI" rev-parse HEAD) != "$PINNED" ]]; then
    echo "$XFSI is not at the pinned commit $PINNED of external/external_commits.txt" >&2
    exit 1
fi

INITIAL_STATE_DIR=None
if [[ -n $INITIAL_STATE_RUN ]]; then
    initial_state_path=$RUNS/$INITIAL_STATE_RUN/checkpoints
    if [[ -n $INITIAL_STATE_SNAPSHOT ]]; then
        initial_state_path=$RUNS/$INITIAL_STATE_RUN/snapshots/$INITIAL_STATE_SNAPSHOT
    fi
    if [[ ! -d $initial_state_path ]]; then
        echo "No checkpoints in $initial_state_path to start from" >&2
        exit 1
    fi
    INITIAL_STATE_DIR="\"$initial_state_path\""
elif [[ -n $INITIAL_STATE_SNAPSHOT ]]; then
    echo "INITIAL_STATE_SNAPSHOT needs INITIAL_STATE_RUN, the run whose snapshot to start from" >&2
    exit 1
fi

SNAPSHOT_DIR=None
SNAPSHOT_TIMES_TUPLE="()"
if [[ -n $SNAPSHOT_TIMES ]]; then
    for time in $SNAPSHOT_TIMES; do
        if [[ ! $time =~ ^[0-9.eE+-]+$ ]]; then
            echo "SNAPSHOT_TIMES must be numbers separated by spaces, not \"$SNAPSHOT_TIMES\"" >&2
            exit 1
        fi
    done
    SNAPSHOT_DIR="\"$RUN_DIR/snapshots\""
    # "0.2 0.4" -> (0.2,0.4,)
    SNAPSHOT_TIMES_TUPLE="($(echo $SNAPSHOT_TIMES | tr ' ' ','),)"
fi

# A fresh run must not overwrite an earlier one; a restart needs its checkpoints.
if [[ $RESTART == True ]]; then
    if [[ ! -d $RUN_DIR/checkpoints ]]; then
        echo "No checkpoints in $RUN_DIR to restart from" >&2
        exit 1
    fi
elif [[ -e $RUN_DIR ]]; then
    echo "$RUN_DIR exists; set RESTART=True or choose another RUN_NAME" >&2
    exit 1
fi

mkdir -p "$RUN_DIR"/{pv,qoi,checkpoints}
cd "$RUN_DIR"

# Every rank runs the call from -c; a script on stdin would only reach rank 0
PY=$(cat <<EOF
from aneurismFSI import $SOLVER_OPTIONS, solve

solve(
    mesh_path="$MESH",
    T=$T,
    dt_val=$DT,
    output_path="$RUN_DIR/pv/$RUN_NAME.bp",
    output_path_p="$RUN_DIR/pv/${RUN_NAME}_p.bp",
    qoi_path="$RUN_DIR/qoi/$RUN_NAME.txt",
    newton_log_path="$RUN_DIR/qoi/${RUN_NAME}_newton.txt",
    solver_options=$SOLVER_OPTIONS_ARG,
$REQUIRES_V_SUB_IS_ARG
    U_in=$U_IN,
    t_ramp_u=$T_RAMP_U,
    p_in_max=$P_IN_MAX,
    t_ramp_p=$T_RAMP_P,
    checkpoint_dir="$RUN_DIR/checkpoints",
    checkpoint_every=$CHECKPOINT_EVERY,
    vtx_save_every=$VTX_SAVE_EVERY,
    restart=$RESTART,
    initial_state_dir=$INITIAL_STATE_DIR,
    snapshot_dir=$SNAPSHOT_DIR,
    snapshot_times=$SNAPSHOT_TIMES_TUPLE,
    gamma_reassemble=$GAMMA_REASSEMBLE,
    predict_displacements=$PREDICT_DISPLACEMENTS,
    max_quadrature_degree=$MAX_QUADRATURE_DEGREE,
    mesh_motion_max_quadrature_degree=$MESH_MOTION_MAX_QUADRATURE_DEGREE,
)
EOF
)

# Record which code and arguments this run (or restart) used
{
    echo "=== job ${SLURM_JOB_ID:-none} on $(hostname), $(date -Iseconds), ${SLURM_NTASKS:-?} ranks"
    git -C "$REPO" log -1 --format="%H %s"
    git -C "$REPO" status --short
    echo "fenicsx_fsi_solver: $(git -C "$XFSI" log -1 --format="%H %s")"
    git -C "$XFSI" status --short
    echo "$PY"
} >> run_info.txt
echo "$PY"

# Plot the QoIs of the whole run (with any earlier restarts) into RUN_DIR/figures, as main() of
# aneurismFSI.py does. Run serially after the solve, since every rank of the solve would plot.
PLOT=$(cat <<EOF
from xfsi_solver.scripts.plot_qois import plot_run_qois

from aneurysm_qoi import ANEURYSM_QOI_LABELS

plot_run_qois(
    "$RUN_DIR/qoi/$RUN_NAME.txt",
    $T,
    qoi_labels=ANEURYSM_QOI_LABELS,
    reference_file=None,
    closeup_interval=(0.9 * $T, $T),
    figure_dir="$RUN_DIR/figures/${SLURM_JOB_NAME:-none}_${SLURM_JOB_ID:-none}",
)
EOF
)

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$REPO:$XFSI/src${PYTHONPATH:+:$PYTHONPATH}
# FFCx JIT cache on node-local disk, one per job
export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-${SLURM_JOB_ID:-none}
# InfiniBand (and shared memory on the node) through UCX
export OMPI_MCA_pml=ucx

# Slurm does not confine jobs to their cores (at least on defq), so mpirun's own binding may
# put the ranks on other jobs' cores and fill one socket first. srun binds them to the cores
# Slurm allocated, which --ntasks-per-socket splits over the sockets.
#
# Plot also after a failed solve, to see how far it got, but still let the job fail with it
status=0
srun --mpi=pmix --cpu-bind="$CPU_BIND" python -u -c "$PY" || status=$?

python -u -c "$PLOT"
exit $status
