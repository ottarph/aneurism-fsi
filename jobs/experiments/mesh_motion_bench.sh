#!/bin/bash -l
# Benchmark the mesh motion of aneurismFSI.solve() alone with mesh_motion_bench.py: the direct solve
# that solve() uses, against CG with GAMG or BoomerAMG on the vector system, and with GAMG on one
# component applied to all three, each at the tolerances of RTOLS. The Dirichlet values come from the two
# checkpoints of the run CHECKPOINT_RUN, by default the 800k warm-up of jobs/experiments/margin_test.sh, so no
# flow is solved. On one whole defq node, as the 64-rank runs of margin_test.sh, so that the times
# compare with their -log_view.
#
#   sbatch jobs/experiments/mesh_motion_bench.sh
#   sbatch --export=ALL,MESH_NAME=600k,CHECKPOINT_RUN=mtest_600k_warmup_n64 jobs/experiments/mesh_motion_bench.sh
#   sbatch --export=ALL,VARIANTS=cg_gamg_block,RTOLS=1e-4 jobs/experiments/mesh_motion_bench.sh
#
# SNAPSHOT_RUN takes the Dirichlet values from the two snapshots of that run instead (RUN_DIR/snapshots/t*/, as
# NUM_SNAPSHOTS=2 of jobs/fsi/aneurismFSI.sh writes them), linked into RUN_DIR/mesh_motion_bench_input/, since each
# snapshot directory holds a checkpoint_0 of its own; jobs/experiments/mesh_motion_5m.sh uses it. The job ends with
# the peak memory (MaxRSS) of the bench's ranks from sacct, mostly that of the direct solve's factorization.
#SBATCH -J mesh-motion-bench
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-socket=32
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH -t 0-01:00:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

# Before set -u, since the Spack shell setup may read unset variables
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011-25112026

set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
XFSI=$REPO/external/fenicsx_fsi_solver
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
MESH_NAME=${MESH_NAME:-800k}
MESH=${MESH:-$REPO/new_meshes/final_mesh_${MESH_NAME}_tagged.xdmf}
CHECKPOINT_RUN=${CHECKPOINT_RUN:-mtest_${MESH_NAME}_warmup_n64}
SNAPSHOT_RUN=${SNAPSHOT_RUN:-}
SOLVES=${SOLVES:-20}
RTOLS=${RTOLS:-1e-3,1e-6}
VARIANTS=${VARIANTS:-cg_gamg,cg_gamg_block,cg_hypre}

if [[ -n $SNAPSHOT_RUN ]]; then
    CHECKPOINT_DIR=$RUNS/$SNAPSHOT_RUN/mesh_motion_bench_input
    mapfile -t snapshots < <(find "$RUNS/$SNAPSHOT_RUN/snapshots" -maxdepth 2 -path '*/t*/checkpoint_*' | sort)
    if [[ ${#snapshots[@]} != 2 ]]; then
        echo "Need two snapshots in $RUNS/$SNAPSHOT_RUN/snapshots, found ${#snapshots[@]}" >&2
        exit 1
    fi
    rm -rf "$CHECKPOINT_DIR"
    mkdir -p "$CHECKPOINT_DIR"
    for i in 0 1; do
        name=$(basename "${snapshots[i]}")
        ln -s "${snapshots[i]}" "$CHECKPOINT_DIR/checkpoint_$i.${name#*.}"
    done
else
    CHECKPOINT_DIR=$RUNS/$CHECKPOINT_RUN/checkpoints
fi
if [[ ! -d $CHECKPOINT_DIR ]]; then
    echo "No checkpoints in $CHECKPOINT_DIR" >&2
    exit 1
fi

echo "=== job ${SLURM_JOB_ID:-none} on $(hostname), $(date -Iseconds), ${SLURM_NTASKS:-?} ranks"
git -C "$REPO" log -1 --format="%H %s"
echo "fenicsx_fsi_solver: $(git -C "$XFSI" log -1 --format="%H %s")"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$REPO:$XFSI/src${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-${SLURM_JOB_ID:-none}
export OMPI_MCA_pml=ucx
# HAN aborts multi-node runs in MPI_Finalize (see jobs/fsi/aneurismFSI.sh)
export OMPI_MCA_coll=^han

srun --mpi=pmix --cpu-bind=cores python -u "$REPO/mesh_motion_bench.py" "$MESH" "$CHECKPOINT_DIR" \
    --solves "$SOLVES" --rtols "$RTOLS" --variants "$VARIANTS"

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    echo "Peak memory of the bench (the job step above), per rank:"
    sacct -j "$SLURM_JOB_ID" --format=JobID,MaxRSS,MaxRSSTask,AveRSS,Elapsed --units=G || true
fi
