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
SOLVES=${SOLVES:-20}
RTOLS=${RTOLS:-1e-3,1e-6}
VARIANTS=${VARIANTS:-cg_gamg,cg_gamg_block,cg_hypre}

if [[ ! -d $RUNS/$CHECKPOINT_RUN/checkpoints ]]; then
    echo "No checkpoints in $RUNS/$CHECKPOINT_RUN" >&2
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

srun --mpi=pmix --cpu-bind=cores python -u "$REPO/mesh_motion_bench.py" "$MESH" "$RUNS/$CHECKPOINT_RUN/checkpoints" \
    --solves "$SOLVES" --rtols "$RTOLS" --variants "$VARIANTS"
