#!/bin/bash
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-socket=4
#SBATCH -t 0-00:30:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt
# Cell shape and flow around a point: sbatch -J <name> cq_job.sh MESH CHECKPOINT_DIR X Y Z RADIUS DT
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011
set -euo pipefail
REPO=/home/hellanottar/code/aneurism-fsi
export PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src OMP_NUM_THREADS=1
export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-${SLURM_JOB_ID:-none}
srun --mpi=pmix python -u /home/hellanottar/aneurismFSI/backflow/cell_quality.py "$@"
