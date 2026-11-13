#!/bin/bash
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-socket=16
#SBATCH -t 0-00:30:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt
# Outlet backflow of saved states: sbatch -J <name> backflow_job.sh MESH STATE_DIR...
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011
set -euo pipefail
REPO=/home/hellanottar/code/aneurism-fsi
export PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src OMP_NUM_THREADS=1
export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-${SLURM_JOB_ID:-none}
srun --mpi=pmix python -u /home/hellanottar/aneurismFSI/backflow/backflow.py "$@"
