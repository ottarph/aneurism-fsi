#!/bin/bash -l
# Run jobs/experiments/vs_coarse_screen.py on eX3 on a saved solid velocity block, with as many ranks as the capture
# run had (pc_block_swap_twin.sh, variant capture), e.g. after capture job <id> of 64 ranks:
#   sbatch -p genoaxq -N 1 --exclusive --ntasks=64 --ntasks-per-socket=32 --dependency=afterok:<id> \
#       -J vs_coarse_screen_64 jobs/experiments/vs_coarse_screen.sh <RUNS>/<run>/solid_block [--pc NAME ...]
#SBATCH -J vs_coarse_screen
#SBATCH -N 1
#SBATCH --hint=nomultithread
#SBATCH -t 0-01:00:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011-25112026
set -euo pipefail
export OMP_NUM_THREADS=1
REPO=${REPO:-$HOME/code/aneurism-fsi}
echo "aneurism-fsi $(git -C "$REPO" rev-parse --short HEAD), job $SLURM_JOB_ID on $SLURMD_NODENAME, $SLURM_NTASKS ranks"
srun --mpi=pmix --cpu-bind=cores python -u "$REPO/jobs/experiments/vs_coarse_screen.py" "$@"
