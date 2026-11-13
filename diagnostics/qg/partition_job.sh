#!/bin/bash -l
#SBATCH -p xeonmaxq
#SBATCH --exclusive
#SBATCH --ntasks=56
#SBATCH --ntasks-per-socket=28
#SBATCH -t 0-00:15:00
#SBATCH -J partition-800k
#SBATCH -o /home/hellanottar/aneurismFSI/logs/partition-800k_%j.txt
# Per-rank partition of the 800k qg mesh with 56 ranks, read as in aneurismFSI.solve (as job 1501181)
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMPI_MCA_pml=ucx
export PYTHONPATH=/home/hellanottar/code/aneurism-fsi
export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-$SLURM_JOB_ID
srun --mpi=pmix --cpu-bind=cores python -u /home/hellanottar/aneurismFSI/partition_counts.py \
    /home/hellanottar/aneurismFSI/runs/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf
set +e
exit 0
