#!/bin/bash
#SBATCH -p xeonmaxq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time 03:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-d
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Cycle 2 of the 5M run: the hi-pass of d again, alone and with the pilot's 64 ranks on n022. In full_5m_b.sh (32
# ranks on n002, beside the spectrograms and the isosurface frames) it read and filtered all steps, then hung
# while writing, without an error, until the time limit.
source $SLURM_SUBMIT_DIR/env_5m.sh  # submitted from the tools folder of the commit
rm -f $P/hi_pass/displacement_25_to_1000*
run hi_pass_d mpirun -n 64 $FEM.create_hi_pass_visualization $R -q d --bands 25 1000 --amplitude --window 100 \
    --points 0.0287731 0.0206753 0.0286068 --verbose
ls -la $P/hi_pass
