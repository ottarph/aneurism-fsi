#!/bin/bash
#SBATCH -p xeonmaxq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time 10:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-a
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Cycle 2 of the 5M run, part A on n022 (112 cores): stress and strain, then their hi-pass; beside it the
# hemodynamic indices and WSS, then the WSS spectrogram.
source $SLURM_SUBMIT_DIR/env_5m.sh  # submitted from the tools folder of the commit
( run stress mpirun -n 56 $FEM.compute_stress_strain $R
  run hi_pass_strain mpirun -n 56 $FEM.create_hi_pass_visualization $R -q strain --bands 25 1000 --amplitude \
      --window 100 --verbose ) &
( run hemo mpirun -n 48 $FEM.compute_hemodynamics $R
  spectra wss ) &
wait
ls -la $P $P/hi_pass
