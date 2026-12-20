#!/bin/bash
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time 08:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-b
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Cycle 2 of the 5M run, part B on n002 (64 cores): the hi-pass of d, the spectrograms of v, p and d, and the
# isosurface frames (|v| = 0.8 m/s, 952 frames of 1 ms, in 4 processes).
source $SLURM_SUBMIT_DIR/env_5m.sh  # submitted from the tools folder of the commit
( run hi_pass_d mpirun -n 32 $FEM.create_hi_pass_visualization $R -q d --bands 25 1000 --amplitude --window 100 \
      --points 0.0287731 0.0206753 0.0286068 --verbose ) &
( spectra v --min-color -20; spectra p ) &
( spectra d --min-color -40 --max-color -22 ) &
( export OMP_NUM_THREADS=6; mkdir -p $V/iso_animation
  run iso frames 4 0 238 $T/924e7fb/iso_animation.py $F $V/iso_animation/frames_0.8 ) &
wait
ls -la $P $P/hi_pass; ls $V/iso_animation/frames_0.8 | wc -l
