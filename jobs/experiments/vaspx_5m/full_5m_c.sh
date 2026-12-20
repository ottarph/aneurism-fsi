#!/bin/bash
#SBATCH -p defq,xeonmaxq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time 06:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-c
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Cycle 2 of the 5M run, part C, after A and B: wall maps of TAWSS and OSI, and the band-passed wall views of d and
# of strain (snapshots, and 952 frames of 1 ms each in 6 processes), with the twin's colour ranges.
source $SLURM_SUBMIT_DIR/env_5m.sh  # submitted from the tools folder of the commit
export OMP_NUM_THREADS=4
W=$T/924e7fb/wall_vibration.py
run hemo_maps $PV $T/924e7fb/hemo_maps.py $F $P/hemodynamic_indices.vtkhdf $V/hemo_maps
H=$P/hi_pass/displacement_25_to_1000.vtkhdf
( run wall_d_snapshots $PV $W $F $H $V/wall_vibration/snapshots --times 1.06 1.15 1.2576 1.4 --range 0 120
  run wall_d frames 6 0 159 $W $F $H $V/wall_vibration/frames --range 0 120 ) &
H=$P/hi_pass/GreenLagrangeStrain_25_to_1000.vtkhdf
( run wall_strain_snapshots $PV $W $F $H $V/wall_strain/snapshots --times 1.06 1.188 1.26 1.4 --range 0 3
  run wall_strain frames 6 0 159 $W $F $H $V/wall_strain/frames --range 0 3 ) &
wait
for d in wall_vibration wall_strain; do echo "$d: $(ls $V/$d/frames | wc -l) frames"; done
