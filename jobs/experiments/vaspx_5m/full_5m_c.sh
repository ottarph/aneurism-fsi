#!/bin/bash
#SBATCH -p genoaxq
#SBATCH -N 1
#SBATCH -n 48
#SBATCH --time 06:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-c
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Cycle 2 of the 5M run, part C, renders with the twin's colour ranges: "sbatch full_5m_c.sh <maps|strain|d> ...".
# maps: wall maps of TAWSS and OSI (after A). strain, d: the band-passed wall view of strain (after A) or of d (after
# D), as snapshots and 952 frames of 1 ms each in 6 processes.
source $SLURM_SUBMIT_DIR/env_5m.sh  # submitted from the tools folder of the commit
export OMP_NUM_THREADS=4
W=$T/924e7fb/wall_vibration.py
wall() {  # wall <name> <file in hi_pass> <top of the colour range> <snapshot times...>
    local d=$V/$1 h=$P/hi_pass/$2 top=$3; shift 3
    run $(basename $d)_snapshots $PV $W $F $h $d/snapshots --times "$@" --range 0 $top
    run $(basename $d) frames 6 0 159 $W $F $h $d/frames --range 0 $top
    echo "$d: $(ls $d/frames | wc -l) frames"
}
for part in "$@"; do
    case $part in
        maps) run hemo_maps $PV $T/924e7fb/hemo_maps.py $F $P/hemodynamic_indices.vtkhdf $V/hemo_maps ;;
        strain) wall wall_strain GreenLagrangeStrain_25_to_1000.vtkhdf 3 1.06 1.188 1.26 1.4 ;;
        d) wall wall_vibration displacement_25_to_1000.vtkhdf 120 1.06 1.15 1.2576 1.4 ;;
        *) echo "unknown part $part" ;;
    esac
done
