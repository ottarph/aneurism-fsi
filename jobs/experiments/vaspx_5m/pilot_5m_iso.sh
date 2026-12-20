#!/bin/bash
#SBATCH -p xeonmaxq
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --time 01:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-pilot-iso
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# The isosurface part of the 5M pilot. --propagate=NONE: the login node's ulimit -v (16 GB, also the hard limit) is
# otherwise copied into the batch shell, and pvbatch ran out of address space loading the 5M mesh.
T=$HOME/aneurismFSI_vasp/tools
F=/global/D1/homes/hellanottar/aneurismFSI_vasp/aneurism_5M_qg_vaspx_pilot
PV=$HOME/opt/ParaView-6.2.0-MPI-Linux-Python3.12-x86_64/bin/pvbatch
export OMP_NUM_THREADS=8
echo "ulimit -v $(ulimit -v)"
/usr/bin/time -v $PV --force-offscreen-rendering $T/924e7fb/iso_animation.py $F $F/postprocessing/pv_iso \
    --start 1.2 --end 1.2015 2>&1 | grep -v "WARN\|^$\|libEGL\|MESA" | tail -25
