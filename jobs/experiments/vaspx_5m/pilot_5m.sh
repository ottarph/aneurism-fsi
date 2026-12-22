#!/bin/bash
#SBATCH -p xeonmaxq
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --time 04:00:00
#SBATCH -J vaspx5m-pilot
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Pilot of VaSP's vaspx tools (fenicsx-refactor e5e8be8) on 50 steps of the 5M run, t = 1.2 to 1.2245 at 2 kHz:
# does each tool run on eX3, and what does it cost in time and memory. Ranks: 64 on n022's 112 cores (224 threads).
# VaSP carries a local one-line patch for empty reads on ranks that own no rows (vasp-e5e8be8-empty-read.patch here; local-empty-read.patch on eX3).
set -u
E=$HOME/miniforge3/envs/vasp-fx
T=$HOME/aneurismFSI_vasp/tools
# The venv adds io4dolfinx, scifem and fenicsx-compat, and VaSP (e5e8be8, through a .pth); DOLFINx 0.12 was built on the
# workstation and copied into the env, with RPATHs of the workstation, hence LD_LIBRARY_PATH.
export PATH=$T/vasp-fx-venv/bin:$E/bin:$PATH LD_LIBRARY_PATH=$E/lib/python3.13/site-packages/basix/lib:$E/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/$USER-mpl-$SLURM_JOB_ID
# On D1 (BeeGFS): parallel HDF5 writes fail on /home, which is NFS (ROMIO requires MPI_File_sync).
F=/global/D1/homes/hellanottar/aneurismFSI_vasp/aneurism_5M_qg_vaspx_pilot
P=$F/postprocessing
mkdir -p $P $MPLCONFIGDIR
I=$(cat $F/inputs.txt | tr '\n' ' ')
W="-st 1.2 -et 1.2245"
N=64
M="mpirun -n $N python -m vasp.postprocessing.postprocessing_fenicsx"
echo "node $(hostname), $(nproc) hardware threads, $(free -g | awk '/Mem/{print $2}') GB; python $(which python)"

# Memory: sample the node's used memory every 2 s; report the peak above the baseline per tool.
mem() { free -m | awk '/Mem/{print $3}'; }
run() {
    local name=$1; shift
    local base=$(mem) t0=$(date +%s) peak=0
    ( while sleep 2; do mem; done ) > $P/mem_$name.txt &
    local sampler=$!
    "$@" > $P/log_$name.txt 2>&1
    local status=$?
    kill $sampler
    peak=$(sort -n $P/mem_$name.txt | tail -1)
    echo "$name: exit $status, $(( $(date +%s) - t0 )) s, peak memory $(( (${peak:-$base} - base) / 1024 )) GB above baseline"
}

run hemo $M.compute_hemodynamics --folder $F --input $I $W
run stress $M.compute_stress_strain --folder $F --input $I $W
run hi_pass_d $M.create_hi_pass_visualization --folder $F --input $I $W -q d --bands 25 1000 --amplitude --window 20 \
    --points 0.0287731 0.0206753 0.0286068
run hi_pass_strain $M.create_hi_pass_visualization --folder $F --input $I $W -q strain --bands 25 1000 --amplitude \
    --window 20
C="from vasp.postprocessing.postprocessing_h5py.vtkhdf_spectra import main_spectrograms; main_spectrograms()"
run spectrogram_v python -c "$C" --folder $F --input $I $W --fsi-region 0.024 0.02 0.03 0.008 -q v --min-color -20

# ParaView, offscreen on the compute node: one isosurface frame and the hemodynamic-index maps.
PV=$HOME/opt/ParaView-6.2.0-MPI-Linux-Python3.12-x86_64/bin/pvbatch
run pv_iso $PV --force-offscreen-rendering $T/924e7fb/iso_animation.py $F $P/pv_iso --start 1.2 --end 1.2
run pv_hemo $PV --force-offscreen-rendering $T/924e7fb/hemo_maps.py $F $P/hemodynamic_indices.vtkhdf $P/pv_hemo
ls -la $P $P/*/ 2>/dev/null
