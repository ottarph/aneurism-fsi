# Sourced by the full_5m_*.sh jobs: environment, run folder and helpers for VaSP's vaspx tools on cycle 2 of the 5M
# run (t = 0.951 to 1.902, 1,902 steps at 2 kHz), with the settings used on the 800k twin's cycle 2.
set -u
E=$HOME/miniforge3/envs/vasp-fx
T=$HOME/aneurismFSI_vasp/tools
# The venv adds io4dolfinx, scifem and fenicsx-compat, and VaSP (e5e8be8 with vasp-e5e8be8-empty-read.patch, through a
# .pth); DOLFINx 0.12 was built on the workstation and copied into the env, with its RPATHs, hence LD_LIBRARY_PATH.
export PATH=$T/vasp-fx-venv/bin:$E/bin:$PATH LD_LIBRARY_PATH=$E/lib/python3.13/site-packages/basix/lib:$E/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/$USER-mpl-$SLURM_JOB_ID
# On D1 (BeeGFS): parallel HDF5 writes fail on /home, which is NFS (ROMIO requires MPI_File_sync).
V=/global/D1/homes/hellanottar/aneurismFSI_vasp/aneurism_5M_qg_cycle2
F=$V/vaspx
P=$F/postprocessing
mkdir -p $P $MPLCONFIGDIR
R="--folder $F --input $(cat $F/inputs.txt | tr '\n' ' ') -st 0.951 -et 1.902"
FEM="python -m vasp.postprocessing.postprocessing_fenicsx"
PV="$HOME/opt/ParaView-6.2.0-MPI-Linux-Python3.12-x86_64/bin/pvbatch --force-offscreen-rendering"
# MPICH's mpirun doesn't bind ranks to cores, so tools started side by side share the node's cores. It must fork its
# ranks here rather than start them through an srun step: the first step takes the whole allocation, and a second
# mpirun then waits ("step creation still disabled") until it ends.
export HYDRA_LAUNCHER=fork
echo "$SLURM_JOB_NAME on $(hostname): $(free -g | awk '/Mem/{print $2}') GB, python $(which python)"
( while sleep 60; do echo "$(date +%T) $(free -g | awk '/Mem/{print $3}') GB used"; done ) \
    > $V/mem_$SLURM_JOB_NAME.txt &
# Out of the job table, so that the jobs' "wait" doesn't wait for this endless loop too (it did, until the time limit).
SAMPLER=$!
disown
trap "kill $SAMPLER" EXIT

# run <name> <command...>: log to $P/log_<name>.txt, report the exit status and wall time, and return the status.
run() {
    local name=$1; shift
    local t0=$(date +%s)
    echo "$(date +%T) $name: start"
    "$@" > $P/log_$name.txt 2>&1
    local status=$?
    echo "$(date +%T) $name: exit $status, $(( $(date +%s) - t0 )) s"
    return $status
}

# spectra <q> [options]: spectrograms and spectrum of q in the twin's sphere, with 9 windows over the cycle (256
# samples, 0.128 s, at 2 kHz; the twin had 7 windows of 512 samples, 0.205 s, at 2.5 kHz).
spectra() {
    local q=$1; shift
    local m=vasp.postprocessing.postprocessing_h5py.vtkhdf_spectra
    for t in main_spectrograms main_spectrum; do
        run ${t}_$q python -c "from $m import $t; $t()" $R --fsi-region 0.024 0.02 0.03 0.008 \
            --num-windows-per-sec 6 -q $q "$@"
    done
}

# frames <n> <first frame> <frames per process> <pvbatch script and arguments...>: one pvbatch per process, each
# rendering every 2nd step (1 ms per frame) of its part of the cycle, numbered on from <first frame>.
frames() {
    local n=$1 k0=$2 c=$3; shift 3
    for j in $(seq 0 $(( n - 1 ))); do
        local k=$(( k0 + j * c ))
        local s=$(python -c "print(f'{0.951 + 0.001 * $k:.4f}')") e=$(python -c "print(f'{0.951 + 0.001 * ($k + $c - 1) + 1e-4:.4f}')")
        $PV "$@" --start $s --end $e --stride 2 --first-frame $k &
    done
    wait
}
