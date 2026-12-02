#!/usr/bin/env bash
#SBATCH --job-name=follower-nan-replay
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --ntasks-per-socket=64
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --propagate=NONE
#SBATCH --time=01:00:00
#SBATCH --output=/home/hellanottar/aneurismFSI/logs/%x_%j.txt

set -eo pipefail
root=${1:?Pass the absolute experiment directory}
name=${2:?Pass the name of the case, the folder under runs/}
shift 2  # further arguments go to follower_nan_replay.py and override the defaults below
cd "$root"
[[ ${SLURM_JOB_NUM_NODES:-} == 1 && ${SLURM_NTASKS:-} == 128 ]]
source /etc/profile
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011-25112026
set -u

export PYTHONPATH="$root/src:$root/solver/src:$root/src/jobs/experiments${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMPI_MCA_pml=ucx OMPI_MCA_coll=^han
export XDG_CACHE_HOME="/tmp/$USER/fenics-cache-$SLURM_JOB_ID"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$HOME/.cache/matplotlib}"
python -c 'import matplotlib.font_manager'

# Check physical cores explicitly because Slurm's core-binding request left the pilot ranks unbound.
mapfile -t rank_cores < <(
    lscpu -p=CPU,CORE,SOCKET,ONLINE | awk -F, '$4 == "Y" && !seen[$2 "," $3]++ { print $1 }'
)
[[ ${#rank_cores[@]} == 128 ]]
export VS_RANK_CORES="${rank_cores[*]}"
VS_BIND_AND_RUN=$(cat <<'PY'
import os
import runpy
import sys

from mpi4py import MPI

cpu = int(os.environ["VS_RANK_CPU"])
for entry in os.listdir("/proc/self/task"):
    try:
        os.sched_setaffinity(int(entry), {cpu})
    except ProcessLookupError:
        pass
comm = MPI.COMM_WORLD
cpus = comm.allgather(tuple(os.sched_getaffinity(0)))
if len(set(cpus)) != comm.size or any(len(c) != 1 for c in cpus):
    raise RuntimeError(f"Expected one distinct core per rank, got {cpus}")
if comm.rank == 0:
    print(f"Verified distinct CPU affinity for {comm.size} ranks", flush=True)
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
PY
)
export VS_BIND_AND_RUN

mesh="$root/inputs/vasp08_800k_ends_tagged.xdmf"
initial="$root/initial"
partition="$root/partition-128"
output="$root/runs/$name"
if [[ ! -s "$initial/checkpoint_0.vtkhdf" && ! -s "$initial/checkpoint_1.vtkhdf" ]]; then
    echo "No checkpoint in $initial" >&2
    exit 1
fi
restart=0
[[ " $* " == *" --restart "* ]] && restart=1
if [[ -e $output && $restart == 0 ]]; then
    echo "$output already exists" >&2
    exit 1
fi
start=(--checkpoint "$initial")
[[ $restart == 1 ]] && start=()  # the checkpoints in the output folder
mkdir -p "$output"
# Replay of the follower-load continuation (job 1548504, NaN residual at t = 0.8629) from its checkpoint at
# t = 0.86, with the same options, the same 128-rank partition and per-iterate diagnostics from t = 0.861.
run=("$root/src/jobs/experiments/follower_nan_replay.py" "$output"
    --mesh "$mesh" --coefficients-dir "$root/inputs" --partition "$partition" "${start[@]}"
    --pc asm-lu --start-time 0.8600 --steps 40 --interface-load follower
    --snes-atol-dimensionless 2e-6 --ksp-rtol 2e-4 --watch-from 0.8610 --dump-from 0.8627 "$@")
{
    printf 'job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)"
    printf '%s\n' "CPU map $VS_RANK_CORES"
    printf '%q ' python "${run[@]}"
    printf '\n'
    cat "$root/source-revisions.txt"
} >> "$output/run_info.txt"
PETSC_OPTIONS="-log_view :$output/petsc-$SLURM_JOB_ID.log" \
    srun --mpi=pmix --cpu-bind=cores bash -c '
        output=$1
        job=$2
        shift 2
        read -ra cores <<< "$VS_RANK_CORES"
        export VS_RANK_CPU="${cores[$SLURM_LOCALID]}"
        exec taskset -c "$VS_RANK_CPU" python -u -c "$VS_BIND_AND_RUN" "$@"
    ' rank "$output" "$SLURM_JOB_ID" "${run[@]}"
