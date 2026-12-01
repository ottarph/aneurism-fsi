#!/usr/bin/env bash
#SBATCH --job-name=vs-phase-128
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --ntasks-per-socket=64
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --propagate=NONE
#SBATCH --time=02:00:00
#SBATCH --output=/home/hellanottar/aneurismFSI/logs/%x_%j.txt

set -eo pipefail
mode=${1:-}
root=${2:?Pass the absolute experiment directory}
cd "$root"
[[ ${SLURM_JOB_NUM_NODES:-} == 1 && ${SLURM_NTASKS:-} == 128 ]]
source /etc/profile
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011-25112026
set -u

export PYTHONPATH="$root/src:$root/solver/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMPI_MCA_pml=ucx OMPI_MCA_coll=^han
export XDG_CACHE_HOME="/tmp/$USER/fenics-cache-$SLURM_JOB_ID"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$HOME/.cache/matplotlib}"
python -c 'import matplotlib.font_manager'

mesh="$root/inputs/vasp08_800k_ends_tagged.xdmf"
initial="$root/initial"
seed="$root/runs/continuation"
partition="$root/partition-128"

check_checkpoint() {
    if [[ ! -s "$1/checkpoint_0.vtkhdf" && ! -s "$1/checkpoint_1.vtkhdf" ]]; then
        echo "No checkpoint in $1" >&2
        exit 1
    fi
}

run_case() {
    local name=$1 pc=$2 start=$3 steps=$4
    shift 4
    local output="$root/runs/$name"
    if [[ $mode != continue-resume && -e $output ]]; then
        echo "$output already exists" >&2
        exit 1
    fi
    mkdir -p "$output"
    local -a run=(python -u "$root/src/jobs/experiments/vs_preconditioners.py" fsi "$output"
        --mesh "$mesh" --coefficients-dir "$root/inputs" --partition "$partition"
        --pc "$pc" --start-time "$start" --steps "$steps" "$@")
    {
        printf 'job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)"
        printf '%q ' "${run[@]}"
        printf '\n'
        cat "$root/source-revisions.txt"
    } >> "$output/run_info.txt"
    echo "=== $name ==="
    PETSC_OPTIONS="-log_view :$output/petsc-$SLURM_JOB_ID.log" \
        srun --mpi=pmix --cpu-bind=cores bash -c '
            output=$1
            job=$2
            shift 2
            exec /usr/bin/time -f "%M" -o "$output/rss-$job-$SLURM_PROCID.kib" "$@"
        ' rank "$output" "$SLURM_JOB_ID" "${run[@]}"
}

case "$mode" in
    pilot)
        check_checkpoint "$initial"
        run_case pilot-mumps mumps 0.3000 20 --checkpoint "$initial"
        run_case pilot-asm asm-lu 0.3000 20 --checkpoint "$initial"
        ;;
    continue)
        check_checkpoint "$initial"
        run_case continuation mumps 0.3000 7400 --checkpoint "$initial" \
            --checkpoint-every 100 --snapshot-times 0.7500 1.0400
        ;;
    continue-resume)
        check_checkpoint "$seed/checkpoints"
        run_case continuation mumps 0.3000 7400 --restart \
            --checkpoint-every 100 --snapshot-times 0.7500 1.0400
        ;;
    compare)
        diastole="$seed/snapshots/t0.7500"
        systole="$seed/snapshots/t1.0400"
        check_checkpoint "$diastole"
        check_checkpoint "$systole"
        run_case diastole-asm asm-lu 0.7500 200 --checkpoint "$diastole"
        run_case diastole-mumps mumps 0.7500 200 --checkpoint "$diastole"
        run_case systole-mumps mumps 1.0400 200 --checkpoint "$systole"
        run_case systole-asm asm-lu 1.0400 200 --checkpoint "$systole"
        ;;
    *)
        echo "Use pilot, continue, continue-resume, or compare" >&2
        exit 2
        ;;
esac
