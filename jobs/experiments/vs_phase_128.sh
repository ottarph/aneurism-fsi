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
[[ ${SLURM_JOB_NUM_NODES:-} == 1 ]]
ranks=${SLURM_NTASKS:?Request one MPI task per physical core}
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
if [[ ${#rank_cores[@]} != "$ranks" ]]; then
    echo "Expected one rank per physical core, got $ranks ranks for ${#rank_cores[@]} cores" >&2
    exit 1
fi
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
seed="$root/runs/continuation"
partition="$root/partition-$ranks"
rank_suffix=
if [[ $ranks != 128 ]]; then
    rank_suffix="-r$ranks"
fi
relaxed_tolerances=(--snes-atol-dimensionless 2e-6 --ksp-rtol 2e-4)
# Follower-load seed: a link to runs/continuation-follower of job 1551804 (follower load, split Newton 2e-7, from t = 0.3).
follower_seed="$root/seed-follower"

check_checkpoint() {
    if [[ ! -s "$1/checkpoint_0.vtkhdf" && ! -s "$1/checkpoint_1.vtkhdf" ]]; then
        echo "No checkpoint in $1" >&2
        exit 1
    fi
}

run_case() {
    local name=$1 pc=$2 start=$3 steps=$4
    shift 4
    local output="$root/runs/$name$rank_suffix"
    if [[ $mode != continue-resume && -e $output ]]; then
        echo "$output already exists" >&2
        return 1
    fi
    mkdir -p "$output" || return
    local -a run=("$root/launchers/jobs/experiments/vs_preconditioners.py" fsi "$output"
        --mesh "$mesh" --coefficients-dir "$root/inputs" --partition "$partition"
        --pc "$pc" --start-time "$start" --steps "$steps" "$@")
    {
        printf 'job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)"
        printf '%s\n' "CPU map $VS_RANK_CORES"
        printf '%q ' python "${run[@]}"
        printf '\n'
        cat "$root/source-revisions.txt" "${VS_LAUNCHER_MANIFEST:-$root/launchers/bound.sha256}"
    } >> "$output/run_info.txt" || return
    echo "=== $name ==="
    local petsc_options=
    if [[ $mode != *predictor-* ]]; then
        petsc_options="-log_view :$output/petsc-$SLURM_JOB_ID.log"
    fi
    PETSC_OPTIONS="$petsc_options" \
        srun --mpi=pmix --cpu-bind=cores bash -c '
            output=$1
            job=$2
            shift 2
            read -ra cores <<< "$VS_RANK_CORES"
            export VS_RANK_CPU="${cores[$SLURM_LOCALID]}"
            exec /usr/bin/time -f "%M" -o "$output/rss-$job-$SLURM_PROCID.kib" \
                taskset -c "$VS_RANK_CPU" python -u -c "$VS_BIND_AND_RUN" "$@"
        ' rank "$output" "$SLURM_JOB_ID" "${run[@]}"
}

case "$mode" in
    pilot)
        check_checkpoint "$initial"
        run_case pilot-mumps mumps 0.3000 20 --checkpoint "$initial"
        run_case pilot-asm asm-lu 0.3000 20 --checkpoint "$initial"
        ;;
    local-lu-pilot)
        check_checkpoint "$initial"
        run_case pilot-local-mumps asm-lu 0.3000 20 --checkpoint "$initial" "${relaxed_tolerances[@]}"
        run_case pilot-local-petsc asm-petsc-lu 0.3000 20 --checkpoint "$initial" "${relaxed_tolerances[@]}"
        ;;
    continue)
        check_checkpoint "$initial"
        run_case continuation asm-lu 0.3000 7400 --checkpoint "$initial" \
            --checkpoint-every 100 --snapshot-times 0.7500 1.0400 "${relaxed_tolerances[@]}"
        ;;
    continue-resume)
        check_checkpoint "$seed/checkpoints"
        run_case continuation asm-lu 0.3000 7400 --restart \
            --checkpoint-every 100 --snapshot-times 0.7500 1.0400 "${relaxed_tolerances[@]}"
        ;;
    diastole-relaxed|systole-relaxed)
        start=0.7500
        if [[ $mode == systole-relaxed ]]; then
            start=1.0400
        fi
        checkpoint="$seed/snapshots/t$start"
        check_checkpoint "$checkpoint"
        status=0
        run_case "$mode-mumps" mumps "$start" 200 --checkpoint "$checkpoint" "${relaxed_tolerances[@]}" || status=$?
        run_case "$mode-asm" asm-lu "$start" 200 --checkpoint "$checkpoint" "${relaxed_tolerances[@]}" || status=$?
        exit "$status"
        ;;
    predictor-diastole|predictor-systole)
        start=0.7500
        if [[ $mode == predictor-systole ]]; then
            start=1.0400
        fi
        checkpoint="$seed/snapshots/t$start"
        check_checkpoint "$checkpoint"
        common=(--checkpoint "$checkpoint" "${relaxed_tolerances[@]}")
        status=0
        run_case "$mode-off" asm-lu "$start" 200 "${common[@]}" --no-predict-displacements || status=$?
        run_case "$mode-on" asm-lu "$start" 200 "${common[@]}" --predict-displacements || status=$?
        exit "$status"
        ;;
    follower-predictor-pilot|follower-predictor-diastole|follower-predictor-systole)
        # Prediction off then on, back to back, in the 5M production configuration: follower load, overlap-2 ASM with
        # local MUMPS LU on v_s, split Newton 1e-7 (theta stays 0.501 as in the seed run; the 5M case uses 0.5 + dt).
        start=0.7500
        steps=200
        if [[ $mode != follower-predictor-diastole ]]; then
            start=1.0400
        fi
        if [[ $mode == follower-predictor-pilot ]]; then
            steps=3
        fi
        checkpoint="$follower_seed/snapshots/t$start"
        check_checkpoint "$checkpoint"
        common=(--checkpoint "$checkpoint" --interface-load follower --snes-atol-dimensionless 1e-7 --ksp-rtol 2e-4)
        status=0
        run_case "$mode-off" asm-lu "$start" "$steps" "${common[@]}" --no-predict-displacements || status=$?
        run_case "$mode-on" asm-lu "$start" "$steps" "${common[@]}" --predict-displacements || status=$?
        exit "$status"
        ;;
    compare|diastole|systole)
        diastole="$seed/snapshots/t0.7500"
        systole="$seed/snapshots/t1.0400"
        if [[ $mode != systole ]]; then
            check_checkpoint "$diastole"
        fi
        if [[ $mode != diastole ]]; then
            check_checkpoint "$systole"
        fi
        if [[ $mode != systole ]]; then
            run_case diastole-asm asm-lu 0.7500 200 --checkpoint "$diastole"
            run_case diastole-mumps mumps 0.7500 200 --checkpoint "$diastole"
        fi
        if [[ $mode != diastole ]]; then
            run_case systole-mumps mumps 1.0400 200 --checkpoint "$systole"
            run_case systole-asm asm-lu 1.0400 200 --checkpoint "$systole"
        fi
        ;;
    *)
        echo "Use pilot, local-lu-pilot, continue, continue-resume, compare, diastole[-relaxed], systole[-relaxed], predictor-diastole, predictor-systole, or follower-predictor-{pilot,diastole,systole}" >&2
        exit 2
        ;;
esac
