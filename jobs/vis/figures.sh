#!/bin/bash -l
# Stage 5 of jobs/pipeline.sh, visualization: gather the figures of one run into RUN/figures/, so that a case's
# figures are in one place. Serial, a few minutes, in VaSP's environment (for vasp-log-plotter). Runs under Slurm
# or with bash on a workstation, e.g.
#
#   sbatch --export=ALL,RUN=$HOME/aneurismFSI/runs/<case>,OUT=$HOME/aneurismFSI_vasp/<case> \
#       jobs/vis/figures.sh
#
# What it does:
#   - vasp-log-plotter --plot-all on each VaSP log of the run (RUN/vasp_logs/*.txt, one per job), into
#     RUN/figures/vasp_log/<log name>/: Newton iterations, flow statistics, probes, CFL, Re, step times.
#   - copies the figures of the post-processing in OUT, if there is one, into RUN/figures/post/: crosscheck.png
#     (jobs/post/vasp_crosscheck.sh) and the spectra, spectrograms and chromagrams in OUT/Spectrograms/.
# The QoI figures are already in RUN/figures/<job>, from the end of jobs/fsi/aneurismFSI.sh. Field views (ParaView
# on RUN/pv/<run>.vtkhdf, or the XDMF files in OUT) are not made here.
#
# Variables:
#   RUN       the run directory of jobs/fsi/aneurismFSI.sh. Required.
#   OUT       the VaSP run folder of jobs/post/vasp_export.sh. Optional.
#   VASP_ENV  VaSP's conda environment. Default: ~/miniforge3/envs/vasp.
#SBATCH -J figures
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -t 0-01:00:00
#SBATCH --propagate=NONE
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

set -euo pipefail

if [[ -z ${RUN:-} || ! -d ${RUN:-} ]]; then
    echo "Set RUN to a run directory of jobs/fsi/aneurismFSI.sh" >&2
    exit 1
fi
RUN=$(realpath "$RUN")
OUT=${OUT:-}
VASP_ENV=${VASP_ENV:-$HOME/miniforge3/envs/vasp}
export PATH=$VASP_ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=${MPLCONFIGDIR:-$HOME/.cache/matplotlib}
FIGURES=$RUN/figures

shopt -s nullglob
logs=("$RUN"/vasp_logs/*.txt)
if [[ ${#logs[@]} -eq 0 ]]; then
    echo "No VaSP logs in $RUN/vasp_logs (VASP_LOG=False, or VASP_LOG_FILE=stdout)"
fi
for log in "${logs[@]}"; do
    dir=$FIGURES/vasp_log/$(basename "$log" .txt)
    mkdir -p "$dir"
    echo "=== vasp-log-plotter $log -> $dir"
    vasp-log-plotter "$log" --plot-all --save --output-directory "$dir" 2>&1 \
        | { grep -v "pkg_resources" || true; }
done

if [[ -n $OUT ]]; then
    if [[ ! -d $OUT ]]; then
        echo "$OUT not found" >&2
        exit 1
    fi
    mkdir -p "$FIGURES/post"
    post=("$OUT"/crosscheck.png "$OUT"/Spectrograms/*.png)
    echo "=== ${#post[@]} figures of $OUT -> $FIGURES/post"
    if [[ ${#post[@]} -gt 0 ]]; then
        cp "${post[@]}" "$FIGURES/post/"
    fi
fi
echo "Figures of $RUN: $FIGURES"
