#!/bin/bash -l
# Check and summarize VaSP's post-processing of a run (a folder of jobs/post/vasp_export.sh after jobs/post/vasp_postprocess.sh):
# vasp_crosscheck.py against the run's QoIs, and vasp_indices_summary.py (the indices on the FSI wall and the peaks
# of the spectra). Both only need h5py, numpy, scipy and matplotlib, so they run in VaSP's environment
# (4778c49:docs/vasp-integration/vasp-env.md), serially. Runs under Slurm or with bash on a workstation, e.g.
#
#   sbatch --export=ALL,OUT=$HOME/aneurismFSI_vasp/vasp08_800k_qv_dt1e-3,RUN=$HOME/aneurismFSI/runs/vasp08_800k_qv_dt1e-3 \
#       jobs/post/vasp_crosscheck.sh
#
# Variables:
#   OUT          the VaSP run folder. Required.
#   RUN          the run directory, for the QoI file qoi/<name>.txt and the tagged mesh of run_info.txt. Required
#                unless QOI and TAGGED_MESH are both given.
#   QOI          the QoI file. Default: RUN/qoi/<basename of RUN>.txt.
#   TAGGED_MESH  the run's tagged mesh (.xdmf, with its _tags.json). Default: the last mesh_path of RUN/run_info.txt.
#   REPO         the checkout with the two scripts. Default: the checkout this script is in, or under Slurm
#                ~/code/aneurism-fsi.
#   VASP_ENV     VaSP's conda environment. Default: ~/miniforge3/envs/vasp.
# Writes OUT/crosscheck.{json,png} and OUT/indices_summary.json, and prints both summaries. On an 800k run of 951
# steps it takes a few minutes, mostly reading WSS.h5.
#SBATCH -J vasp-check
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -t 0-02:00:00
# eX3's login nodes set ulimit -v to 16 GiB, and sbatch passes that on: the spectral tools of 951 steps on
# 800k need more (a 1M x 950 matrix is 7.2 GiB). Don't propagate the limits of the submitting shell.
#SBATCH --propagate=NONE
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

set -euo pipefail

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
else
    REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
fi
if [[ -z ${OUT:-} ]]; then
    echo "Set OUT to a VaSP run folder of jobs/post/vasp_export.sh" >&2
    exit 1
fi
OUT=$(realpath "$OUT")
if [[ -z ${QOI:-} || -z ${TAGGED_MESH:-} ]] && [[ -z ${RUN:-} ]]; then
    echo "Set RUN to the run directory, or QOI and TAGGED_MESH" >&2
    exit 1
fi
QOI=${QOI:-$RUN/qoi/$(basename "$RUN").txt}
if [[ -z ${TAGGED_MESH:-} ]]; then
    TAGGED_MESH=$(grep -oP '^\s*mesh_path="\K[^"]+' "$RUN/run_info.txt" | tail -1)
fi
VASP_ENV=${VASP_ENV:-$HOME/miniforge3/envs/vasp}
export PATH=$VASP_ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=${MPLCONFIGDIR:-$HOME/.cache/matplotlib}
export PYTHONPATH=$REPO

echo "=== vasp_crosscheck.py of $(git -C "$REPO" log -1 --format='%h %s' 2>/dev/null || echo 'an unknown commit')"
echo "    $OUT, $TAGGED_MESH, $QOI"
python "$REPO/vasp_crosscheck.py" "$OUT" "$TAGGED_MESH" "$QOI" --figure "$OUT/crosscheck.png" --json "$OUT/crosscheck.json"
echo "=== vasp_indices_summary.py"
python "$REPO/vasp_indices_summary.py" "$OUT" "$TAGGED_MESH" --json "$OUT/indices_summary.json"
