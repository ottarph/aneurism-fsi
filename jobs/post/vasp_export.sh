#!/bin/bash -l
# Convert the output of an aneurismFSI.py run (a run directory of jobs/fsi/aneurismFSI.sh: its VTKHDF file, or the
# VTX files of runs before fenicsx_fsi_solver 4b538e0) into a VaSP run folder with vasp_export.py, for
# jobs/post/vasp_postprocess.sh. The first job of stage 4 of jobs/pipeline.sh. Serial and streaming: one step in
# memory at a time. Runs under Slurm on eX3 or with bash on a workstation, e.g.
#
#   sbatch --export=ALL,RUN=$HOME/aneurismFSI/runs/aneurismFSI_final_mesh_600k,T_MIN=0.2 jobs/post/vasp_export.sh
#   RUN=~/aneurismFSI_trimmed/aneurismFSI_final_mesh_600k_t0.9-1.bp \
#       P=~/aneurismFSI_trimmed/aneurismFSI_final_mesh_600k_p_t0.9-1.bp \
#       MESH=meshes/final_mesh_600k.h5 OUT=~/aneurismFSI_vasp/600k bash jobs/post/vasp_export.sh
#
# Variables (each may be set at submission or in the environment):
#   RUN          run directory (with pv/ and run_info.txt), or its .vtkhdf or (u, v) VTX file. Required.
#   MESH         legacy mesh.h5 the run's tagged mesh was made from. Default: meshes/<name>.h5 of the
#                checkout, with <name> the tagged mesh of the run record without "_tagged".
#   OUT          VaSP run folder to write. Default: ~/aneurismFSI_vasp/<run name>. It is replaced.
#   P            pressure VTX file, or none. Default: p from the VTKHDF file, or <stem>_p.bp next to a VTX file.
#   TAGGED_MESH  tagged XDMF mesh whose _tags.json gives VaSP's fsi_region. Default: from the run record.
#   T_MIN, T_MAX, STRIDE   the window and the stride of the written steps. Default: all steps.
#   PYTHON       Python with h5py, numpy and scipy (and adios2 for VTX). Default: python of the
#                fenicsx-v011-25112026 Spack environment under Slurm, else .venv/bin/python of the checkout if
#                there is one.
#
# Time and disk use are appended to <OUT>/export_info.txt. Measured on a workstation (nvme disk) for the
# trimmed windows t in [0.9, 1] (101 steps): 100k 2 s and 0.6 GB written; 600k 16 s and 3.8 GB; that is
# 0.16 s and 35 MB per step on 600k. The full 600k run (1000 steps from t = 0.001) is then about 3-4 min
# and 35 GB. VaSP's post-processing writes about as much again. On eX3 defq, a 952-step cycle of 800k took about
# 20 min and wrote 44 GiB. All these are from VTX output; the export of VTKHDF output has not been timed.
#SBATCH -J vasp-export
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -t 0-04:00:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    # Before set -u, since the Spack shell setup may read unset variables
    module use /cm/shared/spack-modules/modulefiles
    module load spack
    spack env activate fenicsx-v011-25112026
    REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
else
    REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
fi

set -euo pipefail

if [[ -z ${RUN:-} ]]; then
    echo "Set RUN to a run directory or a (u, v) VTX file" >&2
    exit 1
fi
RUN=$(realpath "$RUN")
if [[ -x $REPO/.venv/bin/python && -z ${SLURM_JOB_ID:-} ]]; then
    PYTHON=${PYTHON:-$REPO/.venv/bin/python}
else
    PYTHON=${PYTHON:-python}
fi

if [[ -d $RUN ]]; then
    RUN_NAME=$(basename "$RUN")
    RECORD=$RUN/run_info.txt
else
    RUN_NAME=$(basename "${RUN%.*}")
    RECORD=$(dirname "$(dirname "$RUN")")/run_info.txt
fi
if [[ -z ${MESH:-} ]]; then
    TAGGED=$(grep -oP '^\s*mesh_path="\K[^"]+' "$RECORD" 2>/dev/null | tail -1 || true)
    if [[ -z $TAGGED ]]; then
        echo "No mesh_path in $RECORD: set MESH to the legacy mesh.h5" >&2
        exit 1
    fi
    MESH=$REPO/meshes/$(basename "$TAGGED" .xdmf | sed 's/_tagged$//').h5
fi
OUT=${OUT:-$HOME/aneurismFSI_vasp/$RUN_NAME}

ARGS=()
[[ -n ${P:-} ]] && ARGS+=(--p "$P")
[[ -n ${TAGGED_MESH:-} ]] && ARGS+=(--tagged-mesh "$TAGGED_MESH")
[[ -n ${T_MIN:-} ]] && ARGS+=(--t-min "$T_MIN")
[[ -n ${T_MAX:-} ]] && ARGS+=(--t-max "$T_MAX")
[[ -n ${STRIDE:-} ]] && ARGS+=(--stride "$STRIDE")

rm -rf "$OUT"
mkdir -p "$OUT"
echo "Converting $RUN with $MESH to $OUT ${ARGS[*]}"
START=$(date +%s.%N)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} \
    "$PYTHON" "$REPO/vasp_export.py" "$RUN" "$MESH" "$OUT" "${ARGS[@]}" | tee "$OUT/export_info.txt"
SECONDS_USED=$(echo "$(date +%s.%N) - $START" | bc)
{
    echo "source $RUN, mesh $MESH, arguments ${ARGS[*]}"
    echo "vasp_export.py of $(git -C "$REPO" log -1 --format='%h %s' 2>/dev/null || echo 'an unknown commit')"
    echo "time ${SECONDS_USED} s on $(hostname), $(du -sh "$OUT" | cut -f1) written"
} | tee -a "$OUT/export_info.txt"
