#!/bin/bash -l
# The retag stage of jobs/pipeline.sh: retag_rigid_ends.py on a tagged mesh, so that the wall is rigid only in a
# slab of RIGID_DIAMETERS (default 1) diameters at each opening and elastic everywhere else, as the large run needs
# (~/fsi-library aneurysm/project-stages.md). Serial: on the workstation, 37 s and 2.0 GB for the 5.12M-cell
# vasp08_800k_opt_rfluid_tagged.
#
#   sbatch --export=ALL,SOURCE=new_meshes/vasp08_800k_opt_rfluid_tagged.xdmf jobs/mesh/retag_rigid_ends.sh
#
# For SOURCE <stem>_tagged.xdmf it writes OUT, by default <stem>_ends_tagged.xdmf, with its .h5 and _tags.json, next
# to it. It does not run again if OUT exists.
#SBATCH -J retag-rigid-ends
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -t 0-00:30:00
#SBATCH --propagate=NONE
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

if [[ -z ${SOURCE:-} || ! -f ${SOURCE:-} || $SOURCE != *_tagged.xdmf ]]; then
    echo "Set SOURCE to an existing tagged XDMF mesh, <stem>_tagged.xdmf" >&2
    exit 1
fi
SOURCE=$(realpath "$SOURCE")
OUT=${OUT:-${SOURCE%_tagged.xdmf}_ends_tagged.xdmf}
RIGID_DIAMETERS=${RIGID_DIAMETERS:-1.0}
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src${PYTHONPATH:+:$PYTHONPATH}
cd "$REPO"

echo "=== $(date -Iseconds) on $(hostname): $SOURCE -> $OUT, rigid within $RIGID_DIAMETERS diameters of the openings"
if [[ -f $OUT ]]; then
    echo "$OUT exists; not retagged"
else
    "$PYTHON" -u retag_rigid_ends.py "$SOURCE" "$OUT" --diameters "$RIGID_DIAMETERS"
fi
