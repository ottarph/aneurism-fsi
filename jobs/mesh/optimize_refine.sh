#!/bin/bash -l
# The refine stage of jobs/pipeline.sh: a finer tagged mesh from a tagged mesh, by optimize_tagged_mesh.py (gmsh's
# optimizer, then node relocation, then the optimizer again, with every tagged surface fixed) and then
# refine_tagged_mesh.py (every fluid edge split, dolfinx's Plaza refinement). This is how the 5M-cell mesh of the
# large run is made from vasp08_800k: VaSP's generator breaks the 0.25 mm wall below a coarsening factor of about
# 1 on this surface, and optimizing before refining takes the smallest fluid dihedral angle from 3.4 to 8.4
# degrees (both in ~/fsi-library/aneurysm/full-pipeline.md, "Meshes beyond 800k (2026-11-19)").
# Serial: on the workstation, 28 s and 0.9 GB to optimize vasp08_800k, 30 s to refine it to 5.12M cells and 4.5 min
# for the checks, at a peak of 2.5 GB.
#
#   sbatch --export=ALL,SOURCE=new_meshes/vasp08_800k_tagged.xdmf jobs/mesh/optimize_refine.sh
#
# For SOURCE <stem>_tagged.xdmf it writes <stem>_opt_tagged.xdmf (optimized) and <stem>_opt_rfluid_tagged.xdmf
# (optimized and refined, the mesh to run on), next to it, with their .h5 and _tags.json: for vasp08_800k, the
# vasp08_800k_opt_tagged and vasp08_800k_opt_rfluid_tagged of the 5M smoke run.
#
# jobs/pipeline.sh runs it on the tagged X_1 of the pre-deformation (pre-deformed at the source's resolution, so
# that X_1 needs no legacy mesh.h5 of the refined mesh, which no code writes yet:
# ~/fsi-library/aneurysm/predeformation.md, "The 5M mesh has no legacy mesh.h5 (2026-11-23)"), or on the tagged
# imaged mesh with PREDEFORM=0. Neither step runs again if its output exists.
#
# The scripts are on aneurism-fsi main from 8e45de3 (PRs #17 and #18). They need gmsh's Python module, which the
# conda env of the workstation has, and so does the Spack env fenicsx-v011-25112026 on eX3 (checked on a compute
# node, 2026-11-25). The job stops at once without it.
#SBATCH -J optimize-refine
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -t 0-02:00:00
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
OPTIMIZED=${SOURCE%_tagged.xdmf}_opt_tagged.xdmf
OUT=${SOURCE%_tagged.xdmf}_opt_rfluid_tagged.xdmf
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src${PYTHONPATH:+:$PYTHONPATH}
cd "$REPO"

for script in optimize_tagged_mesh.py refine_tagged_mesh.py; do
    if [[ ! -f $script ]]; then
        echo "$REPO/$script not found: it is on aneurism-fsi main from 8e45de3" >&2
        exit 1
    fi
done
if ! "$PYTHON" -c "import gmsh" 2> /dev/null; then
    echo "gmsh's Python module is missing in this environment ($("$PYTHON" -c 'import sys; print(sys.prefix)'))" >&2
    exit 1
fi

echo "=== $(date -Iseconds) on $(hostname): $SOURCE -> $OPTIMIZED -> $OUT"
if [[ ! -f $OPTIMIZED ]]; then
    "$PYTHON" -u optimize_tagged_mesh.py "$SOURCE" "$OPTIMIZED"
fi
if [[ ! -f $OUT ]]; then
    "$PYTHON" -u refine_tagged_mesh.py "$OPTIMIZED" "$OUT"
fi
echo "=== Refined mesh: $OUT"
