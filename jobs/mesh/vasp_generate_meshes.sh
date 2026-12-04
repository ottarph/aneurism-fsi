#!/bin/bash -l
# Stage 1 of jobs/pipeline.sh, meshing: VaSP's own mesh generator on the colleague's segmented surface, as in
# sub-project 08 (4778c49:docs/vasp-integration/08-full-pipeline.md). Serial, about 1-2 min per mesh, in the vasp
# conda env only, so that it can run on a small partition (slowq; not yet tried there). Run it with bash on a
# workstation, or under Slurm with one mesh per job or per task of an array:
#
#   bash jobs/mesh/vasp_generate_meshes.sh                    # the three vasp08 meshes, one after another
#   bash jobs/mesh/vasp_generate_meshes.sh vasp08_200k        # one
#   sbatch --array=0-2 jobs/mesh/vasp_generate_meshes.sh      # the three, one per array task
#   sbatch --export=ALL,NAMES=my_mesh,COARSENING=1.2 jobs/mesh/vasp_generate_meshes.sh   # as pipeline.sh does
#
# For each mesh NAME, in OUT/NAME/ (meshes/vasp08/NAME/ by default, gitignored):
#   - vasp-generate-mesh on a copy NAME.vtp of the surface, with VaSP's defaults (the diameter method, no
#     smoothing, flow extensions of 5, 2 boundary sublayers in fluid and solid) except a constant wall of
#     0.25 mm (-st constant -stp 0.25, in the surface's mm), no visualisation, the coarsening factor below,
#     and -sch5 0.001: only the coordinates of NAME.h5 are scaled to metres. NAME_info.json (areas,
#     inlet and outlet points, mean_flow_rate) and the fluid probes NAME_probe_point.json stay in mm;
#     make_tagged_mesh.py scales the probes to the mesh. MESH_ARGS replaces these arguments (not -i, -c).
#   - The sac is refined too, by default: with SAC_POINT="x y z" (a point on the dome, in the surface's units;
#     default "28.77 20.68 28.61", the dome point of the vasp08 surface), -m diameter -r -rp SAC_POINT is added
#     to the arguments. SAC_POINT=none meshes without it, as before; it is needed to remake the vasp08 meshes of
#     FACTORS below at their cell counts, and the default point fits no other surface than vasp08's (or its
#     subdivision). VaSP then caps the cell size by a sizing that grows
#     linearly from 0.2 mm (times the coarsening factor, the floor is in mm) at the middle of the sac, so the
#     sac and its surroundings get cells of about 0.2-0.25 c mm and the rest is meshed as without it. For the
#     vasp08 surface, the dome point of its tagged meshes: SAC_POINT="28.77 20.68 28.61". On that surface,
#     unsubdivided, c = 1.84 gives 301,359 cells (vasp08_200k: 174,172) and 4,424 FSI facets in the sphere
#     (vasp08_800k: 3,883); subdivided once with butterfly (meshes/5M/surface/), c = 1.31 gives 722,287 cells
#     with lumen edges of 0.24 mm in the sac against 0.5-0.7 mm on aneurysm_800k (c = 1.04), and 867,048 and
#     712,307 at c = 1.22 and 1.32, so about c^-2.5. TetGen segfaulted at c = 1.30 on the subdivided surface
#     (exit 139, no NAME.h5): take a slightly different factor, in a fresh directory. (~/fsi-library,
#     aneurysm/full-pipeline.md, "Refining the sac with -r -rp".)
#   - vasp-generate-solid-probe, with the bounding box FSI_BOX of the FSI sphere (0.024, 0.02, 0.03) m,
#     r = 0.008 m, which is the region it takes, and numpy's seed 0, since it draws its 50 points at random.
#
# Tagging (make_tagged_mesh.py) needs dolfinx, which the vasp env lacks, so it is not part of this stage: the
# pre-deformation job tags the imaged mesh first (jobs/predeform/predeform_iterate.sh), in the Spack env. TAG=1
# tags here too, with PYTHON (our dolfinx venv on the workstation), into TAGGED/NAME_tagged.{xdmf,h5}.
#
# VaSP names every output after the input file up to its first dot, and caches its intermediate files
# (centerlines, the distance to the centerline that sets the cell size) by that name, so each mesh gets its
# own name and directory: a new coarsening factor needs a fresh directory.
#
# Cell counts, total of fluid and solid, against the coarsening factor (-c) on this surface: 817,386 at
# 1.0, 769,255 at 1.03, 410,169 at 1.31 and 211,807 at 1.69, so about c^-2.6. The factors below aim at
# the totals of final_mesh_200k, _400k and _800k (169,949, 364,484 and 742,665). Another NAME needs
# COARSENING.
#SBATCH -J vasp-mesh
#SBATCH -p slowq
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -t 0-01:00:00
# eX3's login nodes set ulimit -v to 16 GiB, and sbatch passes that on; don't propagate the submitting shell's limits
#SBATCH --propagate=NONE
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

set -euo pipefail

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
else
    REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
fi
SURFACE=${SURFACE:-$REPO/meshes/Pair10a_cl_ex_Alban_ultimate.vtp}
OUT=${OUT:-$REPO/meshes/vasp08}
TAGGED=${TAGGED:-$REPO/new_meshes}
VASP_ENV=${VASP_ENV:-$HOME/miniforge3/envs/vasp}
PYTHON=${PYTHON:-$REPO/.venv/bin/python}
TAG=${TAG:-0}
FSI_BOX=${FSI_BOX:-0.016 0.032 0.012 0.028 0.022 0.038}  # x, y, z ranges of the FSI sphere's bounding box
MESH_ARGS=${MESH_ARGS:--viz False -st constant -stp 0.25 -sch5 0.001}
SAC_POINT=${SAC_POINT:-28.77 20.68 28.61}  # x y z on the dome, in the surface's units, to refine the sac; or none
if [[ $SAC_POINT != none ]]; then
    read -ra sac_xyz <<< "$SAC_POINT"
    if [[ ${#sac_xyz[@]} != 3 ]]; then
        echo "SAC_POINT must be three coordinates, x y z; got '$SAC_POINT'" >&2
        exit 1
    fi
    MESH_ARGS="$MESH_ARGS -m diameter -r -rp ${sac_xyz[*]}"
fi

# The factors of the vasp08 meshes, made without the sac refinement (SAC_POINT=none); with it, c = 1.84 gives
# 301k cells instead of 174k
declare -A FACTORS=([vasp08_200k]=1.84 [vasp08_400k]=1.37 [vasp08_800k]=1.04)
if [[ $# -gt 0 ]]; then
    NAMES=("$@")
elif [[ -n ${NAMES:-} ]]; then
    read -ra NAMES <<< "$NAMES"
else
    NAMES=(vasp08_200k vasp08_400k vasp08_800k)
fi
# One mesh per task of an array
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    NAMES=("${NAMES[$SLURM_ARRAY_TASK_ID]}")
fi
if [[ -n ${COARSENING:-} && ${#NAMES[@]} -gt 1 ]]; then
    echo "COARSENING is for one mesh; got ${NAMES[*]}" >&2
    exit 1
fi

if [[ ! -f $SURFACE ]]; then
    echo "$SURFACE not found: copy Pair10a_cl_ex_Alban_ultimate.vtp there" >&2
    exit 1
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
for name in "${NAMES[@]}"; do
    c=${COARSENING:-${FACTORS[$name]:-}}
    if [[ -z $c ]]; then
        echo "No coarsening factor for $name: set COARSENING" >&2
        exit 1
    fi
    dir=$OUT/$name
    mkdir -p "$dir"
    cp "$SURFACE" "$dir/$name.vtp"
    echo "=== $name, coarsening factor $c, $(date -Iseconds) on $(hostname)"
    (
        cd "$dir"
        export PATH=$VASP_ENV/bin:$PATH
        # vasp-generate-mesh may crash in VTK's teardown (exit 139) after writing everything; check the h5
        # shellcheck disable=SC2086
        vasp-generate-mesh -i "$name.vtp" $MESH_ARGS -c "$c" > "$name.log" 2>&1 \
            || echo "vasp-generate-mesh exited with $?"
        if [[ ! -s $name.h5 ]]; then
            echo "vasp-generate-mesh wrote no $dir/$name.h5; see $dir/$name.log" >&2
            exit 1
        fi
        grep "Number of cells:" "$name.log"
        # shellcheck disable=SC2086
        python -c "import numpy as np; np.random.seed(0)
from vasp.preprocessing.generate_solid_probe import main; main()" \
            --mesh-path "$name.h5" --fsi-region $FSI_BOX
    )
    if [[ $TAG == 1 ]]; then
        mkdir -p "$TAGGED"
        PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src${PYTHONPATH:+:$PYTHONPATH} \
            "$PYTHON" "$REPO/make_tagged_mesh.py" "$dir/$name.h5" "$TAGGED/${name}_tagged.xdmf"
    fi
done
