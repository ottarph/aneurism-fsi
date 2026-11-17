#!/bin/bash
# The three meshes of sub-project 08 (4778c49:docs/vasp-integration/08-full-pipeline.md), made by VaSP's own mesh
# generator from the colleague's segmented surface, then tagged for our solver. Runs on the workstation, in
# the vasp conda env for VaSP's tools and our dolfinx venv for make_tagged_mesh.py:
#
#   bash jobs/vasp_generate_meshes.sh                 # all three
#   bash jobs/vasp_generate_meshes.sh vasp08_200k     # one
#
# For each mesh NAME, in meshes/vasp08/NAME/ (gitignored):
#   - vasp-generate-mesh on a copy NAME.vtp of the surface, with VaSP's defaults (the diameter method, no
#     smoothing, flow extensions of 5, 2 boundary sublayers in fluid and solid) except a constant wall of
#     0.25 mm (-st constant -stp 0.25, in the surface's mm), no visualisation, the coarsening factor below,
#     and -sch5 0.001: only the coordinates of NAME.h5 are scaled to metres. NAME_info.json (areas,
#     inlet and outlet points, mean_flow_rate) and the fluid probes NAME_probe_point.json stay in mm;
#     make_tagged_mesh.py scales the probes to the mesh.
#   - vasp-generate-solid-probe, with the bounding box of the FSI sphere (0.024, 0.02, 0.03) m, r = 0.008 m,
#     which is the region it takes, and numpy's seed 0, since it draws its 50 points at random.
#   - make_tagged_mesh.py: new_meshes/NAME_tagged.{xdmf,h5} and _tags.json, with the default FSI sphere.
#
# VaSP names every output after the input file up to its first dot, and caches its intermediate files
# (centerlines, the distance to the centerline that sets the cell size) by that name, so each mesh gets its
# own name and directory: a new coarsening factor needs a fresh directory.
#
# Cell counts, total of fluid and solid, against the coarsening factor (-c) on this surface: 817,386 at
# 1.0, 769,255 at 1.03, 410,169 at 1.31 and 211,807 at 1.69, so about c^-2.6. The factors below aim at
# the totals of final_mesh_200k, _400k and _800k (169,949, 364,484 and 742,665).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
SURFACE=${SURFACE:-$REPO/meshes/Pair10a_cl_ex_Alban_ultimate.vtp}
OUT=${OUT:-$REPO/meshes/vasp08}
TAGGED=${TAGGED:-$REPO/new_meshes}
VASP_BIN=${VASP_BIN:-$HOME/miniforge3/envs/vasp/bin}
PYTHON=${PYTHON:-$REPO/.venv/bin/python}
FSI_BOX="0.016 0.032 0.012 0.028 0.022 0.038"  # x, y, z ranges of the FSI sphere's bounding box

declare -A COARSENING=([vasp08_200k]=1.84 [vasp08_400k]=1.37 [vasp08_800k]=1.04)
NAMES=("$@")
if [[ ${#NAMES[@]} -eq 0 ]]; then
    NAMES=(vasp08_200k vasp08_400k vasp08_800k)
fi

if [[ ! -f $SURFACE ]]; then
    echo "$SURFACE not found: copy Pair10a_cl_ex_Alban_ultimate.vtp there" >&2
    exit 1
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
for name in "${NAMES[@]}"; do
    c=${COARSENING[$name]}
    dir=$OUT/$name
    mkdir -p "$dir" "$TAGGED"
    cp "$SURFACE" "$dir/$name.vtp"
    echo "=== $name, coarsening factor $c, $(date -Iseconds)"
    (
        cd "$dir"
        export PATH=$VASP_BIN:$PATH
        # vasp-generate-mesh may crash in VTK's teardown (exit 139) after writing everything; check the h5
        vasp-generate-mesh -i "$name.vtp" -viz False -st constant -stp 0.25 -sch5 0.001 -c "$c" \
            > "$name.log" 2>&1 || echo "vasp-generate-mesh exited with $?"
        grep "Number of cells:" "$name.log"
        python -c "import numpy as np; np.random.seed(0)
from vasp.preprocessing.generate_solid_probe import main; main()" \
            --mesh-path "$name.h5" --fsi-region $FSI_BOX
    )
    PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src${PYTHONPATH:+:$PYTHONPATH} \
        "$PYTHON" "$REPO/make_tagged_mesh.py" "$dir/$name.h5" "$TAGGED/${name}_tagged.xdmf"
done
