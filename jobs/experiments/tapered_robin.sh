#!/usr/bin/env bash
# Prepare meshes and run one workstation inflation from the tapered Robin experiment.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
out=$(realpath "${1:?output directory}")
mesh_size=${2:?400k or 800k}
case "$mesh_size" in
    400k) ranks=12 ;;
    800k) ranks=16 ;;
    *) echo "Only the 400k and 800k butterfly meshes are supported" >&2; exit 2 ;;
esac

mesh="$out/meshes/aneurysm_${mesh_size}_plane_tagged.xdmf"
legacy="$repo/meshes/5M/aneurysm_$mesh_size/aneurysm_$mesh_size.h5"
python="$repo/.venv/bin/python"
if [[ ${3:-prepare} == prepare ]]; then
    mkdir -p "$out/meshes"
    "$python" - "$legacy" <<'PY'
import sys

import h5py

with h5py.File(sys.argv[1], "r") as file:
    count = file["mesh/topology"].shape[0]
    if count > 800_000:
        raise SystemExit(f"Mesh exceeds the 800,000-cell cap: {count}")
    print(f"{count:,} cells")
PY
    "$python" "$repo/make_tagged_mesh.py" "$legacy" "$mesh" --plane-ends
    exit
fi

run_name=${3:?run name}
stiffness=${4:?end spring stiffness}
length=${5:?length in opening diameters}
[[ -f "$mesh" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LAUNCHER=mpirun NRANKS="$ranks" PYTHON="$python" REPO="$repo"
export RUNS="$out" RUN_NAME="$run_name" MESH="$mesh"
export BCS=predeform PREDEFORM_SOLID=vasp INTERFACE_LOAD=follower
export BACKFLOW_BETA=1.0 Q_MEAN=1.25e-6 P_MEAN=11960.8 GAMMA_REASSEMBLE=0.2
export PIN_V_R=False END_ROBIN_K_S="$stiffness" END_ROBIN_DIAMETERS="$length"
export SOLVER=mumps_on_solid SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}'
export VASP_FC_DIR=${VASP_FC_DIR:-"$HOME/code/VaSP/src/vasp/simulations"}
exec bash "$repo/jobs/fsi/aneurismFSI.sh"
