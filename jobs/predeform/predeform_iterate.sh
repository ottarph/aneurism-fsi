#!/bin/bash -l
# Iterated pre-deformation (sub-project 07, 4778c49:docs/vasp-integration/07-iterative-predeformation.md): the
# fixed-point iteration X_{k+1} = X_k + OMEGA (x - X_k - u_k) for the zero-pressure geometry, from X_0 = x,
# the imaged mesh, where u_k is the steady inflation of X_k under the mean load (BCS=predeform of
# jobs/fsi/aneurismFSI.sh). One step with OMEGA = 1 is VaSP's pre-deformation (vasp-predeform-mesh), and the default,
# N_ITER=1: it inflates x and writes X_1, tagged and checked, without inflating X_1 again.
#
# Inflating a predeformed mesh X_k (k > 0) folds a fluid cell at the FSI wall: on 100k, every inflation of X_1,
# with our StVK wall or VaSP's Mooney-Rivlin one, reached det F < 0 on the fluid mesh between t = 0.57 and 0.69
# with the harmonic mesh motion, where solve() stops. The pointwise fold is what made the 400k main run of
# sub-project 08 at the generator's flow stall at one cell (det F down to -0.30), which the cell averages of the
# VaSP log did not show. More iterations (N_ITER > 1) need a mesh motion that keeps those cells valid.
#
# This is stage 2 of jobs/pipeline.sh. When the tagged imaged mesh IMAGED_TAGGED does not exist, the job first
# makes it with make_tagged_mesh.py (serially, before the inflation), since the meshing stage runs in VaSP's
# environment, which has no dolfinx.
#
# Each iteration k runs, in WORK/it<k>:
#   - make_tagged_mesh.py on X_k (k > 0; X_0 is the tagged imaged mesh IMAGED_TAGGED),
#   - jobs/fsi/aneurismFSI.sh with BCS=predeform on it, as the run RUN_PREFIX_it<k> in RUNS,
#   - vasp_export.py --save-deg 1 of that run, into WORK/it<k>/vasp,
#   - predeform_check.py quality of X_k against x,
#   - predeform_iterate.py update: the residual |X_k + u_k - x| over the FSI wall and X_{k+1}.
# Every X_k is written as WORK/it<k>/<mesh>_predeformed.h5, next to links to the VaSP files of the imaged
# mesh (_info.json and the probes), so that make_tagged_mesh.py and VaSP read them for it as for the
# output of vasp-predeform-mesh. Its residual is printed in iteration k, after the inflation of X_k.
#
#   SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}' sbatch -p xeonmaxq --exclusive \
#       --export=ALL,SOLVER=mumps_on_solid,\
#       IMAGED=/home/hellanottar/code/aneurism-fsi/meshes/final_mesh_200k.h5,\
#       IMAGED_TAGGED=/home/hellanottar/code/aneurism-fsi/new_meshes/final_mesh_200k_tagged.xdmf,\
#       VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,RUN_PREFIX=predeform_200k \
#       -t 0-02:00:00 jobs/predeform/predeform_iterate.sh
#
# (SOLVER_OPTIONS_UPDATE is set outside --export, which --export=ALL passes on, so that its JSON needs no
# quoting inside the comma-separated list.) One inflation of the imaged 200k mesh took 202 s there (06).
#
# To continue an iteration, or to start from 06's one-step mesh, set START=k and START_MESH to the legacy mesh
# of X_k, and FIRST to the export of the inflation of x (for max |u_0|; without it, the residuals are relative
# to max |u_k| of each iteration). Every other variable of jobs/fsi/aneurismFSI.sh (SOLVER,
# SOLVER_OPTIONS_UPDATE, DT, ...) is passed on to it; SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}' saved
# Newton iterations on 100k at no measurable cost (07).
#SBATCH -J predeform-iterate
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-socket=16
#SBATCH --hint=nomultithread
#SBATCH -t 0-06:00:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

# Before set -u, since the Spack shell setup may read unset variables
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011-25112026

set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
IMAGED=${IMAGED:-$REPO/meshes/final_mesh_100k.h5}
IMAGED_TAGGED=${IMAGED_TAGGED:-$REPO/new_meshes/$(basename "${IMAGED%.h5}")_tagged.xdmf}
RUN_PREFIX=${RUN_PREFIX:-predeform_$(basename "${IMAGED%.h5}")}
WORK=${WORK:-$RUNS/${RUN_PREFIX}_iterations}
N_ITER=${N_ITER:-1}
OMEGA=${OMEGA:-1.0}
START=${START:-0}
START_MESH=${START_MESH:-$IMAGED}
FIRST=${FIRST:-}
STEM=$(basename "${IMAGED%.h5}")

for f in "$IMAGED" "$START_MESH"; do
    if [[ ! -f $f ]]; then
        echo "$f not found" >&2
        exit 1
    fi
done
if [[ $START -gt 0 && $START_MESH -ef $IMAGED ]]; then
    echo "START=$START needs START_MESH, the legacy mesh of X_$START" >&2
    exit 1
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src${PYTHONPATH:+:$PYTHONPATH}
cd "$REPO"

# The imaged mesh as the meshing stage left it, untagged (see the header)
if [[ ! -f $IMAGED_TAGGED ]]; then
    echo "=== Tagging $IMAGED as $IMAGED_TAGGED"
    mkdir -p "$(dirname "$IMAGED_TAGGED")"
    python -u make_tagged_mesh.py "$IMAGED" "$IMAGED_TAGGED"
fi

# WORK/it<k> with links to the VaSP files of the imaged mesh, for X_k = WORK/it<k>/<stem>_predeformed.h5
make_dir() {  # k
    local dir=$WORK/it$1
    mkdir -p "$dir"
    for suffix in _info.json _probe_point.json _solid_probe.json; do
        if [[ -f ${IMAGED%.h5}$suffix ]]; then
            ln -sf "$(realpath "${IMAGED%.h5}$suffix")" "$dir/$STEM$suffix"
        fi
    done
}

make_dir "$START"
if [[ $START -gt 0 && ! -f $WORK/it$START/${STEM}_predeformed.h5 ]]; then
    cp "$START_MESH" "$WORK/it$START/${STEM}_predeformed.h5"
fi

for ((k = START; k < START + N_ITER; k++)); do
    dir=$WORK/it$k
    echo "=== Iteration $k, $(date -Iseconds)"
    if [[ $k -eq 0 ]]; then
        mesh=$IMAGED
        tagged=$IMAGED_TAGGED
    else
        mesh=$dir/${STEM}_predeformed.h5
        tagged=$dir/${STEM}_predeformed_tagged.xdmf
        if [[ ! -f $tagged ]]; then
            python -u make_tagged_mesh.py "$mesh" "$tagged"
        fi
        python -u predeform_check.py quality "$IMAGED" "$mesh"
    fi
    run=${RUN_PREFIX}_it$k
    # A finished inflation is not run again; an unfinished one stops the loop, since its run directory exists
    if ! grep -q "Steady state" "$dir/inflation.txt" 2>/dev/null; then
        if ! BCS=predeform MESH=$tagged RUN_NAME=$run REPO=$REPO RUNS=$RUNS \
            bash "$REPO/jobs/fsi/aneurismFSI.sh" > "$dir/inflation.txt" 2>&1; then
            # On 100k, the Jacobian reuse failed once at t = 0.85 (iteration 4 with OMEGA=0.5), with either
            # solver; rerun with GAMMA_REASSEMBLE=None, or from a checkpoint with INITIAL_STATE_RUN, worked
            echo "The inflation of X_$k failed; see $dir/inflation.txt:" >&2
            grep -m 1 "RuntimeError\|exists; set" "$dir/inflation.txt" >&2 || tail -3 "$dir/inflation.txt" >&2
            exit 1
        fi
    fi
    grep "Steady state\|Elapsed time\|Jacobian assemblies" "$dir/inflation.txt" || true
    python -u vasp_export.py "$RUNS/$run" "$mesh" "$dir/vasp" --save-deg 1
    if [[ $k -eq 0 && -z $FIRST ]]; then
        FIRST=$dir/vasp
    fi
    make_dir "$((k + 1))"
    python -u predeform_iterate.py update "$IMAGED" "$mesh" "$dir/vasp" "$WORK/it$((k + 1))/${STEM}_predeformed.h5" \
        --omega "$OMEGA" ${FIRST:+--first "$FIRST"} --tagged-mesh "$IMAGED_TAGGED"
done

# The last mesh, X_{START + N_ITER}, which the loop wrote but did not tag: tagged and checked here, for the main run
last=$WORK/it$((START + N_ITER))
if [[ ! -f $last/${STEM}_predeformed_tagged.xdmf ]]; then
    python -u make_tagged_mesh.py "$last/${STEM}_predeformed.h5" "$last/${STEM}_predeformed_tagged.xdmf"
fi
python -u predeform_check.py quality "$IMAGED" "$last/${STEM}_predeformed.h5"
echo "=== X_$((START + N_ITER)) for the main run: $last/${STEM}_predeformed_tagged.xdmf"

# A login shell runs ~/.bash_logout at exit, which fails without a terminal on eX3 (see jobs/fsi/aneurismFSI.sh)
set +e
exit 0
