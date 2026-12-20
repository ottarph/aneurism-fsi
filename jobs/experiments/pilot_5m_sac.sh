#!/bin/bash
# Cost pilot of the 5M run on the sac-refined, plane-ends 5M mesh, from rest (t = 0), on milanq (2 x 64 cores per
# node, 2 TB), with the settings of jobs/aneurism_submit.sh: the generator's flow (BCS=vasp, MESH_INFO), dt = 1e-4,
# theta = 0.5 + dt, VaSP's "medium" Mooney-Rivlin wall with the Robin outer wall and backflow stabilisation,
# SOLVER=asm_on_solid, SNES_ATOL_DIMENSIONLESS=1e-7, the displacement prediction and the GAMG mesh motion. The mesh
# is tagged with plane ends, so pin_v_r is off and the tapered end spring (1e8 Pa/m over 1 D) is on, by default.
#
# Steps from rest converge in few or no Newton iterations, so they do not give the counts of a loaded step; the
# counts come from the 800k runs in the library. What the pilot measures is the cost of each piece at 5M:
# start-up (mesh, forms, first Jacobian and Schwarz set-up), a residual, a Jacobian assembly with the
# preconditioner set-up, an FGMRES iteration and a mesh-motion solve, from -log_view and the Newton log. The
# variants, named $PREFIX_<variant>:
#   n128         1 node, 128 ranks, the case's settings: what the first steps cost
#   n128_tight   as n128 with SNES_ATOL_DIMENSIONLESS=1e-10, so that every step iterates: the cost per Newton
#                and per FGMRES iteration
#   n256_tight   as n128_tight on 2 nodes, 128 ranks each: whether a second node pays
#
#   bash jobs/experiments/pilot_5m_sac.sh             # print the sbatch commands
#   SUBMIT=1 bash jobs/experiments/pilot_5m_sac.sh    # submit them, one at a time (--dependency=singleton)
set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
PREFIX=${PREFIX:-pilot_5M_sac}
PARTITION=${PARTITION:-milanq}
TIME_LIMIT=${TIME_LIMIT:-0-02:00:00}
SUBMIT=${SUBMIT:-0}
NODELIST=${NODELIST:-}
MESH_NAME=${MESH_NAME:?the 5M sac mesh, e.g. aneurysm_5M_sac_c063 (the only one with a _predeformed_opt_tagged mesh)}
ONLY=${ONLY:-n128 n128_tight n256_tight}
# 30 steps of 1e-4
T=${T:-0.003}

MESH_MOTION_GAMG='{"ksp_type": "cg", "ksp_rtol": 1e-3, "ksp_atol": 0.0, "ksp_max_it": 500, "pc_type": "python", '
MESH_MOTION_GAMG+='"pc_python_type": "xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC", '
MESH_MOTION_GAMG+='"identical_interleaved_blocks_num": 3, "block_pc_type": "gamg"}'
COMMON=(
    BCS=vasp THETA_SHIFT=None VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc
    MESH="$REPO/new_meshes/${MESH_NAME}_predeformed_opt_tagged.xdmf"
    MESH_INFO="$REPO/meshes/5M/$MESH_NAME/${MESH_NAME}_info.json"
    SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}'
    ROBIN_K_S=1.0e5 ROBIN_C_S=10.0 BACKFLOW_BETA=1.0
    DT=1e-4 T="$T" PREDICT_DISPLACEMENTS=True MESH_MOTION_OPTIONS="$MESH_MOTION_GAMG" SOLVER=asm_on_solid
    CHECKPOINT_EVERY=None OUTPUT_EVERY=None NUM_SNAPSHOTS=0 VASP_LOG=False
    PETSC_OPTIONS=-log_view
)

# submit VARIANT NODES [VAR=VALUE ...]
submit() {
    local variant=$1 nodes=$2
    shift 2
    local name=${PREFIX}_${MESH_NAME}_${variant}
    if [[ -e $RUNS/$name ]]; then
        echo "# $name exists, skipped"
        return
    fi
    local cmd=(
        env RUN_NAME="$name" "${COMMON[@]}" "$@"
        sbatch -J "$PREFIX" -p "$PARTITION" ${NODELIST:+-w "$NODELIST"} --exclusive
        -N "$nodes" --ntasks=$((nodes * 128)) --ntasks-per-node=128 --ntasks-per-socket=64 --hint=nomultithread
        --dependency=singleton -t "$TIME_LIMIT" --export=ALL "$REPO/jobs/fsi/aneurismFSI.sh"
    )
    if [[ $SUBMIT == 1 ]]; then
        "${cmd[@]}"
    else
        printf '%q ' "${cmd[@]}"
        echo
    fi
}

for variant in $ONLY; do
    case $variant in
        n128) submit "$variant" 1 SNES_ATOL_DIMENSIONLESS=1e-7 ;;
        n128_tight) submit "$variant" 1 SNES_ATOL_DIMENSIONLESS=1e-10 ;;
        n256_tight) submit "$variant" 2 SNES_ATOL_DIMENSIONLESS=1e-10 ;;
        *)
            echo "Unknown variant $variant" >&2
            exit 1
            ;;
    esac
done
