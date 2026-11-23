#!/bin/bash
# Multi-node scaling test of aneurismFSI.solve() with MUMPS_ON_SOLID on milanq (2 x 64 cores per node,
# up to 2 TB per node): the 800k qg run (vasp08_800k X_1, BCS=vasp) from the t = 1.0461 snapshot of
# vasp08_800k_qg_dt1e-4, the start of the -log_view baselines logview2 to logview4_inlet (xeonmaxq, 56 ranks),
# over the same 5 ms near peak inflow. The question is which parts stop scaling across nodes: the MUMPS
# solves on v_s, the multiplicative s/r/f split, BoomerAMG on the Schur complement, assembly.
#
# DT = 2.5e-5 gives a VaSP max CFL of about 0.9 here (about 3.6 at 1e-4, 36.5 at 1e-3), the CFL a refined
# run would keep. The runs, named $PREFIX_<variant>:
#   n128_dt1e-4        1 node, 128 ranks, DT = 1e-4: the iteration counts at today's CFL, on this hardware
#   n128               1 node, 128 ranks
#   n128_2nodes        2 nodes, 64 ranks each: the same partition as n128, with the network between them
#   n256               2 nodes, 128 ranks each: strong scaling
#   n256_telescope2    as n256, with the MUMPS solve of v_s on ranks 0-127 (the first node) by PCTELESCOPE
#                      with a contiguous subcommunicator; PCTELESCOPE's default, interlaced, would spread
#                      them over both nodes
#   n256_telescope2_mm as n256_telescope2, with the mesh-motion factorisation on the first node too, by
#                      the same PCTELESCOPE around the IdenticalInterleavedBlocksPC of the default
#   n256_telescope2_gamg  as n256_telescope2, with the mesh motion by CG and GAMG (rtol 1e-3) on all ranks
#   n128_gamg          as n128, with the mesh motion by CG and GAMG: the cost of GAMG on one node
#
# All take whole nodes (--exclusive) and run one at a time (--dependency=singleton on one job name), so
# that they don't share nodes or the network. Each prints -log_view, with the log stages of aneurismFSI.py,
# at the end of its job log in ~/aneurismFSI/logs. Compare s/step without the first step (mesh-motion
# factorisation, Jacobian), FGMRES per solve, and the events KSPSolve, KSPSolve_FS_*, MatSolve,
# MatLUFactorNum, PCSetUp and VecScatterEnd (its max/min ratio for the imbalance).
#
#   bash jobs/experiments/node_scaling.sh             # print the sbatch commands
#   SUBMIT=1 bash jobs/experiments/node_scaling.sh    # submit them
#   ONLY="n128 n256" SUBMIT=1 bash jobs/experiments/node_scaling.sh
#
# Where other jobs hold some cores, PER_NODE sets the ranks per node (128 in the names above stands for
# PER_NODE and 256 for twice it, also in the run names), NODELIST picks the nodes and EXCLUSIVE=0 shares
# them. On n013 and n014, where GPU jobs held 6 cores of socket 0 on 2026-11-17:
#   PER_NODE=116 NODELIST=n013,n014 EXCLUSIVE=0 ONLY="n128 n128_gamg n256_telescope2 ..." SUBMIT=1 bash jobs/experiments/node_scaling.sh

set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
PREFIX=${PREFIX:-nscale_800k_qg}
PARTITION=${PARTITION:-milanq}
TIME_LIMIT=${TIME_LIMIT:-0-01:30:00}
SUBMIT=${SUBMIT:-0}
PER_NODE=${PER_NODE:-128}
NODELIST=${NODELIST:-}
EXCLUSIVE=${EXCLUSIVE:-1}
ONLY=${ONLY:-n128_dt1e-4 n128 n128_2nodes n256 n256_telescope2 n256_telescope2_mm n256_telescope2_gamg n128_gamg}
START_RUN=${START_RUN:-vasp08_800k_qg_dt1e-4}
START_SNAPSHOT=${START_SNAPSHOT:-t1.0461}
# 5 ms: 200 steps of 2.5e-5, 50 of 1e-4
T=${T:-1.0511}

# The settings of the 800k qg runs and of the -log_view baselines (run_info.txt of
# vasp08_800k_qg_dt1e-4_logview4_inlet)
COMMON=(
    BCS=vasp SOLVER=mumps_on_solid MUMPS_SPHERE_MARGIN=1.0e-3
    MESH="$RUNS/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf"
    VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc Q_MEAN=3.57526e-06 THETA_SHIFT=None
    GAMMA_REASSEMBLE=0.2 PREDICT_DISPLACEMENTS=True
    INITIAL_STATE_RUN="$START_RUN" INITIAL_STATE_SNAPSHOT="$START_SNAPSHOT" T="$T"
    CHECKPOINT_EVERY=None OUTPUT_EVERY=None NUM_SNAPSHOTS=0 VASP_LOG=False
    PETSC_OPTIONS=-log_view
)

s=fieldsplit_v_0_fieldsplit_s_
TELESCOPE2="SOLVER_OPTIONS_UPDATE={\"${s}pc_type\": \"telescope\", \"${s}pc_telescope_reduction_factor\": 2, \"${s}pc_telescope_subcomm_type\": \"contiguous\", \"${s}telescope_ksp_type\": \"preonly\", \"${s}telescope_pc_type\": \"lu\", \"${s}telescope_pc_factor_mat_solver_type\": \"mumps\"}"

# The mesh motion (MESH_MOTION_OPTIONS replaces its defaults, MUMPS LU on the x component for all three)
MM_TELESCOPE2='MESH_MOTION_OPTIONS={"ksp_type": "preonly", "pc_type": "telescope", "pc_telescope_reduction_factor": 2, "pc_telescope_subcomm_type": "contiguous", "telescope_ksp_type": "preonly", "telescope_pc_type": "python", "telescope_pc_python_type": "xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC", "telescope_identical_interleaved_blocks_num": 3, "telescope_block_pc_type": "lu", "telescope_block_pc_factor_mat_solver_type": "mumps", "telescope_block_mat_mumps_cntl_1": 1e-4}'
# The tolerance applies to the correction from the current u_f, so it is relative to the change in a step.
# On 100k (8 ranks, 3 steps of 2.5e-5) rtol 1e-3 took 9 CG iterations per solve (1e-6 took 16) and moved
# the QoIs by at most 1.4e-7 relative to the MUMPS mesh motion.
MM_GAMG='MESH_MOTION_OPTIONS={"ksp_type": "cg", "ksp_rtol": 1e-3, "ksp_atol": 0.0, "ksp_max_it": 500, "pc_type": "gamg"}'

# submit VARIANT NODES RANKS_PER_NODE [VAR=VALUE ...]
submit() {
    local variant=$1 nodes=$2 per_node=$3
    shift 3
    # In one pass, so that n256 doesn't become n128 and then n$PER_NODE
    local label=${variant//n128/@}
    label=${label//n256/n$((2 * PER_NODE))}
    label=${label//@/n$PER_NODE}
    local name=${PREFIX}_${label}
    if [[ -e $RUNS/$name ]]; then
        echo "# $name exists, skipped"
        return
    fi
    # -w must name exactly the nodes of the job: the first of NODELIST for one node
    local nodelist=$NODELIST
    [[ $nodes == 1 ]] && nodelist=${NODELIST%%,*}
    # Through the environment and --export=ALL, since --export=VAR=VALUE splits values at commas.
    # -J is the same for all, for --dependency=singleton; RUN_NAME names the run.
    local cmd=(
        env RUN_NAME="$name" "${COMMON[@]}" "$@"
        sbatch -J "$PREFIX" -p "$PARTITION" ${nodelist:+-w "$nodelist"} $([[ $EXCLUSIVE == 1 ]] && echo --exclusive)
        -N "$nodes" --ntasks=$((nodes * per_node))
        --ntasks-per-node="$per_node" --ntasks-per-socket=$((per_node / 2)) --hint=nomultithread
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
        n128_dt1e-4) submit "$variant" 1 "$PER_NODE" DT=1e-4 ;;
        n128) submit "$variant" 1 "$PER_NODE" DT=2.5e-5 ;;
        n128_2nodes) submit "$variant" 2 $((PER_NODE / 2)) DT=2.5e-5 ;;
        n256) submit "$variant" 2 "$PER_NODE" DT=2.5e-5 ;;
        n256_telescope2) submit "$variant" 2 "$PER_NODE" DT=2.5e-5 "$TELESCOPE2" ;;
        n256_telescope2_mm) submit "$variant" 2 "$PER_NODE" DT=2.5e-5 "$TELESCOPE2" "$MM_TELESCOPE2" ;;
        n256_telescope2_gamg) submit "$variant" 2 "$PER_NODE" DT=2.5e-5 "$TELESCOPE2" "$MM_GAMG" ;;
        n128_gamg) submit "$variant" 1 "$PER_NODE" DT=2.5e-5 "$MM_GAMG" ;;
        *)
            echo "Unknown variant $variant" >&2
            exit 1
            ;;
    esac
done
