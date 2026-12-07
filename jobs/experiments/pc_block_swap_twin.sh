#!/bin/bash
# Which block of the ASM_ON_SOLID preconditioner makes FGMRES slow on the sac-refined meshes? The 800k twin
# (jobs/cases/aneurism_800k_twin.sh) and the 5M run take 14-18 FGMRES iterations per decade of residual reduction,
# twice the 6-9 of the earlier 800k runs on vasp08_800k_ends, at all phases of the cycle (~/fsi-library, the counts
# of 2026-12-06). This restarts the twin from its snapshots for STEPS steps (default 30) of its own dt = 2e-4, once
# per variant, each a swap of one part of the solve for an exact or a different one:
#
#   base        the twin's settings: FGMRES (rtol 1e-4, atol the mass tolerance) with the upper Schur factor,
#               selfp; velocity: multiplicative split into the solid (ASM overlap 2, MUMPS per subdomain) and the
#               fluid (block Jacobi, ILU(0)); pressure: one BoomerAMG V-cycle on the selfp matrix
#   f_lu        the fluid velocity block by MUMPS LU instead of block Jacobi + ILU(0)
#   s_mumps     the solid velocity block by one global MUMPS LU instead of ASM (SOLVER=mumps_on_solid)
#   v_lu        the whole velocity block by MUMPS LU: what is left is the Schur approximation and BoomerAMG
#   p_lu        the selfp matrix by MUMPS LU instead of BoomerAMG
#   v_p_lu      v_lu and p_lu: what is left is selfp alone
#   ks1e5       the Robin outer wall k_s = 1e5 Pa/m of the earlier 800k runs (a physics change, as a diagnostic)
#   mm_mumps    the exact (MUMPS) mesh motion instead of CG + GAMG at rtol 1e-3
#   block_conv  FGMRES stops by blocks (KSP_BLOCK_CONVERGENCE=True), each at its own Newton tolerance
# and, not run by default:
#   f_ilu1      ILU(1) on the fluid blocks
#   f_asm       ASM overlap 1 with ILU(0) on the fluid block
#   no_pred     the displacement prediction off
#   capture     base for STEPS steps (use STEPS=1) that saves the solid velocity block of its first Jacobian to
#               RUNS/<run>/solid_block, for jobs/experiments/vs_coarse_screen.py on the same number of ranks
#   s_ovl4      ASM on the solid with overlap 4 instead of 2 (and s_ovl6, overlap 6): one-level Schwarz without a
#               coarse space degrades as the overlap thins against the subdomains, and the sac refinement makes two
#               cell layers physically thinner there (about 0.5 mm in the twin against 1.3 mm on vasp08_800k_ends)
#   s_aff16     a coarse space for the solid Schwarz (SOLVER=two_level_on_solid): multiplicative two-level Schwarz
#               with the 12 affine modes on each of 16 parts of every rank's solid nodes, MUMPS on the coarse
#               matrix; the best of the frozen-block screen (jobs/experiments/vs_coarse_screen.py, aff16_asm2)
#   s_rbm16     the same with the 6 rigid-body modes per part
#   s_aff16_tel s_aff16 with the coarse MUMPS solve telescoped onto an eighth of the ranks (contiguous, so on the
#               first node of a multi-node job): MUMPS triangular solves did not scale across nodes at 800k
#
# The other classical term, the number of subdomains, by a rank sweep of base and s_mumps (the gap between them is
# what the Schwarz solid block costs at that rank count), each with its own PREFIX, e.g.
#   SUBMIT=1 SNAPSHOTS=t1.1412 VARIANTS="base s_mumps" NTASKS=16 NTASKS_PER_SOCKET=8 PREFIX=pcswap_twin_r16 ...
#
# The run whose block is slow comes back to about 6-9 FGMRES iterations per decade when it is swapped. Compare with
#   python jobs/experiments/pc_block_swap_summary.py ~/aneurismFSI/logs/pcswap_twin_*.txt
#
# Each run starts with a freshly assembled Jacobian, so compare variants with base, not with the twin's own steps
# (whose Jacobian was older). All runs use the same rank count, so the block Jacobi and ASM subdomains agree; base is
# the twin's 64 defq ranks. -log_view goes to each run's folder, for the setup times (MatLUFactorNum, PCSetUp).
#
#   bash jobs/experiments/pc_block_swap_twin.sh              # print the sbatch commands only
#   SUBMIT=1 bash jobs/experiments/pc_block_swap_twin.sh     # submit, one job per snapshot and variant
#   LOCAL=1 NTASKS=28 STEPS=1 bash jobs/experiments/pc_block_swap_twin.sh   # run here with mpirun, one by one
#
# Variables: SNAPSHOTS (default t1.1412, systole at the peak plateau, and t0.8560, late diastole), VARIANTS (default
# the first nine above), STEPS, PREFIX (default pcswap_twin), PARTITION, NODES, NTASKS, NTASKS_PER_SOCKET (default defq,
# 1, 64, 32), TIME_LIMIT, START_RUN (default aneurism_800k_twin_qg), MESH, MESH_MOTION (the MESH_MOTION_OPTIONS of all but
# mm_mumps; default the twin's CG + GAMG, None with LOCAL=1), RUNS, REPO, SUBMIT, LOCAL, PYTHON (LOCAL only),
# EXCLUSIVE (default 1; 0 lets jobs share a node, one core per rank by jobs/fsi/aneurismFSI.sh's --hint=nomultithread:
# the iteration counts stay comparable, the step times do not).
# The twin's mesh is in the checkout it ran from; on eX3 pass
#   MESH=~/code/aneurism-fsi-5M/new_meshes/aneurysm_800k_sac_predeformed_opt_tagged.xdmf
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
RUNS=${RUNS:-$HOME/aneurismFSI/runs}
MESH=${MESH:-$REPO/new_meshes/aneurysm_800k_sac_predeformed_opt_tagged.xdmf}
START_RUN=${START_RUN:-aneurism_800k_twin_qg}
SNAPSHOTS=${SNAPSHOTS:-t1.1412 t0.8560}
PREFIX=${PREFIX:-pcswap_twin}
STEPS=${STEPS:-30}
VARIANTS=${VARIANTS:-base f_lu s_mumps v_lu p_lu v_p_lu ks1e5 mm_mumps block_conv}
PARTITION=${PARTITION:-defq}
NODES=${NODES:-1}
NTASKS=${NTASKS:-64}
NTASKS_PER_SOCKET=${NTASKS_PER_SOCKET:-32}
TIME_LIMIT=${TIME_LIMIT:-0-02:00:00}
SUBMIT=${SUBMIT:-0}
LOCAL=${LOCAL:-0}
EXCLUSIVE=${EXCLUSIVE:-1}

# The twin's settings (jobs/cases/aneurism_800k_twin.sh on jobs/aneurism_submit.sh, as its run_info.txt records them)
DT=2e-4
MESH_MOTION_GAMG='{"ksp_type": "cg", "ksp_rtol": 1e-3, "ksp_atol": 0.0, "ksp_max_it": 500, "pc_type": "python", '
MESH_MOTION_GAMG+='"pc_python_type": "xfsi_solver.tools.petsc_reuse.IdenticalInterleavedBlocksPC", '
MESH_MOTION_GAMG+='"identical_interleaved_blocks_num": 3, "block_pc_type": "gamg"}'
# The mesh motion of every variant but mm_mumps. The workstation's PETSc (fenicsx-env) segfaults in this block-GAMG
# mesh motion and eX3's does not (~/fsi-library/infrastructure/environments.md), so LOCAL=1 uses the exact one (None)
if [[ $LOCAL == 1 ]]; then
    MESH_MOTION=${MESH_MOTION:-None}
    VASP_FC_DIR=${VASP_FC_DIR:-$HOME/code/VaSP/src/vasp/simulations}
else
    MESH_MOTION=${MESH_MOTION:-$MESH_MOTION_GAMG}
    VASP_FC_DIR=${VASP_FC_DIR:-/home/hellanottar/aneurismFSI/vasp_fc}
fi
TWIN=(BCS=vasp Q_MEAN=3.575238e-06 P_MEAN=11200.0 T_CYCLE=0.951 VASP_FC_DIR="$VASP_FC_DIR"
    THETA_SHIFT=None RELATIVE_THETA_SHIFT=10
    SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}'
    ROBIN_K_S=0.0 ROBIN_C_S=10.0 BACKFLOW_BETA=1.0 INTERFACE_LOAD=follower
    SNES_ATOL_DIMENSIONLESS=1e-7 GAMMA_REASSEMBLE=0.2 PREDICT_DISPLACEMENTS=True
    MAX_QUADRATURE_DEGREE=6 MESH_MOTION_MAX_QUADRATURE_DEGREE=6
    DT="$DT" OUTPUT_EVERY=None CHECKPOINT_EVERY=None NUM_SNAPSHOTS=0 VASP_LOG=False)
if [[ $LOCAL != 1 ]]; then
    TWIN+=(PYTHONPATH_PREPEND=/home/hellanottar/aneurismFSI/venvs/io4dolfinx-2.2.1/lib/python3.13/site-packages)
fi

lu() {  # options prefix: MUMPS LU on that block
    echo "\"$1pc_type\": \"lu\", \"$1pc_factor_mat_solver_type\": \"mumps\""
}
F=fieldsplit_v_0_fieldsplit_f_
S=fieldsplit_v_0_fieldsplit_s_
variant_vars() {  # variant, snapshot -> the words for jobs/fsi/aneurismFSI.sh that differ from base
    local solver=asm_on_solid update=""
    case $1 in
        base) ;;
        f_lu) update="{$(lu $F)}" ;;
        s_mumps) solver=mumps_on_solid ;;
        v_lu) update="{$(lu fieldsplit_v_0_)}" ;;
        p_lu) update="{$(lu fieldsplit_p_1_)}" ;;
        v_p_lu) update="{$(lu fieldsplit_v_0_), $(lu fieldsplit_p_1_)}" ;;
        ks1e5) echo ROBIN_K_S=1.0e5 ;;
        mm_mumps) echo MESH_MOTION_OPTIONS=None ;;
        block_conv) echo KSP_BLOCK_CONVERGENCE=True ;;
        f_ilu1) update="{\"${F}sub_pc_factor_levels\": 1}" ;;
        f_asm) update="{\"${F}pc_type\": \"asm\", \"${F}pc_asm_overlap\": 1, \"${F}sub_pc_type\": \"ilu\"}" ;;
        no_pred) echo PREDICT_DISPLACEMENTS=False ;;
        capture) echo "SOLID_BLOCK_SAVE_DIR=$RUNS/${PREFIX}_${2}_capture/solid_block" ;;
        s_ovl4) update="{\"${S}pc_asm_overlap\": 4}" ;;
        s_ovl6) update="{\"${S}pc_asm_overlap\": 6}" ;;
        s_aff16) solver=two_level_on_solid ;;
        s_rbm16) solver=two_level_on_solid update="{\"${S}coarse_space\": \"rbm\"}" ;;
        s_aff16_tel)
            solver=two_level_on_solid
            update="{\"${S}coarse_pc_type\": \"telescope\", \"${S}coarse_pc_telescope_reduction_factor\": 8, "
            update+="\"${S}coarse_telescope_ksp_type\": \"preonly\", $(lu "${S}coarse_telescope_")}"
            ;;
        *) echo "Unknown variant $1" >&2; return 1 ;;
    esac
    echo "SOLVER=$solver"
    [[ $1 == mm_mumps ]] || echo "MESH_MOTION_OPTIONS=$MESH_MOTION"
    [[ -z $update ]] || echo "SOLVER_OPTIONS_UPDATE=$update"
}

missing=0
for file in "$MESH" "${MESH%.xdmf}.h5" "${MESH%.xdmf}_tags.json"; do
    [[ -f $file ]] || { echo "$file not found" >&2; missing=1; }
done
for snapshot in $SNAPSHOTS; do
    [[ -d $RUNS/$START_RUN/snapshots/$snapshot ]] || { echo "$RUNS/$START_RUN/snapshots/$snapshot not found" >&2; missing=1; }
    for variant in $VARIANTS; do
        variant_vars "$variant" "$snapshot" > /dev/null || missing=1
        [[ -e $RUNS/${PREFIX}_${snapshot}_$variant ]] && { echo "$RUNS/${PREFIX}_${snapshot}_$variant exists" >&2; missing=1; }
    done
done
if [[ $SUBMIT == 1 || $LOCAL == 1 ]] && ((missing)); then
    exit 1
fi

NODE=(-p "$PARTITION" -N "$NODES" --ntasks="$NTASKS" --ntasks-per-socket="$NTASKS_PER_SOCKET" -t "$TIME_LIMIT")
[[ $EXCLUSIVE == 1 ]] && NODE+=(--exclusive)
for snapshot in $SNAPSHOTS; do
    t0=${snapshot#t}
    T=$(LC_ALL=C awk -v t0="$t0" -v n="$STEPS" -v dt="$DT" 'BEGIN { printf "%.10g", t0 + n * dt }')
    echo "=== $snapshot: $STEPS steps of $DT from $START_RUN/$snapshot to t = $T; $NTASKS ranks" >&2
    for variant in $VARIANTS; do
        mapfile -t vars < <(variant_vars "$variant" "$snapshot")
        run=${PREFIX}_${snapshot}_$variant
        common=(REPO="$REPO" RUNS="$RUNS" MESH="$MESH" RUN_NAME="$run"
            INITIAL_STATE_RUN="$START_RUN" INITIAL_STATE_SNAPSHOT="$snapshot" T="$T" "${TWIN[@]}" "${vars[@]}"
            PETSC_OPTIONS="-log_view ::ascii_info,:$RUNS/$run/log_view_detail.txt:ascii_info_detail")
        if [[ $LOCAL == 1 ]]; then
            cmd=(env "${common[@]}" LAUNCHER=mpirun NRANKS="$NTASKS" PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
                bash "$REPO/jobs/fsi/aneurismFSI.sh")
            printf '%-10s' "$variant" >&2
            printf ' %q' "${cmd[@]}" >&2
            echo >&2
            mkdir -p "$RUNS/logs"
            "${cmd[@]}" > "$RUNS/logs/$run.txt" 2>&1 || echo "$run failed, see $RUNS/logs/$run.txt" >&2
            continue
        fi
        cmd=(env "${common[@]}" sbatch --parsable --export=ALL -J "$run" "${NODE[@]}" "$REPO/jobs/fsi/aneurismFSI.sh")
        id=$variant
        if [[ $SUBMIT == 1 ]]; then
            id=$("${cmd[@]}")
            id=${id%%;*}
        fi
        printf '%-10s %-10s' "$variant" "$id" >&2
        printf ' %q' "${cmd[@]}" >&2
        echo >&2
    done
done
