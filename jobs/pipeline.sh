#!/bin/bash
# Submit the aneurysm pipeline of one or more cases on eX3: each stage is its own Slurm job (or a few), sized for
# what it does, and each waits for the jobs it reads from (--dependency=afterok). A case is a file of variables,
# jobs/cases/<case>.sh, which is sourced; see jobs/aneurism_submit.sh, the large run, and jobs/cases/test_200k.sh. Run it on an eX3 login node, in the
# checkout:
#
#   bash jobs/pipeline.sh jobs/cases/<case>.sh                         # print the sbatch commands only
#   SUBMIT=1 bash jobs/pipeline.sh jobs/cases/<case>.sh                # submit them
#   STAGES="post vis" SUBMIT=1 bash jobs/pipeline.sh jobs/cases/...    # some stages, on the outputs of earlier ones
#   AFTER=1494200 STAGES="post vis" SUBMIT=1 bash jobs/pipeline.sh ...  # the first job also waits for job 1494200
#
# (Never sbatch --test-only on eX3: the dry run prints the commands instead.)
#
# The stages, and what each job needs. The times are measured on 800k, one 952-step cycle at dt = 1e-3 (~/fsi-library);
# a mesh of 5-8 million cells will need several times more, and more nodes for the FSI:
#   mesh       jobs/mesh/vasp_generate_meshes.sh   serial, slowq, 1-2 min; vasp env. Untagged mesh.h5 and VaSP's
#                                                  _info.json and probes in MESH_ROOT/MESH_NAME/.
#   predeform  jobs/predeform/predeform_iterate.sh one parallel job, a node: tags the imaged mesh x, inflates it
#                                                  (BCS=predeform; 13-31 min at VaSP's flow, up to 3 h at the
#                                                  generator's), exports, writes X_1 and tags it (serial, minutes).
#   refine     jobs/mesh/optimize_refine.sh        with REFINE=1 only: serial, minutes, a few GB. gmsh's optimizer and
#                                                  a refinement of every fluid edge, on the tagged mesh the FSI would
#                                                  run on (X_1, or the imaged mesh with PREDEFORM=0): how the 5M mesh
#                                                  of the large run is made from vasp08_800k.
#   retag      jobs/mesh/retag_rigid_ends.sh       with RIGID_ENDS=1 only: serial, under a minute, 2 GB at 5M cells.
#                                                  The wall rigid only within RIGID_DIAMETERS diameters of each
#                                                  opening and elastic elsewhere, on the mesh the FSI would run on.
#   fsi        jobs/fsi/aneurismFSI.sh             one large parallel job, a node: 1-2 h, up to 20 h at dt = 1e-4.
#   post       jobs/post/vasp_export.sh            serial, about 20 min, 44 GiB
#              jobs/post/vasp_postprocess.sh       STEPS="refine separate hdf5": serial, about 15 min, then
#                                                    STEPS=hemo: 16 ranks, 3.5-4.3 h, the longest
#                                                    STEPS=stress: 16 ranks, about 30 min, 161 GiB
#                                                    STEPS="spectrum spectrograms": an array of 3 serial tasks
#                                                    (d, v, p), up to 50 min each, > 7.2 GiB of memory each
#                                                    STEPS=hipass (only with HIPASS=1): serial, about 1 h per 100 steps
#              jobs/post/vasp_crosscheck.sh        serial, minutes, after all of these
#   vis        jobs/vis/figures.sh                 serial, minutes: VaSP log plots and the post figures in RUN/figures
#
# A stage whose output is there already is skipped, and the next one starts at once: mesh if MESH_ROOT/MESH_NAME/
# MESH_NAME.h5 exists, predeform if the tagged X_1 does, refine if the refined mesh does, retag if the retagged mesh
# does. The others refuse to
# overwrite: fsi if the run directory
# exists (a restart is jobs/fsi/aneurismFSI.sh with RESTART=True, by hand), post if the VaSP folder does (set
# OVERWRITE_POST=1 to replace it, as jobs/post/vasp_export.sh does).
#
# Where a case's files go:
#   MESH_ROOT/MESH_NAME/MESH_NAME.h5                         the imaged mesh x (default MESH_ROOT: meshes/pipeline)
#   new_meshes/MESH_NAME_tagged.xdmf                         x tagged
#   RUNS/predeform_CASE_iterations/it1/MESH_NAME_predeformed{.h5,_tagged.xdmf}   X_1, and the inflation run
#                                                            RUNS/predeform_CASE_it0
#   <X_1 or x tagged, without _tagged.xdmf>_opt{,_rfluid}_tagged.xdmf   with REFINE=1: optimized, then refined
#   <that mesh, without _tagged.xdmf>_ends_tagged.xdmf     with RIGID_ENDS=1: the wall rigid only at the openings
#   RUNS/CASE                                                the FSI run, with figures/ (stage 5)
#   VASP_RUNS/CASE                                           the VaSP folder of stage 4
#   RUNS/pipelines/CASE.txt                                  the job ids and commits of each submission
#
# The flow and the time step. FLOW=generator, the default, is the generator's high flow (qg, measurement caveat 23):
# VaSP's pulsatile inflow and pressure (BCS=vasp) scaled to 0.31 m/s times the inlet area, which jobs/fsi/aneurismFSI.sh
# computes from the mesh's _info.json (MESH_INFO), about 3.575e-6 m^3/s on the vasp08 surface. FLOW=vasp is VaSP's
# Q_MEAN = 1.25e-6 m^3/s (qv), whose inflation keeps VaSP's DT = 0.01, GAMMA_REASSEMBLE=0.2 and snes_atol = 1e-6.
# Either way the main run has our usual theta = 0.5 + dt (THETA_SHIFT=None, not VaSP's fixed 0.501) and the default
# solver, MUMPS_ON_SOLID with ILU(0) on the fluid velocity block. Sub-project 08's qg settings (theta = 0.51, ILU(1),
# an inflation at dt = 0.0025 without Jacobian reuse) are not used: they made dt = 1e-3 work on 200k-800k, where the
# CFL was far above 1. Instead each case sets a DT small enough for a manageable CFL on its mesh: DT in FSI_VARS is
# required for the fsi stage, and at FLOW=generator also in PREDEFORM_VARS for the predeform stage (unless
# PREDEFORM_FLOW=boosted). A case's own VAR=value words come after these defaults, so they replace them one by one.
#
# PREDEFORM_FLOW=boosted (with FLOW=generator) inflates at VaSP's flow instead, with FLOW=vasp's inflation settings
# (dt = 0.01, a sixth to a tenth of the cost), and makes up for the lower flow with a higher interface pressure: P_MEAN
# of the inflation is PREDEFORM_P_MEAN, which the case must set. The main run keeps the generator's flow and P_MEAN.
# Nearly all of the inflation comes from the pressure; the flow adds its own pressure on the wall, about 170 Pa at
# VaSP's flow and 940 Pa at the generator's (area means over the FSI wall). Raising P_MEAN by the difference
# reproduced the generator-flow inflation of vasp08_200k, 400k and 800k to 15 um (2% of max |u_0|; 5 um in the mean),
# against 40 um without it (~/fsi-library/aneurysm/predeformation.md, "Flow's share of the inflation, and the
# pressure boost (2026-11-19)"). The difference hardly depends on the mesh (742, 767 and 769 Pa on 200k, 400k,
# 800k), so for a mesh of the vasp08 surface, take that of 800k: PREDEFORM_P_MEAN=11960.8 (the default
# P_MEAN = 11200 Pa, whose cycle mean is 11322.2 Pa, plus 769 Pa). Another surface needs its own difference, from
# inflations of one mesh at both flows.
#
# A case file sets (bash; the arrays are lists of words):
#   CASE                 the name of the case. Required.
#   MESH_NAME            the mesh. Required. MESH_ROOT, SURFACE, COARSENING, MESH_ARGS and SAC_POINT are for the
#                        mesh stage (see jobs/mesh/vasp_generate_meshes.sh).
#   SAC_POINT            "x y z", a point on the dome in the surface's units (mm), to refine the sac in the mesh
#                        stage. Default: the mesh stage's, "28.77 20.68 28.61", the vasp08 surface's dome, so the
#                        sac is refined unless SAC_POINT=none. The sac then gets cells of about 0.2-0.25 c mm, so
#                        pick COARSENING for the total (c = 1.31 gives about 720k cells on the subdivided surface,
#                        against 1.04 without it).
#   PREDEFORM            1 (default) to run on X_1; 0 to run on the tagged imaged mesh, which must then exist.
#   PREDEFORM_PREFIX     the RUN_PREFIX of the pre-deformation. Default: predeform_CASE.
#   REFINE               1 to run the FSI on the optimized and refined mesh (the refine stage); default 0. The
#                        pre-deformation then runs at the source's resolution, before refining.
#   RIGID_ENDS           1 to run the FSI with the wall rigid only within RIGID_DIAMETERS (default 1) diameters of
#                        each opening and elastic elsewhere (the retag stage); default 0, the wall elastic only in
#                        the FSI sphere. The pre-deformation still inflates the wall split at the FSI sphere:
#                        predeform_iterate.py finds the FSI wall of the legacy mesh by the sphere.
#   FSI_MESH             a tagged mesh made outside the pipeline (meshed, pre-deformed and retagged by hand) for the
#                        fsi stage to run on. The mesh, predeform, refine and retag stages are then left out, and
#                        REFINE, RIGID_ENDS and PREDEFORM have no effect. MESH_ROOT/MESH_NAME/MESH_NAME_info.json must
#                        still exist at FLOW=generator, for the flow. The post stage needs LEGACY_MESH.
#   LEGACY_MESH          with REFINE=1 or FSI_MESH, the legacy mesh.h5 of the mesh the FSI runs on, which the post stage needs
#                        (jobs/post/vasp_export.sh). No code writes one yet (~/fsi-library/aneurysm/
#                        predeformation.md, "The 5M mesh has no legacy mesh.h5 (2026-11-23)"), so without it the
#                        post stage is skipped.
#   FLOW                 generator (default) or vasp, see above.
#   PREDEFORM_FLOW       same (default): inflate at FLOW; or boosted (FLOW=generator only, see above), with
#   PREDEFORM_P_MEAN     P_MEAN of the boosted inflation, e.g. 11960.8 for the vasp08 surface. Required for boosted.
#   SHARED_VARS          VAR=value words for both predeform and fsi, e.g. Q_MEAN=3e-6 to set the flow outright
#   PREDEFORM_VARS       VAR=value words for jobs/predeform/predeform_iterate.sh (and the aneurismFSI.sh it runs)
#   FSI_VARS             VAR=value words for jobs/fsi/aneurismFSI.sh, e.g. T=1.902 DT=1e-3 (two cycles)
#   FSI_STAGES           end times, e.g. "0.375 0.75 1.902": the fsi stage as one job per end time, each waiting for the
#                        one before and restarting from its checkpoints (T=<end time>, RESTART=True after the first),
#                        labelled fsi1, fsi2, ... Each end but the last must fall on a restart checkpoint (a multiple
#                        of CHECKPOINT_EVERY steps of DT): a run writes no checkpoint at its last step, so the next job
#                        would redo the steps since the last one. Set SNAPSHOT_TIMES in FSI_VARS too, since each job
#                        would otherwise place its NUM_SNAPSHOTS snapshots by its own T; each job is given those up to
#                        its end time. Default: one job, to T.
#   EXPORT_VARS          VAR=value words for jobs/post/vasp_export.sh, e.g. T_MIN=0.951
#   POST_VARS            VAR=value words for each jobs/post/vasp_postprocess.sh job, e.g. "BANDS=25 100"
#   HIPASS               1 to run hipass too. Default: 0.
#   <STAGE>_SBATCH       sbatch arguments of each job, replacing the defaults below: MESH_SBATCH, PREDEFORM_SBATCH,
#                        REFINE_SBATCH, RETAG_SBATCH, FSI_SBATCH, EXPORT_SBATCH, PREP_SBATCH, HEMO_SBATCH, STRESS_SBATCH, SPECTRA_SBATCH,
#                        HIPASS_SBATCH, CHECK_SBATCH, VIS_SBATCH.
# Values are passed to the jobs with env, not with --export, so they may hold commas and quotes, such as
# SOLVER_OPTIONS_UPDATE={"snes_atol": 1e-6}. Every job gets the environment of this shell too (--export=ALL), so
# don't run the pipeline with DT, T, MESH and the like exported.
#
# Variables of this script: SUBMIT (1 to submit), STAGES (default "mesh predeform refine retag fsi post
# vis"), AFTER (job ids,
# separated by ":", that the first job waits for), REPO, RUNS, VASP_RUNS, OVERWRITE_POST.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RUNS=${RUNS:-$HOME/aneurismFSI/runs}
VASP_RUNS=${VASP_RUNS:-$HOME/aneurismFSI_vasp}
SUBMIT=${SUBMIT:-0}
STAGES=${STAGES:-mesh predeform refine retag fsi post vis}
AFTER=${AFTER:-}
OVERWRITE_POST=${OVERWRITE_POST:-0}

if [[ $# -eq 0 ]]; then
    echo "Usage: [SUBMIT=1] [STAGES=...] bash jobs/pipeline.sh jobs/cases/<case>.sh ..." >&2
    exit 1
fi
for stage in $STAGES; do
    case $stage in
        mesh | predeform | refine | retag | fsi | post | vis) ;;
        *) echo "Unknown stage $stage; the stages are mesh, predeform, refine, retag, fsi, post and vis" >&2; exit 1 ;;
    esac
done
if [[ $SUBMIT == 1 ]] && ! command -v sbatch > /dev/null; then
    module load slurm 2> /dev/null || true
fi

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

# has_word VAR words...: whether one of the VAR=value words sets VAR
has_word() {
    local var=$1 word
    shift
    for word in "$@"; do
        [[ $word == "$var="* ]] && return 0
    done
    return 1
}

# Submit a job and print its id. submit <label> <dependencies, ":"-separated, or ""> <script> [VAR=value ...] \
#     -- [sbatch arguments ...]. In a dry run, print the command and a placeholder id.
submit() {
    local label=$1 dependency=$2 script=$3
    shift 3
    local vars=()
    while [[ $# -gt 0 && $1 != -- ]]; do
        vars+=("$1")
        shift
    done
    [[ ${1:-} == -- ]] && shift
    local args=(--parsable --export=ALL -J "$CASE-$label" "$@")
    [[ -n $dependency ]] && args+=(--dependency="afterok:$dependency")
    local cmd=(env "${vars[@]}" sbatch "${args[@]}" "$REPO/$script")
    local id
    if [[ $SUBMIT == 1 ]]; then
        id=$("${cmd[@]}")
        id=${id%%;*}
    else
        id=$label
    fi
    {
        printf '%-10s %-12s' "$label" "$id"
        printf ' %q' "${cmd[@]}"
        echo
    } | tee -a "${RECORD:-/dev/null}" >&2
    echo "$id"
}

run_case() {  # the case file
    # The defaults, which the case file may replace
    local CASE= MESH_NAME= MESH_ROOT=$REPO/meshes/pipeline SURFACE= COARSENING= MESH_ARGS= SAC_POINT= PREDEFORM=1 \
        PREDEFORM_PREFIX= REFINE=0 RIGID_ENDS=0 RIGID_DIAMETERS=1.0 LEGACY_MESH= HIPASS=0 FLOW=generator PREDEFORM_FLOW=same PREDEFORM_P_MEAN= \
        FSI_MESH= VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc
    local SHARED_VARS=() PREDEFORM_VARS=() FSI_VARS=() EXPORT_VARS=() POST_VARS=() FSI_STAGES=()
    local MESH_SBATCH=(-p slowq -t 0-01:00:00)
    local PREDEFORM_SBATCH=(-p defq --exclusive --ntasks=32 --ntasks-per-socket=16 -t 0-06:00:00)
    local REFINE_SBATCH=(-p defq --ntasks=1 -t 0-02:00:00)
    local RETAG_SBATCH=(-p defq --ntasks=1 -t 0-00:30:00)
    local FSI_SBATCH=(-p defq --exclusive --ntasks=32 --ntasks-per-socket=16 -t 0-12:00:00)
    local EXPORT_SBATCH=(-p defq --ntasks=1 -t 0-02:00:00)
    local PREP_SBATCH=(-p defq --ntasks=1 -t 0-02:00:00)
    local HEMO_SBATCH=(-p defq --ntasks=16 -t 0-08:00:00)
    local STRESS_SBATCH=(-p defq --ntasks=16 -t 0-02:00:00)
    local SPECTRA_SBATCH=(-p defq --ntasks=1 -t 0-04:00:00)
    local HIPASS_SBATCH=(-p defq --ntasks=1 -t 0-12:00:00)
    local CHECK_SBATCH=(-p defq --ntasks=1 -t 0-02:00:00)
    local VIS_SBATCH=(-p defq --ntasks=1 -t 0-01:00:00)
    # shellcheck disable=SC1090
    source "$1"
    if [[ -z $CASE || -z $MESH_NAME ]]; then
        echo "$1 must set CASE and MESH_NAME" >&2
        return 1
    fi
    # FSI_MESH: the mesh is made outside the pipeline, so the stages that make it have nothing to do (this runs in
    # the case's subshell, so the next case gets STAGES unchanged)
    if [[ -n $FSI_MESH ]]; then
        local stage kept=
        for stage in $STAGES; do
            case $stage in
                mesh | predeform | refine | retag) echo "$stage: FSI_MESH is set; skipped" ;;
                *) kept+=" $stage" ;;
            esac
        done
        STAGES=${kept# }
    fi
    PREDEFORM_PREFIX=${PREDEFORM_PREFIX:-predeform_$CASE}

    local imaged=$MESH_ROOT/$MESH_NAME/$MESH_NAME.h5
    # The flow's defaults (see the header), before the case's own words, which replace them
    local flow_shared=(SOLVER=mumps_on_solid VASP_FC_DIR="$VASP_FC_DIR") flow_predeform flow_fsi
    case $FLOW in
        generator)
            flow_shared+=(MESH_INFO="${imaged%.h5}_info.json")
            flow_predeform=()
            flow_fsi=(BCS=vasp THETA_SHIFT=None)
            ;;
        vasp)
            flow_shared+=(Q_MEAN=1.25e-6)
            flow_predeform=(GAMMA_REASSEMBLE=0.2 'SOLVER_OPTIONS_UPDATE={"snes_atol": 1e-6}')
            flow_fsi=(BCS=vasp THETA_SHIFT=None)
            ;;
        *)
            echo "FLOW must be generator or vasp, not $FLOW" >&2
            return 1
            ;;
    esac
    local predeform_label=$FLOW
    case $PREDEFORM_FLOW in
        same) ;;
        boosted)
            if [[ $FLOW != generator ]]; then
                echo "PREDEFORM_FLOW=boosted is for FLOW=generator, not $FLOW" >&2
                return 1
            fi
            if [[ -z $PREDEFORM_P_MEAN ]]; then
                echo "PREDEFORM_FLOW=boosted needs PREDEFORM_P_MEAN, e.g. 11960.8 for the vasp08 surface" >&2
                return 1
            fi
            # The boost was measured for the generator's flow and the default P_MEAN of the main run
            local word
            for word in "${SHARED_VARS[@]}"; do
                if [[ $word == Q_MEAN=* || $word == P_MEAN=* ]]; then
                    echo "PREDEFORM_FLOW=boosted: $word in SHARED_VARS would change the flow or pressure that" \
                        "PREDEFORM_P_MEAN was measured for" >&2
                    return 1
                fi
            done
            # FLOW=vasp's inflation, at P_MEAN=PREDEFORM_P_MEAN. Q_MEAN takes precedence over MESH_INFO.
            flow_predeform=(Q_MEAN=1.25e-6 P_MEAN="$PREDEFORM_P_MEAN" GAMMA_REASSEMBLE=0.2
                'SOLVER_OPTIONS_UPDATE={"snes_atol": 1e-6}')
            predeform_label="vasp, boosted to P_MEAN=$PREDEFORM_P_MEAN"
            ;;
        *)
            echo "PREDEFORM_FLOW must be same or boosted, not $PREDEFORM_FLOW" >&2
            return 1
            ;;
    esac
    # The time step is the case's (see the header)
    if has_stage fsi && ! has_word DT "${FSI_VARS[@]}"; then
        echo "$1: set DT in FSI_VARS, small enough for a manageable CFL on $MESH_NAME" >&2
        return 1
    fi
    if has_stage fsi && has_stage post && ! has_word OUTPUT_EVERY "${FSI_VARS[@]}"; then
        echo "$1: set OUTPUT_EVERY in FSI_VARS: without it the run writes no output for the post stage" >&2
        return 1
    fi
    if has_stage predeform && [[ $PREDEFORM == 1 && $FLOW == generator && $PREDEFORM_FLOW == same ]] \
        && ! has_word DT "${PREDEFORM_VARS[@]}"; then
        echo "$1: set DT in PREDEFORM_VARS for the inflation at the generator's flow (VaSP's 0.01 is far too large)" >&2
        return 1
    fi
    SHARED_VARS=("${flow_shared[@]}" "${SHARED_VARS[@]}")
    PREDEFORM_VARS=("${flow_predeform[@]}" "${PREDEFORM_VARS[@]}")
    FSI_VARS=("${flow_fsi[@]}" "${FSI_VARS[@]}")
    local imaged_tagged=$REPO/new_meshes/${MESH_NAME}_tagged.xdmf
    local work=$RUNS/${PREDEFORM_PREFIX}_iterations
    local x1=$work/it1/${MESH_NAME}_predeformed.h5
    local run=$RUNS/$CASE out=$VASP_RUNS/$CASE
    # base: the tagged mesh before refining, which the FSI runs on unless REFINE=1
    local base=$imaged_tagged legacy_mesh=$imaged
    if [[ $PREDEFORM == 1 ]]; then
        base=${x1%.h5}_tagged.xdmf
        legacy_mesh=$x1
    fi
    # tagged: the mesh after refining, if REFINE=1; fsi_mesh: that mesh retagged, if RIGID_ENDS=1
    local tagged=$base
    if [[ $REFINE == 1 ]]; then
        tagged=${base%_tagged.xdmf}_opt_rfluid_tagged.xdmf
        legacy_mesh=$LEGACY_MESH
    fi
    local fsi_mesh=$tagged
    if [[ $RIGID_ENDS == 1 ]]; then
        fsi_mesh=${tagged%_tagged.xdmf}_ends_tagged.xdmf
    fi
    if [[ -n $FSI_MESH ]]; then
        fsi_mesh=$FSI_MESH
        legacy_mesh=$LEGACY_MESH
        if has_stage fsi && [[ ! -f $FSI_MESH ]]; then
            echo "FSI_MESH $FSI_MESH not found; copy it (.xdmf, .h5 and _tags.json) to the checkout" >&2
            return 1
        fi
        if has_stage fsi && [[ $FLOW == generator && ! -f ${imaged%.h5}_info.json ]]; then
            echo "${imaged%.h5}_info.json not found: the generator's flow is computed from it" >&2
            return 1
        fi
    fi

    if [[ -n $FSI_MESH ]]; then
        predeform_label="made outside the pipeline, FSI_MESH"
    fi
    echo "=== $CASE ($1): flow $FLOW (pre-deformation: $predeform_label), stages $STAGES"
    if [[ $RIGID_ENDS == 1 && $PREDEFORM == 1 ]] && has_stage predeform; then
        echo "Note: the pre-deformation inflates the wall split at the FSI sphere; the FSI run's wall is elastic" \
            "everywhere but within $RIGID_DIAMETERS diameters of the openings"
    fi
    local RECORD=
    if [[ $SUBMIT == 1 ]]; then
        mkdir -p "$RUNS/pipelines"
        RECORD=$RUNS/pipelines/$CASE.txt
        {
            echo "=== $(date -Iseconds) on $(hostname): $1, stages $STAGES"
            echo "aneurism-fsi: $(git -C "$REPO" log -1 --format='%H %s')"
            git -C "$REPO" status --short
            echo "fenicsx_fsi_solver: $(git -C "$REPO/external/fenicsx_fsi_solver" rev-parse HEAD 2> /dev/null || echo none)"
            sed 's/^/    /' "$1"
        } >> "$RECORD"
    fi

    # The solver must be at the pinned commit (aneurismFSI.sh checks again in the job)
    if has_stage predeform || has_stage fsi; then
        local pinned
        pinned=$(awk '$1 == "fenicsx_fsi_solver" {print $4}' "$REPO/external/external_commits.txt")
        if [[ $(git -C "$REPO/external/fenicsx_fsi_solver" rev-parse HEAD 2> /dev/null) != "$pinned" ]]; then
            echo "external/fenicsx_fsi_solver is not at the pinned commit $pinned" >&2
            return 1
        fi
    fi

    local last=$AFTER  # what the next job waits for

    if has_stage mesh; then
        if [[ -f $imaged ]]; then
            echo "mesh: $imaged exists; skipped"
        else
            last=$(submit mesh "$last" jobs/mesh/vasp_generate_meshes.sh \
                NAMES="$MESH_NAME" OUT="$MESH_ROOT" REPO="$REPO" \
                ${SURFACE:+SURFACE="$SURFACE"} ${COARSENING:+COARSENING="$COARSENING"} \
                ${MESH_ARGS:+MESH_ARGS="$MESH_ARGS"} ${SAC_POINT:+SAC_POINT="$SAC_POINT"} -- "${MESH_SBATCH[@]}")
        fi
    elif [[ ! -f $imaged ]] && { has_stage predeform || { has_stage fsi && [[ $PREDEFORM == 0 ]]; }; }; then
        echo "$imaged not found: add the mesh stage" >&2
        return 1
    fi

    if [[ $PREDEFORM == 0 ]] && has_stage predeform; then
        echo "predeform: PREDEFORM=0; skipped"
    elif has_stage predeform; then
        if [[ -f $base ]]; then
            echo "predeform: $base exists; skipped"
        else
            last=$(submit predeform "$last" jobs/predeform/predeform_iterate.sh \
                "${SHARED_VARS[@]}" "${PREDEFORM_VARS[@]}" REPO="$REPO" RUNS="$RUNS" IMAGED="$imaged" \
                IMAGED_TAGGED="$imaged_tagged" RUN_PREFIX="$PREDEFORM_PREFIX" WORK="$work" \
                -- "${PREDEFORM_SBATCH[@]}")
        fi
    fi

    if [[ $REFINE == 0 ]] && has_stage refine; then
        echo "refine: REFINE=0; skipped"
    elif has_stage refine; then
        if [[ -f $tagged ]]; then
            echo "refine: $tagged exists; skipped"
        else
            if [[ ! -f $base ]] && ! has_stage predeform; then
                echo "$base not found: add the predeform stage (or tag it, with PREDEFORM=0)" >&2
                return 1
            fi
            last=$(submit refine "$last" jobs/mesh/optimize_refine.sh REPO="$REPO" SOURCE="$base" \
                -- "${REFINE_SBATCH[@]}")
        fi
    fi

    if [[ $RIGID_ENDS == 0 ]] && has_stage retag; then
        echo "retag: RIGID_ENDS=0; skipped"
    elif has_stage retag; then
        if [[ -f $fsi_mesh ]]; then
            echo "retag: $fsi_mesh exists; skipped"
        else
            if [[ ! -f $tagged ]] && ! has_stage refine && ! has_stage predeform; then
                echo "$tagged not found: add the stage that makes it" >&2
                return 1
            fi
            last=$(submit retag "$last" jobs/mesh/retag_rigid_ends.sh REPO="$REPO" SOURCE="$tagged" \
                OUT="$fsi_mesh" RIGID_DIAMETERS="$RIGID_DIAMETERS" -- "${RETAG_SBATCH[@]}")
        fi
    fi

    if has_stage fsi; then
        if [[ -e $run ]]; then
            echo "$run exists: leave out the fsi stage, or choose another CASE" >&2
            return 1
        fi
        if [[ -n $FSI_MESH ]]; then
            :  # checked above
        elif [[ $REFINE == 1 && ! -f $tagged ]] && ! has_stage refine; then
            echo "$tagged not found: add the refine stage" >&2
            return 1
        elif [[ $RIGID_ENDS == 1 && ! -f $fsi_mesh ]] && ! has_stage retag; then
            echo "$fsi_mesh not found: add the retag stage" >&2
            return 1
        elif [[ ! -f $tagged && ! -f $base ]]; then
            if [[ $PREDEFORM == 1 ]] && ! has_stage predeform; then
                echo "$base not found: add the predeform stage" >&2
                return 1
            fi
            if [[ $PREDEFORM == 0 ]]; then
                echo "PREDEFORM=0 needs the tagged mesh $base: make it with make_tagged_mesh.py" >&2
                return 1
            fi
        fi
        if [[ ${#FSI_STAGES[@]} -eq 0 ]]; then
            last=$(submit fsi "$last" jobs/fsi/aneurismFSI.sh \
                "${SHARED_VARS[@]}" "${FSI_VARS[@]}" REPO="$REPO" RUNS="$RUNS" MESH="$fsi_mesh" RUN_NAME="$CASE" \
                -- "${FSI_SBATCH[@]}")
        else
            # One job per end time, chained; the later words (T, RESTART, SNAPSHOT_TIMES) replace those of FSI_VARS.
            # The solver refuses snapshot times after its T, so each job gets those of SNAPSHOT_TIMES up to its end
            # (a restart keeps the snapshots the jobs before it wrote).
            local k=0 end restart=False word all_snapshots= snapshots
            for word in "${FSI_VARS[@]}"; do
                [[ $word == SNAPSHOT_TIMES=* ]] && all_snapshots=${word#SNAPSHOT_TIMES=}
            done
            for end in "${FSI_STAGES[@]}"; do
                k=$((k + 1))
                snapshots=()
                if [[ -n $all_snapshots ]]; then
                    snapshots=("SNAPSHOT_TIMES=$(LC_ALL=C awk -v end="$end" \
                        '{ for (i = 1; i <= NF; i++) if ($i <= end * (1 + 1e-9)) printf "%s%s", (n++ ? " " : ""), $i }' \
                        <<< "$all_snapshots")")
                fi
                last=$(submit "fsi$k" "$last" jobs/fsi/aneurismFSI.sh \
                    "${SHARED_VARS[@]}" "${FSI_VARS[@]}" REPO="$REPO" RUNS="$RUNS" MESH="$fsi_mesh" RUN_NAME="$CASE" \
                    T="$end" RESTART=$restart "${snapshots[@]}" -- "${FSI_SBATCH[@]}")
                restart=True
            done
        fi
    fi

    local post=0
    if has_stage post && [[ -z $legacy_mesh ]]; then
        echo "post: skipped: no legacy mesh.h5 of $fsi_mesh; set LEGACY_MESH" \
            "(~/fsi-library/aneurysm/predeformation.md, 'The 5M mesh has no legacy mesh.h5 (2026-11-23)')"
    elif has_stage post; then
        post=1
    fi
    if [[ $post == 1 ]]; then
        if ! has_stage fsi && [[ ! -d $run ]]; then
            echo "$run not found: add the fsi stage" >&2
            return 1
        fi
        if [[ -e $out && $OVERWRITE_POST != 1 ]]; then
            echo "$out exists: set OVERWRITE_POST=1 to replace it" >&2
            return 1
        fi
        local export_id prep hemo stress spectra hipass= check
        export_id=$(submit export "$last" jobs/post/vasp_export.sh \
            "${EXPORT_VARS[@]}" REPO="$REPO" RUN="$run" MESH="$legacy_mesh" OUT="$out" -- "${EXPORT_SBATCH[@]}")
        prep=$(submit prep "$export_id" jobs/post/vasp_postprocess.sh \
            "${POST_VARS[@]}" OUT="$out" STEPS="refine separate hdf5" -- "${PREP_SBATCH[@]}")
        hemo=$(submit hemo "$prep" jobs/post/vasp_postprocess.sh \
            "${POST_VARS[@]}" OUT="$out" STEPS=hemo -- "${HEMO_SBATCH[@]}")
        stress=$(submit stress "$prep" jobs/post/vasp_postprocess.sh \
            "${POST_VARS[@]}" OUT="$out" STEPS=stress -- "${STRESS_SBATCH[@]}")
        spectra=$(submit spectra "$prep" jobs/post/vasp_postprocess.sh \
            "${POST_VARS[@]}" OUT="$out" STEPS="spectrum spectrograms" QUANTITIES="d v p" \
            -- --array=0-2 "${SPECTRA_SBATCH[@]}")
        if [[ $HIPASS == 1 ]]; then
            hipass=$(submit hipass "$prep" jobs/post/vasp_postprocess.sh \
                "${POST_VARS[@]}" OUT="$out" STEPS=hipass -- "${HIPASS_SBATCH[@]}")
        fi
        check=$(submit check "$hemo:$stress:$spectra${hipass:+:$hipass}" jobs/post/vasp_crosscheck.sh \
            REPO="$REPO" OUT="$out" RUN="$run" -- "${CHECK_SBATCH[@]}")
        last=$check
    fi

    if has_stage vis; then
        local vis_out=
        if [[ $post == 1 || -d $out ]]; then
            vis_out=$out
        fi
        last=$(submit vis "$last" jobs/vis/figures.sh RUN="$run" ${vis_out:+OUT="$vis_out"} -- "${VIS_SBATCH[@]}")
    fi
    if [[ $SUBMIT != 1 ]]; then
        echo "(dry run: SUBMIT=1 to submit)"
    fi
}

for case_file in "$@"; do
    # Each case in a subshell, so that one case's variables don't leak into the next
    (run_case "$case_file")
done
if [[ $SUBMIT == 1 ]]; then
    squeue -u "$USER" -o "%.10i %.9P %.30j %.8T %.10l %.20R" 2> /dev/null || true
fi
