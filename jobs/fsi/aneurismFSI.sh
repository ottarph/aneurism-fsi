#!/bin/bash -l
# Run the aneurysm FSI problem with aneurismFSI.solve() on final_mesh_100k on one eX3 node, by default
# up to t = 1 with dt = 1e-4 and the direct (MUMPS LU) solver. Based on jobs/threeDfsi_c0ip.sh of
# fenicsx_fsi_solver. Stage 3 of jobs/pipeline.sh, and the inflation of stage 2 (jobs/predeform/predeform_iterate.sh).
#
#   sbatch jobs/fsi/aneurismFSI.sh
#
# The arguments of solve() are set below. Each can be overridden at submission without
# editing this file, e.g. a restart, or a separate short run:
#   sbatch --export=ALL,RESTART=True jobs/fsi/aneurismFSI.sh
#   sbatch --export=ALL,RUN_NAME=aneurismFSI_100k_short,T=0.1 -t 0-01:00:00 jobs/fsi/aneurismFSI.sh
# Values are inserted as Python expressions: True/False, None, numbers or arithmetic.
#
# With INITIAL_STATE_RUN, a new run starts from the latest checkpoint of that earlier run, with
# its own DT, and only reads from the earlier run's directory. Such a run that stopped is resumed
# with RESTART=True, without INITIAL_STATE_RUN.
#
# SNAPSHOT_TIMES keeps the state at the time steps closest to these times, each in
# RUN_DIR/snapshots/t<t>, named by the time reached (see xfsi_solver.tools.checkpoint.SnapshotWriter),
# besides the restart checkpoints every CHECKPOINT_EVERY steps, which overwrite each other. Separate
# the times by spaces, since sbatch ends a variable of --export at a comma:
#   sbatch --export=ALL,SNAPSHOT_TIMES="0.2 0.4 0.6" jobs/fsi/aneurismFSI.sh
# A restart needs the same SNAPSHOT_TIMES to write the snapshots after its checkpoint. With
# INITIAL_STATE_SNAPSHOT, e.g. t0.4000, a new run starts from that snapshot of INITIAL_STATE_RUN
# instead of its latest checkpoint.
# Without SNAPSHOT_TIMES, a run keeps NUM_SNAPSHOTS (default 20) snapshots evenly spaced over (0, T],
# at T/20, 2T/20, ..., T, each rounded to the nearest step of DT (times that round to the same step are
# kept once). A restart with the same T and DT gets the same times. A run from INITIAL_STATE_RUN skips
# those before its start. NUM_SNAPSHOTS=0 keeps none, the default with BCS=predeform. At 800k a
# snapshot takes about 0.46 GB.
#
# SOLVER is mumps_on_solid (the default; MUMPS_ON_SOLID, FGMRES with a Schur fieldsplit with the velocity block
# split again into the solid dofs within MUMPS_SPHERE_MARGIN metres of the elastic wall (the aneurysm sphere, or the wall outside the rigid slabs at
# the openings on a mesh from retag_rigid_ends.py), by MUMPS LU, and the other solid dofs and
# the fluid dofs, each by block Jacobi with ILU; run with requires_v_sub_IS=True), direct
# (DEFAULT_DIRECT_SOLVER_OPTIONS, MUMPS LU, about 4.6 times slower on 100k), or iterative
# (DEFAULT_ITERATIVE_SOLVER_OPTIONS, the Schur fieldsplit with GAMG on the velocity), which was slow on this mesh.
# asm_on_solid (ASM_ON_SOLID) is mumps_on_solid with additive Schwarz of overlap 2 and a local MUMPS LU on each
# subdomain in place of the global MUMPS LU on those solid dofs. two_level_on_solid (TWO_LEVEL_ON_SOLID) adds a
# coarse space to that Schwarz: the 12 affine modes on each of 16 parts of every rank's solid nodes (solid_coarse.py).
#
# BCS=predeform with PREDEFORM_SOLID=vasp inflates with the wall of predeform.py instead of ours (measurement
# caveat 16): VaSP's compressible three-term Mooney-Rivlin solid (C10 = 0, C01 = 0.02 MPa, C11 = 1.8 MPa, the
# bulk modulus of our mu_s and lambda_s) and its Robin outer wall (k_s = 1e5 Pa/m, c_s = 10 Pa s/m on the free
# outer surface). SOLID_MATERIAL, MOONEY_RIVLIN_3, ROBIN_K_S and ROBIN_C_S set either part on its own, with any
# BCS. MOONEY_RIVLIN_3 is a Python dict, whose commas end a variable of --export, so set it outside:
#   MOONEY_RIVLIN_3='{"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}' sbatch --export=ALL,SOLID_MATERIAL=mooney_rivlin_3 ...
#
# The defaults of PIN_V_R and END_ROBIN_K_S (None) follow the mesh. On a mesh tagged with plane ends (the default of
# make_tagged_mesh.py), only the solid end rings are rigid, PIN_V_R is False, and END_ROBIN_K_S is 1e8 Pa/m: a
# spring on the outer wall at each opening that tapers to zero over END_ROBIN_DIAMETERS (default 1) local
# diameters (aneurismFSI.DEFAULT_END_ROBIN_K_S; END_ROBIN_K_S=0 is plane-only pins). On a mesh split at the FSI
# sphere (make_tagged_mesh.py --no-plane-ends) or with rigid slabs (retag_rigid_ends.py), END_ROBIN_K_S is 0 and
# PIN_V_R is True: v = 0 on the solid nodes farther than MUMPS_SPHERE_MARGIN from the elastic wall, inside the
# rigid wall (aneurismFSI.solve's pin_v_r), without lifting; it needs SKIP_DIRICHLET_LIFTING=True. PIN_V_R=False
# leaves them free, as before the option existed.
#
# BACKFLOW_BETA (default 0: traction-free outlets) turns on backflow stabilisation on the outlets, the traction
# beta rho_f / 2 (v . n)_- v (aneurismFSI.solve's backflow_beta); 1 cancels the kinetic energy that inflow brings in.
#
# The momentum equation of the residual is multiplied by dt, and solve() multiplies the snes_atol and ksp_atol of
# SOLVER by dt (SCALE_ATOL_BY_DT=True, the default), so they, and those of SOLVER_OPTIONS_UPDATE, are given for
# the momentum residual without the factor, as before the solver at 0a9f64f. SCALE_ATOL_BY_DT=False takes them
# as they are. SNES_ATOL_V and SNES_ATOL_P (given together; None: PETSc's test of the whole residual) hold the
# momentum rows (v, given as snes_atol is, times dt) and the mass rows (p, in m^3/s) each to their own absolute
# tolerance (aneurismFSI.solve's snes_atol_v and snes_atol_p). SNES_ATOL_DIMENSIONLESS (default 1e-6; None with
# BCS=predeform) holds each to that fraction of its scale: the momentum rows to it times dt P A (interface pressure
# times FSI area), the mass rows to it times the flow rate Q. SNES_ATOL_V and SNES_ATOL_P take its place when given;
# SNES_ATOL_DIMENSIONLESS=None without them is PETSc's test of the whole residual with snes_atol (of SOLVER and
# SOLVER_OPTIONS_UPDATE), which the block tests otherwise leave unused. KSP_BLOCK_CONVERGENCE=True (with block tolerances) makes FGMRES stop by the same
# blocks, each at ksp_rtol of its part of the right-hand side or below its Newton tolerance.
# SOLID_BLOCK_SAVE_DIR saves the solid velocity block of the first Jacobian, with its residual rows and node
# coordinates, there (aneurismFSI.solve's solid_block_save_dir; jobs/experiments/vs_coarse_screen.py reads it).
#
# INTERFACE_LOAD=follower (the default) applies the interface pressure on the deformed area and normal,
# p cof(F) N dA; INTERFACE_LOAD=dead (VaSP's code) on the reference ones. BCS=predeform inflates with the same
# load, so that the pre-deformation fits the FSI runs; give both stages the same INTERFACE_LOAD.
#
# INTERFACE_ALE=True adds the interface ALE terms to the Jacobian (aneurismFSI.solve's interface_ale), the
# derivatives of the fluid equations through the motion of the interface; the Jacobian is then a nest matrix with
# any SOLVER. INTERFACE_ALE_QUADRATURE_DEGREE (None: that of the residual) integrates them at a lower degree, and
# INTERFACE_ALE_ROWS, a Python tuple of "momentum" and "mass" (both by default), picks the rows that get them;
# its commas end a variable of --export, so set it outside, as MOONEY_RIVLIN_3. INTERFACE_PRESSURE_TRACTION_JACOBIAN
# =True adds only the derivative of the fluid pressure's force on the interface, a lighter alternative, not with
# INTERFACE_ALE; INTERFACE_PRESSURE_TRACTION_QUADRATURE_DEGREE sets its degree.
#
# OUTPUT_EVERY writes VTX BP4 under RUN_DIR/pv/: <run>.bp for u and v, <run>_p.bp for p, and
# <run>_cell_tags.bp for the static cell tags. VTX_SAVE_EVERY is also accepted. OUTPUT_FORMAT=vtkhdf
# writes one VTKHDF file instead, RUN_DIR/pv/<run>.vtkhdf, with u, v, p and the cell tags, gzip-compressed
# with shuffle (xfsi_solver.tools.vtkhdf); with io4dolfinx before 2.2.1 its appends slow down with every
# write, so put 2.2.1 first with PYTHONPATH_PREPEND (below). Restarts add
# _from_t<t> to each of these stems. Checkpoints and snapshots are VTKHDF. The solver still reads
# older ADIOS2 .bp checkpoints for restarts and INITIAL_STATE_RUN. The pinned solver needs io4dolfinx >= 2.1.0.
# Runs from before the November 2026 VTKHDF port lack the det(F) QoI columns required by RESTART=True.
# Continue them as new runs using INITIAL_STATE_RUN.
#
# SKIP_DIRICHLET_LIFTING=True, the default, assembles the residual without lifting the Dirichlet conditions of
# v, whose lifting by the no-slip wall cost about a Jacobian assembly on the wall in every residual; False
# lifts by every condition, as dolfinx does.
#
# PREDICT_DISPLACEMENTS sets the displacements from dt * v_old before each Newton solve, the default
# upstream; on 100k and 200k it saved at most 2 of about 36 Newton iterations in 10 steps at full load.
# GAMMA_REASSEMBLE=None reassembles the Jacobian in every Newton iteration. Its default here stays
# 0.2, as in upstream's job script, although solve() now defaults to 0.1, the best of upstream's
# runs of threeDfsi_simplified.
#
# BCS=vasp runs the pulsatile boundary data of VaSP's aneurysm problem (sub-project 05, see BCS below)
# instead of the steady ones, e.g. two cycles of 0.951 s:
#   sbatch --export=ALL,BCS=vasp,T=1.902,RUN_NAME=aneurismFSI_100k_vasp_bcs -t 1-00:00:00 jobs/fsi/aneurismFSI.sh
#
# BCS=predeform runs VaSP's pre-deformation (predeform.py, sub-project 06) with our solid and the mean loads
# of BCS=vasp (see BCS below): a pseudo-transient inflation of the imaged mesh to the steady state, by
# default with DT=0.01 to T=1, output every 10 steps and checkpoints every 50. Each step prints max |u_s| and
# its change, and the end the change over the last 10 steps. On 100k, SOLVER=mumps_on_solid took 6.7 FGMRES
# iterations per solve at this DT and agreed with direct to 1e-9 m, in a third of its time. Then subtract the
# last displacement from the mesh with VaSP's vasp-predeform-mesh, which reads it in turtleFSI's save_deg=1
# layout, and tag the result, e.g. for 200k:
#   sbatch -p xeonmaxq --exclusive --export=ALL,BCS=predeform,SOLVER=mumps_on_solid,\
#       MESH=/home/hellanottar/code/aneurism-fsi/new_meshes/final_mesh_200k_tagged.xdmf,\
#       VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,RUN_NAME=predeform_200k -t 0-02:00:00 jobs/fsi/aneurismFSI.sh
#   python vasp_export.py <runs>/predeform_200k meshes/final_mesh_200k.h5 <vasp_dir> --save-deg 1
#   vasp-predeform-mesh --folder <vasp_dir> --mesh-path meshes/final_mesh_200k.h5   # VaSP env, workstation
#   python make_tagged_mesh.py meshes/final_mesh_200k_predeformed.h5 new_meshes/final_mesh_200k_predeformed_tagged.xdmf
#   python predeform_check.py quality meshes/final_mesh_200k.h5 meshes/final_mesh_200k_predeformed.h5
# vasp-predeform-mesh writes <mesh>_predeformed.h5 next to the mesh, and make_tagged_mesh.py reads the VaSP
# files (info, probes) of the original mesh for it. vasp-predeform-mesh is not installed on eX3: copy the
# run's pv/ to the workstation, and the predeformed mesh h5 and its tagged mesh (.xdmf, .h5, _tags.json)
# back. The main run then starts from the predeformed mesh, which the mean load inflates back to about the
# imaged geometry, only roughly: on 100k to within 34% of the inflation at worst and 10% in the mean over
# the FSI wall (4778c49:docs/vasp-integration/06-predeformation.md). We keep to VaSP's one step: a second step,
# from the inflation of that mesh, got to 28% and 7.5% (4778c49:docs/vasp-integration/07-iterative-predeformation.md),
# but inflating the predeformed mesh folds a fluid cell at the FSI wall (det F < 0 from t = 0.57 to 0.69 on 100k
# with the harmonic mesh motion), where solve() now stops. jobs/predeform/predeform_iterate.sh runs the one step on eX3 and
# writes X_1 and its tagged mesh to $RUNS/<RUN_PREFIX>_iterations/it1/, not to new_meshes/; set MESH to the
# tagged mesh there, or copy it to new_meshes/ as below:
#   sbatch --export=ALL,BCS=vasp,T=1.902,MESH=/home/hellanottar/code/aneurism-fsi/new_meshes/final_mesh_200k_predeformed_tagged.xdmf,\
#       RUN_NAME=aneurismFSI_200k_vasp_bcs_predeformed jobs/fsi/aneurismFSI.sh
#
# With VASP_LOG=True, the default, the run writes the lines that VaSP's vasp-log-plotter parses (see
# vasp_log.py): Newton iterations, and every VASP_LOG_EVERY steps the flow statistics, probes, the
# interface pressure and the step time, at about 1% of the time of a step. They go to a file of their own,
# VASP_LOG_FILE, by default RUN_DIR/vasp_logs/<job name>_<job id>.txt (one per job, so a restart does not
# overwrite the log of the run it continues), and stay out of the job log. VASP_LOG_FILE=stdout puts them
# in the job log instead, as before. Plot them in the VaSP environment with
#   vasp-log-plotter <VASP_LOG_FILE> --plot-all --save --output-directory <dir>
#
# Each run gets its own directory, RUN_DIR, in ~/aneurismFSI/runs, which holds the QoIs (with the range of
# det(F) in the solid and on the fluid mesh in the last four columns; a run stops where it is not positive),
# the Newton log (one row per Newton iterate, see xfsi_solver.tools.newton_log), checkpoints, snapshots,
# output, QoI figures and a record of the code version and arguments. The job log goes to
# ~/aneurismFSI/logs, which Slurm does not create: make it before the first submission,
#   mkdir -p ~/aneurismFSI/logs
#
# The mesh is not in git: copy new_meshes/final_mesh_100k_tagged.{xdmf,h5} to the checkout on eX3
# first, with the *_tags.json file that make_tagged_mesh.py writes next to them (the FSI sphere and the
# dome; without it, those of the ICA aneurysm are used). A mesh from VaSP (vasp-generate-mesh) is tagged
# with make_tagged_mesh.py and run with MESH set to it. fenicsx_fsi_solver is not in git either: clone it to external/fenicsx_fsi_solver and check
# out the commit in external/external_commits.txt. The job refuses to run from another commit.
#
# FEniCSx and PETSc come from the Spack environment fenicsx-v011-25112026, a rebuild of fenicsx-v011
# (https://github.com/finsberg/ex3-spack-envs/tree/main/fenicsx-v0.11) with io4dolfinx 2.1.0 and fenicsx-compat
# 0.6.0, which the pinned solver needs (fenicsx-v011 has io4dolfinx 1.4.0).
# xfsi_solver and the scripts here are imported from the checkouts through PYTHONPATH. The
# environment is built for x86_64_v3 (AVX2), which srl-login3 lacks, so check once on srl-login1
# or on a compute node (srun), after activating the environment as below, that everything it
# needs imports:
#   PYTHONPATH=/home/hellanottar/code/aneurism-fsi:/home/hellanottar/code/aneurism-fsi/external/fenicsx_fsi_solver/src \
#       python -c "import aneurismFSI, xfsi_solver.scripts.plot_qois, io4dolfinx, scifem"
#
# The mesh is small (87k cells), and MUMPS gains little from many ranks on it, so the job takes 32
# ranks, split evenly over the two sockets, and not the whole node. On a workstation, 24 ranks took
# about 1.5 s per step before the ramps end at t = 0.05 and about 2.2 s per step after, with the
# Jacobian reassembled in about 3% of the steps: estimated 5 to 7 h for the 10000 steps to t = 1,
# not yet measured on eX3 or with 32 ranks.
#SBATCH -J aneurism-fsi
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-socket=16
#SBATCH --hint=nomultithread
#SBATCH -t 0-12:00:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

# LAUNCHER=srun (the default) runs on eX3, in the Spack environment below. LAUNCHER=mpirun runs on a workstation, with
# NRANKS ranks of the mpirun and PYTHON (default python) of the calling environment, e.g. from the checkout:
#   OMP_NUM_THREADS=1 conda run --no-capture-output -n fenicsx-env env LAUNCHER=mpirun NRANKS=16 \
#       PYTHON=$PWD/.venv/bin/python REPO=$PWD RUNS=$PWD/output/runs BCS=predeform MESH=... bash jobs/fsi/aneurismFSI.sh
# It keeps the FFCx cache in ~/.cache/fenics, so start runs whose forms are not cached yet one at a time.
LAUNCHER=${LAUNCHER:-srun}
if [[ $LAUNCHER == srun ]]; then
    # Before set -u, since the Spack shell setup may read unset variables
    module use /cm/shared/spack-modules/modulefiles
    module load spack
    spack env activate fenicsx-v011-25112026
elif [[ $LAUNCHER != mpirun ]]; then
    echo "LAUNCHER must be srun or mpirun, not $LAUNCHER" >&2
    exit 1
fi

set -euo pipefail

PYTHON=${PYTHON:-python}
if [[ $LAUNCHER == mpirun && -z ${NRANKS:-} ]]; then
    echo "LAUNCHER=mpirun needs NRANKS" >&2
    exit 1
fi

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
XFSI=$REPO/external/fenicsx_fsi_solver
RUNS=${RUNS:-/home/hellanottar/aneurismFSI/runs}
RUN_NAME=${RUN_NAME:-aneurismFSI_final_mesh_100k}
RUN_DIR=$RUNS/$RUN_NAME
INITIAL_STATE_RUN=${INITIAL_STATE_RUN:-}
INITIAL_STATE_SNAPSHOT=${INITIAL_STATE_SNAPSHOT:-}
SNAPSHOT_TIMES=${SNAPSHOT_TIMES:-}

# Arguments of solve(). BCS (see below) sets the defaults of some of them.
BCS=${BCS:-steady}
if [[ $BCS == predeform ]]; then
    # VaSP's predeform.py: dt = 0.01 to T = 1, output every 10 steps (its save_step), checkpoints every 50
    # and no snapshots: the inflation only needs its last state
    DEFAULT_DT=0.01 DEFAULT_OUTPUT_EVERY=10 DEFAULT_CHECKPOINT_EVERY=50 DEFAULT_NUM_SNAPSHOTS=0
    # The inflation keeps PETSc's test of the whole residual (snes_atol, which jobs/pipeline.sh sets): the block
    # tolerances were measured only at dt = 1e-4
    DEFAULT_SNES_ATOL_DIMENSIONLESS=None
else
    DEFAULT_DT=0.0001 DEFAULT_OUTPUT_EVERY=None DEFAULT_CHECKPOINT_EVERY=250 DEFAULT_NUM_SNAPSHOTS=20
    DEFAULT_SNES_ATOL_DIMENSIONLESS=1e-6
fi
# The wall: ours, or with BCS=predeform and PREDEFORM_SOLID=vasp, that of VaSP's predeform.py
PREDEFORM_SOLID=${PREDEFORM_SOLID:-main}
case $PREDEFORM_SOLID in
    main)
        DEFAULT_SOLID_MATERIAL=stvk DEFAULT_MOONEY_RIVLIN_3=None DEFAULT_ROBIN_K_S=0.0 DEFAULT_ROBIN_C_S=0.0
        ;;
    vasp)
        if [[ $BCS != predeform ]]; then
            echo "PREDEFORM_SOLID=vasp is for BCS=predeform; set SOLID_MATERIAL and the rest for BCS=$BCS" >&2
            exit 1
        fi
        DEFAULT_SOLID_MATERIAL=mooney_rivlin_3
        DEFAULT_MOONEY_RIVLIN_3='{"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}'
        DEFAULT_ROBIN_K_S=1.0e5 DEFAULT_ROBIN_C_S=10.0
        ;;
    *)
        echo "PREDEFORM_SOLID must be main or vasp, not $PREDEFORM_SOLID" >&2
        exit 1
        ;;
esac
SOLID_MATERIAL=${SOLID_MATERIAL:-$DEFAULT_SOLID_MATERIAL}
MOONEY_RIVLIN_3=${MOONEY_RIVLIN_3:-$DEFAULT_MOONEY_RIVLIN_3}
ROBIN_K_S=${ROBIN_K_S:-$DEFAULT_ROBIN_K_S}
ROBIN_C_S=${ROBIN_C_S:-$DEFAULT_ROBIN_C_S}
END_ROBIN_K_S=${END_ROBIN_K_S:-None}
END_ROBIN_DIAMETERS=${END_ROBIN_DIAMETERS:-1.0}
BACKFLOW_BETA=${BACKFLOW_BETA:-0.0}
PIN_V_R=${PIN_V_R:-None}
SCALE_ATOL_BY_DT=${SCALE_ATOL_BY_DT:-True}
SNES_ATOL_V=${SNES_ATOL_V:-None}
SNES_ATOL_P=${SNES_ATOL_P:-None}
SNES_ATOL_DIMENSIONLESS=${SNES_ATOL_DIMENSIONLESS:-$DEFAULT_SNES_ATOL_DIMENSIONLESS}
KSP_BLOCK_CONVERGENCE=${KSP_BLOCK_CONVERGENCE:-False}
if [[ -n ${SOLID_BLOCK_SAVE_DIR:-} ]]; then
    SOLID_BLOCK_SAVE_DIR_ARG="\"$SOLID_BLOCK_SAVE_DIR\""
else
    SOLID_BLOCK_SAVE_DIR_ARG=None
fi
INTERFACE_LOAD=${INTERFACE_LOAD:-follower}
INTERFACE_ALE=${INTERFACE_ALE:-False}
INTERFACE_ALE_QUADRATURE_DEGREE=${INTERFACE_ALE_QUADRATURE_DEGREE:-None}
INTERFACE_ALE_ROWS=${INTERFACE_ALE_ROWS:-'("momentum", "mass")'}
INTERFACE_PRESSURE_TRACTION_JACOBIAN=${INTERFACE_PRESSURE_TRACTION_JACOBIAN:-False}
INTERFACE_PRESSURE_TRACTION_QUADRATURE_DEGREE=${INTERFACE_PRESSURE_TRACTION_QUADRATURE_DEGREE:-None}
MESH=${MESH:-$REPO/new_meshes/final_mesh_100k_tagged.xdmf}
T=${T:-1.0}
DT=${DT:-$DEFAULT_DT}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-$DEFAULT_CHECKPOINT_EVERY}
OUTPUT_EVERY=${OUTPUT_EVERY:-${VTX_SAVE_EVERY:-$DEFAULT_OUTPUT_EVERY}}
OUTPUT_FORMAT=${OUTPUT_FORMAT:-vtx}
case $OUTPUT_FORMAT in
    vtx) OUTPUT_SUFFIX=.bp ;;
    vtkhdf) OUTPUT_SUFFIX=.vtkhdf ;;
    *)
        echo "OUTPUT_FORMAT must be vtx or vtkhdf, not \"$OUTPUT_FORMAT\"" >&2
        exit 1
        ;;
esac
NUM_SNAPSHOTS=${NUM_SNAPSHOTS:-$DEFAULT_NUM_SNAPSHOTS}
GAMMA_REASSEMBLE=${GAMMA_REASSEMBLE:-0.2}
PREDICT_DISPLACEMENTS=${PREDICT_DISPLACEMENTS:-True}
SKIP_DIRICHLET_LIFTING=${SKIP_DIRICHLET_LIFTING:-True}
MAX_QUADRATURE_DEGREE=${MAX_QUADRATURE_DEGREE:-6}
MESH_MOTION_MAX_QUADRATURE_DEGREE=${MESH_MOTION_MAX_QUADRATURE_DEGREE:-6}
SOLVER=${SOLVER:-mumps_on_solid}
MUMPS_SPHERE_MARGIN=${MUMPS_SPHERE_MARGIN:-1.0e-3}
U_IN=${U_IN:-0.611}
P_IN_MAX=${P_IN_MAX:-5333.0}
# BCS=steady: the parabolic inflow U_IN and the constant interface pressure P_IN_MAX, ramped up linearly.
# BCS=vasp: the boundary data and fluid of VaSP's aneurysm problem: a Womersley inflow of the waveform
# FC_MCA_10 scaled by Q_MEAN, and the interface pressure FC_Pressure scaled by P_MEAN, both of period
# T_CYCLE and ramped up by cosine ramps over 0.25 s and 0.2 s, with rho_f = 1000 kg/m^3 and VaSP's fixed
# theta = 0.501 (0.5 + 0.001 at any DT, where the steady set-up has 0.5 + DT; THETA_SHIFT changes the
# 0.001, e.g. THETA_SHIFT=0.05 for theta = 0.55; THETA_SHIFT=None gives 0.5 + DT, as jobs/pipeline.sh runs, and
# THETA_SHIFT=None RELATIVE_THETA_SHIFT=c gives 0.5 + c DT). The coefficient
# files are read from VASP_FC_DIR, e.g. src/vasp/simulations of a VaSP checkout (not vendored: GPL).
# BCS=predeform: VaSP's pre-deformation (predeform.py), the steady means of BCS=vasp, from the same
# variables: a parabolic inflow of the flux Q_MEAN, cosine-ramped over [0, 0.2] s, and the interface
# pressure of the cycle mean of that of BCS=vasp (FC_Pressure and P_MEAN; about 11320 Pa), cosine-ramped
# over [T_START_P, T_RAMP_P] = [0.2, 0.9] s, with the fluid of BCS=vasp, theta = 1 (backward Euler), and
# a line per step on the change of the solid displacement.
# Q_MEAN is VaSP's 1.25e-6 m^3/s by default (qv). With MESH_INFO, the _info.json that vasp-generate-mesh wrote for
# the mesh, and no Q_MEAN, it is the generator's flow instead (qg), as jobs/pipeline.sh runs by default: 0.31 m/s
# times the inlet area of the surface, which _info.json gives in mm^2 (3.575e-6 m^3/s for the surface of the vasp08
# meshes; measurement caveat 23, 4778c49:docs/vasp-integration/measurement-caveats.md).
# The coefficient files and the mean flow and pressure of BCS=vasp and BCS=predeform
if [[ $BCS == vasp || $BCS == predeform ]]; then
    VASP_FC_DIR=${VASP_FC_DIR:-$HOME/code/VaSP/src/vasp/simulations}
    if [[ -z ${Q_MEAN:-} && -n ${MESH_INFO:-} ]]; then
        if [[ ! -f $MESH_INFO ]]; then
            echo "MESH_INFO $MESH_INFO not found" >&2
            exit 1
        fi
        Q_MEAN=$("$PYTHON" -c "import json, sys; print(f\"{0.31 * json.load(open(sys.argv[1]))['inlet_area'] * 1e-6:.6e}\")" \
            "$MESH_INFO")
        echo "Q_MEAN = $Q_MEAN m^3/s, the generator's flow of $MESH_INFO"
    fi
    Q_MEAN=${Q_MEAN:-1.25e-6}
    P_MEAN=${P_MEAN:-11200.0}
    T_CYCLE=${T_CYCLE:-0.951}
    for f in FC_MCA_10 FC_Pressure; do
        if [[ ! -f $VASP_FC_DIR/$f ]]; then
            echo "$VASP_FC_DIR/$f not found; set VASP_FC_DIR to VaSP's src/vasp/simulations" >&2
            exit 1
        fi
    done
    VASP_ARGS="    pressure_coefficients_path=\"$VASP_FC_DIR/FC_Pressure\",
    Q_mean=$Q_MEAN,
    P_mean=$P_MEAN,
    T_cycle=$T_CYCLE,
    rho_f=1000.0,
    nu_f=3.5e-3 / 1000.0,"
fi
RAMP_SHAPE=linear
LOG_STEADY_STATE=False
case $BCS in
    steady)
        T_RAMP_U=${T_RAMP_U:-0.05}
        T_RAMP_P=${T_RAMP_P:-0.05}
        T_START_P=${T_START_P:-0.0}
        BCS_ARGS="    U_in=$U_IN,
    p_in_max=$P_IN_MAX,"
        ;;
    vasp)
        T_RAMP_U=${T_RAMP_U:-0.25}
        T_RAMP_P=${T_RAMP_P:-0.2}
        T_START_P=0.0  # the Fourier pressure ramps from 0
        # womersley_nu stays at its default, VaSP's 3.5e-3 (see pulsatile_bcs.py)
        BCS_ARGS="    inflow=\"womersley\",
    interface_pressure=\"fourier\",
    flow_coefficients_path=\"$VASP_FC_DIR/FC_MCA_10\",
$VASP_ARGS
    absolute_theta_shift=${THETA_SHIFT:-0.001},
    relative_theta_shift=${RELATIVE_THETA_SHIFT:-None},"
        ;;
    predeform)
        T_RAMP_U=${T_RAMP_U:-0.2}
        T_START_P=${T_START_P:-0.2}
        T_RAMP_P=${T_RAMP_P:-0.9}
        RAMP_SHAPE=cosine
        LOG_STEADY_STATE=True
        # U_in=None: the flux Q_mean
        BCS_ARGS="    inflow=\"parabolic\",
    U_in=None,
    interface_pressure=\"fourier_mean\",
$VASP_ARGS
    absolute_theta_shift=0.5,"
        ;;
    *)
        echo "BCS must be steady, vasp or predeform, not $BCS" >&2
        exit 1
        ;;
esac
RESTART=${RESTART:-False}
VASP_LOG=${VASP_LOG:-True}
VASP_LOG_EVERY=${VASP_LOG_EVERY:-1}
VASP_LOG_FILE=${VASP_LOG_FILE:-$RUN_DIR/vasp_logs/${SLURM_JOB_NAME:-none}_${SLURM_JOB_ID:-none}.txt}
if [[ $VASP_LOG_FILE == stdout ]]; then
    VASP_LOG_PATH_ARG=None
else
    VASP_LOG_PATH_ARG="\"$VASP_LOG_FILE\""
fi
# A dict of PETSc options merged into those of SOLVER, e.g. SOLVER_OPTIONS_UPDATE='{"ksp_atol": 1e-7}'
SOLVER_OPTIONS_UPDATE=${SOLVER_OPTIONS_UPDATE:-}
# A dict of PETSc options for the mesh-motion KSP, replacing its defaults (MUMPS LU on the x component,
# reused for all three), e.g. MESH_MOTION_OPTIONS='{"ksp_type": "cg", "pc_type": "gamg"}'; None keeps them
MESH_MOTION_OPTIONS=${MESH_MOTION_OPTIONS:-None}
# srun --cpu-bind. Where Slurm counts each hardware thread as a core (rome16q except n049), "cores"
# may put two ranks on one core; there, with --exclusive, bind to the first thread of each core
# instead, e.g. CPU_BIND=map_cpu:0,1,...,15.
CPU_BIND=${CPU_BIND:-cores}

# Only MUMPS_ON_SOLID, ASM_ON_SOLID and TWO_LEVEL_ON_SOLID split the velocity block
REQUIRES_V_SUB_IS_ARG=
case $SOLVER in
    direct) SOLVER_OPTIONS=DEFAULT_DIRECT_SOLVER_OPTIONS ;;
    iterative) SOLVER_OPTIONS=DEFAULT_ITERATIVE_SOLVER_OPTIONS ;;
    mumps_on_solid | asm_on_solid | two_level_on_solid)
        SOLVER_OPTIONS=${SOLVER^^}
        REQUIRES_V_SUB_IS_ARG="    requires_v_sub_IS=True,
    mumps_sphere_margin=$MUMPS_SPHERE_MARGIN,"
        ;;
    *)
        echo "SOLVER must be direct, iterative, mumps_on_solid, asm_on_solid or two_level_on_solid, not $SOLVER" >&2
        exit 1
        ;;
esac
SOLVER_OPTIONS_ARG=$SOLVER_OPTIONS${SOLVER_OPTIONS_UPDATE:+ | $SOLVER_OPTIONS_UPDATE}

if [[ ! -f $MESH ]]; then
    echo "Mesh $MESH not found; copy it to the checkout first" >&2
    exit 1
fi

# The solver is tested against the pinned library commit only
PINNED=$(awk '$1 == "fenicsx_fsi_solver" {print $4}' "$REPO/external/external_commits.txt")
if [[ ! -d $XFSI ]] || [[ $(git -C "$XFSI" rev-parse HEAD) != "$PINNED" ]]; then
    echo "$XFSI is not at the pinned commit $PINNED of external/external_commits.txt" >&2
    exit 1
fi

INITIAL_STATE_DIR=None
if [[ -n $INITIAL_STATE_RUN ]]; then
    initial_state_path=$RUNS/$INITIAL_STATE_RUN/checkpoints
    if [[ -n $INITIAL_STATE_SNAPSHOT ]]; then
        initial_state_path=$RUNS/$INITIAL_STATE_RUN/snapshots/$INITIAL_STATE_SNAPSHOT
    fi
    if [[ ! -d $initial_state_path ]]; then
        echo "No checkpoints in $initial_state_path to start from" >&2
        exit 1
    fi
    INITIAL_STATE_DIR="\"$initial_state_path\""
elif [[ -n $INITIAL_STATE_SNAPSHOT ]]; then
    echo "INITIAL_STATE_SNAPSHOT needs INITIAL_STATE_RUN, the run whose snapshot to start from" >&2
    exit 1
fi

if [[ ! $NUM_SNAPSHOTS =~ ^[0-9]+$ ]]; then
    echo "NUM_SNAPSHOTS must be a whole number, not \"$NUM_SNAPSHOTS\"" >&2
    exit 1
fi
if [[ -z $SNAPSHOT_TIMES ]] && ((NUM_SNAPSHOTS > 0)); then
    # k T / NUM_SNAPSHOTS for k = 1, ..., NUM_SNAPSHOTS, at the nearest step of DT, each step once
    # (LC_ALL=C: a locale with a decimal comma would print 0,05)
    SNAPSHOT_TIMES=$(LC_ALL=C awk -v T="$T" -v dt="$DT" -v n="$NUM_SNAPSHOTS" 'BEGIN {
        last = 0
        for (k = 1; k <= n; k++) {
            s = int(k * T / n / dt + 0.5)
            if (s > last) { printf "%s%.10g", (last > 0 ? " " : ""), s * dt; last = s }
        }
    }')
fi
SNAPSHOT_DIR=None
SNAPSHOT_TIMES_TUPLE="()"
if [[ -n $SNAPSHOT_TIMES ]]; then
    for time in $SNAPSHOT_TIMES; do
        if [[ ! $time =~ ^[0-9.eE+-]+$ ]]; then
            echo "SNAPSHOT_TIMES must be numbers separated by spaces, not \"$SNAPSHOT_TIMES\"" >&2
            exit 1
        fi
    done
    SNAPSHOT_DIR="\"$RUN_DIR/snapshots\""
    # "0.2 0.4" -> (0.2,0.4,)
    SNAPSHOT_TIMES_TUPLE="($(echo $SNAPSHOT_TIMES | tr ' ' ','),)"
fi

# A fresh run must not overwrite an earlier one; a restart needs its checkpoints.
if [[ $RESTART == True ]]; then
    if [[ ! -d $RUN_DIR/checkpoints ]]; then
        echo "No checkpoints in $RUN_DIR to restart from" >&2
        exit 1
    fi
elif [[ -e $RUN_DIR ]]; then
    echo "$RUN_DIR exists; set RESTART=True or choose another RUN_NAME" >&2
    exit 1
fi

mkdir -p "$RUN_DIR"/{pv,qoi,checkpoints}
cd "$RUN_DIR"

# Every rank runs the call from -c; a script on stdin would only reach rank 0
PY=$(cat <<EOF
from aneurismFSI import $SOLVER_OPTIONS, abort_on_uncaught_exception, solve

abort_on_uncaught_exception()
solve(
    mesh_path="$MESH",
    T=$T,
    dt_val=$DT,
    output_path="$RUN_DIR/pv/$RUN_NAME$OUTPUT_SUFFIX",
    qoi_path="$RUN_DIR/qoi/$RUN_NAME.txt",
    newton_log_path="$RUN_DIR/qoi/${RUN_NAME}_newton.txt",
    solver_options=$SOLVER_OPTIONS_ARG,
$REQUIRES_V_SUB_IS_ARG
$BCS_ARGS
    solid_material="$SOLID_MATERIAL",
    mooney_rivlin_3=$MOONEY_RIVLIN_3,
    robin_k_s=$ROBIN_K_S,
    robin_c_s=$ROBIN_C_S,
    end_robin_k_s=$END_ROBIN_K_S,
    end_robin_diameters=$END_ROBIN_DIAMETERS,
    backflow_beta=$BACKFLOW_BETA,
    pin_v_r=$PIN_V_R,
    scale_atol_by_dt=$SCALE_ATOL_BY_DT,
    snes_atol_v=$SNES_ATOL_V,
    snes_atol_p=$SNES_ATOL_P,
    snes_atol_dimensionless=$SNES_ATOL_DIMENSIONLESS,
    ksp_block_convergence=$KSP_BLOCK_CONVERGENCE,
    solid_block_save_dir=$SOLID_BLOCK_SAVE_DIR_ARG,
    interface_load="$INTERFACE_LOAD",
    interface_ale=$INTERFACE_ALE,
    interface_ale_quadrature_degree=$INTERFACE_ALE_QUADRATURE_DEGREE,
    interface_ale_rows=$INTERFACE_ALE_ROWS,
    interface_pressure_traction_jacobian=$INTERFACE_PRESSURE_TRACTION_JACOBIAN,
    interface_pressure_traction_quadrature_degree=$INTERFACE_PRESSURE_TRACTION_QUADRATURE_DEGREE,
    t_ramp_u=$T_RAMP_U,
    t_ramp_p=$T_RAMP_P,
    t_start_p=$T_START_P,
    ramp_shape="$RAMP_SHAPE",
    log_steady_state=$LOG_STEADY_STATE,
    checkpoint_dir="$RUN_DIR/checkpoints",
    checkpoint_every=$CHECKPOINT_EVERY,
    output_every=$OUTPUT_EVERY,
    restart=$RESTART,
    initial_state_dir=$INITIAL_STATE_DIR,
    snapshot_dir=$SNAPSHOT_DIR,
    snapshot_times=$SNAPSHOT_TIMES_TUPLE,
    gamma_reassemble=$GAMMA_REASSEMBLE,
    predict_displacements=$PREDICT_DISPLACEMENTS,
    skip_dirichlet_lifting=$SKIP_DIRICHLET_LIFTING,
    max_quadrature_degree=$MAX_QUADRATURE_DEGREE,
    mesh_motion_options=$MESH_MOTION_OPTIONS,
    mesh_motion_max_quadrature_degree=$MESH_MOTION_MAX_QUADRATURE_DEGREE,
    vasp_log=$VASP_LOG,
    vasp_log_every=$VASP_LOG_EVERY,
    vasp_log_path=$VASP_LOG_PATH_ARG,
)
EOF
)

# Record which code and arguments this run (or restart) used
{
    echo "=== job ${SLURM_JOB_ID:-none} on $(hostname), $(date -Iseconds), ${SLURM_NTASKS:-${NRANKS:-?}} ranks"
    git -C "$REPO" log -1 --format="%H %s"
    git -C "$REPO" status --short
    echo "fenicsx_fsi_solver: $(git -C "$XFSI" log -1 --format="%H %s")"
    git -C "$XFSI" status --short
    echo "$PY"
} >> run_info.txt
echo "$PY"

# Plot the QoIs of the whole run (with any earlier restarts) into RUN_DIR/figures, as main() of
# aneurismFSI.py does. Run serially after the solve, since every rank of the solve would plot.
PLOT=$(cat <<EOF
from xfsi_solver.scripts.plot_qois import plot_run_qois

from aneurysm_qoi import ANEURYSM_QOI_LABELS

plot_run_qois(
    "$RUN_DIR/qoi/$RUN_NAME.txt",
    $T,
    qoi_labels=ANEURYSM_QOI_LABELS,
    reference_file=None,
    closeup_interval=(0.9 * $T, $T),
    figure_dir="$RUN_DIR/figures/${SLURM_JOB_NAME:-none}_${SLURM_JOB_ID:-none}",
)
EOF
)

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# PYTHONPATH_PREPEND: directories put before everything, the Spack env included, e.g. pure-Python packages newer
# than the env's (installed with pip install --no-deps --target). For OUTPUT_FORMAT=vtkhdf, io4dolfinx 2.2.1:
#   PYTHONPATH_PREPEND=/home/hellanottar/aneurismFSI/venvs/io4dolfinx-2.2.1/lib/python3.13/site-packages
# A PYTHONPATH given to the job does not do this: `spack env activate` above puts the env's site-packages first.
export PYTHONPATH=${PYTHONPATH_PREPEND:+$PYTHONPATH_PREPEND:}$REPO:$XFSI/src${PYTHONPATH:+:$PYTHONPATH}
# FFCx JIT cache on node-local disk, one per job
if [[ $LAUNCHER == srun ]]; then
    export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-${SLURM_JOB_ID:-none}
fi
# Matplotlib (imported by aneurismFSI.py) would otherwise keep its font cache in that empty directory too,
# and every rank would rebuild it at once. Each rebuild runs fc-list, which locks files in ~/.fontconfig on
# NFS: in job 1496285 all 56 ranks deadlocked there. Keep the cache in one shared place and build it once,
# serially, before the solve, so that the ranks only read it.
export MPLCONFIGDIR=${MPLCONFIGDIR:-$HOME/.cache/matplotlib}
"$PYTHON" -c "import matplotlib.font_manager"
# The io4dolfinx the job imports, in run_info.txt. VTKHDF visualization output needs 2.2.1 or later: with the
# Spack env's 2.2.0 every append gets slower (eX3 job 1561002 against 1552973; ~/fsi-library/topics/checkpointing.md),
# so refuse to start without it (PYTHONPATH_PREPEND, above).
IO4DOLFINX=$("$PYTHON" -c "import io4dolfinx; print(io4dolfinx.__version__, io4dolfinx.__file__)")
echo "io4dolfinx $IO4DOLFINX" | tee -a "$RUN_DIR/run_info.txt"
if [[ $OUTPUT_FORMAT == vtkhdf && $OUTPUT_EVERY != None ]] &&
    ! "$PYTHON" -c "import io4dolfinx, sys; v = tuple(int(x) for x in io4dolfinx.__version__.split('.')[:3]); sys.exit(v < (2, 2, 1))"; then
    echo "OUTPUT_FORMAT=vtkhdf needs io4dolfinx >= 2.2.1, but the job imports $IO4DOLFINX; set PYTHONPATH_PREPEND" >&2
    exit 1
fi
# InfiniBand (and shared memory on the node) through UCX
export OMPI_MCA_pml=ucx
# Without Open MPI's HAN collectives (coll/han), which only take over on more than one node. With them,
# every run over two nodes aborted in MPI_Finalize (called by PetscFinalize after -log_view) with glibc
# heap corruption ("corrupted double-linked list"), in HAN's teardown of its subcommunicators while
# Open MPI frees the communicators still allocated, and Slurm marked the job FAILED, which breaks
# --dependency=afterok chains. Open MPI 5.0.8, 100k on 2 defq nodes: 1523765 (MUMPS_ON_SOLID) and
# 1523771 (direct) aborted, 1523766 without HAN exited cleanly, at the same time per step; collecting
# Python garbage before exit did not help (1523767). The collectives then come from coll/tuned, as on
# one node.
export OMPI_MCA_coll=^han

# Slurm does not confine jobs to their cores (at least on defq), so mpirun's own binding may
# put the ranks on other jobs' cores and fill one socket first. srun binds them to the cores
# Slurm allocated, which --ntasks-per-socket splits over the sockets.
#
# Plot also after a failed solve, to see how far it got, but still let the job fail with it
status=0
if [[ $LAUNCHER == srun ]]; then
    srun --mpi=pmix --cpu-bind="$CPU_BIND" python -u -c "$PY" || status=$?
else
    mpirun -n "$NRANKS" "$PYTHON" -u -c "$PY" || status=$?
fi

# Without the solve's PETSC_OPTIONS: with -log_view to a file, the plot step, which also initialises PETSc,
# overwrote the solve's profile (1496341)
PETSC_OPTIONS= "$PYTHON" -u -c "$PLOT"
# A login shell (bash -l) runs ~/.bash_logout at `exit`. On eX3 that runs clear_console when SHLVL is 1,
# as in jobs submitted over a non-interactive ssh, and it fails without a terminal: under set -e that
# made the job exit with 1 after a successful run.
set +e
exit $status
