#!/bin/bash
# Backflow at the openings of an aneurismFSI run, on eX3, in one of two modes:
#
#   sbatch jobs/post/outlet_backflow.sh states MESH_XDMF STATE_DIR [STATE_DIR ...]
#       outlet_backflow.py on 32 ranks: saved checkpoints or snapshots (each STATE_DIR holds checkpoint_<i>.bp);
#       prints a table to the log.
#   sbatch jobs/post/outlet_backflow.sh vtx MESH_XDMF VTX_BP OUT_CSV [STRIDE]
#       outlet_backflow_vtx.py on one rank: every STRIDE-th step of the run's VTX output (default every step);
#       writes OUT_CSV.
#
# MESH_XDMF is the tagged mesh of the run (mesh_path in its run_info.txt). For example, the second cycle of the
# 800k qg run at dt = 1e-4 (job 1545063, 2026-11-30, about 30 s):
#
#   R=$HOME/aneurismFSI/runs
#   sbatch jobs/post/outlet_backflow.sh vtx \
#       $R/predeform_vasp08_800k_qg_iterations/it1/vasp08_800k_predeformed_tagged.xdmf \
#       $R/vasp08_800k_qg_dt1e-4_cycle2/pv/vasp08_800k_qg_dt1e-4_cycle2.bp $HOME/cycle2_800k_vtx_1ms.csv
#SBATCH -J outlet-backflow
#SBATCH -p xeonmaxq
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH -t 0-01:00:00
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

# Before set -u, since the Spack shell setup may read unset variables. /etc/profile defines `module` when the job
# was submitted from a shell without it (a non-interactive ssh command).
source /etc/profile
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011-25112026
set -euo pipefail

REPO=${REPO:-/home/hellanottar/code/aneurism-fsi}
# After the Spack env's own PYTHONPATH, which holds its site-packages
export PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-${SLURM_JOB_ID:-none}

mode=${1:-}
shift || true
case $mode in
    states) srun --mpi=pmix python -u "$REPO/outlet_backflow.py" "$@" ;;
    vtx) srun --mpi=pmix -n 1 python -u "$REPO/outlet_backflow_vtx.py" "$@" ;;
    *)
        echo "Usage: sbatch $0 states MESH_XDMF STATE_DIR... | vtx MESH_XDMF VTX_BP OUT_CSV [STRIDE]" >&2
        exit 1
        ;;
esac
