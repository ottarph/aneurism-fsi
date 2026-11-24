#!/bin/bash -l
# Run VaSP v1.1's post-processing on a VaSP run folder written by jobs/post/vasp_export.sh, in the conda
# environment of 4778c49:docs/vasp-integration/vasp-env.md. Runs under Slurm or with bash on a workstation, e.g.
#
#   sbatch --export=ALL,OUT=$HOME/aneurismFSI_vasp/aneurismFSI_final_mesh_600k jobs/post/vasp_postprocess.sh
#   OUT=~/aneurismFSI_vasp/600k NP=8 bash jobs/post/vasp_postprocess.sh
#   OUT=~/aneurismFSI_vasp/600k STEPS="spectrum spectrograms" bash jobs/post/vasp_postprocess.sh
#
# The steps, in order (STEPS selects some of them; later steps need the output of earlier ones):
#   refine        vasp-refine-mesh: Mesh/mesh_refined.h5, numbered as Visualization/velocity.h5 (serial)
#   separate      vasp-separate-mesh: fluid and solid meshes, of mesh.h5 and mesh_refined.h5 (serial)
#   hdf5          vasp-create-hdf5: u (fluid) and d (solid) on P1 of the refined meshes, for the window,
#                 in Visualization_separate_domain/ (serial)
#   hemo          vasp-compute-hemo: WSS of every step, TAWSS, OSI, RRT, ECAP and TWSSG over the window,
#                 in Hemodynamic_indices/ (NP ranks)
#   stress        vasp-compute-stress: Green-Lagrange strain, true stress and their maximum principal
#                 values in the solid, in StressStrain/ (NP ranks)
#   spectrum      vasp-create-spectrum for d, v and p, through the workaround below (serial)
#   spectrograms  vasp-create-spectrograms-chromagrams for d, v and p (serial)
#   hipass        vasp-create-hi-pass-viz for d, band-pass filtered fields in the BANDS (serial)
# The spectra and spectrograms go to Spectrograms/, named after the parent folder of OUT.
#
# Variables:
#   OUT       the VaSP run folder. Required.
#   VASP_ENV  the conda environment of VaSP. Default: ~/miniforge3/envs/vasp. Its bin/ goes first on
#             PATH; `conda run` is not used, since it takes options such as -v of the tools as its own.
#   NP        MPI ranks of hemo and stress. Default: SLURM_NTASKS, else 8.
#   T0, T1    the window. Default: the first converted (not padding) step and the last step. The
#             converted folder should hold only the window: vasp_export.py's --t-min and --t-max.
#   BANDS     frequency bands (Hz) of hipass, pairs. Default: "25 100 100 250 250 450", below the
#             Nyquist frequency of 1 kHz sampling.
#   STEPS     the steps to run. Default: all.
#   QUANTITIES  the quantities of spectrum and spectrograms. Default: "d v p". In an array job each task takes
#             one of them, by SLURM_ARRAY_TASK_ID, so that jobs/pipeline.sh runs the three side by side.
#
# jobs/pipeline.sh runs this script as stage 4 in several jobs on the same folder: refine, separate and hdf5
# (serial); then hemo and stress (16 ranks each) and spectrum with spectrograms (an array of 3 serial tasks over
# d, v and p) side by side. They write separate folders, except that the spectral tools of d, v and p create
# the same npz_* folder, by a mkdir that fails if it exists (create_transformed_matrix of VaSP v1.1): each
# array task waits 20 s per index first, so that one creates it before the others look. The spectral tools
# read Mesh/mesh_refined.h5 (save_deg 2), so they need refine.
#
# Pinned arguments, all from VaSP's --help and the windows of our runs:
#   - vasp-create-hdf5 gets -st T0 + dt/2: its start index int(st / dt) - 1 can round down to the padding
#     step before T0 (see vasp_export.py). The h5py tools get --start-time T0, which they round.
#   - The spectral tools (spectrum, spectrograms, hipass) get --end-time T1 - dt/4. VaSP's
#     create_transformed_matrix allocates int((t1 - t0) / dt) - 1 columns but fills round(t1 / dt) - 2 -
#     round(t0 / dt) of them, so when t1 - t0 rounds up in floating point (t0 = 0.951, t1 = 1.902: 951.0000001)
#     the last column stays 0, a jump at the end of every series. With t1 - dt/4 both counts are equal; the
#     series still ends at the step 2 dt before T1, as VaSP's tools always do.
#   - hemo and stress delete Hemodynamic_indices/ and StressStrain/ first: VaSP appends to the XDMF files there,
#     so a rerun after an interrupted one would list the interrupted steps first.
#   - The spectral tools sample 1000 random points (VaSP's default) in fsi_region, the aneurysm sphere of
#     default_variables.json, with the default high-pass at 25 Hz and --ylim at the Nyquist frequency.
#   - p is a scalar, so it needs --component mag: the default, all, looks for x, y and z.
#   - vasp-create-spectrum of v1.1 reads args.point_id where its parser defines --point-ids, and fails on
#     any input. It is run as `python -c` with that attribute added; VaSP itself is unchanged.
#   - OMP_NUM_THREADS=1: otherwise each rank's BLAS starts threads of its own.
#
# Time per step is logged. On a workstation with NP=8, for the 600k window t in [0.9, 1] (101 steps), all
# steps took 70 min: hipass 39 min (serial), hemo 25 min, the rest 6 min; they wrote 21 GB, 12 GB of it
# in StressStrain/. See 4778c49:docs/vasp-integration/results-600k-800k.md for 100k and 800k.
#SBATCH -J vasp-post
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=8
#SBATCH -t 0-12:00:00
# eX3's login nodes set ulimit -v to 16 GiB, and sbatch passes that on: the spectral tools of 951 steps on
# 800k need more (a 1M x 950 matrix is 7.2 GiB). Don't propagate the limits of the submitting shell.
#SBATCH --propagate=NONE
#SBATCH -o /home/hellanottar/aneurismFSI/logs/%x_%j.txt

set -euo pipefail

if [[ -z ${OUT:-} ]]; then
    echo "Set OUT to a VaSP run folder of jobs/post/vasp_export.sh" >&2
    exit 1
fi
OUT=$(realpath "$OUT")
VASP_ENV=${VASP_ENV:-$HOME/miniforge3/envs/vasp}
NP=${NP:-${SLURM_NTASKS:-8}}
BANDS=${BANDS:-25 100 100 250 250 450}
STEPS=${STEPS:-refine separate hdf5 hemo stress spectrum spectrograms hipass}
QUANTITIES=${QUANTITIES:-d v p}
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    read -ra quantities <<< "$QUANTITIES"
    QUANTITIES=${quantities[$SLURM_ARRAY_TASK_ID]}
    # See the header: the first task creates npz_*
    sleep $((20 * SLURM_ARRAY_TASK_ID))
fi
export PATH=$VASP_ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
# Open MPI's shared-memory single copy needs ptrace rights, which workstations often lack
export OMPI_MCA_btl_vader_single_copy_mechanism=none
# The environment's Open MPI warns that it cannot initialize InfiniBand (openib) on eX3; the steps run on one node,
# over shared memory
export OMPI_MCA_btl=${OMPI_MCA_btl:-^openib}

# The window and the time between steps, from the converted folder
read -r DT FIRST LAST < <(python - "$OUT" <<'EOF'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
dt = json.loads((out / "Checkpoint" / "default_variables.json").read_text())["dt"]
steps = re.findall(r'<Time Value="(.+?)".*?"HDF">(.+?):/', (out / "Visualization" / "velocity.xdmf").read_text(), re.S)
real = [float(t) for t, h5 in steps if not h5.endswith("_padding.h5")]
print(dt, real[0], real[-1])
EOF
)
T0=${T0:-$FIRST}
T1=${T1:-$LAST}
ST_HDF5=$(python -c "print($T0 + $DT / 2)")
NYQUIST=$(python -c "print(round(1 / (2 * $DT)))")
# The end time of the spectral tools, see the header
ET_SPECTRAL=$(python -c "print($T1 - $DT / 4)")
echo "VaSP post-processing of $OUT, t in [$T0, $T1], dt = $DT, Nyquist frequency $NYQUIST Hz, steps: $STEPS"
echo "Spectral quantities: $QUANTITIES"

# `vasp-create-spectrum` with the attribute its main() reads added, see the header
SPECTRUM="from vasp.postprocessing.postprocessing_h5py import create_spectrum as c, spectrograms as s
r = s.read_command_line_spec
s.read_command_line_spec = lambda: (a := r(), setattr(a, 'point_id', a.point_ids), a)[2]
c.main()"

run() {
    echo "=== $* ($(date -Iseconds))"
    local start=$SECONDS
    "$@" 2>&1 | { grep --line-buffered -v "pkg_resources\|^  import pkg_resources\|^WARNING: Oasis" || true; }
    echo "=== $(($SECONDS - start)) s: $1 ${2:-}"
}

component() { [[ $1 == p ]] && echo "--component mag" || true; }

for step in $STEPS; do
    case $step in
        refine) run vasp-refine-mesh --folder "$OUT" ;;
        separate) run vasp-separate-mesh --folder "$OUT" ;;
        hdf5) run vasp-create-hdf5 --folder "$OUT" -st "$ST_HDF5" -et "$T1" ;;
        hemo) rm -rf "$OUT/Hemodynamic_indices"; run mpirun -n "$NP" vasp-compute-hemo --folder "$OUT" ;;
        stress) rm -rf "$OUT/StressStrain"; run mpirun -n "$NP" vasp-compute-stress --folder "$OUT" ;;
        spectrum)
            for q in $QUANTITIES; do
                # shellcheck disable=SC2046
                run python -c "$SPECTRUM" --folder "$OUT" --quantity $q $(component $q) \
                    --start-time "$T0" --end-time "$ET_SPECTRAL"
            done
            ;;
        spectrograms)
            for q in $QUANTITIES; do
                # shellcheck disable=SC2046
                run vasp-create-spectrograms-chromagrams --folder "$OUT" --quantity $q $(component $q) \
                    --start-time "$T0" --end-time "$ET_SPECTRAL" --ylim "$NYQUIST"
            done
            ;;
        hipass)
            # shellcheck disable=SC2086
            run vasp-create-hi-pass-viz --folder "$OUT" --quantity d --start-time "$T0" --end-time "$ET_SPECTRAL" \
                --bands $BANDS --overwrite
            ;;
        *)
            echo "Unknown step $step" >&2
            exit 1
            ;;
    esac
done
echo "Done: $(du -sh "$OUT" | cut -f1) in $OUT"
