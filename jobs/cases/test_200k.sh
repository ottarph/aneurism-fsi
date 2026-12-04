# shellcheck shell=bash disable=SC2034
# A case of jobs/pipeline.sh, optional: a short end-to-end test of every stage on a small mesh, before the large run
# (jobs/aneurism_submit.sh), with its settings. A fresh mesh at the coarsening of vasp08_200k (in meshes/pipeline/, so
# that the mesh stage runs, on slowq); its one-step pre-deformation at VaSP's flow with the boosted pressure (13 min
# for vasp08_200k at that flow in sub-project 08, on 32 defq ranks); 100 steps of dt = 1e-4 at the generator's flow
# (t up to 0.01, at the start of the ramps; VaSP's max CFL of 200k qg was 21 at dt = 1e-3), with theta = 0.5 + dt and
# ILU(0); and all of the post-processing and figures on those steps (each job some minutes). The mesh stage refines
# the sac by default, so the mesh has about 301k cells rather than vasp08_200k's 174k (SAC_POINT=none for those).
#
#   bash jobs/pipeline.sh jobs/cases/test_200k.sh
#   SUBMIT=1 bash jobs/pipeline.sh jobs/cases/test_200k.sh

CASE=pipeline_test_200k
MESH_NAME=pipeline_test_200k
COARSENING=1.84

PREDEFORM_FLOW=boosted
PREDEFORM_P_MEAN=11960.8
PREDEFORM_SBATCH=(-p defq --exclusive --ntasks=32 --ntasks-per-socket=16 -t 0-01:00:00)

SHARED_VARS=(SOLID_MATERIAL=mooney_rivlin_3 'MOONEY_RIVLIN_3={"C10": 0.0, "C01": 0.02e6, "C11": 1.8e6}')
FSI_VARS=(T=0.01 DT=1e-4 OUTPUT_EVERY=1 CHECKPOINT_EVERY=50 NUM_SNAPSHOTS=0)
FSI_SBATCH=(-p defq --exclusive --ntasks=32 --ntasks-per-socket=16 -t 0-01:00:00)

HEMO_SBATCH=(-p defq --ntasks=16 -t 0-01:00:00)
SPECTRA_SBATCH=(-p defq --ntasks=1 -t 0-01:00:00)
