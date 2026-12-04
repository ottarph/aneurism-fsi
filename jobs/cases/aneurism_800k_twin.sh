#!/bin/bash
# The 800k twin of the large run (jobs/aneurism_submit.sh): the same model and parameters on the sac-refined 800k mesh
# of the same surface, the mesh whose inflation was moved onto the 5M mesh. To run alongside the 5M run (the user's
# request of 2026-12-04). It sources the 5M case, so every solver, physics, output and staging setting there (wall,
# Robin, backflow, theta, dt, T, the five chained jobs, VTKHDF output, D1) carries over, and replaces only:
#   - the mesh: aneurysm_800k_sac (meshes/5M/aneurysm_800k_sac/, VaSP's generator with the sac refinement, 722,287
#     cells), pre-deformed by its own plane-ends inflation (output/runs/predeform_5m_sac/predeform_aneurysm_800k_sac_plane
#     on the workstation: the medium Mooney-Rivlin wall, k_s = 1e5, the tapered end Robin, backflow stabilisation, VaSP's
#     flow with P_MEAN = 11960.8, max |u| = 1.025 mm), the same inflation the 5M mesh was pre-deformed from:
#       predeform_iterate.py update (X_1 = x - u, meshes/5M/aneurysm_800k_sac/aneurysm_800k_sac_predeformed.h5),
#       make_tagged_mesh.py with plane ends, optimize_tagged_mesh.py:
#     aneurysm_800k_sac_predeformed_opt_tagged, 705,570 cells, smallest dihedral angle 6.82 degrees in the fluid and
#     13.36 in the solid. The 5M mesh had the displacement interpolated from this 800k mesh, so the two X_1 differ only
#     by that transfer (fine solid vertices at most 33 um outside the coarse solid);
#   - the flow: the inlet area of aneurysm_800k_sac_info.json (MESH_NAME), 11.53 mm^2 as on the 5M mesh;
#   - theta: 0.5 + c dt with c = 10 (THETA_SHIFT=None RELATIVE_THETA_SHIFT=10; the user's choice of 2026-12-04), in place
#     of the 5M case's fixed 0.5 + 0.001. At the case's dt = 1e-4 both are 0.501; the relative form keeps c = 10 if the
#     twin's dt is changed;
#   - the machine: one defq node, 64 ranks, 2 days per job (defq has no time limit). 800k on 112 xeonmaxq ranks took
#     2.2-3.0 s per step with these solver settings (jobs 1560117 and 1560118, aneurism-fsi@1b8536e:
#     jobs/experiments/vs_phase_128.sh); defq was about 1.5 times slower than xeonmaxq on 800k (~/fsi-library/
#     infrastructure/ex3.md), so a guess is 5-8 s per step, 1.1-1.8 days for the run and 6-9 hours per job, output not
#     included.
# Before submitting, copy to the checkout on eX3:
#   new_meshes/aneurysm_800k_sac_predeformed_opt_tagged.{xdmf,h5} and new_meshes/aneurysm_800k_sac_predeformed_opt_tagged_tags.json
#   meshes/5M/aneurysm_800k_sac/aneurysm_800k_sac_info.json
#
#   bash jobs/cases/aneurism_800k_twin.sh                  # print the sbatch commands only
#   SUBMIT=1 bash jobs/cases/aneurism_800k_twin.sh         # submit them, chained

# As a script: run jobs/pipeline.sh on this file
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    exec bash "$(dirname "$0")/../pipeline.sh" "$0"
fi
# shellcheck disable=SC2034

# shellcheck source=../aneurism_submit.sh
source "$(dirname "${BASH_SOURCE[0]}")/../aneurism_submit.sh"

CASE=aneurism_800k_twin_qg
MESH_NAME=aneurysm_800k_sac
MESH_ROOT=$REPO/meshes/5M
FSI_MESH=$REPO/new_meshes/aneurysm_800k_sac_predeformed_opt_tagged.xdmf
FSI_SBATCH=(-p defq --exclusive --ntasks=64 --ntasks-per-socket=32 -t 2-00:00:00)
FSI_VARS+=(THETA_SHIFT=None RELATIVE_THETA_SHIFT=10)
