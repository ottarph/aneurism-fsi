# Slotting our solver into the VaSP pipeline

## Goal

Use our dolfinx FSI solver (`aneurismFSI.py`, built on `fenicsx_fsi_solver`) as the simulation stage of
VaSP, the Vascular Fluid–Structure Interaction Pipeline (Yamamoto et al., SoftwareX 32 (2025) 102392,
https://github.com/KVSlab/VaSP, tag `v1.1`). VaSP's meshing then feeds our solver, and VaSP's
post-processing (hemodynamic indices, stress and strain, spectra and spectrograms) runs on our results.
VaSP itself is not modified.

## How VaSP is built

| Stage | VaSP commands | Notes |
|---|---|---|
| 1. Pre-processing (VMTK, VaMPy) | `vasp-generate-mesh`, `vasp-predeform-mesh` | Surface model (`.stl`/`.vtp`) to tetrahedral fluid and solid mesh, `mesh.h5` with `/mesh`, `/domains`, `/boundaries`, plus `mesh_info.json` and `mesh_probe_point.json`. |
| 2. FSI simulation (turtleFSI) | `turtleFSI --problem <file>` | Monolithic Newton on (d, v, p). Problem-file hooks: `set_problem_parameters`, `get_mesh_domain_and_boundaries`, `create_bcs`, `initiate`, `pre_solve`, `post_solve`, `finished`. Output goes to `<run>/Visualization/*.xdmf/.h5` and `<run>/Checkpoint/default_variables.json`. |
| 2b. Diagnostics | `vasp-log-plotter` | Uses regexes on the text log of a run. |
| 3a. Mesh post-processing | `vasp-refine-mesh`, `vasp-separate-mesh` | The refined mesh has one vertex per P2 dof. Its node numbering is corrected to match `Visualization/velocity.h5`. |
| 3b. FEniCS post-processing | `vasp-create-hdf5`, `vasp-compute-hemo`, `vasp-compute-stress` | Splits v and d into fluid and solid, then computes full fields of TAWSS, OSI and the other hemodynamic indices, plus strain and stress. |
| 3c. Signal processing (h5py, scipy) | `vasp-create-spectrum`, `vasp-create-spectrograms-chromagrams`, `vasp-create-hi-pass-viz` | Spectra, spectrograms, bandedness and band-pass filtered modes. |

VaSP and turtleFSI run on legacy FEniCS (`dolfin` 2019). We run on dolfinx 0.11. **The interface between
the two is therefore files only**, with two Python environments:

```
VaSP env (legacy FEniCS + VMTK)          our env (dolfinx 0.11 + xfsi_solver)          VaSP env
-------------------------------          -------------------------------------          --------
vasp-generate-mesh  ──> mesh.h5  ──────> make_tagged_mesh.py ──> aneurismFSI.solve
vasp-predeform-mesh                                                  │ VTX (BP4) output
                                                                     v
                                          vasp_export.py (new) ──> <run>/Visualization, Mesh, Checkpoint
                                                                     │
                                                                     v
                                                         vasp-refine-mesh, vasp-separate-mesh,
                                                         vasp-create-hdf5, vasp-compute-hemo/-stress,
                                                         vasp-create-spectrum/-spectrograms/...
```

## What already works

- `meshread.read_legacy_mesh` reads VaSP and turtleFSI `mesh.h5` files. Our `meshes/final_mesh_*.h5` were
  made this way.
- `boundary_tags.bc_facet_tags` maps the legacy tags (2/3/4 openings, 11 solid ends, 22 interface, 33 outer)
  onto `FacetTag`, and splits the wall at the aneurysm sphere the way VaSP's `fsi_region` does.
- The physics matches the VaSP aneurysm template `src/vasp/simulations/aneurysm.py` in structure:
  - St. Venant–Kirchhoff wall with E = 1 MPa and ν = 0.45.
  - A rigid wall outside a sphere.
  - The pressure load on the solid side of the FSI interface.

  The boundary data differ:

  | | VaSP | ours |
  |---|---|---|
  | Inflow | Pulsatile Womersley | Ramped steady parabolic |
  | Interface pressure | Pulsatile (Fourier series), mean 11200 Pa | Constant 5333 Pa |

## Sub-projects

| # | Brief | Touches | Depends on |
|---|---|---|---|
| 01 | [Mesh input from any VaSP mesh](01-mesh-input.md) | `boundary_tags.py`, `make_tagged_mesh.py`, `meshread.py`, `aneurismFSI.py` (tag checks) | – |
| 02 | [Export our output in VaSP's layout](02-output-converter.md) | new `vasp_export.py`, a new test file | – |
| 03 | [Run VaSP post-processing on our runs](03-postprocessing-run.md) | new job scripts and docs, no solver code | 02 |
| 04 | [VaSP-compatible run log](04-log-format.md) | `aneurismFSI.py` (time loop, Newton monitor) | 01 (same file) |
| 05 | [Pulsatile boundary conditions as in VaSP](05-pulsatile-bcs.md) | `aneurismFSI.py` (BCs), new BC module | 01, 04 (same file) |
| 06 | [Pre-deformation with our solver](06-predeformation.md) | `aneurismFSI.py` (θ, ramps), `vasp_export.py` (`save_deg=1`), `jobs/aneurismFSI.sh` | 01–05 |
| 07 | [Iterated pre-deformation](07-iterative-predeformation.md) | new `predeform_iterate.py`, `jobs/predeform_iterate.sh`, a new test file | 06 |
| 08 | [The full pipeline from the surface, on fine meshes](08-full-pipeline.md) | runs, a meshing job script, docs | 06, 07 |
| 09 | [Pre-deformation by inverse elastostatics](09-inverse-elastostatics.md) (dropped, see Status) | new `inverse_predeform.py`, a new test file | 06, 07 |
| 10 | [VaSP's post-processing of the second cycle of three 800k runs](results-08-postprocessing.md) (results, no brief) | job scripts, `vasp_indices_summary.py`, `vasp_compare_runs.py` | 03, 08 |

There are two tracks that can run in parallel:

- **Track A (solver input and physics):** 01, then 04, then 05, then 06. These all edit `aneurismFSI.py`, so do them
  one at a time, each on a branch made from the previous one, or merge each into
  `vasp-pipeline-integration` before starting the next.
- **Track B (output and post-processing):** 02, then 03. These touch no solver code.

## Status (2026-11-17)

The goal is met: VaSP's meshing feeds our solver, and VaSP's post-processing runs on our results.

- **01–07** are merged. Sub-project 08 used the one-step pre-deformation X_1. It is good enough, and the
  iterated X_2 of 07 is available as an option.
- **08** ran the whole pipeline from the segmented surface. The steps were VaSP's mesh generator at three
  resolutions, X_1, and two cycles at two flow scales. At VaSP's flow the runs converge across resolutions
  within 1–5%. At the higher flow, 800k completes at θ = 0.51 with dt = 1e-3 and at dt = 1e-4. 200k and 400k
  fail in the second cycle; the Addendum of 08 gives the diagnosis.
- **09 is dropped.** Inverse elastostatics folds the wall before full load, so it was not merged. Its branch,
  `vasp/09-inverse-elastostatics`, is kept.
- **10:** VaSP's hemodynamic indices, stress and strain, spectra and spectrograms of three 800k runs, in
  [results-08-postprocessing.md](results-08-postprocessing.md).
- **Solver changes made on the way:**
  - PETSc log stages and a per-rank partition summary in `aneurismFSI.py`.
  - The residual is lifted only by the inflow condition, and only at Newton iteration 0. This cut the 800k
    run time by 30%, with the same iterates.

## Shared context for every sub-project

- **Repository:** `git@github.com:ottarph/aneurism-fsi.git`. Branch off `vasp-pipeline-integration`, one
  branch per sub-project, named `vasp/<NN>-<short-name>`. Do not commit to `main`.
- **Commits:**
  - Make logical, reviewable commits, with tests in the same commit as the code they test.
  - Write commit messages in the imperative.
  - End each commit with a `Co-authored-by: Claude <noreply@anthropic.com>` line.
  - Do not amend, rebase or force-push.
- **Solver dependency:** `fenicsx_fsi_solver` is not in git here. Clone
  `https://github.com/ottarph/fenicsx_fsi_solver.git` into `external/fenicsx_fsi_solver` and check out the
  commit in `external/external_commits.txt`. Then put `.` and `external/fenicsx_fsi_solver/src` on
  `PYTHONPATH`.
- **Meshes and output are not in git.** `meshes/`, `new_meshes/` and `output/` are gitignored. The legacy
  meshes (`meshes/final_mesh_{100k,...,800k}.h5`, plus `final_mesh_100k_refined*.h5`) and the tagged XDMF
  meshes (`new_meshes/*_tagged.{xdmf,h5}`) have to be copied over. On eX3 they are in the checkout and in
  `~/aneurismFSI/runs`.
- **Existing runs with VTX output** are useful test data for 02 and 03. They are on eX3 in
  `~/aneurismFSI/runs/aneurismFSI_final_mesh_{600k,800k}`: T = 1, dt = 1e-4, VTX every 10 steps, 53 GB and
  72 GB. The flow is unsteady after t ≈ 0.1. For smaller tests, make a short 100k run with `vtx_save_every`
  set.
- **Running the solver:** ask before starting any FSI solve. Never run the direct solver (MUMPS LU) on the
  200k mesh or larger outside the cluster. Production runs go through `jobs/aneurismFSI.sh` on eX3 (see its
  header). A smoke test is the 100k mesh with T = 3 dt.
- **VaSP environment:** VaSP v1.1 needs legacy FEniCS and VMTK. Install it from its own instructions
  (https://kvslab.github.io/VaSP/) in a separate conda environment. Never import `dolfin` in our code.
- **Licence:** VaSP is GPL-3.0 and this repo is MIT. Read VaSP's code for its formats and conventions, but do
  not copy its code here. The Fourier coefficient files (`FC_MCA_10`, `FC_Pressure`) are read from a VaSP
  checkout at run time, not vendored.
- **Math in markdown:** write inline math as `\(...\)` and display math as `\[...\]`, not with dollar signs.
