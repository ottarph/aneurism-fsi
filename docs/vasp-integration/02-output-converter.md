# 02 – Export our output in VaSP's layout

Read [README.md](README.md) first for the overall plan and shared context.

## Goal

Add a new script, `vasp_export.py`, that turns the VTX output of an `aneurismFSI.py` run into a VaSP run
folder. VaSP's post-processing (`vasp-refine-mesh` onwards) should then run on that folder unchanged, as
if turtleFSI had written it. Do the conversion after the run and do not touch the solver.

## Our output (input to the converter)

`aneurismFSI.solve` with `vtx_save_every` writes three VTX files, with ADIOS2 engine BP4 and
`VTXMeshPolicy.reuse`, so the mesh is stored only in the first step:

- `<name>.bp`: `u` (displacement) and `v` (velocity), both P2 vector fields on the parent mesh.
  `u` is put together from `u_s` and `u_f` by `SubmeshComposite.gather`.
- `<name>_p.bp`: `p`, a P1 field on the fluid submesh.
- `<name>_cell_tags.bp`: DG0 cell tags, written once.

These are written from a partitioned run. The point order is dolfinx's, block by rank, with duplicated
points on rank boundaries. `trim_vtx.py` already reads and copies these files with `adios2`, and shows how
the blocks and mesh variables are laid out. Reuse its approach.

Other run data:

- the QoI file (`t`, ...)
- the original legacy mesh (`meshes/final_mesh_*.h5`), which the run's XDMF was made from by
  `make_tagged_mesh.py`
- `dt` and `vtx_save_every`, from the run record that `jobs/aneurismFSI.sh` writes in the run directory

## VaSP's expected layout (output of the converter)

This was checked against VaSP v1.1 (`src/vasp/postprocessing/`). Verify each item against the source
again before relying on it.

```
<run>/Mesh/mesh.h5                         # the legacy input mesh (/mesh, /domains, /boundaries)
<run>/Visualization/velocity.xdmf + velocity.h5
<run>/Visualization/displacement.xdmf + displacement.h5
<run>/Visualization/pressure.xdmf + pressure.h5     # used by the h5py spectral tools ('p')
<run>/Checkpoint/default_variables.json
```

- **The `.h5` files** follow legacy dolfin's `XDMFFile.write` layout:
  - one dataset per saved step, `VisualisationVector/<i>`, an array of (n_points × 3) for vectors;
  - the mesh at `Mesh/0/mesh/geometry`, with topology next to it.

  `vasp-refine-mesh` reads `Visualization/velocity.h5:Mesh/0/mesh/geometry` and renumbers its refined
  mesh to match those coordinates (it sorts both by coordinates). So the point order is ours to choose,
  but the coordinates must be exactly the vertices of the plaza-refined mesh. For affine P1 geometry,
  those are the P2 dof coordinates: vertices plus edge midpoints. Remove the duplicated points from rank
  boundaries.
- **The `.xdmf` files** are parsed with text regexes in `postprocessing_common.output_file_lists`:
  - `<Time Value="(.+?)"`
  - `"HDF">(.+?):/`
  - `VisualisationVector/(.+?)</DataItem`

  Write the XDMF so that each saved step has its time and its DataItem in this form. Do not use the
  `FiniteElementFunction` checkpoint form.
- **`default_variables.json`** needs at least `dt`, `save_step`, `save_deg` (2), `dx_f_id` (1) and
  `dx_s_id` (2). Look through the post-processing scripts for any other keys they read.
- **Pressure** is P1 on the fluid submesh for us. Find out what node set `pressure.h5` uses in turtleFSI
  output with `save_deg = 2` (probably the vertices of the unrefined or of the refined mesh, on the whole
  domain) and match it. Fill the solid nodes with 0, and say so in the docs.
- **Time indexing:** `vasp-create-hdf5` computes the start index as
  `int(start_time / save_time_step) - 1`. That assumes the series starts at `t = save_time_step` and is
  evenly spaced. Either write the full series or test what happens with a window that starts later, such
  as t ∈ [0.9, 1.0]. Restarted runs write `<name>_from_t<t>.bp` files (see
  `xfsi_solver.tools.checkpoint.restart_output_path`), so the converter has to be able to join them.

## Design

- **Command line:**

  ```bash
  python vasp_export.py <run_dir or bp path> <legacy mesh.h5> <out_run_dir> [--t-min --t-max --stride]
  ```

- **Serial, streaming:** read one step at a time. Our runs are 50–70 GB, so never hold the whole series in
  memory.
- **Point order:** build the deduplicated point set and its permutation once from the first step's mesh
  variables. Apply the same index arrays to every step.
- **Fields:** write `u` as `displacement`, `v` as `velocity` and `p` as `pressure`.
- **Dependencies:** only `adios2`, `h5py` and `numpy`, the same as `trim_vtx.py`. No dolfinx and no
  `dolfin`, so it can run in either environment.

## Done when

- A short 100k run (ask before running it; T = 3 dt to 10 dt with `vtx_save_every = 1`), or a trimmed
  window of an existing eX3 run, converts. In the VaSP environment, these then run without errors:
  - `vasp-refine-mesh`
  - `vasp-separate-mesh`
  - `vasp-create-hdf5`
  - one `vasp-create-spectrum`
- After `vasp-refine-mesh` renumbers the refined mesh, its coordinates equal the point coordinates in
  `velocity.h5` up to rounding.
- There are pytest tests for:
  - deduplication and permutation, on a tiny VTX file written by dolfinx in the test, in serial and with
    two MPI ranks if practical;
  - the XDMF text matching VaSP's regexes; copy the three patterns into the test with a pointer to their
    source;
  - joining a restarted series.
- A short usage section in this brief or in the script's docstring.

## Result

`vasp_export.py` does this; its docstring has the usage and the VaSP commands to run after it, and
`test_vasp_export.py` the tests. On the trimmed 100k window, t ∈ [0.9, 1.0] of the eX3 run (101 steps), the
conversion takes 3 s, and `vasp-refine-mesh`, `vasp-separate-mesh`, `vasp-create-hdf5` and
`vasp-create-spectrum` (v, d and p) run without errors. The same holds on the 600k window (721,692 points):
20 s for the conversion, 3.5 min for all the steps, at most 3 GB of memory (`vasp-separate-mesh`), and
8.5 GB on disk. Where VaSP v1.1 differs from the brief above:

- **The refined mesh needs no renumbering.** We write the vertices of the legacy mesh in its order, then the
  edge midpoints \((a + b)/2\) in the order of the sorted vertex pairs. `vasp-refine-mesh` reports "Node
  numbering is already correct": its coordinates equal those of `velocity.h5` bit for bit. The VTX
  coordinates themselves differ from these by rounding (about 1e-17 m, also between the ghost copies of a
  point), so the converter matches them with a k-d tree (scipy) and writes the exact coordinates.
- **The h5py tools index the series by \(t / \Delta t\),** with `dt` from `default_variables.json`, not by
  \(t / (\Delta t \cdot \text{save\_step})\) as `vasp-create-hdf5` does. Both agree only with
  `save_step = 1`, which is what VaSP's own aneurysm problem uses. So `dt` is the time between the written
  steps (1e-3 for our runs) and `save_step` is 1; the solver's dt goes into `solver_dt`.
- **Windows that start late** get padding steps in the XDMF files from \(t = \Delta t\) on, which read as NaN
  from an empty dataset. `vasp-create-hdf5` truncates `int(start_time / dt) - 1`, which with `-st` at the
  first step can land one step early (`int(0.3 / 0.1) = 2`), so pass `-st t0 + dt/2`. `-et t1` is fine.
- **`pressure.h5`** holds the vertices of the unrefined mesh, the whole domain, as turtleFSI's
  `save_files_visualization` writes a P1 pressure with `save_deg = 2`. The spectral tools index it with the
  vertex ids of `Mesh/mesh.h5`. It is 0 at the vertices of the solid only.
- **`default_variables.json`** also needs `T` (default end time of the spectral tools), `fsi_region`
  (sampling sphere), `mu_f` (`vasp-compute-hemo`), and `solid_properties`/`fluid_properties` in turtleFSI's
  form (`vasp-compute-stress`). The converter fills them from the defaults of `aneurismFSI.solve`.
- **`vasp-create-spectrum` fails on any input in v1.1** (and on VaSP's master): its `main()` reads
  `args.point_id`, but the parser defines `--point-ids`. The docstring of `vasp_export.py` has a one-line
  `python -c` that runs the same `main()` with the attribute added. For `--quantity p` it also needs
  `--component mag`.
- **VaSP's environment has no adios2,** so the converter runs in ours. VaSP names the spectra after the
  parent of `--folder`, so give it an absolute path.
