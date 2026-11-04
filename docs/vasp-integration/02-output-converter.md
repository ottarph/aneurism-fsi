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
