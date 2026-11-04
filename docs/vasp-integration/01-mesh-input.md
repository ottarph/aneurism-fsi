# 01 – Mesh input from any VaSP mesh

Read [README.md](README.md) first for the overall plan and shared context.

## Goal

`make_tagged_mesh.py` and `aneurismFSI.solve` should accept any mesh made by `vasp-generate-mesh`, not
only our ICA meshes. The test is a fresh VaSP mesh of a different geometry with a different number of
outlets: it should go through `make_tagged_mesh.py` and the setup phase of `solve()` with no code changes.

## Current state

- `meshread.read_legacy_mesh` reads `/mesh`, `/domains`, `/boundaries` from the legacy HDF5 file. This
  already works for VaSP output.
- `boundary_tags.py` has four things hard-coded for the ICA aneurysm:
  - **Openings by area.** The inlet is found by sorting the openings (legacy tags 2, 3, 4) by area, because
    their order differs between our meshes.
  - **Two outlets.** `FacetTag` has exactly two outlets (`OUTLET_1`, `OUTLET_2`).
  - **Sphere constants.** `SPHERE_CENTER` and `SPHERE_RADIUS` are module constants in metres.
  - **Tag ids.** The legacy ids (11, 22, 33, fluid 1, solid 2) are fixed in `LegacyFacetTag`.
- `aneurismFSI.solve` raises an error unless the facet tags are exactly the seven `FacetTag` values (see
  the check after the mesh is read). It also imports `SPHERE_CENTER` and `SPHERE_RADIUS` for the
  `MUMPS_ON_SOLID` split.
- `aneurysm_qoi.DOME_POINT` is specific to this aneurysm.

## What VaSP provides

`vasp-generate-mesh` writes `<mesh>_info.json` next to `<mesh>.h5`. VaSP reads it with
`vasp.simulations.simulation_common.load_mesh_info`. The relevant keys are:

- `inlet_id`, or `inlet_ids` when there are several inlets
- `outlet_ids`
- `inlet_area`, `area_ratio`, `mean_flow_rate`
- `solid_side_wall_id`, `interface_fsi_id`, `solid_outer_wall_id`
- `fluid_volume_id`, `solid_volume_id`

The FSI region is a problem parameter in VaSP, not part of the mesh: `fsi_region = [x, y, z, radius]`.
The same file also holds `<mesh>_probe_point.json` (fluid probes), and `vasp-generate-solid-probe` writes
`<mesh>_solid_probe.json`.

## Tasks

1. **Read tag ids from `mesh_info.json` when it exists.** Fall back to the current area-based matching
   when it does not, so our existing meshes keep working, and test that fallback.
2. **Support any number of outlets.**
   - Choose how `FacetTag` represents them, for example `OUTLET_BASE + k` or a separate mapping. Keep
     `INLET`, `FSI`, `NO_SLIP`, `RIGID` and `OUTER_FREE` stable.
   - Relax the exact-set check in `solve()` to a check that the required tags exist.
   - Check every place in `aneurismFSI.py` and `aneurysm_qoi.py` that names `OUTLET_1` or `OUTLET_2`. The
     outlets are traction free, so there may be none.
3. **Make the FSI sphere a parameter.**
   - `make_tagged_mesh.py` gets a `--fsi-region x y z r` option, defaulting to the current constants.
   - Store the sphere in the output XDMF, for example as an attribute or a JSON file next to it. Then
     `solve()` and the `MUMPS_ON_SOLID` split read the same sphere that tagged the mesh, instead of
     importing the constants.
4. **Units.** We work in metres, and VaSP's mesh and probe files may be in mm (VaSP has a `scale_probe`
   flag for this). Find out what `vasp-generate-mesh` writes. If it is not metres, add a `--scale` option
   and check that the inlet area comes out plausible.
5. **Dome point.** Make `DOME_POINT` in `aneurysm_qoi.py` optional or configurable. Without it, the
   displacement QoIs could use, for example, the FSI vertex farthest from the clamped wall. That rule
   already defined the current point on the 100k mesh.
6. **Predeformed meshes.** These only change coordinates, so confirm that the output of
   `vasp-predeform-mesh` goes through unchanged.

## Done when

- `make_tagged_mesh.py` gives the same tags as now on `meshes/final_mesh_100k.h5`. The file contents may
  differ only in what was added.
- A VaSP-generated mesh with three or more outlets is tagged correctly. Check this with the tag counts that
  `make_tagged_mesh.py` prints, and in ParaView with `--facets`.
- The setup phase of `solve()` runs on it. A unit test can build the problem without time stepping;
  otherwise a T = 3 dt smoke run on a small mesh, but ask before running it.
- There are pytest tests for the tag mapping, with the fallback path and the `mesh_info.json` path. Use
  small synthetic meshes where possible. `ruff` is clean.

## Getting a test mesh

Run `vasp-generate-mesh` on one of VaSP's tutorial models (see the VaSP docs) in the VaSP environment.
Keep the mesh small, for example with a coarse `--meshing-method constant` edge length, so tests stay fast.
Do not commit meshes; write in the test or the docs where each one came from.

## Outcome

Checked against VaSP v1.1 (conda-forge `vasp=1.1`) and its source.

- **What `vasp-generate-mesh` writes.**
  - `<mesh>_info.json` has `inlet_id` and `outlet_ids` as lists, even with one inlet. With
    `--has-multiple-inlets` it writes `inlet_ids` and `outlet_id` instead. The facet ids in it match the
    `.h5` file.
  - The volume ids in the JSON are those given to the generator (default fluid 0, solid 1). The `.h5` file
    has them plus 1 (fluid 1, solid 2): see `convert_xml_mesh_to_hdf5` in `preprocessing_common.py`.
    `read_mesh_info` adds the 1.
  - The fluid side of the wall is tagged 1 in the `.h5` file, on the same facets as the interface 22.
- **Units.**
  - The `.h5` coordinates are in the units of the surface model times `--scale-factor-h5`. VaSP's
    tutorials pass `-sch5 0.001` to turn a model in mm into metres.
  - The info file (inlet and outlet centres and areas) and the probe points stay in the units of the
    surface model, usually mm.
  - `make_tagged_mesh.py --scale` rescales a mesh that is still in mm. The script prints the inlet area,
    the equivalent diameter and the length ratio to the info file, and warns when the diameter is
    implausible for metres.
- **Outlets.** Outlet k (from 0) is tagged `OUTLET_1` = 2 and `OUTLET_2` = 3 for the first two, as before,
  and `100 + k` after them (`boundary_tags.outlet_tag`).
  - With an info file, the outlets follow the order of `outlet_ids`.
  - Without one, they are sorted by decreasing area, which gives the same tags as before on the ICA meshes.
  - `solve()` checks that the required tags are present (inlet, FSI, no-slip, rigid, outer free) and that
    every tag is known, so the number of outlets is free.
- **FSI region and dome.** `make_tagged_mesh.py` writes `<tagged mesh>_tags.json` next to the XDMF file.
  It holds the FSI sphere (`--fsi-region`), the dome point and normal of the displacement QoIs, the outlet
  tags and the legacy ids.
  - `solve()` reads the sphere for the `MUMPS_ON_SOLID` split and the dome for the QoIs.
  - A tagged mesh without the file (all the existing ICA ones) gets the ICA defaults, with a warning.
  - With the default region, the dome is `DOME_POINT` and `DOME_NORMAL`. Otherwise it comes from
    `--dome-point` or from `aneurysm_qoi.dome_from_mesh`: the FSI vertex farthest from the no-slip wall,
    with the area-weighted normal there. On the 100k mesh that rule gives `DOME_POINT` exactly, and a
    normal within 0.5 degrees of `DOME_NORMAL`.
- **Predeformed meshes.** `vasp-predeform-mesh` writes a copy `<mesh>_predeformed.h5` with only the
  coordinates moved, and no info file of its own. `mesh_info_path` falls back to `<mesh>_info.json`, and a
  test checks that a predeformed copy gets the same tags.
- **Test mesh.** No public VaSP model with three or more outlets was at hand (AneuriskWeb did not respond),
  so `make_test_surface.py` builds a synthetic open surface in mm: a parent vessel with a sidewall sac and
  three daughter branches. The test docstring in `test_boundary_tags.py` gives the `vasp-generate-mesh`
  command. The mesh (54k cells) is tagged with `--fsi-region 0.0032 0 0.010 0.0035`. A T = 3 dt run of
  `solve()` with MUMPS on 4 ranks works on it.
- **Unchanged default.**
  - `make_tagged_mesh.py` on `meshes/final_mesh_100k.h5` writes byte-identical `.xdmf` and `.h5` files;
    only `_tags.json` is new.
  - A T = 3 dt run on 100k gives the same QoIs as before the change, up to the 2e-11 relative
    run-to-run noise of the solver.
