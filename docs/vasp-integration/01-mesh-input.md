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
