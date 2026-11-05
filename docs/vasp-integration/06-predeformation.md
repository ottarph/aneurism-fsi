# 06 – Pre-deformation with our solver

Read [README.md](README.md) first for the overall plan and shared context, and
[measurement-caveats.md](measurement-caveats.md), items 16–19, for the decisions below. This sub-project
edits `aneurismFSI.py` and the job scripts, after 01–05 have been merged.

## Goal

VaSP's pipeline runs the main FSI simulation on a pre-deformed mesh: an approximate zero-pressure geometry
that the mean blood pressure inflates back to about the imaged geometry (VaSP's `docs/prestress.md`). Our
`BCS=vasp` runs so far start from the imaged mesh. Produce the pre-deformed 100k and 200k meshes with our
solver doing the inflation that turtleFSI does in VaSP, and VaSP's own `vasp-predeform-mesh` doing the
rest.

## VaSP's two steps (v1.1)

1. **Inflation, `src/vasp/simulations/predeform.py`.** A pseudo-transient FSI run that ends at the steady
   state under a mean load; only the last displacement is used.
   - θ = 1 (backward Euler), dt = 0.01, T = 1, `save_deg=1`.
   - Steady parabolic inflow, centreline velocity `v_max_final`, with VaSP's cosine ramp over [0, 0.2] s.
     The profile is 1 − r²/R² around the inlet centroid with R = √(A/π), as in VaSP's other inflows.
   - Steady interface pressure `P_final` on the solid side of the FSI interface, with the reference normal
     (a dead load, as in `aneurysm.py`), and the cosine ramp over [0.2, 0.9] s.
2. **`vasp-predeform-mesh --folder <run> --mesh-path <mesh.h5>`** (`postprocessing/predeform_mesh.py`).
   It reads the last dataset of `<run>/Visualization/displacement.h5`, `VisualisationVector/<last>`,
   and adds −1 times it to `mesh/coordinates`, `domains/coordinates` and `boundaries/coordinates` of a
   copy, `<mesh>_predeformed.h5`. So the displacement has to be P1, one row per vertex of the legacy mesh,
   in the order of `mesh/coordinates`. That is why VaSP insists on `save_deg=1` for this run.

## Decisions already made (do not reopen)

- **Run the pseudo-transient problem, 100 steps, as VaSP does.** Not a quasi-static solid-only solve.
- **Solid: our St. Venant–Kirchhoff, as in the main `BCS=vasp` run:** E = 1 MPa, ν = 0.45, ρ_s = 1000
  kg/m³, and the main run's wall conditions (clamped outside the FSI sphere, no Robin condition). Not
  VaSP's Mooney–Rivlin with a Robin wall (item 16). No incompressible material.
- **Every other parameter from the main `BCS=vasp` run** (item 17), not from `predeform.py`'s defaults,
  which are those of its cylinder example:
  - fluid: ρ_f = 1000 kg/m³, ν = 3.5e-6 m²/s;
  - inflow: parabolic with the flux `Q_mean` (1.25e-6 m³/s by default), so a centreline velocity of
    2 Q_mean / A, about 0.25 m/s on the 100k inlet;
  - `P_final`: the time mean over one cycle of the main run's interface pressure `FourierPressure`
    (VaSP's modulus, item 13), about 1.0109 × 11200 ≈ 11320 Pa. Compute it from the coefficient file and
    `P_mean`; do not hard-code it;
  - the FSI sphere and the mesh motion of the main run.
- **One pre-deformation step,** as VaSP (item 19), but measure its error (task 5).

## Tasks

1. **The inflation problem in `solve()`.**
   - Add what the inflation needs that `solve()` lacks. At least:
     - θ = 1. Check how `theta` and the shift options combine to give exactly 1.
     - A cosine ramp that starts later, over [0.2, 0.9] s, for the steady pressure. `pulsatile_bcs.cosine_ramp`
       takes `t_start`. The steady set-up now ramps linearly from 0; keep that as the default.
     - A cosine ramp for the steady parabolic inflow over [0, 0.2] s.
   - The steady parabolic inflow rescales its flux to `U_in A`. With `U_in = Q_mean / A` that gives the
     flux `Q_mean`, a 0.1% difference from VaSP's unscaled profile (item 15). Keep the rescaling, and say
     so in the outcome.
   - Make it a mode of `jobs/aneurismFSI.sh`, for example `BCS=predeform`, that sets all of the above from
     the same variables as `BCS=vasp` (`Q_MEAN`, `P_MEAN`, `VASP_FC_DIR`, ...), so the two cannot drift
     apart.
   - Log the steady state (item 18): at least max |u| and max |u_n − u_{n−1}| per step over the solid,
     and print the relative change over the last 10 steps at the end.
2. **The `save_deg=1` displacement.**
   - Write the last displacement as `<run>/Visualization/displacement.h5` (+ `.xdmf`) in the layout above:
     P1, one row per vertex of the legacy mesh, in the order of its `mesh/coordinates`. `vasp_export.py`
     already writes turtleFSI's `save_deg=2` layout and maps our dofs to the legacy mesh; extend it with a
     `save_deg=1` option rather than writing a second exporter. Writing only the last step is fine; writing
     every saved step is also fine, since the tool takes the last.
   - Test it without the VaSP environment: export a known displacement (for example an affine one) and check,
     with h5py, that applying the tool's formula to the legacy mesh's coordinates gives the expected moved
     coordinates, for the vertices of the fluid and the solid and on more than one rank.
3. **Pre-deformed mesh.** Run `vasp-predeform-mesh` in the `vasp` conda env on the workstation (it is not
   installed on eX3; copy the displacement file back), then make the tagged mesh from
   `<mesh>_predeformed.h5` as 01 does. 01 already reads `_predeformed` meshes with the info file of the
   original.
   - Check the pre-deformed mesh: no inverted or degenerate cells (minimum volume and minimum quality
     against the original), and the boundary tags and the inlet still found.
4. **100k on the workstation.** Run the inflation on the 100k mesh (at most 16 ranks, `OMP_NUM_THREADS=1`;
   runs of this size on the workstation need no go-ahead), then produce
   `meshes/final_mesh_100k_predeformed.h5` and its tagged mesh.
5. **Error of the one-step inverse (item 19), on 100k.**
   - Run the same inflation on the pre-deformed mesh, and compare the inflated coordinates with the
     imaged mesh: max and mean vertex distance over the FSI wall, relative to max |u| of the first
     inflation.
   - Report it; do not iterate the correction.
6. **200k on eX3, only with the user's go-ahead.**
   - Give the `sbatch` line for the 200k inflation (xeonmaxq or defq, `MUMPS_ON_SOLID`; see the
     header of `jobs/aneurismFSI.sh` and the job logs for timings) and do not submit it without asking.
   - eX3 has no GitHub access: see the README and the job script header for how the checkout there is
     updated.

## Done when

- `BCS=predeform` runs the inflation with the decisions above, and the steady set-up and `BCS=vasp` are
  unchanged.
- The `save_deg=1` export has a test.
- `final_mesh_100k_predeformed.h5` and its tagged mesh exist, with the checks of task 3.
- The outcome below has the steady-state check, the inverse error on 100k, and the 200k launch line.
- The header of `jobs/aneurismFSI.sh` describes `BCS=predeform` and how to run the main `BCS=vasp` run on the
  pre-deformed mesh.

## Outcome

To be written when the work is done.
