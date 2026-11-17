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

- **`BCS=predeform`** in `jobs/aneurismFSI.sh` runs the inflation. It takes `VASP_FC_DIR`, `Q_MEAN`, `P_MEAN`
  and `T_CYCLE` from the block it shares with `BCS=vasp`, and the fluid (ρ_f = 1000 kg/m³,
  ν = 3.5e-6 m²/s) and the solid and wall conditions are those of `BCS=vasp`. Its defaults are `DT=0.01`,
  `T=1`, VTX every 10 steps and checkpoints every 50. The header describes it, the steps after it, and
  the main run on the predeformed mesh. The steady set-up and `BCS=vasp` pass the same values to
  `solve()` as before, plus `t_start_p=0.0`, `ramp_shape="linear"` and `log_steady_state=False`, which
  are the defaults.
- **`solve()`** has new arguments; their defaults keep the steady set-up unchanged:
  - `ramp_shape="linear" | "cosine"` for the steady inflow and pressure, and `t_start_p` for a pressure
    ramp that starts later. `pulsatile_bcs.linear_ramp` with `t_start=0` is `min(t / t_end, 1)` to the
    last bit (tested), so the steady path is unchanged.
  - `U_in=None`: a parabolic inflow of the flux `Q_mean`.
  - `interface_pressure="fourier_mean"`: a steady pressure, the cycle mean of the `BCS=vasp` pressure,
    `FourierPressure.cycle_mean()`, computed from `FC_Pressure` and `P_mean`: **11322.2 Pa** (1.0109
    `P_mean`).
  - θ = 1 is `absolute_theta_shift=0.5`: `theta_value` returns 0.5 + 0.5 = 1.0 exactly, and the
    (1 − θ) terms vanish.
  - `log_steady_state`: max |u_s| and max |u_s − u_s_old| over the solid nodes per step, and the change
    over the last `steady_state_window` (10) steps at the end.
- **The inflow,** as the brief says, is rescaled to the flux `Q_mean` (item 15). On 100k its peak is
  0.2488 m/s against VaSP's unscaled 2 Q_mean / A = 0.2486 m/s, 0.1% more. The logged inlet flux at full
  inflow is 1.250000e-6 m³/s. VaSP's `VelInPara` measures r as the 3d distance to the inlet centroid, not
  in the inlet plane. The 100k inlet is planar to 12 µm (R = 1.79 mm), so r²/R² differs by less than
  5e-5.
- **`vasp_export.py --save-deg 1`** writes v and u on the vertices of the legacy mesh, in the order of its
  `mesh/coordinates`, and `save_deg: 1` in `default_variables.json`. `test_save_deg_1_predeform_mesh`, on 1
  and 2 ranks, applies `vasp-predeform-mesh`'s formula with h5py to all three coordinate datasets of a
  copy of the mesh. It checks that every fluid and every solid vertex moves by −u.
- **`predeform_check.py`** (tested in `test_predeform_check.py`) does the checks below with h5py only:
  `quality` compares the meshes cell by cell, and `inverse` gives the error of the one-step inverse.

### 100k on the workstation

Three runs, all with `BCS=predeform` through the job script, with `srun` replaced by `mpirun`. Run
directories are in `output/runs/` of the worktree (gitignored):

| Run | Ranks | Solver | Wall time | Newton its | Jacobian assemblies | min Jacobian |
|---|---|---|---|---|---|---|
| imaged mesh | 16 | direct | 972 s | 263 | 38 | 0.907 |
| imaged mesh | 14 | mumps_on_solid | 290 s | 292 (6.7 FGMRES per solve, max 18) | 47 | 0.907 |
| predeformed mesh | 16 | direct | 1367 s* | 270 | 52 | 0.922 |

\* It ran alongside the `mumps_on_solid` run.

- **Solver behaviour:**
  - Newton converges in every step, with no line search or damping (VaSP's `predeform.py` damps its
    Newton steps by 0.5).
  - In the direct runs, Newton often stalls at a few 1e-7, just above `snes_atol` = 1e-7. The second
    chord iteration gains less than the factor 1/`gamma_reassemble`, so the Jacobian is refactorized
    (about 22 s each): 38 assemblies in 100 steps.
  - `mumps_on_solid` copes with dt = 0.01, where the fluid block is no longer dominated by its mass. It
    gives the final displacement of direct to 1.0e-9 m, 1.4e-6 of max |u|, in a third of the time.
- **The full load:** max fluid speed 0.40 m/s, inlet flux Q_mean, interface pressure 11322 Pa from
  t = 0.9 s. A smoke test of the first version, with half of P_final in one step (cosine ramp over
  [0, 0.02] s), diverged in step 1. With VaSP's ramp the largest increment is about 250 Pa per step.

**Steady-state check (item 18).** The displacement settles well before T = 1:

| Run | max \|u_s\| at T = 1 | max \|u_s(1.0) − u_s(0.9)\| | relative |
|---|---|---|---|
| imaged mesh | 0.7214 mm | 7.2e-8 m | 9.9e-5 |
| predeformed mesh | 0.8100 mm | 5.2e-8 m | 6.4e-5 |

- In the last three steps the initial residual is already below `snes_atol`, so Newton takes no
  iteration, and u_s creeps by dt × the leftover velocity, 7.7e-10 m per step.
- turtleFSI's loop (`while t <= T + dt / 10: t += dt`) takes a 101st step to t = 1.01 and saves it, so
  VaSP subtracts the displacement at t = 1.01. One more step at full load changes nothing measurable.

**Pre-deformed mesh.** Our export, then `vasp-predeform-mesh --folder output/vasp/predeform_100k
--mesh-path meshes/final_mesh_100k.h5` in the `vasp` env, then `make_tagged_mesh.py`:
`meshes/final_mesh_100k_predeformed.h5` and `new_meshes/final_mesh_100k_predeformed_tagged.{xdmf,h5}`
with `_tags.json`. The files are gitignored; copies are in the main checkout's `meshes/` and `new_meshes/`.

- **Vertices:** 11066 of 15503 move, at most 0.721 mm. The fluid vertices move with the mesh motion of u_f.
- **Cells (`predeform_check.py quality`):** no inverted or degenerate cell.

  | | V_pre / V | min \|V\| | min mean-ratio quality | q_pre / q |
  |---|---|---|---|---|
  | fluid | 0.345–1.190 | 1.32e-12 → 0.99e-12 m³ | 0.206 → 0.193 | 0.467–1.160 |
  | solid | 0.866–1.207 | 1.67e-12 → 1.66e-12 m³ | 0.208 → 0.208 | 0.886–1.263 |

  The fluid cells next to the wall take the largest change, since the mesh motion squeezes them as the
  wall moves in.
- **Tags:** the inlet (101 facets, the same area 1.0058e-5 m²), both outlets, RIGID (3132) and OUTER_FREE
  (1479) are found unchanged. One interface facet changed sides: FSI 1490 → 1489, NO_SLIP 2965 → 2966. Its
  midpoint was 0.3 µm inside the sphere and moved 3.8 µm out of it (new item 21). VaSP does the same.

**Error of the one-step inverse (item 19).** The predeformed mesh was inflated again under the same load,
on its own tagged mesh, as the main run would see it. Compared with the imaged mesh by
`predeform_check.py inverse`, vertex by vertex:

| Vertices | max \|x_pre + u_2 − x\| | mean | mean \|u_1\| there |
|---|---|---|---|
| FSI wall (773) | 0.247 mm (0.34 max \|u_1\|) | 75 µm (0.10) | 313 µm |
| moving outer wall (768) | 0.248 mm (0.34) | 73 µm (0.10) | 303 µm |
| all solid (6738) | 0.248 mm (0.34) | 25 µm (0.035) | 106 µm |

Here max |u_1| = 0.721 mm is the first inflation, which is also the error of not predeforming at all.

- **Not just a scale error.** The predeformed mesh does not inflate by the same field:
  - In the middle of the sac, 4–5 mm inside the FSI sphere near the dome, it moves only about half as
    far, |u_2| ≈ 0.5 |u_1|. There the inflated sac ends up to 0.25 mm short of the imaged one.
  - Elsewhere it overshoots: max |u_2| = 0.81 mm against 0.72 mm.
  - Split into components normal and tangential to the imaged wall: the normal (shape) error is at most
    0.246 mm and 41 µm in the mean, with a mean signed value of −19 µm (inward). The tangential sliding
    is 56 µm in the mean.
  - Where |u_1| > 0.5 max |u_1|, the wall falls short by 6% of u_1 in the median.
  - Pointwise, the error is 25% of |u_1| in the median over the FSI vertices with |u_1| above 10% of
    its max.
- **So one step leaves a third of the inflation as error at the worst point, and a tenth on average over
  the FSI wall.** It is a first-order correction for displacements that are not small: 0.72 mm on a sac
  of radius about 4 mm, with the wall softer where it is predeformed inwards. As the brief says, the
  correction is not iterated. A fixed-point iteration, x_pre ← x − u(x_pre), would be the next step if
  this error matters for the comparison.

### 200k on eX3 (not submitted)

`mumps_on_solid`, as measured above on 100k. xeonmaxq n022 ran 200k `MUMPS_ON_SOLID` at about 2.5 s per
step at dt = 1e-4 with 32 ranks, so 100 steps should take well under an hour with the refactorizations. The
eX3 checkout has to be on this code first. Once the PR is merged into `vasp-pipeline-integration`, push it
from the workstation with `git push ex3-login1:code/aneurism-fsi vasp-pipeline-integration:refs/heads/incoming-vpi`,
then run `git merge --ff-only incoming-vpi` in the checkout there. Then:

```bash
sbatch -p xeonmaxq --exclusive --export=ALL,BCS=predeform,SOLVER=mumps_on_solid,MESH=/home/hellanottar/code/aneurism-fsi/new_meshes/final_mesh_200k_tagged.xdmf,VASP_FC_DIR=/home/hellanottar/aneurismFSI/vasp_fc,RUN_NAME=predeform_200k -t 0-02:00:00 jobs/aneurismFSI.sh
```

(or `-p defq` if n022 is still busy with the `BCS=vasp` runs). After it, copy
`~/aneurismFSI/runs/predeform_200k/pv` to the workstation and run the export, `vasp-predeform-mesh`,
`make_tagged_mesh.py` and `predeform_check.py quality` as in the job script's header. Then copy
`final_mesh_200k_predeformed.h5` and the tagged mesh back to eX3. make_tagged_mesh.py takes the probes
of the predeformed mesh from `final_mesh_200k_probe_point.json` and `_solid_probe.json` next to the legacy
mesh. Check that its `_tags.json` has the same probes as `new_meshes/final_mesh_200k_tagged_tags.json`,
whose probes were made by hand.

**New caveats:** items 20 (VaSP's ramps are 1 at their start time; harmless in VaSP) and 21 (the FSI
region of the predeformed mesh is split again). Item 19 now has the measured error.
