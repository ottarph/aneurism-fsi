# 08 – The full pipeline from the surface, on fine meshes

Read [README.md](README.md) first, then [06-predeformation.md](06-predeformation.md),
[07-iterative-predeformation.md](07-iterative-predeformation.md) and
[measurement-caveats.md](measurement-caveats.md) (items 12–23). This sub-project mostly runs things: VaSP's
mesh generator on the workstation, then our pre-deformation and main runs on eX3. Add code only where a
step needs it (a job script, a small helper), with tests for any new Python.

## Goal

Run VaSP's whole pipeline with our solver in place of turtleFSI, starting from the segmented surface:

1. `vasp-generate-mesh` on the surface, at three resolutions;
2. our tagging (`make_tagged_mesh.py`, 01);
3. one-step pre-deformation (06): the inflation with `BCS=predeform`, then the update;
4. the main two-cycle `BCS=vasp` run (05) on the pre-deformed mesh;

at two flow scales, and compare the results across resolutions and scales.

So far every run used the colleague's volume meshes (`meshes/final_mesh_*.h5`). Their lumen lies on the
colleague's surfaces to about 10 µm, except within 4–6 mm of the inlet and outlets, where the cuts
differ by up to 2.9 mm. Those meshes are not pre-deformed. Here the meshes come from VaSP's own generator.

## Decisions already made (do not reopen)

- **Surface:** `Pair10a_cl_ex_Alban_ultimate.vtp`, in millimetres, from
  `/home/ottarhellan/.claude/uploads/local_67c1c0d5-c584-4b5a-a0cc-fb0ea2348998/`. Copy it to `meshes/`
  (gitignored) and work from that copy. Do not use `Pair10a_cl_ex.vtp`.
- **Mesh generation:** `vasp-generate-mesh`, without interactive steps. Keep VaSP's defaults, except:
  - a constant wall thickness of **0.25 mm** (`-st constant -stp 0.25` in the surface's millimetres), as
    in our current meshes, not VaSP's default of 0.3 mm;
  - `-viz False`, since nothing can be shown;
  - `--coarsening-factor`, to hit the sizes below.

  Use VaSP's own defaults for everything else: the `diameter` meshing method, no smoothing, flow
  extensions of 5, and 2 boundary sublayers in the fluid and the solid. Find out how to get the
  legacy `.h5` in **metres**, like `meshes/final_mesh_*.h5` and VaSP's `aneurysm.py`. Probably that is
  `--scale-factor-h5 0.001`, but check what it does to the probes and to `_info.json`.
- **Three resolutions,** close (within about 10%) to the total cell counts of our current meshes:

  | Name | Target cells | Current mesh (fluid + solid) |
  |---|---|---|
  | `vasp08_200k` | ~170,000 | 123,815 + 46,134 |
  | `vasp08_400k` | ~364,000 | 280,400 + 84,084 |
  | `vasp08_800k` | ~743,000 | 598,101 + 144,564 |

  The split between fluid and solid will differ with the generator's boundary layers. Report it.
- **FSI sphere:** the same as for the current meshes, centre (0.024, 0.02, 0.03) m and radius 0.008 m.
  The surface is in the same frame as our meshes, so the sphere sits on the same place on the sac. Check
  that it does.
- **Probes:** VaSP's own.
  - The fluid probes are those `vasp-generate-mesh` writes.
  - Make the solid probes with `vasp-generate-solid-probe`, with the FSI sphere above.
- **Pre-deformation: one step (X_1),** as VaSP does. The user decided that one step is good enough for
  now (07 found two steps only a little better).
  - Run `jobs/predeform_iterate.sh` with `N_ITER=2`, so that X_1 is tagged and its own inflation measures
    its error.
  - Use `SOLVER=mumps_on_solid` and `SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}'`. The main run uses X_1
    from `it1/`.
- **Two flow scales.** Each scale pre-deforms with its own mean load: `BCS=predeform` reads the same
  `Q_MEAN` as `BCS=vasp`.
  - **VaSP's:** `Q_MEAN=1.25e-6` m³/s, as in `aneurysm.py` and all our `BCS=vasp` runs so far.
  - **The generator's** (item 23): Q = 0.31 m/s × the inlet area.
    - Use one value for all three meshes, so the meshes are comparable: the inlet area of
      `vasp08_800k`, in m².
    - The `_info.json` may hold `mean_flow_rate` and `inlet_area` in the surface's millimetres; convert
      them with care and say how.
    - Expect about 3.2e-6 m³/s.
- **Everything else as in `BCS=vasp`:** P_mean = 11200 Pa, VaSP's Womersley ν (3.5e-3, item 12), θ = 0.501.
- **Main runs:**
  - `BCS=vasp`, `T=1.902` (two cycles), `DT=0.001`, `SOLVER=mumps_on_solid`, `VTX_SAVE_EVERY=1` and
    `CHECKPOINT_EVERY=25`.
  - xeonmaxq, `--exclusive`. Use 32 ranks for 200k and 400k, as in job 1482638.
  - For 800k, pick the rank count from the 800k solver tests in `~/aneurismFSI/logs/mtest_800k_*` (56 ranks
    ran 20 steps in 132 s).
- **One time-step check:** `vasp08_200k` at the generator's scale, also at `DT=0.0001` with
  `VTX_SAVE_EVERY=10`. At 2.6 times the flow, the CFL number is about 2.6 times that of the runs at VaSP's
  scale. At VaSP's scale, dt = 1e-3 matched 1e-4 on the old 200k mesh to under 0.3% on the wall QoIs.
- **No new runs on the imaged (not pre-deformed) mesh.** The old 200k mesh already has that pair.

### The run matrix, approved by the user

The user approved this matrix ("The proposed matrix is good"), so submit it without asking again.
Ask before any run outside it.

| Mesh | Scale | Pre-deformation (N_ITER=2) | Main run |
|---|---|---|---|
| `vasp08_200k` | VaSP's, 1.25e-6 | yes | dt = 1e-3 |
| `vasp08_400k` | VaSP's | yes | dt = 1e-3 |
| `vasp08_800k` | VaSP's | yes | dt = 1e-3 |
| `vasp08_200k` | the generator's | yes | dt = 1e-3, and dt = 1e-4 |
| `vasp08_400k` | the generator's | yes | dt = 1e-3 |
| `vasp08_800k` | the generator's | yes | dt = 1e-3 |

Rough cost:
- At VaSP's scale on the old 200k mesh, the main run took 46 min and the dt = 1e-4 run 5.8 h.
- One 200k inflation took about 3 min.
- 800k is roughly 4 times 200k.
- In all, about 15 node-hours, and about 0.5 TB of output if every step is saved. That is fine on
  `/home`; do not use D1 storage.

## Tasks

1. **Meshes, on the workstation** (`vasp` conda env; see [vasp-env.md](vasp-env.md) and the memory
   notes on calling `~/miniforge3/envs/vasp/bin/vasp-*` directly, not through `conda run`).
   - Generate the three meshes. Record the exact commands in a script, for example
     `jobs/vasp_generate_meshes.sh`.
   - Check each mesh:
     - cell counts and quality;
     - the wall thickness inside the FSI sphere (it should be 0.25 mm);
     - the inlet and outlet ids and areas from `_info.json`;
     - how far the lumen lies from the surface inside the FSI sphere, where it should be within a few µm;
     - where the flow extensions put the inlet and outlets, compared with our current meshes.
   - Tag each mesh with `make_tagged_mesh.py`, which reads `_info.json` and the probes next to the mesh.
2. **Copy to eX3:** the legacy `.h5`, `_info.json`, the probe files and the tagged mesh (`.xdmf`, `.h5`,
   `_tags.json`). eX3 has no GitHub access: update its checkout as in the README (push to a temporary
   ref, `git merge --ff-only`, delete the ref).
3. **Pre-deformation on eX3:** six `predeform_iterate.sh` jobs, one per mesh and scale, each with its own
   `RUN_PREFIX` and `Q_MEAN`. Report the residual of X_1 for each, against 07's 0.342 / 0.105 on the old
   100k mesh and 0.342 / 0.099 on the old 200k mesh.
4. **Main runs on eX3:** submit each with `--dependency=afterok` on its pre-deformation job, and
   `MESH` set to the tagged X_1 in `it1/`.
   - Check the logs as they run: Newton iterations per step, the minimum Jacobian, and max CFL and Re.
   - A job may show FAILED 1:0 after finishing every step; that is the old `.bash_logout` issue. Check
     the log, not the state.
5. **Comparison,** from the QoI and Newton logs (`qoi/`, the VaSP-style log). Use the second cycle.
   - Across resolutions, at each scale: wall QoIs (displacement, WSS), p_mean and the forces. How far
     is 400k from 800k, and 200k from 400k?
   - Between the scales.
   - The 200k dt check: dt = 1e-3 against 1e-4 at the generator's scale.
   - Against the old 200k runs at VaSP's scale, on the imaged and on the pre-deformed old mesh, as far as
     the different meshes allow.

   Keep the analysis scripts in the repository if they are reusable. Plots go to
   `docs/vasp-integration/figures/`.

   VaSP's own post-processing (03) of these runs is a follow-up, not part of this sub-project, unless it
   is cheap at 200k.
6. **Outcome:** write it below, and add caveat items for anything in VaSP's meshing that may not measure
   what it intends.

## Constraints

- On the workstation: at most 16 ranks, `OMP_NUM_THREADS=1`, and no MUMPS LU on 200k or larger meshes
  (meshing and tagging are fine).
- Never import dolfin in our code, and do not copy GPL VaSP code into the repository.
- eX3: `module load slurm`; `bash -lc` for remote commands; logs in `~/aneurismFSI/logs/`; runs in
  `~/aneurismFSI/runs/`; the coefficient files in `~/aneurismFSI/vasp_fc`. Do not rely on
  `sbatch --test-only`.
- Commits: no amend, rebase or force-push. Branch `vasp/08-full-pipeline` off `vasp-pipeline-integration`,
  and open a PR into it.

## Done when

- The three meshes exist on the workstation and on eX3, tagged, with the checks of task 1 and the commands
  in a script.
- All six pre-deformations and seven main runs have finished, or a failure is explained.
- The outcome has the mesh table, the X_1 residuals, the convergence across resolutions at both scales,
  the dt check, and the comparison with the old meshes.

## Outcome

Code: `jobs/vasp_generate_meshes.sh` (meshing, solid probes, tagging), `mesh_check.py` (mesh checks),
`jobs/vasp08_submit.sh` (the run matrix on eX3, with the changes made on the way in its header),
`predeform_check.py volume` and `qoi_compare.py` (the comparison), each with tests. Meshes and runs are not in
git: the meshes are in `meshes/vasp08/<name>/` and `new_meshes/<name>_tagged.*` on the workstation (this
worktree) and in the eX3 checkout; the runs are in `~/aneurismFSI/runs/` on eX3: `predeform_<name>_<scale>_*`
and `<name>_<scale>_dt<dt>`, with `qv` for VaSP's scale and `qg` for the generator's.

**In short:**

- **Meshes:** the three meshes (174k, 357k, 743k cells) are VaSP's own, with a 0.25 mm wall, and their lumen
  lies about 40 µm inside the surface (item 24).
- **Pre-deformation:** X_1 has the same residual at every resolution and both scales, about a third of the
  inflation at the worst point.
- **VaSP's scale:** the main runs converge across resolutions within 1–5%.
- **The old meshes** give 20–24% lower pressure and force on the sac, and 6–9% lower wall shear stress. This
  is consistent with the shorter flow extensions and the wider lumen of the old meshes.
- **The generator's scale (2.86 times the flow):**
  - The inflation needs dt = 0.0025, and the main runs need ILU(1) on the fluid velocity block.
  - At dt = 1e-3 (θ = 0.501), a numerical mode of about 125 Hz grows about tenfold from the start of the
    second cycle (item 28). The qg runs at dt = 1e-3 are unstable in this sense, not only under-resolved.
    At dt = 1e-4 the mode stays small and decays.
  - On 200k the cycle means of dV, p_mean and wss_mean still hold to 3% against dt = 1e-4. On 800k the
    mode raises wss_mean by 7.6%. The instantaneous force, dome displacement and peak wall shear stress
    are off on both.
  - **Damping test:** θ = 0.51 at dt = 1e-3 keeps the mode at the size of dt = 1e-4, with the means within
    1.5%. The user chose it, and the three qg main runs were rerun with θ = 0.51.
  - **800k at θ = 0.51** completed without the mode. 200k at dt = 1e-4 agrees with it within 1–6% on the
    cycle means, except wss_max (−27%), as at VaSP's scale.
  - **200k and 400k at θ = 0.51 failed** in the second cycle (t = 1.183 and 1.038), as 400k had at
    θ = 0.501 (t = 1.036, and 1.040 with a stronger preconditioner). At θ = 0.51, one FGMRES solve hit its
    200 iterations, on a Jacobian freshly reassembled for that Newton iteration. The second-cycle failures
    are not the mode alone. The later diagnosis (Addendum) finds a preconditioner failure on 200k and a
    folded mesh-motion cell on 400k.
- **Solid probes:** on X_1, 10–22 of the 50 return NaN, since they were placed on the imaged wall (item 29).

### Meshes

`vasp-generate-mesh -i <name>.vtp -viz False -st constant -stp 0.25 -sch5 0.001 -c <c>`, VaSP's defaults
otherwise (the diameter method, no smoothing, flow extensions of 5, 2 sublayers in fluid and solid). Each took
1–2 min on the workstation, with no segmentation fault at exit this time.

- **Units:** `-sch5 0.001` scales only the coordinates of the `.h5`. `_info.json` (areas, opening points,
  `mean_flow_rate`) and the fluid probes stay in the surface's mm; make_tagged_mesh.py scales the probes by
  1e-3 (it detects the unit) and prints the length unit against `_info.json` (0.999). `--scale-factor`
  would scale everything, but also the thickness and the resampling step, and is not combined with `-sch5`.
- **Coarsening factor:** the cell count goes as about c^-2.6 (817,386 cells at c = 1.0).

| Name | c | Cells: fluid + solid = total | Off target | FSI facets | Mean FSI edge | Min mean-ratio q, fluid / solid |
|---|---|---|---|---|---|---|
| `vasp08_200k` | 1.84 | 122,062 + 52,110 = 174,172 | +2.5% | 1,258 | 0.60 mm | 0.178 / 0.203 |
| `vasp08_400k` | 1.37 | 264,859 + 92,424 = 357,283 | −2.0% | 2,216 | 0.45 mm | 0.201 / 0.280 |
| `vasp08_800k` | 1.04 | 579,788 + 163,374 = 743,162 | +0.1% | 3,883 | 0.34 mm | 0.149 / 0.304 |
| `final_mesh_200k` | | 123,815 + 46,134 = 169,949 | | 2,404 | 0.46 mm | 0.205 / 0.252 |
| `final_mesh_400k` | | 280,400 + 84,084 = 364,484 | | 4,306 | 0.35 mm | 0.214 / 0.294 |
| `final_mesh_800k` | | 598,101 + 144,564 = 742,665 | | 8,021 | 0.25 mm | 0.202 / 0.248 |

- **The split:** the solid takes 30%, 26% and 22% of the cells, against 27%, 23% and 19% on the old meshes.
- **The sac is coarser.** The diameter method sizes the cells by the distance to the centreline, so the wide
  sac gets large cells and the thin ACA small ones. At the same total, the new meshes have about half the FSI
  facets of the old ones: on the sac, `vasp08_800k` is like `final_mesh_400k` (0.34 mm edges) and
  `vasp08_400k` like `final_mesh_200k`.

**Checks** (`mesh_check.py`, inside the FSI sphere):

- **Wall thickness:** 0.249 mm in the mean from the outer wall to the interface and 0.250 mm at most, on all
  three (minimum 0.20–0.22 mm, at a few vertices near the edge of the sphere, where the outer wall turns).
- **Lumen against the surface:** the interface vertices lie 43 µm from the surface in the mean, up to 0.10 mm,
  the same at all three resolutions, and 37–38 µm inside it in the signed mean. The old meshes lie 5–9 µm
  from it. The cause is VaSP's Laplacian smoothing of the whole surface after the flow extensions, which
  `no_smooth` does not turn off (new caveat item 24). So the sac has 220–222 mm² of FSI wall, against
  227–228 mm² on the old meshes.
- **The FSI sphere** sits on the sac as on the old meshes (the same wall area, less the 3% of the smoothing).
- **Openings,** from the mesh and `_info.json` (VaSP flattens each into a plane after meshing):

  | Opening | Area (surface) | Area, 200k / 400k / 800k | Centroid | Moved from `final_mesh_200k` |
  |---|---|---|---|---|
  | inlet (ICA) | 11.53 mm² | 11.34 / 11.45 / 11.52 mm² | (23.88, −7.17, 11.44) mm | 7.7 mm upstream |
  | MCA | 5.51 mm² | 5.39 / 5.42 / 5.47 mm² | (40.75, 24.25, 20.38) mm | 7.6 mm downstream |
  | ACA | 2.01 mm² | 1.94 / 1.96 / 1.96 mm² | (16.01, 24.97, 23.77) mm | 5.4 mm downstream |

  The ids differ between the meshes (VMTK's order): the inlet is 2, 3, 2 and `OUTLET_1` is the MCA on 200k
  and the ACA on 400k and 800k. make_tagged_mesh.py reads them from `_info.json`, so the inlet is right on
  all three; no QoI depends on the outlet order (item 26).
- **Probes:** 25 fluid probes from the generator, two of them in the sac; 50 solid probes from
  `vasp-generate-solid-probe` with the bounding box of the sphere (its region is a box) and numpy's seed 0,
  of which 20, 29 and 14 lie outside the sphere, on the clamped wall (item 25).
- **Warnings:** `vtkvmtkDolfinWriter: Found boundary cells not on boundary!` on every mesh; the tags are
  complete (every legacy facet id is found, the tagged meshes have all FacetTags).

### Flow scales

- **qv,** VaSP's: `Q_MEAN` = 1.25e-6 m³/s.
- **qg,** the generator's: `mean_flow_rate` in `_info.json` is 0.31 × `inlet_area` in units of the surface,
  0.31 × 11.533 = 3.5753 (m/s × mm²), so **Q = 3.5753e-6 m³/s**, the same in all three files, since the area
  is measured on the surface before meshing. The discrete inlet of `vasp08_800k` (11.520 mm²) would give 0.1%
  less. This is 2.86 times VaSP's scale, not the brief's estimate of about 3.2e-6 (2.6 times), because the
  new inlet, cut further upstream in the flow extension, is 11.5 mm² against 10.3 mm² on the old meshes.
  At this flow the mean inlet velocity is 0.31 m/s and the mean Reynolds number about 340.

### Pre-deformation (X_1)

`jobs/predeform_iterate.sh`, `N_ITER=2`, `mumps_on_solid`, `snes_atol` = 1e-6, 32 ranks (64 for 800k) on
defq. Residual of X_1, |X_1 + u_1 − x| over the FSI wall, relative to max |u_0| of the inflation of the imaged
mesh:

| Mesh | Scale | Job | Wall time | max \|u_0\| | Residual of X_1: max / mean | Fluid V_1 / V (min) | FSI facets on X_1 |
|---|---|---|---|---|---|---|---|
| `vasp08_200k` | qv | 1484076 | 13 min | 0.707 mm | **0.337 / 0.086** | 0.52 | 1257 of 1258 |
| `vasp08_400k` | qv | 1484077 | 22 min | 0.707 mm | **0.353 / 0.088** | 0.39 | 2216 of 2216 |
| `vasp08_800k` | qv | 1484078 | 31 min | 0.711 mm | **0.359 / 0.090** | 0.40 | 3881 of 3883 |
| `vasp08_200k` | qg | 1484131 | 80 min | 0.735 mm | **0.338 / 0.087** | 0.49 | 1257 of 1258 |
| `vasp08_400k` | qg | 1484132 | 79 min* | 0.737 mm | missing* | 0.36 | 2216 of 2216 |
| `vasp08_800k` | qg | 1484133 | 3 h 7 min | 0.740 mm | **0.360 / 0.091** | 0.36 | 3881 of 3883 |
| `final_mesh_100k` (07) | qv | | | 0.721 mm | 0.342 / 0.105 | 0.35 | 1489 of 1490 |
| `final_mesh_200k` (07) | qv | 1483907 | 12.5 min† | 0.724 mm | 0.342 / 0.099 | | |

\* The inflation of X_1 of 400k qg failed at t = 0.2525 (FGMRES at 200 iterations), after X_1 had been
written, checked and tagged, so its residual is missing; the main run used X_1. It was not rerun. † Three inflations, on xeonmaxq.

The wall clock times are on defq (64 cores per node), except as marked; the qg inflations took 400 steps
with the Jacobian assembled in every Newton iteration.

- **The residual is the same at every resolution and both scales:** about a third of the inflation at the
  worst point and 9% in the mean, a little less in the mean than on the old meshes. No cell is inverted, and
  one or two FSI facets change sides at the sphere on 200k and 800k (item 21).
- **The generator's scale needed dt = 0.0025 for the inflation** (new caveat item 27). At dt = 0.01, max CFL
  reached about 124 (VaSP's log definition) and Re about 1200 at t = 0.15–0.24, and FGMRES failed, with the
  Jacobian reused (job 1484079) and with it reassembled in every Newton iteration (job 1484111). So the qg
  inflations ran at dt = 0.0025 (400 steps) with `GAMMA_REASSEMBLE=None`, VTX every 40 steps; the ramps are in
  seconds and stay at [0, 0.2] and [0.2, 0.9] s.
- **Steady state (item 18).** At qv, max |u_s(1.0) − u_s(0.9)| is 8.9e-8 m (1.3e-4 of max |u_s|) on 200k and
  400k, as on the old meshes. At qg the flow in the sac does not settle: the log's 10-step window (now
  0.025 s) shows 8.3e-7 m (1.1e-3) on 200k and 2.4e-6 m (3.2e-3) on 800k, and over 0.9–1.0 s, from the
  export, 7.8e-7 m on 200k and 1.2e-7 m on 400k. max |u_s| wanders by about ±2 µm during the hold. That is
  under 1% of the 0.24–0.27 mm residual of X_1, so it does not matter for the pre-deformation.

### Main runs

`BCS=vasp`, `T=1.902` (two cycles), `DT=0.001`, `mumps_on_solid`, VTX every step and checkpoints every
0.025 s, on X_1 of each mesh and scale. The qg runs use ILU(1) on the fluid velocity block (below). Also:

- the 200k qg run at dt = 1e-4 (VTX every 10 steps);
- an extra run on X_1 of the old 200k mesh (it1 of 1483907), approved during the sub-project, set up as job
  1482638 of 07 on the imaged mesh.

| Run | Job | Partition, ranks | Wall time | Newton its per step, mean / max | Jacobian assemblies | VaSP max CFL | Max Re | Min Jacobian |
|---|---|---|---|---|---|---|---|---|
| 200k qv | 1484082 | xeonmaxq, 32 | 42 min | 2.26 / 4 | 145 | 7.8 | 754 | 0.901 |
| 400k qv | 1484083 | xeonmaxq, 32 | 1 h 21 min | 2.28 / 4 | 200 | 9.8 | 757 | 0.888 |
| 800k qv | 1484084 | xeonmaxq, 56 | 1 h 49 min | 2.33 / 4 | 171 | 12.5 | 758 | 0.878 |
| 200k qg | 1484729 | xeonmaxq, 32 | 1 h 53 min | 4.71 / 8 | 946 | 21.4 | 2069 | 0.885 |
| 400k qg | 1484730 | xeonmaxq, 32 | failed at t = 1.036 after 1 h 56 min | | | 20.7 | 1598 | 0.882 |
| 400k qg, ASM(2) restart | 1485071 | xeonmaxq, 32 | failed at t = 1.040 after 5 min (from t = 1.025) | | | | | |
| 800k qg | 1484136, 1484728 | defq, 56 | 39 min to t = 0.204 (failed, ILU(0)), then 16 h 23 min from t = 0.2 | 5.29 / 9 | 1348 | 36.5 | 2213 | 0.856 |
| 200k qg, dt = 1e-4 | 1484731 | xeonmaxq, 32 | 7 h 44 min | 2.66 / 5 | 252 (of 9511 steps) | 2.1 | 2064 | 0.885 |
| 200k qg, θ = 0.51 | 1489892 | xeonmaxq, 32 | failed at t = 1.183 after 1 h 0 min | (3.84 / 7 to t = 1.182) | | 21.4 | 2062 | 0.885 |
| 400k qg, θ = 0.51 | 1489893 | xeonmaxq, 32 | failed at t = 1.038 after 1 h 47 min | (3.07 / 4 to t = 1.037) | | 25.5 | 1964 | 0.882 |
| 800k qg, θ = 0.51 | 1489894 | defq, 56 | 10 h 43 min | 3.58 / 7 | 791 | 34.3 | 2077 | 0.866 |
| old 200k X_1, qv | 1484096 | xeonmaxq, 32 | 47 min | 2.26 / 4 | 190 | 5.7 | 667 | 0.885 |
| old 200k imaged, qv (07) | 1482638 | xeonmaxq, 32 | 46 min | 2.54 / 5 | 62 | 5.8 | 674 | 0.873 |

Newton iterations and assemblies are over the second cycle (952 steps at dt = 1e-3). CFL, Re and the
Jacobian are over the whole run, as VaSP's log defines them (items 1 and 2). defq is about 1.5 times slower
per step than xeonmaxq for 800k (198 against 132 s per 20 steps in the solver tests), so 800k qg ran at about
35 s per step.

**Comparison.** `qoi_compare.py --window 0.951 1.902`, the second cycle. dV is shifted by the volume between
the imaged and the predeformed FSI wall (`predeform_check.py volume`), so that it is the volume change of the
sac against the imaged mesh:

| X_1 | qv | qg |
|---|---|---|
| `vasp08_200k` | −52.81 mm³ | −56.07 mm³ |
| `vasp08_400k` | −53.74 mm³ | −57.16 mm³ |
| `vasp08_800k` | −54.16 mm³ | −57.62 mm³ |
| `final_mesh_200k` | −55.87 mm³ | |

The solid probes are not used: on X_1, 10–22 of the 50 return NaN in every step (item 29), and many of the
rest lie on the clamped wall (item 25). No QoI uses the probes. u_n is left out of the tables. The dome node lies 270–620 µm from `DOME_POINT` (380 µm on 800k, 617 µm on
200k), so u_n is measured at a different point on each mesh.

**VaSP's scale, across resolutions** (`figures/vasp08_qv_resolutions.png`). Time means, and the difference
from 800k: of the means, and the largest pointwise difference relative to the largest value of 800k:

| QoI | 800k | 400k | 200k | old 200k, X_1 | old 200k, imaged |
|---|---|---|---|---|---|
| dV | −10.24 mm³ | +2.2% (1.5%) | +4.8% (3.5%) | −6.4% (4.8%) | +56.05 mm³ |
| wss_mean | 1.566 Pa | +1.0% (1.2%) | +1.6% (1.9%) | −6.4% (7.0%) | −9.1% (14%) |
| wss_max | 17.89 Pa | +4.8% (5.9%) | +2.2% (9.3%) | −5.6% (13%) | −21% (22%) |
| p_mean | 178.5 Pa | +0.8% (1.8%) | +2.2% (2.8%) | −24% (24%) | −23% (23%) |
| \|F\| | 4.87 mN | +0.6% (1.7%) | +2.7% (3.1%) | −21% (21%) | −20% (19%) |

- **The three new meshes agree within 1–5%**, and the time curves lie on top of each other. The new meshes
  are resolved enough at VaSP's scale.
- **The old meshes differ systematically:** p_mean and F are 20–24% lower on the old 200k mesh, imaged
  or predeformed, and wss_mean 6–9% lower.
  - p_mean is the mean pressure on the sac relative to the zero pressure at the outlets. The gap is 43 Pa
    (178.5 against 134.8 Pa).
  - The new outlets lie 5–8 mm further downstream (the flow extensions). Poiseuille gives about 20 Pa for the
    extra MCA length alone, about half of the gap.
  - The other plausible part is the lumen, about 40 µm narrower on the new meshes (item 24). The resistance
    goes as 1/r⁴, and the narrower vessels also raise the wall shear stress.
  - Both are estimates of the size, not a check.
- **The pre-deformation works on both mesh families:** on X_1, the mean sac volume ends 10–11 mm³ below the
  imaged geometry, on the new and on the old meshes. The run on the imaged mesh ends 56 mm³ above it.

**The generator's scale, across resolutions** (`figures/vasp08_qg_resolutions.png`). Only 200k and 800k over
the second cycle: the 400k qg run failed at t = 1.036 (Solver notes, with its first cycle). Against 800k:

| QoI | 800k | 200k | 200k, dt = 1e-4 |
|---|---|---|---|
| dV | −12.34 mm³ | +6.4% (7.0%) | +7.2% (7.6%) |
| wss_mean | 11.18 Pa | −5.8% (17%) | −8.2% (17%) |
| wss_max | 105.0 Pa | −28% (48%) | −29% (49%) |
| p_mean | 907.8 Pa | −0.8% (11%) | −0.6% (11%) |
| \|F\| | 36.6 mN | −16% (74%) | −34% (77%) |
| F_y, F_z (the mean components) | 22.7, 6.9 mN | +1.3%, +0.9% | +1.9%, +0.9% |

- **The scale:** 2.86 times the flow gives 4.9–5.1 times p_mean, 6.6–7.1 times wss_mean and 4.1–5.9 times
  wss_max, with the Reynolds number up to about 2100.
- **The resolution matters more than at VaSP's scale.** wss_max at peak systole is about twice as high on
  800k (300 Pa against 150–190 Pa), and wss_mean differs by 6–8%. dV differs by 6–7%, against 5% at
  VaSP's scale. p_mean and the mean force components agree within 2%.
- **But at dt = 1e-3 a numerical mode grows at this scale** (next paragraph), so these numbers are not
  converged in time. |F| is the most affected, since the oscillation is in F_x and F_z.

**The dt check, 200k qg** (`figures/vasp08_qg_dt.png`). Against dt = 1e-4:

| QoI | dt = 1e-4 | dt = 1e-3 |
|---|---|---|
| dV | −11.45 mm³ | −0.8% (2.3%) |
| wss_mean | 10.27 Pa | +2.6% (8.8%) |
| wss_max | 74.2 Pa | +1.9% (32%) |
| p_mean | 902.3 Pa | −0.2% (7.7%) |
| \|F\| | 24.2 mN | +27% (58%) |

- **The means of dV, p_mean and the wall shear stress hold to 3%** between the two time steps.
- **At dt = 1e-3 a mode of about 125 Hz grows** (new caveat item 28). It is a numerical instability at this
  flow, with θ = 0.501, not only an under-resolved oscillation.

  F_x rms in mN, after removing a 25 ms moving mean, in 0.1 s windows from t = 0.1 to 1.8 s. The second
  cycle starts with the window at t = 1.0 s:

  | Run | First cycle | Second cycle |
  |---|---|---|
  | 200k qg, dt = 1e-3 | 0.0 0.7 1.3 1.5 1.6 1.8 1.9 1.9 1.8 | 2.9 5.5 9.7 11.5 13.6 14.8 16.3 16.4 15.8 |
  | 400k qg, dt = 1e-3 | 0.0 0.6 1.6 1.9 2.0 2.2 2.4 2.2 2.0 | (fails at t = 1.036–1.040) |
  | 800k qg, dt = 1e-3 | 0.0 0.6 1.6 2.1 2.3 2.3 2.4 2.6 2.6 | 4.0 7.3 13.3 17.4 22.7 23.2 22.2 23.0 23.6 |
  | 200k qg, dt = 1e-4 | 0.0 0.5 0.9 0.7 0.6 0.4 0.4 0.3 0.2 | 0.3 1.0 1.3 1.0 1.0 0.6 0.5 0.4 0.3 |
  | 800k qv, dt = 1e-3 | 0.0 throughout (below 0.05) | 0.0 throughout |

  The parent session measured this independently (`~/aneurismFSI/osc.py` on eX3), and the numbers are
  reproduced here from the QoI files.

  - **First cycle:** at dt = 1e-3 the mode is flat at about 2 mN.
  - **Second cycle:** it grows about tenfold from t ≈ 1.0 and saturates at 16 mN on 200k and 23 mN on
    800k. At dt = 1e-3 it has 8 steps per period. u_n carries it too: rms 27 and 52 µm over 1.4–1.9 s.
  - **At dt = 1e-4** the same mode (132 Hz in F_x) stays at 1.3 mN or less and decays. That is 25 times
    less in F_x and 11 times less in u_n over 1.4–1.9 s.
  - **At VaSP's scale** it is absent at dt = 1e-3.
  - **Consequences:**
    - The instantaneous F, u_n and wss_max of the dt = 1e-3 qg runs carry a growing numerical oscillation.
    - Their cycle means of dV, p_mean and wss_mean are still good to about 3% on 200k.
    - A resolution study at qg with θ = 0.501 would need dt ≈ 2.5e-4 or less.

**The damping test, 200k qg** (parent session, after the user's go-ahead). Three runs from t = 0 to 1.4 on
defq, 32 ranks, ILU(1) on v_f, otherwise as the main run, as `damptest_200k_qg_<θ>_<dt>` in
`~/aneurismFSI/runs/` (`~/aneurismFSI/damptest_submit.sh`; the parent's analysis is
`~/aneurismFSI/damposc.py`). θ = 0.51 and 0.55 are set with the job script's `THETA_SHIFT` (0.01 and
0.05). Means over [0.951, 1.4] against the dt = 1e-4 run, from `qoi_compare.py` (reproduced here; dV
unshifted), and F_x rms as above:

| Run | Job | Wall time | F_x rms, 0.1 s windows from t = 0.1 (mN) | dV | p_mean | wss_mean | wss_max | \|F\| |
|---|---|---|---|---|---|---|---|---|
| θ = 0.51, dt = 1e-3 | 1485132 | 2 h 40 min | 0.0 0.5 0.6 0.4 0.3 0.1 0.1 0.1 0.0 · 0.2 0.9 1.2 0.9 | −0.1% | −1.2% | +0.3% | −1.5% | −0.7% |
| θ = 0.55, dt = 1e-3 | 1485133 | 2 h 15 min | 0.0 0.3 0.2 0.1 0.1 0.0 0.0 0.0 0.0 · 0.2 0.5 0.4 0.1 | −0.1% | −1.1% | +0.8% | −2.5% | −0.6% |
| θ = 0.501, dt = 2.5e-4 | 1485134 | 4 h 22 min | 0.0 0.5 1.1 0.9 0.8 0.7 0.6 0.5 0.4 · 0.6 1.2 1.0 0.8 | −0.04% | −0.5% | +0.1% | −0.7% | −0.3% |
| θ = 0.501, dt = 1e-3 (main run) | 1484729 | | 0.0 0.7 1.3 1.5 1.6 1.8 1.9 1.9 1.8 · 2.9 5.5 9.7 11.5 | −0.1% | −0.6% | +0.2% | +0.7% | +3.9% |

The dot marks the start of the second cycle. u_n rms over 1.0–1.4 s: 3.2, 1.5 and 3.3 µm, against 2.6 µm at
dt = 1e-4 and 12.4 µm for the θ = 0.501 main run.

- **θ = 0.51 at dt = 1e-3** keeps the mode at the size of dt = 1e-4, and its means are within 1.5%.
- **θ = 0.55** damps the mode further but moves wss_mean and wss_max more.
- **θ = 0.501 at dt = 2.5e-4** is the closest, within 0.7%, but took 1.6 times the wall time of θ = 0.51.
- The window ends at t = 1.4, before the θ = 0.501 main run's mode is fully grown, so its |F| differs by
  only 3.9% here, against 27% over the whole second cycle.
- θ = 0.51 departs from VaSP's 0.501 (item 28). It adds a first-order error of size (θ − 0.5)·dt, here the
  1–1.5% on the means.
- **The user chose θ = 0.51 at dt = 1e-3** for the qg main runs. All three meshes were rerun so, as
  `<name>_qg_th051_dt1e-3`: 200k (1489892) and 400k (1489893) on xeonmaxq with 32 ranks, 800k (1489894) on
  defq with 56. The settings are those of `main_run` with ILU(1) on v_f, `Q_MEAN=3.57526e-06` and
  `THETA_SHIFT=0.01` (`~/aneurismFSI/qg_th051_submit.sh`). The job script on eX3 was at 8045369, so they
  also write its 20 default snapshots.

**The θ = 0.51 main runs** (`figures/vasp08_qg_theta.png`; table above). 800k completed; 200k and 400k
failed in the second cycle (Solver notes). F_x rms as above:

| Run | First cycle | Second cycle |
|---|---|---|
| 200k qg, θ = 0.51 | 0.0 0.5 0.6 0.4 0.3 0.1 0.1 0.1 0.0 | 0.2 (fails at t = 1.183) |
| 400k qg, θ = 0.51 | 0.0 0.7 1.3 0.8 0.5 0.3 0.2 0.1 0.1 | (fails at t = 1.038) |
| 800k qg, θ = 0.51 | 0.0 0.3 1.2 1.0 0.6 0.3 0.2 0.1 0.1 | 0.2 0.9 1.8 1.2 0.8 0.5 0.3 0.2 0.1 |

Cycle means against 800k at θ = 0.51, `qoi_compare.py`, dV shifted as above:

| QoI | 800k, θ = 0.51 | 800k, θ = 0.501 | 200k, dt = 1e-4 | 200k, θ = 0.501 |
|---|---|---|---|---|
| **Second cycle** [0.951, 1.902] | | | | |
| dV | −12.13 mm³ | −1.7% | +5.6% | +4.8% |
| wss_mean | 10.39 Pa | +7.6% | −1.2% | +1.4% |
| wss_max | 102.2 Pa | +2.7% | −27% | −26% |
| p_mean | 909.9 Pa | −0.2% | −0.8% | −1.0% |
| \|F\| | 23.9 mN | +53% | +1.2% | +28% |
| u_n | 128 µm | −3.0% | +5.9% | +4.6% |
| **First cycle** [0.1, 0.951] | | | | |
| dV | −13.89 mm³ | −0.0% | +5.3% | +5.4% |
| wss_mean | 9.02 Pa | +0.2% | −1.6% | −1.6% |
| wss_max | 88.5 Pa | −0.7% | −25% | −25% |
| p_mean | 788.5 Pa | +0.0% | +0.5% | +0.9% |
| \|F\| | 20.9 mN | +1.1% | +2.1% | +2.8% |

(For dV, a positive difference is a smaller volume change: the shifted dV is negative.)

- **In the first cycle,** before the mode has grown, θ = 0.51 and θ = 0.501 agree within 1.1% on 800k.
- **In the second cycle,** θ = 0.51 removes the mode from 800k (F_x rms at most 1.8 mN against 23 mN).
  The mode had raised wss_mean by 7.6% and |F| by 53% in the θ = 0.501 run: the wall shear stress and |F|
  are magnitudes, so the oscillation adds to their means.
- **Across resolutions at this scale,** with 800k at θ = 0.51 and 200k at dt = 1e-4 (both without the
  mode): dV differs by 5–6%, wss_mean, p_mean and |F| by 0.5–2%, and wss_max by 25–27%. That is as at
  VaSP's scale, apart from wss_max. The earlier 200k-against-800k comparison (above) overstated the
  differences in wss_mean and |F| because of the mode on 800k.
- **No 200k or 400k second cycle at θ = 0.51.** Up to t = 1.182, 200k follows the damping test with the
  same θ to 1e-9 early on, drifting to about 1% in F_x by t = 1.18. So it is the same discrete problem
  (the code moved from ee9365c to 8045369 between the two, with the same PETSc options).

**Solver notes.**

- **ILU(1) on v_f at the generator's scale.** The qg main runs set
  `SOLVER_OPTIONS_UPDATE="{'fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels': 1}"`: block Jacobi with
  ILU(1) instead of ILU(0) on the fluid velocity block of `mumps_on_solid`.
  - **Why:** the 800k qg run with ILU(0) (1484136) failed at t = 0.204, near peak inflow, with FGMRES at its
    200 iterations.
  - **Tests,** restarted from its t = 0.2 checkpoint to t = 0.26, on defq with 56 ranks:
    - block Jacobi + ILU(0) and ASM(1) + ILU(0): failed at t = 0.204;
    - block Jacobi + ILU(1): passed, FGMRES 22 per solve in the mean and 54 at most, about 34 s per step;
    - ASM(2) + ILU(1): passed, FGMRES 37 at most, about 52 s per step;
    - GAMG, BoomerAMG and AIR: failed at the first solve;
    - MUMPS LU on v_f: about 12 FGMRES iterations.
  - **The CFL number** does not explain the change from qv to qg by itself. The true peak cell CFL is about
    5–6 on 800k qg against about 2 at qv. VaSP's logged CFL overstates it about 5 times (item 1).
  - This changes only the linear solver, not the discrete problem.
- **400k qg failed even with ILU(1),** at t = 1.036, early systole of the second cycle:
  - Up to t = 1.034, FGMRES took 12–13 iterations per solve.
  - At t = 1.035, Newton needed 9 iterations, with about 21 FGMRES iterations each.
  - At t = 1.036, the second solve hit FGMRES's 200-iteration limit.
  - 800k qg passed the same time.
  - **Restarted with ASM(2) + ILU(1) on v_f** (user's request, via the parent session): job 1485071,
    xeonmaxq, 32 ranks. It ran from the t = 1.025 checkpoint with `RESTART=True` and otherwise the
    settings of `main_run`, using `~/aneurismFSI/restart_400k_qg.sh` on eX3.
    - It passed t = 1.036, with FGMRES at 25–41 per step and about 9.5 s per step.
    - At t = 1.039, Newton took 15 iterations, with the residual going up and down: 8e-2, 1.4e-4, 2.9e-6,
      1.2e-4, …, 1.1e-7.
    - At t = 1.040 Newton stalled, and FGMRES hit 200 in its fifth iteration. The job failed after
      5 min 39 s.
    - So the failure comes from the growing mode (item 28), not from the preconditioner. A 400k qg result
      would need a smaller dt, about 2.5e-4, not a stronger preconditioner. After the damping test it was
      rerun with θ = 0.51 at dt = 1e-3 instead (1489893, above). That conclusion did not hold (next).
    - The restart wrote `<run>_from_t1.0250.bp` (and `_p`, `_cell_tags`) next to the first output. It
      continued the QoI and Newton files to t = 1.039 and 1.040, rewriting 1.026–1.036 without repeated
      times, so `qoi_compare.py` reads them as before.
  - Over its first cycle, [0.1, 0.951] s, it lies between 200k and 800k. Its means of dV, wss_mean,
    p_mean and |F| are within 2% of 800k (200k: within 5.4%). Its wss_max is like that of 800k (+2.6%,
    against −24.5% on 200k).
- **The θ = 0.51 runs of 200k and 400k failed the same way,** with the mode damped:
  - **400k (1489893)** failed at t = 1.038, two steps after the θ = 0.501 run. The step began with a
    reused Jacobian. The first linear solve took 42 FGMRES iterations and brought the residual from 8.4e-2
    to 3.0e-4, about ten times higher than at the steps before. The residual then grew, to 1.3e-2 in the
    Newton log, so the Jacobian was reassembled, and the next solve, on that fresh Jacobian, hit 200.
  - **200k (1489892)** failed at t = 1.183, 0.23 s into the second cycle, a step the θ = 0.501 run and the damping test
    had passed. Up to then Newton took 4–5 iterations per step. At t = 1.183 the first two solves took 26
    and 46 FGMRES iterations, the residual fell from 3.0e-3 to 4.7e-5 as at the steps before, and then
    only by a factor 0.28 (above γ = 0.2), so the Jacobian was reassembled. The third solve, on that fresh
    Jacobian, hit 200.
  - FGMRES per solve: 9.5–10.8 in the mean and 52–54 at most over the first cycle on all three meshes;
    over the second cycle 17.7 on 200k (to the failure) and 14.4 on 800k, at most 60 on 800k.
  - So in both runs an isolated solve, with a preconditioner built on a fresh Jacobian, does not reach the
    tolerance in 200 iterations. With the mode damped, the failures come at different times on each mesh
    and node. The mode may have made them more likely at θ = 0.501, but it is not their cause. Since the
    failing solves already had a fresh Jacobian, reassembling more often (`GAMMA_REASSEMBLE=None`) or
    reassembling and retrying would not have helped. *(Corrected 2026-11-17: this section first said the
    failing solves had a reused Jacobian. The Newton logs show they were reassembled.)*
- **Addendum (2026-11-17): why the 200k and 400k qg runs fail.** The investigation after this sub-project
  is on the branch `vasp/08-qg-diagnostics`, whose `diagnostics/qg/README.md` maps each script to its
  eX3 jobs. In short:
  - **200k** is a preconditioner failure. Restarting from the checkpoint and tolerating the failed solve
    (`snes_max_linear_solve_fail`) gets it through the step.
  - **400k** stalls at one fluid cell next to the FSI wall, where the P2 mesh-motion map folds
    (det(I + ∇u) < 0). The 200k and 800k meshes have no folded cell, but their worst-distorted cells are
    at the same spot.
  - **The Jacobian omits the dependence of the fluid terms on u_f through the mesh motion.** This slows
    Newton near convergence, but adding the term does not prevent the failures.
  - **800k at dt = 1e-4** (θ = 0.5001, job 1494200) completed both cycles with no failures.
- **The 800k qg restart** writes its VTX output from t = 0.2 to `<run>_from_t0.2000.bp`, next to `<run>.bp`,
  which holds 0–0.203. The QoI file continues across the restart, with no repeated time.
- **The qg inflations** ran at dt = 0.0025 with `GAMMA_REASSEMBLE=None` (above, item 27).
- **The mean flow at the generator's scale** is Q = 3.58e-6 m³/s on these meshes, not the brief's estimate
  of about 3.2e-6 (Flow scales).

