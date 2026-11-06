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

To be written when the work is done.
