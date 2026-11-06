# 07 – Iterated pre-deformation

Read [06-predeformation.md](06-predeformation.md) first, and [measurement-caveats.md](measurement-caveats.md),
items 16–22. This sub-project adds scripts and runs only; the solver is unchanged.

## Goal

06 found that VaSP's single pre-deformation step leaves a large error on 100k: the predeformed mesh,
inflated again by the mean load, is up to 0.247 mm (34% of the first inflation, max |u_0| = 0.721 mm) from
the imaged wall, and 75 µm (10%) in the mean over the FSI wall. Test whether iterating the correction
gives a more correct zero-pressure geometry, and how many iterations to use for 200k.

## Method

Sellier's backward-displacement method, a fixed-point iteration for the zero-pressure geometry X, the one
that the mean load inflates to the imaged geometry x. With X_0 = x:

- inflate X_k with `BCS=predeform` (06) to the steady state, to get u_k at every vertex;
- set X_{k+1} = X_k + ω (x − X_k − u_k), vertex by vertex. For ω = 1 this is x − u_k, which is what
  `vasp-predeform-mesh` computes if it is always passed the imaged mesh. X_1 is VaSP's predeformed mesh.

The residual r_k = X_k + u_k − x, the distance from the inflated X_k to the imaged geometry, is the error of
X_k. It comes out of the same inflation that gives X_{k+1}, so measuring X_k costs nothing extra. The
topology and vertex order are those of the imaged mesh, and the fluid vertices move with the mesh motion of
u_f, as in 06. Each X_k is tagged with `make_tagged_mesh.py`, so the FSI-sphere split is redone on it
(item 21), as VaSP's main run would do.

**Code:**

- **`predeform_iterate.py update`** (h5py only, tested in `test_predeform_iterate.py`):
  - writes X_{k+1} to `mesh/coordinates`, `domains/coordinates` and `boundaries/coordinates` of a copy of
    the imaged mesh;
  - prints the residual of X_k over the FSI wall of the imaged mesh, relative to max |u_0|, and the FSI
    facets that change sides.

  For k = 0 and ω = 1, its X_1 is bit for bit the `final_mesh_100k_predeformed.h5` that 06 made with
  `vasp-predeform-mesh`. Its residual of X_1 is 06's `predeform_check.py inverse` result, 0.3424 and
  0.1046.
- **`jobs/predeform_iterate.sh`** runs the loop: tag X_k, inflate it through `jobs/aneurismFSI.sh`, export
  it with `vasp_export.py --save-deg 1`, run `predeform_check.py quality`, then update. It can start from
  any X_k (`START`, `START_MESH`).
  - It needs no VaSP environment, so the whole loop runs on eX3. That part is untested: here it ran on the
    workstation, with `srun` replaced by `mpirun`.
  - Each X_k is written as `it<k>/<mesh>_predeformed.h5`, next to links to the VaSP files of the imaged
    mesh, so make_tagged_mesh.py finds the probes for it as for VaSP's output.

**Runs:** 100k, workstation, `SOLVER=mumps_on_solid` with 16 ranks (14 for the tolerance check),
`OMP_NUM_THREADS=1`, `snes_atol` = 1e-6 (below). X_1 and its inflation are 06's (`predeform_100k`,
`predeform_100k_second`, direct, `snes_atol` = 1e-7), reused. The run directories and the iterates are in
this worktree's `output/` (gitignored): `output/iter/it<k>` for ω = 1, `output/iter_w05/it<k>` for ω = 0.5.

## Looser Newton tolerance

In 06, Newton often stalled at a few 1e-7, just above `snes_atol` = 1e-7, and the Jacobian was refactorized
for it. Here `SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}'`, a key of `DEFAULT_SOLVER_OPTIONS` that the job
script merges into `MUMPS_ON_SOLID`. FGMRES keeps its own `ksp_atol` = 1e-8 and `ksp_rtol` = 1e-4.
`solve()` then logs the solver as "custom PETSc options", since the merged dict is no longer
`MUMPS_ON_SOLID`; the solve itself is the same.

The inflation of the imaged mesh, with 14 ranks as in 06, run one after the other under the same load (a
colleague's jobs held about 36 of the 64 cores):

| `snes_atol` | Wall time | Newton its | Jacobian assemblies | FGMRES per solve |
|---|---|---|---|---|
| 1e-7 (06's setting) | 319 s | 292 | 47 | 6.7 |
| 1e-6 | 288 s | 240 | 42 | 7.9 |

- **Accuracy:** the final displacement changes by at most 6.6e-9 m, **9.2e-6 of max |u|** (2.8e-9 m in the
  mean over the FSI wall), against 06's `mumps_on_solid` run. That is 1e-4 of the 0.247 mm error of one
  step, and of the order of the difference between direct and `mumps_on_solid` in 06 (1.0e-9 m).
- **Time:** 31 s saved, **10%**: 18% fewer Newton iterations and 11% fewer refactorizations. The Newton
  iteration counts match 06's run exactly, and 06's 290 s ran on a less loaded machine.
- The steady state is unaffected: max |u_s(1.0) − u_s(0.9)| = 6.6e-8 m (9.2e-5 of max |u_s|), against
  7.1e-8 m in 06.

## Results

Residual r_k = X_k + u_k − x of each iterate over the FSI wall of the imaged mesh (773 vertices), relative to
max |u_0| = 0.721 mm. The normal and tangential parts are taken against the vertex normals of the imaged FSI
wall, oriented out of the fluid. The normal part is the error in shape, and the tangential part is the
sliding of material points along the wall. (06 got 41 µm for the normal part of X_1, with normals oriented
along u_0; this table orients them by the fluid cells.)

| Iterate | max \|r\| | mean \|r\| | vertices > 0.1 | normal: max / mean / signed mean | tangential mean | max \|x − X_k\| | max \|u_k\| |
|---|---|---|---|---|---|---|---|
| X_0 = x (no predeformation) | 1.000 | 0.434 | 692 | 698 / 238 / +232 µm | 171 µm | 0 | 0.721 mm |
| X_1 (VaSP, 06) | 0.342 | 0.105 | 414 | 244 / 47 / −31 µm | 52 µm | 0.721 mm | 0.810 mm |
| X_2 | **0.283** | **0.075** | 205 | 200 / 38 / +13 µm | 32 µm | 0.810 mm | 1.004 mm |
| X_3 | 0.277 | 0.069 | 185 | 193 / 35 / +8 µm | 30 µm | 1.004 mm | 1.191 mm |
| X_4 | 0.315 | 0.066 | 177 | 222 / 34 / +10 µm | 28 µm | 1.191 mm | 1.403 mm |
| X_3', ω = 0.5 from X_2 | 0.277 | 0.072 | 187 | 194 / 36 / +10 µm | 31 µm | 0.906 mm | 1.096 mm |
| X_4', ω = 0.5 | 0.283 | 0.070 | 182 | 198 / 35 / +10 µm | 30 µm | 1.001 mm | 1.193 mm |

"Vertices > 0.1" counts the FSI vertices with |r| > 0.1 max |u_0|.

**Cell quality** of X_k against the imaged mesh (`predeform_check.py quality`). No cell is inverted or
degenerate in any iterate. The solid cells barely change. The fluid cells next to the wall take the change,
since the mesh motion squeezes them as the wall moves in:

| Iterate | fluid V_k / V | fluid min mean-ratio q (imaged 0.206) | fluid q_k / q | solid V_k / V | min mesh-motion Jacobian in its inflation | FSI facets |
|---|---|---|---|---|---|---|
| X_1 | 0.345–1.190 | 0.193 | 0.467–1.160 | 0.866–1.207 | 0.922 (direct, 06) | 1489 |
| X_2 | 0.507–1.192 | 0.206 | 0.623–1.186 | 0.830–1.161 | 0.868 | 1490 |
| X_3 | 0.368–1.195 | 0.206 | 0.509–1.237 | 0.811–1.173 | 0.792 | 1489 |
| X_4 | 0.408–1.226 | 0.196 | 0.494–1.277 | 0.793–1.180 | 0.716 | 1490 |
| X_5 (not inflated) | 0.326–1.279 | 0.165 | 0.414–1.311 | 0.777–1.193 | – | 1489 |
| X_3', ω = 0.5 | 0.437–1.193 | 0.206 | 0.568–1.212 | 0.820–1.166 | 0.830 | 1489 |
| X_4', ω = 0.5 | 0.411–1.194 | 0.206 | 0.544–1.234 | 0.811–1.169 | 0.791 | 1489 |

**Wall time and Newton work per inflation** (16 ranks, `mumps_on_solid`, `snes_atol` = 1e-6): 267 s, 266 s
and 281 s for X_2, X_3 and X_4, about the same as for X_0. The machine was shared, with a colleague's jobs
on 36 to 50 of its 64 cores for most of the time. The Jacobian is refactorized more often as k
grows: 42 times for X_0 (14 ranks), then 64, 75 and 82 times for X_2, X_3 and X_4, with 276–292 Newton
iterations. FGMRES stays at about 7 iterations per solve. One run failed: X_4' at t = 0.85, where
Newton's residual went 4.4e-5 → 7.6e-6 → 1.4e-5 → 4.2e-6 with a reused Jacobian and FGMRES then hit its
200 iterations. The tolerance did not cause this: with 1e-7 the iterates up to there would have been the
same. Nor did the linear solver:
- `SOLVER=direct` gave the same four Newton iterates, and then Newton diverged (to 4e-2).
- With the Jacobian reassembled in every Newton iteration (`GAMMA_REASSEMBLE=None`), from the run's
  checkpoint at t = 0.5 (`INITIAL_STATE_RUN`), t = 0.85 converged in one iteration and the run finished,
  in 119 s for the second half.

So the Jacobian reuse failed there, not the inflation itself. Its tangent changes faster than in the
earlier iterates, which also shows in the growing number of refactorizations.

### What the iteration does

- **The first extra step pays; the ones after it hardly do.** X_2 lowers the error of VaSP's X_1 from
  0.342 to 0.283 at the worst point, and from 0.105 to 0.075 in the mean (normal part 47 → 38 µm).
  X_3 gains another 2% and 8%. X_4 is worse at the worst point (0.315) and still 4% better in the mean.
- **It does not converge.** From X_1 to X_2 the residual shrinks by a median factor of 0.41 over the FSI wall,
  and from X_2 to X_3 by only 0.89. Where the residual is large, it keeps its direction (median cosine 0.89
  between r_1 and r_2), so the iteration does not oscillate; the remaining error just barely contracts.
- **At the worst point it drifts.** At the vertex of largest inflation, 2 mm from the centre of the FSI
  sphere, the residual is +0.181, +0.179 and +0.207 mm (outward, overshooting) for X_2, X_3 and X_4.
  Each update moves X inward there by that amount, |u_k| grows by as much (0.99, 1.18 and 1.40 mm), and
  X_k + u_k barely moves. A vertex 4 mm away does the same in the other direction: it falls short by
  0.13 mm while X moves outward. Locally the iteration map has an eigenvalue of 1 or more: the inflated
  position there hardly depends on the reference position. So max |x − X_k| grows by about 0.2 mm per
  iteration, the fluid cells next to the wall get worse (min q 0.165 on X_5), and the Jacobian of the mesh
  motion falls.
- **Not a rigid motion of the sac:** a rigid fit explains 16–17% of r_2 … r_4. **Not the material:** the
  principal stretches around the drifting vertex stay in 0.91–1.09, far from St. Venant–Kirchhoff's
  compressive limit point (stretch 0.577). The wall is 0.25 mm thick everywhere. Why the inflated position
  is insensitive there is not resolved. A few candidates:
  - the dead-load pressure on the reference normals (item 14), which turns with X_k;
  - or the clamping at the sphere.

  The inflations themselves converge (see the failed run above).
- **Under-relaxation does not help.** ω = 0.5 from X_2 gives X_3' at about the error of X_3 (0.277,
  0.072) with less drift (max |x − X| 0.91 mm against 1.00 mm), and better cells. X_4' has 0.283 and
  0.070, no better than X_3.
  For the drifting mode, whose eigenvalue is about 1, ω < 1 only slows the drift. For the modes that do
  contract, it slows the contraction too. Over-relaxation would speed up the drift.

### FSI facets (item 21)

The same single facet changes sides in every plain iteration, with period 2. Its midpoint is 0.32 µm
inside the FSI sphere on the imaged mesh:

- In X_1, X_3 and X_5 it lies 3.7 µm outside, so make_tagged_mesh.py makes it no-slip. Its vertices are then
  clamped in that inflation (u_k = 0 there), so X_{k+1} = x − u_k puts them back at the imaged position,
  0.32 µm inside.
- In X_2 and X_4 it is back inside, and is inflated and moved out again.

So the split at the sphere feeds back into the iteration, by a few µm at one facet. With ω = 0.5 the
oscillation is damped (1.7 µm and then 0.7 µm outside on X_3' and X_4'). Splitting every X_k by the FSI
facets of the imaged mesh would remove it, but VaSP's main run splits its own mesh (item 21).

## Recommendation for 200k

- **Use two updates, X_2: one more inflation than VaSP.** On 100k it removes a third of the mean error
  of VaSP's one step (0.105 → 0.075 of max |u_0|) and a sixth of the worst-point error (0.342 → 0.283).
  It has the best cells of any iterate (fluid V ratio ≥ 0.51 against 0.35 for X_1). Further iterations
  gain a few per cent in the mean and lose at the worst point, while the mesh drifts.
- **Run three inflations** (`jobs/predeform_iterate.sh` with `N_ITER=3`, and `SOLVER=mumps_on_solid` with
  `SOLVER_OPTIONS_UPDATE='{"snes_atol": 1e-6}'`). The third inflation measures the error of X_2. Keep X_3
  instead only if its residual is clearly lower. On 100k the difference was 2% at the worst point and 8%
  in the mean, against worse fluid cells.
  - The inflation of the imaged 200k mesh took 202 s on xeonmaxq with 32 ranks (job 1483625, 06, with
    `snes_atol` = 1e-7), so the loop, with its exports and tagging, should take well under an hour.
  - If an inflation fails as one did here, rerun it with `GAMMA_REASSEMBLE=None`: rename its run
    directory and its `inflation.txt`, and set `START` to that iteration. `SOLVER=direct` does not help;
    on 100k it failed at the same step.
- **An error of about 0.28 max |u_0| at the worst point and 0.07 in the mean remains.** Near the dome the
  iteration map has a mode with an eigenvalue of about 1 or more, so the plain fixed-point iteration cannot
  reach the fixed point there, whether or not one exists, and more iterations are not the way to remove
  the error. Better remedies change the problem itself: a Newton-type inverse, or the inverse
  (Govindjee–Mihalic) formulation solved directly on x.
- **This deviates from VaSP,** which takes one step (item 19, new item 22). With X_2, the main run starts
  from another geometry than VaSP's pipeline would give it.
