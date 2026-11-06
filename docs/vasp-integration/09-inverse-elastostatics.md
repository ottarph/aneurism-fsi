# 09 – Pre-deformation by inverse elastostatics

Read [README.md](README.md), [06-predeformation.md](06-predeformation.md),
[07-iterative-predeformation.md](07-iterative-predeformation.md) and
[measurement-caveats.md](measurement-caveats.md), items 14 and 16–22. This is an investigation on the
workstation, on the old 100k mesh. It adds a new module and its tests, and changes nothing that existing
runs use.

## Goal

Find the zero-pressure geometry X that the mean load inflates exactly to the imaged geometry x, and check
that it does. 06 and 07 used the backward-displacement fixed-point iteration X_{k+1} = x − u(X_k). Its
first step is VaSP's pre-deformation. It stalls after the second step:

| | Worst | Mean over the FSI wall |
|---|---|---|
| X_1 | 0.342 | 0.105 |
| X_2 | 0.283 | 0.075 |

These are fractions of max |u_0| = 0.72 mm. Near the dome, the inflated position barely depends on the
reference there, so the iteration map has an eigenvalue of 1 or more in some direction.

Inverse elastostatics (Govindjee and Mihalic; Gee et al. for arteries) avoids that iteration. It writes
the equilibrium on the known loaded geometry x and solves for X in one nonlinear solve. No adjoint is
needed.

## Formulation

Let w = X − x on the solid of the imaged mesh, f = I + ∇ₓw = ∂X/∂x, F = f⁻¹ and J = det F = 1 / det f.

- **Material:** our St. Venant–Kirchhoff (`Solid.STVK` in `external/fenicsx_fsi_solver`), E = 1 MPa,
  ν = 0.45, the same as `aneurismFSI.solve`. E_GL = (FᵀF − I)/2, S = λ tr(E_GL) I + 2μ E_GL and
  σ = J⁻¹ F S Fᵀ.
- **Equilibrium on x:** ∫ σ : ∇ₓv dx = ∫ t · v da, for all v vanishing on the clamped boundary.
- **Clamping:** w = 0 wherever the forward problem clamps the wall:
  - the end rings;
  - the outer surface and the interface outside the FSI sphere (`RIGID`, `NO_SLIP` in
    `boundary_tags.py`).

  There u = 0, so X = x.
- **Interface pressure as a dead load,** as in VaSP's code and our forward run (item 14): the force P N dA on
  the reference area. On x, by Nanson's formula, that is P det(f) f⁻ᵀ n da.
  - P = P_final, the cycle mean of the modulus pressure, about 11322 Pa
    (`pulsatile_bcs.FourierPressure.cycle_mean()`; see `BCS=predeform` in `jobs/aneurismFSI.sh`).
  - Copy the sign and orientation from the forward residual, `p_in * inner(n, dv) * ds_fsi_solid` in
    `aneurismFSI.py`, so that the two problems apply the same load.
- **Fluid traction:** the forward inflation (`BCS=predeform`) also has the steady flow's traction, at
  `Q_mean` = 1.25e-6 m³/s.
  - First measure how large it is against P. Use the wall pressure and shear of the steady state of 06's
    or 07's inflation of the imaged 100k mesh, whose run directories are listed below.
  - If it is below about 1% of P, leave it out and say so.
  - Otherwise, add the traction of a steady flow on the rigid imaged lumen. That geometry is exactly x.
- **Element:** use the solid displacement element of `aneurismFSI.solve` for w.
- **Fluid vertices:** extend w into the fluid with the same mesh-motion operator that the forward solver
  uses for u_f, so X is a whole mesh.
  - Write X as a legacy `.h5` copy of the imaged mesh, with one row per vertex in the order of
    `mesh/coordinates`, as `predeform_iterate.write_coordinates` does.
  - Then tag it with `make_tagged_mesh.py`, as 06 and 07 did.
- **Solver:** Newton with a load ramp in P if needed, and direct LU (MUMPS) on the solid only, which is
  small on 100k.

## Tasks

1. **Module and tests:** add `inverse_predeform.py` (dolfinx; never import dolfin) and
   `test_inverse_predeform.py`. The main test is a round trip on a small mesh, for example a thick
   cylinder or a block with one face clamped and a pressure on another:
   - solve the forward St. Venant–Kirchhoff problem on a reference;
   - solve the inverse problem on the deformed result;
   - recover the reference to solver tolerance.

   Test it with the dead load and with a follower load.
2. **Fluid traction:** measure it as above, and decide.
3. **Inverse solve on the old 100k mesh** (`meshes/final_mesh_100k.h5`,
   `new_meshes/final_mesh_100k_tagged.xdmf`). Write X_inv and tag it. Run `predeform_check.py quality`
   against the imaged mesh, and compare max |x − X| with X_1 and X_2.
4. **Check by forward inflation:**
   - Inflate X_inv with `BCS=predeform`, exactly as 06 and 07 did (`SOLVER=mumps_on_solid`,
     `snes_atol` 1e-6).
   - Take its residual |X + u − x| over the FSI wall with `predeform_iterate.py update`. Pass `--first`,
     the export of the inflation of the imaged mesh, so it is relative to max |u_0|.
   - Compare it with X_1 to X_4 in a table, as in 07. The target is a residual near the Newton
     tolerance, far below 0.28.
5. **If it does not work:** if Newton fails or is near-singular, or X_inv has folded, inverted or badly
   squeezed cells near the dome, say so and show where. That would mean there is no well-behaved exact
   pre-image for this wall model and load. The next step would then be a regularized least-squares
   problem with adjoint gradients. Describe it, but do not implement it.
6. **Optional, if time allows:** the follower-load variant, inverse and forward with the same load. That
   tests whether 07's stall came from the dead load. The forward follower load needs a small change in
   `aneurismFSI.py`; keep it off by default.
7. **Outcome** below, and a caveat item if the method changes what we recommend instead of VaSP's single
   step.

## Data from 06 and 07 (100k)

- **06** (`/home/ottarhellan/code/aneurism-fsi/.claude/worktrees/vasp-06-predeformation-229704/output/`):
  - the inflation of the imaged mesh: `runs/predeform_100k*` and `vasp/predeform_100k_mumps_on_solid`;
  - X_1 is `meshes/final_mesh_100k_predeformed.h5` in the main checkout.
- **07** (`/home/ottarhellan/code/aneurism-fsi/.claude/worktrees/vasp-07-iterative-predeformation-c513bc/output/`):
  `iter/it<k>` (X_k and the export of its inflation) and `iter_w05/`.

## Resources: the workstation is shared

- **Memory:** 125 GB in all, and another user's job holds about 74 GB and 10 cores. At the time of
  writing about 45 GB is free.
  - Keep your own use under about 20 GB.
  - Check `free -g` and `uptime` before each run.
  - Use at most 12 MPI ranks, with `OMP_NUM_THREADS=1`.
- **Mesh size:** 100k only. No MUMPS LU on the whole FSI system of 200k or larger meshes here. The inverse
  solve is solid-only, so LU on it is fine on 100k.
- **No eX3 runs.** Ask the user first if you think one is needed.

## Practical

- **Python:** `/home/ottarhellan/code/aneurism-fsi/.venv/bin/python` with
  `PYTHONPATH=$REPO:$REPO/external/fenicsx_fsi_solver/src`, run as `mpirun -n N`.
- **ruff:** `/home/ottarhellan/miniforge3/envs/xfsi_solver/bin/ruff`.
- **Branch and PR:** `vasp/09-inverse-elastostatics` off `vasp-pipeline-integration`, with a PR into it.
  No amend, rebase or force-push. Use the commit trailer given in the README.
- **Caveat items:** 08 is adding items to `measurement-caveats.md` on its own branch at the same time.
  Add any new item at the end with the next number after the last one on `vasp-pipeline-integration`,
  and expect to renumber it at merge.

## Done when

- `inverse_predeform.py` passes its round-trip tests, with dead and follower loads.
- X_inv on 100k exists and is tagged, with the quality check.
- Its forward inflation's residual is in a table with X_1 to X_4.
- The Outcome says whether inverse elastostatics gives a mesh that inflates to the imaged geometry, and
  what to use for the main runs.

## Outcome

**Short answer: no.** On 100k there is no zero-pressure geometry that the mean load inflates to the imaged
geometry, with either load model:

- The inverse problem has a solution only up to **0.277 P** with the dead load and **0.606 P** with a
  follower load (P = 11322 Pa).
- At those loads it has a fold: the smallest eigenvalue of its Jacobian goes to zero.
- The singular mode lies on the wall of the parent artery inside the FSI sphere, below the neck, 1–1.5 mm
  from the centre of the sphere. This is where 07's fixed-point iteration drifted.
- Below the fold, the method works as intended. The full FSI solver inflates the dead-load X of 0.277 P,
  at 0.277 P, back onto the imaged wall to 40 µm at the worst point and 4.4 µm in the mean. VaSP's one
  step at the same load leaves 96 µm and 28 µm.
- But that X lies up to 1.3 mm from the imaged wall, four times the 0.31 mm that 0.277 P inflates it by,
  because the wall approaches the fold.

**Recommendation:** keep VaSP's single step (X_1) or 07's X_2 for the main runs. Exact pre-deformation of
this wall model under this load is not possible, and inverse elastostatics cannot give a full-load mesh.
The options that could are below (regularized least squares, prestress), and none is implemented.

### Code

- **`inverse_predeform.py`** (dolfinx; no dolfin):
  - **`solve`:** the inverse problem on the solid submesh of the imaged tagged mesh, as specified above.
    - P2 element, the forward solver's quadrature cap (6), and clamping on RIGID ∪ NO_SLIP.
    - Dead load P det(f) f⁻ᵀ n (sign and orientation as in `aneurismFSI.py`), or the follower load P n
      (`--load follower`), plus the fluid load (below).
    - Newton (PETSc SNES, MUMPS LU on the solid, 134k dofs) with a load ramp in P. It halves failed steps
      and stops at the last converged load, writing that X with `_load<s>` in its name.
    - `--eigenvalues` gives the eigenvalues of the Jacobian of smallest modulus at each converged load
      (SLEPc shift-and-invert at 0) and where their mode is largest.
    - At the end it inflates the vertex-only X forward (solid only) as a check, then extends w into the
      fluid with the harmonic mesh motion of `aneurismFSI.solve` and writes the legacy `.h5`.
  - **`extend`:** extends X − x of an existing X into the fluid again, harmonically or by the C0IP
    biharmonic mesh motion of `xfsi_solver`.
  - **`stretch`:** h5py only. The principal stretches of X → x per solid cell, and the turn of the FSI wall.
  - **`fluid-load`:** h5py only. Wall pressure and shear of an inflation, against P.
- **`test_inverse_predeform.py`** (1–3 ranks):
  - forward then inverse round trips on a clamped block under pressure, with deflections of 10–16% of
    its length, recovering X to below 1e-9 of max |u|:
    - P1 with dead and with follower load;
    - P2 on a curved (P2-geometry) mesh, with dead and with follower load.

    The round trip is exact for any quadrature degree. At each quadrature point of the reference cell,
    σ : ∇ₓv det(∂x/∂ξ) = P : ∇_X v det(∂X/∂ξ), and Nanson's formula holds pointwise, so the discrete inverse
    equations are the forward ones point by point.
  - the whole-mesh extension on a two-domain box, with the forward check.
- **`aneurismFSI.solve(interface_load="dead" | "follower")`** and `INTERFACE_LOAD` in
  `jobs/aneurismFSI.sh`, `dead` by default: the follower load p J F⁻ᵀ N on the FSI interface, with
  F = I + ∇u_s (task 6). The default runs are unchanged. The forward check of the follower case below
  uses it.
- **Figures:** `figures/inverse_predeform_vtu.py` (venv) and `figures/inverse_predeform_render.py`
  (ParaView's `pvbatch`, ParaView 6.2 in `~/opt/paraview`).

### Fluid load (task 2): included, at 1.2% of P

- **The forward inflation of the imaged mesh** (06's `predeform_100k_mumps_on_solid`, `fluid-load`)
  has, at its steady state over the FSI wall:
  - wall pressure 59–155 Pa, mean 134 Pa: 0.5–1.4% of P, mean 1.18%;
  - wall shear stress (a P1 estimate) at most 10.7 Pa, mean 1.2 Pa: below 0.1% of P.

  That is above the brief's 1%, so the load is included.
- **How it is taken:** as the forward solver applies it. It is the residual of the fluid momentum
  equation at the steady flow on the rigid imaged lumen, tested with the velocity basis functions of the
  wall, which in the monolithic forward problem is what the solid rows at the interface receive.
  - The steady flow is Taylor–Hood P2/P1 Navier–Stokes, with the parabolic inflow of flux Q_mean rescaled
    as `aneurismFSI.solve` does it, no-slip walls and traction-free outlets. It takes 3 continuation steps
    and 17 Newton iterations, about 300 s on 10 ranks; `--fluid-load-file` caches the result.
  - In the least-squares sense this load is **1.20%** of the pressure load P n, with 0.11% left over. That
    agrees with the 1.18% mean wall pressure of the forward run.
  - Only P is ramped: the fluid load is at full strength throughout, as in `BCS=predeform`, whose inflow
    is ramped up before the pressure.

### The inverse problem on 100k has a fold

Smallest eigenvalue of the Jacobian, relative to its value at no load (it is negative: the inverse
tangent at w = 0 is −K), along the load ramp. Newton converged in 3–7 iterations at every load in the
table:

| Load / P | Dead load | Follower load |
|---|---|---|
| 0.125 | −1.49 | −1.03 |
| 0.25 | −1.67 | −1.06 |
| 0.50 | – | −1.12 |
| 0.5938 | – | −1.05 ± 0.23i |
| 0.2734 / 0.6016 | −1.09 | −0.91 ± 0.23i |
| 0.2769 / 0.6055 | −0.51 | −0.45 |
| 0.2773 / 0.6060 | **−0.14** | **−0.085** |
| next step | no convergence, with steps down to 1e-4 P | the same |

- **The folds:** at about 0.2774 P (3140 Pa) with the dead load and 0.6061 P (6860 Pa) with the follower
  load, extrapolating the eigenvalues.
  - A first run, which ramped the fluid load with P, folded at 0.2808 P and 0.6103 P. There the
    eigenvalue went down to −0.0012 and −0.014.
  - Beyond the fold, Newton diverges from every step tried. There is no solution on this branch: it turns
    back.
- **Where:**
  - At low load, the mode of the smallest eigenvalue is largest at the dome, 0.55 mm from the dome point.
  - Near the fold it is largest at (24.7, 19.3, 30.4) mm (dead, from 0.25 P on) and (24.6, 18.8, 30.7) mm
    (follower, from 0.6055 P on), 1.1 and 1.5 mm from the centre of the FSI sphere. That is the wall of the
    parent artery inside the sphere, below the neck, the tube segment that the sphere cuts out (figures
    below). max |w| = |X − x| is also there: 1.30 mm (dead) and 1.62 mm (follower).
  - 07's drifting vertex, "2 mm from the centre of the FSI sphere", is in the same place. So is the
    largest displacement of the forward inflation of the imaged mesh.
- **Not the material, and not the cells:**
  - **Solid cells at the fold** (`predeform_check.py quality`, `stretch`): none inverted. det f = dV_X/dV_x
    is 0.98–1.04 at the cell midpoints.
  - **Principal stretches of X → x:** 0.89–1.18 (dead) and 0.84–1.31 (follower), far from St.
    Venant–Kirchhoff's limit point in compression, stretch 1/√3 = 0.58. For comparison, VaSP's X_1 has
    0.82–1.34.
  - **What does change:** the wall of X turns against the imaged wall, by up to 32° (dead) and 38°
    (follower) at the fold, against at most 19° for X_1.

  The fold is structural. To inflate to the round imaged artery wall, X has to flatten that part of the
  wall (the cuts in the figures). Our reading is that a flattened wall inflated by pressure is close to a
  snap-through, so there the inflated shape stops depending on the reference shape.
- **Why the dead load folds earlier:** its force P N dA turns with the reference normal. Where X is
  tilted against x, the reference normal pushes partly along the wall, and less of the force goes into
  inflating it. With a follower load, which turns with the actual wall, the same wall folds only at about
  twice the pressure. So the dead load of item 14, the first candidate that 07 named, makes it worse but
  is not the whole cause. That the fold sits on the piece of parent artery inside the sphere points at the
  second candidate, the clamping at the sphere. It leaves a short tube wall there that is free between
  two clamped cuts, and that inflates the most (07's drifting vertex). This is a hypothesis: no run here
  changes the FSI region.

### X at the fold, and the check by forward inflation

| | Dead, 0.2773 P | Follower, 0.6060 P |
|---|---|---|
| Inverse solve (10 ranks, with the eigenvalues) | 30 load steps (20 failed near the fold), 297 Newton its, 750 s | 26 (17 failed), 302 its, 822 s |
| max \|X − x\| | 1.304 mm | 1.624 mm |
| P2 edge nodes of X off the straight edges (lost in the legacy mesh) | 36 µm | 40 µm |
| Solid-only forward check: max \|X + u − x\| | 40 µm (max \|u\| 1.26 mm) | 37 µm (max \|u\| 1.59 mm) |
| Solid cells (V_X/V_x, min quality) | 0.89–1.09, 0.208 → 0.208 | 0.86–1.11, 0.208 → 0.208 |
| Fluid cells, harmonic extension | 0.035–1.31, min q 0.206 → **0.039**, 0 inverted | **25 inverted**, min q 0.0026 |
| Fluid cells, biharmonic extension | – | 0.45–1.16, min q 0.197, 0 inverted |
| FSI facets after tagging (item 21) | 1489 (imaged 1490) | 1489 |

The harmonic extension, the forward solver's mesh motion, cannot follow the artery wall moving 1.3–1.6 mm
into a lumen of 3.6 mm. With the follower load it inverts 25 fluid cells, so that X was extended again by
the C0IP biharmonic mesh motion (`extend --extension biharmonic`) for its FSI run. The solid vertices are
unchanged.

**FSI forward inflation** (task 4, at the reduced load):

- **Set-up:** `BCS=predeform`, `SOLVER=mumps_on_solid`, `snes_atol` 1e-6, 12 ranks. `P_MEAN` is scaled
  by the load s, so that P_final is s P; the inflow is unchanged, Q_mean.
- **The follower case** also runs with `INTERFACE_LOAD=follower`.
- **Residual** over the FSI wall from `predeform_iterate.py update`, as in 07 (relative to 07's
  max |u_0| = 0.721 mm):

| Mesh | Load | max \|r\| | mean \|r\| | max \|u\| | Wall time | Newton its / Jacobian assemblies |
|---|---|---|---|---|---|---|
| X_0 = x (no predeformation) | P | 1.000 | 0.434 | 0.721 mm | | |
| X_1 (VaSP, 06) | P | 0.342 | 0.105 | 0.810 mm | | |
| X_2 (07) | P | 0.283 | 0.075 | 1.004 mm | | |
| X_3 (07) | P | 0.277 | 0.069 | 1.191 mm | | |
| X_4 (07) | P | 0.315 | 0.066 | 1.403 mm | | |
| **X_inv, dead** | 0.2773 P | **0.056** (40 µm) | **0.0061** (4.4 µm) | 1.264 mm | 355 s | 284 / 81 |
| **X_inv, follower** (biharmonic extension) | 0.6060 P, follower | **0.052** (38 µm) | **0.012** (8.4 µm) | 1.588 mm | 354 s | 296 / 78 |
| X_1 at the reduced load: VaSP's step from the inflation of x at 0.2773 P | 0.2773 P | 0.133 (96 µm) | 0.039 (28 µm) | 0.387 mm | 262 s | |

**At the same load the comparison is less flattering than against the full-load rows:**

- At 0.2773 P the imaged mesh inflates by only max |u_0| = 0.310 mm (250 s run). Relative to that:
  - VaSP's step leaves 0.310 at the worst point and 0.091 in the mean, about the same fractions as at
    the full load (0.342 and 0.105).
  - The inverse X leaves 0.130 and 0.014: 2.4 times better at the worst point and 6.4 times better in
    the mean.
- But the inverse X lies up to 1.30 mm from x, four times the inflation it is meant to undo, all of it on
  the piece of parent artery. That is the fold seen from the other side: near it, a large change of the
  reference barely moves the inflated wall.
- Its worst-point error, 40 µm, is the straight-edge loss of that strongly curved X. A legacy mesh with P2
  geometry would remove it, but VaSP's mesh format has none.

- **The FSI inflation agrees with the solid-only check** to 0.1 µm (40.4 µm against 40.3 µm), so the
  fluid load taken on the rigid lumen and the pseudo-transient steady state add nothing visible. What is
  left comes from the straight-edged legacy mesh: X is a P2 field whose edge nodes lie up to 36 µm off the
  straight edges between its vertices, and the forward run sees only the vertices.
- **The steady state:** the change over the last 0.1 s is 2.7e-5 (dead) and 4.1e-5 (follower) of max |u_s|.
- **Over the fluid vertices** the residual is up to 0.25 mm (dead) and 0.34 mm (follower). That is the mesh
  motion, which puts the fluid vertices of X + u elsewhere than those of x; it does not matter.

**Runs** (gitignored, in `output/` of this worktree, `.claude/worktrees/ecstatic-leavitt-7a693c`):

- `logs/inverse_{dead,follower}.txt`: the inverse solves.
- `inverse/{dead,follower}/`: X at the fold, as legacy `.h5`, tagged, with `w.bp`, the mode `w_mode.bp`,
  the inflation log and its export. The follower's X for the FSI run is `X_biharmonic.h5`.
- `inverse/fluid_load.npz`: the cached fluid load.
- `inverse/vasp_x1_s0.2773/`: VaSP's step at the reduced load.
- `runs/`: the four FSI runs.

### Figures

Rendered in ParaView. The wall inside the FSI sphere, seen along the normal of the plane through the
centre of the sphere, the dome point and the fold. Left: X before loading, coloured by |X − x|, with the
imaged wall translucent. Middle: X + u after the FSI inflation, on the same colour scale, coloured by the
residual. Right: the cut by that plane, with x black, X blue and X + u red.

![Dead load](figures/inverse_predeform_dead.png)

![Follower load](figures/inverse_predeform_follower.png)

For comparison, VaSP's one step at the full load (06):

![VaSP's X_1](figures/inverse_predeform_vasp_x1.png)

### What would come next (not implemented)

The fold means that x is not in the range of the forward map X ↦ X + u(X) for this model and load. A
method that returns *the best X*, not an exact pre-image, is needed. Two candidates:

1. **Regularized least squares with adjoint gradients.**
   - **Problem:**
     \[\min_d \tfrac12 \int_{\Gamma_\mathrm{FSI}} |d + u(d)|^2 \,\mathrm{d}a + \tfrac\alpha2 \int_{\Omega_s} |\nabla d|^2 \,\mathrm{d}x\]
     with X = x + d.
   - **The forward problem in d:** u(d) solves the forward wall problem on X (solid only, as the forward
     check here, with the dead or follower load and the fluid load). It is written on the imaged mesh
     with d as a mesh displacement, as the ALE fluid in `aneurismFSI.py` is: F_X = I + ∇d,
     dX = det F_X dx. So ∂R/∂d is a plain `ufl.derivative`.
   - **Gradient:** one forward Newton solve and one adjoint solve with the transposed Jacobian (one more
     MUMPS factorization) per evaluation; then L-BFGS.
   - **Behaviour:** the regularization picks one X among those that inflate equally well, and keeps the
     tilting near the fold in check. α sets the trade-off, chosen by an L-curve.
   - **Cost:** each iteration costs about one solid-only forward solve, 1–2 min on 10 ranks. Expect
     30–100 iterations.
   - **Outcome:** an X with a small residual over the sac, and the remaining misfit concentrated near the
     parent artery, where it is inherent.
2. **Prestress instead of a reference shape** (Gee, Förster and Wall's MULF, 2010).
   - Keep X = x and find a stress S_0 for which the imaged geometry is in equilibrium under the mean
     load. Equilibrium on a fixed geometry only constrains the stress, so such a stress exists whatever
     the load. MULF finds one by an incremental update of the deformation gradient, with no fold to cross.
   - The main run then starts exactly at the imaged geometry, with the mean load in equilibrium.
   - It needs an initial stress in the St. Venant–Kirchhoff law of `aneurismFSI.solve`.
   - It deviates further from VaSP, which has no prestress.

The fold also says something about the FSI region. A sphere that cuts a short piece of the parent artery
free makes a wall that is far softer than the sac and dominates the inverse problem. Clamping the parent
artery, or shrinking the sphere to the sac, could move the fold above P. That would change the main runs'
FSI region, so it is for the user to decide.
