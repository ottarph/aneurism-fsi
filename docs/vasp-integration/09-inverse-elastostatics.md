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

To be written when the work is done.
