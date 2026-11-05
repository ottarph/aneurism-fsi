# Where VaSP's quantities may not measure what they say

For now the goal is to swap turtleFSI for our solver, and nothing else. So we follow VaSP's definitions,
also where we would define a quantity differently. This file lists those definitions: what VaSP
computes, why that may not be what the name or the label suggests, and what it means for our runs. It is
a list to come back to once the pipeline runs end to end. Nothing here is changed yet.

References are to VaSP v1.1 (`~/code/VaSP`, tag v1.1) and to turtleFSI as installed in the `vasp` conda
environment.

## Run log (`vasp_log.py`, sub-project 04)

The log prints what `calculate_and_print_flow_properties`, `compute_minimum_jacobian` and
`InterfacePressure` in `src/vasp/simulations/simulation_common.py`, and turtleFSI's `newtonsolver.py`,
print.

1. **CFL number.**
   - **VaSP:** |v| dt / h_min × (velocity degree). Here |v| is the mean, min or max of the cell averages
     of |v|, and h_min is the smallest cell diameter of the whole mesh.
   - **Why that may not be the intent:** this is not a cell CFL number. The fastest cell is divided by the
     smallest cell anywhere in the mesh, which is often in the solid or at a wall, not in the jet.
   - **Effect:** it overestimates the largest cell CFL number. In the first step of the trifurcation smoke
     run, VaSP's max CFL was 4.3 times the largest per-cell |v| dt / h. The factor 2 for P2 velocity is
     part of that.
   - **What a cell CFL number would be:** max over cells of |v| dt / h_cell.
2. **Reynolds number.**
   - **VaSP:** ρ |v| D / μ, with D = √(4A/π) from the inlet area A, and |v| the mean, min or max of the
     cell averages of |v| over the whole mesh.
   - **Why that may not be the intent:** the mean is a vessel Reynolds number, but over the volume, not
     over the inlet. The max uses the fastest cell with the inlet diameter, a length that has nothing to
     do with that cell. It is neither the inlet Reynolds number nor a cell Reynolds number.
   - **What one would use instead:** the inlet Reynolds number Q D / (A ν) from the flow rate, and
     separately the cell Reynolds number |v| h / ν for resolution.
3. **Velocity statistics include the solid.**
   - **VaSP:** the cell averages of |v| are over the whole mesh. In turtleFSI the solid cells carry the
     solid velocity. Our `v` lives on the parent mesh as well, so it is the same.
   - **Effect:**
     - The min is the solid next to the clamped ends, about 0 (1e-43 m/s in the smoke run).
     - The mean is diluted by the solid volume.
     - The mean is unweighted, so small cells count as much as large ones.
4. **Mean over ranks.**
   - **VaSP:** each rank takes the mean over the cells it owns, and rank 0 prints the plain mean of those
     per-rank means (`simulation_common.py`, `np.mean(V_mean)`). Every rank gets the same weight,
     whatever its number of cells.
   - **Why that is not the mean over the mesh:** with N_r cells and mean m_r on rank r, VaSP prints
     (1/R) Σ m_r, while the mean over all cells is Σ N_r m_r / Σ N_r. They differ by Σ (1/R − N_r/N) m_r.
     That is not rounding error: it is zero only if every rank owns the same number of cells, or every
     rank has the same mean.
   - **Effect:** the partitioner balances cell counts to within a few percent, but the per-rank means
     differ a lot: a rank in the clamped solid has m_r ≈ 0, a rank in the jet a large m_r. So the
     difference is small, probably well under a percent, but it changes with the number of ranks and the
     partition. The min and max are exact.
   - **What we print:** the mean over all cells. On one rank this is the same as VaSP's.
5. **Flow rate at the inlet.**
   - **VaSP:** |∫ v·n ds| over the inlet.
   - **Why that may not be the intent:** the absolute value hides the sign. Backflow at the inlet, which
     is possible with the pulsatile inflow of 05, shows up as forward flow.
6. **Minimum Jacobian.**
   - **VaSP:** the smallest cell average of det(I + ∇d) over the whole mesh, with d the displacement of
     both the fluid and the solid.
   - **Why that may not be the intent:**
     - Its docstring calls it a measure of mesh distortion. That holds in the fluid, where d is the mesh
       motion. In the solid, det F is the volume change of the material, which is physics, not mesh quality.
       The two are mixed in one minimum.
     - VaSP prints `Minimum Jacobian:`, but its own plotter looks for `Minimum jacobian:` (lower-case j).
       So `vasp-log-plotter` never plots the Jacobian of a turtleFSI run.
   - **What we print:** `Minimum jacobian` in lower case, so the plotter finds it.
7. **`ramp_factor = ... m^3/s`.**
   - **VaSP:** the dimensionless ramp, from 0 to 1, of the interface pressure (`InterfacePressure`),
     labelled in m³/s.
   - **Why that may not be the intent:** it is not a flow rate, and it is not the ramp of the inflow.
   - **What we print:** p_in / p_in_max, with VaSP's label. Our inflow has a separate ramp, `t_ramp_u`,
     which the log does not show.
8. **Newton lines.**
   - **turtleFSI:**
     - `r (atol)` is |F(x_k)|, the residual before the update.
     - `r (rel)` is the l2 norm of the Newton increment |x_{k+1} − x_k|. Despite its label, this is
       absolute, not relative.
     - The last iterate gets no line.
   - **Why that may not be the intent:**
     - The increment mixes units, m/s for v and Pa for p, so the pressure dominates it. In the smoke run
       the first increment is about 5e3, from a pressure of a few kPa.
     - In turtleFSI the increment also holds the displacement. Ours holds only (v, p).
   - **The tolerances printed are those of our SNES,** not turtleFSI's:
     - The `rtol` of our SNES is on |F| / |F_0|. turtleFSI's `rtol` is on the increment.
     - So the tolerance printed next to `r (rel)` is not the one that `r (rel)` is checked against. The
       plotter does not read the tolerances.

## Post-processing (sub-project 03)

Found in the post-processing of the 100k, 600k and 800k windows
([results-600k-800k.md](results-600k-800k.md) on `vasp/03-postprocessing-run`).

9. **Wall shear stress on the reference configuration.**
   - **VaSP:** `vasp-compute-hemo` takes the velocity gradient on the undeformed mesh.
   - **Why that may not be the intent:** the WSS acts on the deformed wall. So VaSP's WSS, TAWSS, OSI, RRT,
     ECAP and TWSSG are those of the undeformed geometry.
   - **Effect:**
     - The WSS on the FSI wall is 4.9–5.9% above the WSS on the current configuration, at every step and
       on every mesh. The wall moves by up to 0.45 mm.
     - Our `aneurysm_qoi.py` computes `wss_mean` on the current configuration. Computed both ways, our
       values match VaSP's to 3e-4 on the reference configuration.
   - **Why it matters:** VaSP's convention is the same for turtleFSI runs. So the 5% offset is between
     VaSP's numbers and ours, not between solvers, but it has to be kept in mind whenever the two are
     compared.
10. **TAWSS as a nodal mean.**
    - **VaSP:** TAWSS is the time mean of |WSS|, stored per node in DG1.
    - **Why that may not be the intent:** |·| does not commute with the interpolation. So the area mean
      of TAWSS is a few percent above the time mean of the per-step area mean of |WSS|.
11. **Cycle-averaged indices without a cycle.**
    - **VaSP:** OSI, RRT and ECAP compare the mean WSS vector with the mean WSS magnitude over the
      averaging window.
    - **Why that may not be the intent:** they are meant for one cardiac cycle. With our steady inflow
      they measure how much the flow fluctuations turn the WSS within the window. That is not comparable
      with the OSI of the literature until 05 brings pulsatile inflow.
12. **Sampling rate of the spectral tools.**
    - **VaSP:** fs = (number of samples) / (t1 − t0), and its tools use 98 of the 101 steps of a 0.1 s
      window.
    - **Effect:**
      - On a 0.1 s window the frequency axis is 2% low: a 112 Hz peak shows at 110 Hz.
      - Over t ≥ 0.2 (800 steps) the error is 0.25%.

## Pulsatile boundary data (`pulsatile_bcs.py`, sub-project 05)

From VaSP v1.1's `aneurysm.py`, `InterfacePressure` in `simulation_common.py`, VaMPy's `Womersley.py`, and
VaSP's `docs/aneurysm.md`. [figures/pulsatile_bcs.png](figures/pulsatile_bcs.png) shows one cycle of each.

13. **Womersley numbers from the dynamic viscosity.**
    - **VaSP:** passes `mu_f` = 3.5e-3 Pa s to `make_womersley_bcs` as its `nu`. Its own docs say that
      α_n = R √(nω/ν) uses the kinematic viscosity, which is 3.5e-6 m²/s.
    - **Effect:** the Womersley numbers are √1000 ≈ 32 times too small. On the 100k inlet (R = 1.79 mm),
      α_1 = 0.078 instead of 2.46. So every mode is quasi-steady, and the inlet profile is Poiseuille
      flow of Q(t).
      - At peak flow, the centreline velocity is 0.40 m/s, against 0.37 m/s for the blunter profile of
        the kinematic viscosity.
      - The flow rate is the same either way.
    - **What we do:** `womersley_nu` defaults to VaSP's 3.5e-3.
14. **Interface pressure from the modulus of the series.**
    - **VaSP:** P(t) = P_mean |Σ C_n e^{inωt}|. For a real waveform with coefficients (A_n, B_n), one
      would expect the real part, Σ (A_n cos nωt + B_n sin nωt).
    - **Effect:** with `FC_Pressure`, the modulus is up to 5.2 mmHg above the real part, at t ≈ 0.03 s in
      the cycle. Its time mean is 1.011 P_mean, not P_mean. Its range, 69.8–108.9 mmHg, is close to
      the "70–110 mmHg" of VaSP's docs. The real part gives 68.7–108.0 mmHg.
    - **What we do:** take the modulus, as VaSP does.
15. **Interface pressure as a dead load.**
    - **VaSP's docs** apply the pressure with the deformed normal, J F⁻ᵀ n (Nanson's formula).
    - **The v1.1 code** applies it with the reference normal, `inner(n('+'), psi('+'))`, so as a dead load.
    - **What we do:** follow the code. Our residual has `p_in * inner(n, dv)` with the reference normal, for
      the steady pressure and the pulsatile one alike.
16. **The flux of the inflow profile is not corrected.**
    - **VaSP:** sets the analytic profile of the circle of the inlet area at the inlet dofs. Then the
      solid's boundary condition sets the dofs on the edge of the inlet to 0. Nothing rescales the result
      to Q(t).
    - **Effect on the discrete inlet:** the flux of the profile is below Q(t):

      | Mesh | Flux / Q(t) | Largest r / R of an inlet dof |
      |---|---|---|
      | 100k | 0.9990–0.9993 | 0.995 |
      | trifurcation | 0.9958–0.9971 | 0.901 |

    - **Points outside the circle:** VaSP does not cut the profile off at r > R. On these two meshes no
      inlet dof has r > R, so that does not matter here.
    - **What we do:** the Womersley inflow follows VaSP. Our steady parabolic inflow does rescale its flux
      to U_in A, and it still does.
