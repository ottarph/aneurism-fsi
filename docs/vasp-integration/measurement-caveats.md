# Where VaSP's quantities may not measure what they say

For now the goal is to swap turtleFSI for our solver, and nothing else. So we follow VaSP's definitions,
also where we would define a quantity differently. This file lists those definitions: what VaSP
computes, why that may not be what the name or the label suggests, and what it means for our runs. It is
a list to come back to once the pipeline runs end to end. Nothing here is changed yet, except where an
item says that we deviate from VaSP.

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
   - **With the pulsatile load of 05** (mean 11.2 kPa) on the pre-deformed vasp08_800k, the offset is 8% at
     end-diastole and 11% at peak systole, over the second cycle of all three runs post-processed in
     [results-08-postprocessing.md](results-08-postprocessing.md). The reference configuration there is the
     pre-deformed mesh X_1, not the loaded wall.
10. **TAWSS as a nodal mean.**
    - **VaSP:** TAWSS is the time mean of |WSS|, stored per node in DG1.
    - **Why that may not be the intent:** |·| does not commute with the interpolation. So the area mean
      of TAWSS is a few percent above the time mean of the per-step area mean of |WSS|.
11. **Sampling rate of the spectral tools.**
    - **VaSP:** fs = (number of samples) / (t1 − t0), and its tools use 98 of the 101 steps of a 0.1 s
      window.
    - **Effect:**
      - On a 0.1 s window the frequency axis is 2% low: a 112 Hz peak shows at 110 Hz.
      - Over t ≥ 0.2 (800 steps) the error is 0.25%.
      - Over a cardiac cycle (952 steps, of which the tools use 949) it is 0.18%
        ([results-08-postprocessing.md](results-08-postprocessing.md)).
    - **The PSD files are natural logs.** `create_spectrum.py` writes `np.log` of the power, not log10.

## Pulsatile boundary data (`pulsatile_bcs.py`, sub-project 05)

From VaSP v1.1's `aneurysm.py`, `InterfacePressure` in `simulation_common.py`, VaMPy's `Womersley.py`, and
VaSP's `docs/aneurysm.md`. [figures/pulsatile_bcs.png](figures/pulsatile_bcs.png) shows one cycle of each.

12. **Womersley numbers from the dynamic viscosity.**
    - **VaSP:** passes `mu_f` = 3.5e-3 Pa s to `make_womersley_bcs` as its `nu`. Its own docs say that
      α_n = R √(nω/ν) uses the kinematic viscosity, which is 3.5e-6 m²/s.
    - **Effect:** the Womersley numbers are √1000 ≈ 32 times too small. On the 100k inlet (R = 1.79 mm),
      α_1 = 0.078 instead of 2.46. So every mode is quasi-steady, and the inlet profile is Poiseuille
      flow of Q(t).
      - At peak flow, the centreline velocity is 0.40 m/s, against 0.37 m/s for the blunter profile of
        the kinematic viscosity.
      - The flow rate is the same either way.
    - **What we do:** `womersley_nu` defaults to VaSP's 3.5e-3.
13. **Interface pressure from the modulus of the series.**
    - **VaSP:** P(t) = P_mean |Σ C_n e^{inωt}|. For a real waveform with coefficients (A_n, B_n), one
      would expect the real part, Σ (A_n cos nωt + B_n sin nωt).
    - **Effect:** with `FC_Pressure`, the modulus is up to 5.2 mmHg above the real part, at t ≈ 0.03 s in
      the cycle. Its time mean is 1.011 P_mean, not P_mean. Its range, 69.8–108.9 mmHg, is close to
      the "70–110 mmHg" of VaSP's docs. The real part gives 68.7–108.0 mmHg.
    - **What we do:** take the modulus, as VaSP does.
14. **Interface pressure as a dead load.**
    - **VaSP's docs** apply the pressure with the deformed normal, J F⁻ᵀ n (Nanson's formula).
    - **The v1.1 code** applies it with the reference normal, `inner(n('+'), psi('+'))`, so as a dead load.
    - **What we do:** follow the code. Our residual has `p_in * inner(n, dv)` with the reference normal, for
      the steady pressure and the pulsatile one alike.
15. **The flux of the inflow profile is not corrected.**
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

## Pre-deformation (`simulations/predeform.py`, `vasp-predeform-mesh`, sub-project 06)

VaSP approximates the zero-pressure geometry in two steps, as described in its `docs/prestress.md`.
First, `predeform.py` inflates the imaged mesh to a steady state under a mean load: a pseudo-transient
FSI run with θ = 1, dt = 0.01, T = 1, a steady parabolic inflow ramped over [0, 0.2] s and a steady
interface pressure `P_final` ramped over [0.2, 0.9] s. Then `vasp-predeform-mesh` subtracts the last
displacement from the mesh coordinates.

16. **The inflation uses a different solid from the main run.**
    - **VaSP:** `predeform.py` uses a Mooney–Rivlin solid (C01 = 0.02 MPa, C10 = 0, C11 = 1.8 MPa) and a
      Robin condition on the outer wall (k_s = 1e5, c_s = 10). `aneurysm.py` uses turtleFSI's default
      St. Venant–Kirchhoff solid (E = 1 MPa, ν = 0.45) and no Robin condition.
    - **Why that may not be the intent:** the pre-deformation only undoes the inflation if the main run
      inflates the predeformed mesh the same way. With another material and another wall condition, the
      main run's mean state is not the imaged geometry, even apart from item 19.
    - **What we do:** we deviate from VaSP here. Our inflation uses the main run's St. Venant–Kirchhoff
      solid, E = 1 MPa, ν = 0.45, and its wall conditions: clamped outside the FSI sphere, no Robin
      condition.
17. **The loads of the inflation are not those of the main run.**
    - **VaSP:** `predeform.py` defaults to `P_final` = 10000 Pa, documented as "your cycle-averaged gage
      pressure", and to a centreline velocity `v_max_final` = 0.75 m/s, with ρ_f = 1025 kg/m³ and the
      FSI sphere of its cylinder example. `aneurysm.py` has ρ_f = 1000 kg/m³ and its own sphere.
    - **Why that may not be the intent:** these are the defaults of the cylinder example, to be set per
      case. For the aneurysm case:
      - the time mean of the main run's interface pressure is 1.0109 × 11200 ≈ 11320 Pa, because of the
        modulus in item 13, not `P_mean` and not 10000 Pa;
      - the cycle-averaged centreline velocity of a parabolic profile with flux `Q_mean` is
        2 Q_mean / A, 0.25 m/s on the 100k inlet.
    - **What we do:** take every load and parameter of the inflation from the main run: `P_final` is the
      time mean of the `BCS=vasp` pressure, the inflow is parabolic with the flux `Q_mean`, and the fluid,
      the solid and the FSI sphere are those of `BCS=vasp`.
18. **Nothing checks that the inflation is steady.**
    - **VaSP:** takes the displacement at T = 1, after a hold of 0.1 s at full load.
    - **Why that may not be the intent:** the pseudo-transient run is meant to end at the steady state,
      but T = 1 is fixed and nothing tests that the displacement has stopped changing. A steady inflow
      need not give a steady flow in the aneurysm. The wall is loaded mostly by the 11 kPa pressure, not
      by the fluid traction of a few hundred Pa, so the displacement should still settle.
    - **What we do:** the same run, and we log the change of the displacement over the last steps.
19. **The pre-deformation is a first-order inverse.**
    - **VaSP:** subtracts the forward displacement once, from the imaged coordinates.
    - **Why that may not be the intent:** inflating the predeformed mesh does not give back the imaged
      geometry exactly: the deformation is not linear, and the load acts on another configuration.
      Iterating the correction (a fixed-point iteration) would get closer to the zero-pressure geometry.
      VaSP does one step and does not report the error.
    - **What we do:** one step, as VaSP, and 06 measures the error by inflating the predeformed mesh again
      and comparing with the imaged mesh. On 100k the error is not small. Over the FSI wall, the inflated
      predeformed mesh is up to 0.25 mm from the imaged one, 34% of the 0.72 mm of the first inflation, and
      75 µm (10%) in the mean. The predeformed sac inflates only about half as far in its middle and
      further elsewhere (see 06-predeformation.md, Outcome).
      07 iterates the correction; see item 22.
20. **The ramps of the inflation are 1 at their start time.**
    - **VaSP:** `VelInPara.update` and `InnerP.update` in `predeform.py` take the ramp factor 0 for
      t < t_start, the cosine for t_start < t < t_end, and 1 otherwise. So at t = t_start exactly, the
      factor is 1, not 0: the full load for one step.
    - **Effect:** none in VaSP's runs. turtleFSI adds dt to t in every step, so with dt = 0.01 its t is
      0.20000000000000004 at the start of the pressure ramp, not 0.2, and the inflow ramp starts at 0,
      before the first step.
    - **What we do:** `pulsatile_bcs.cosine_ramp` is 0 at t_start. Our t is t0 + n dt, which is exactly 0.2
      in step 20, so VaSP's rule would give us the full pressure there.
21. **The FSI region of the predeformed mesh is not that of the inflation.**
    - **VaSP:** `aneurysm.py` and `predeform.py` split the wall at the FSI sphere by the midpoints of the
      facets of the mesh they read, so the main run splits the predeformed mesh, whose wall has moved
      inwards. A facet near the sphere can change sides.
    - **Effect:** the main run clamps or frees a slightly different wall from the one that was inflated.
      On 100k, one interface facet of 1490, 0.3 µm inside the sphere, moved 3.8 µm out of it and became
      no-slip, while the outer facets next to it stayed free.
    - **What we do:** the same: make_tagged_mesh.py splits the predeformed mesh by its own midpoints. The
      inflation of the predeformed mesh in 06 (item 19) runs on that split, as the main run does.
      Iterating the pre-deformation (item 22) makes the same facet flip sides with period 2: when it is
      no-slip, its vertices are clamped in that inflation, so the next update puts them back inside.
22. **Iterating the pre-deformation helps once, then stalls (sub-project 07).**
    - **VaSP:** one step, X_1 = x − u(x) (item 19).
    - **Why that may not be the intent:** the zero-pressure geometry is the fixed point X + u(X) = x. The
      backward-displacement iteration X_{k+1} = x − u(X_k), whose first step is VaSP's, should approach it.
    - **Effect, on 100k:** the second step, X_2, lowers the error of X_1 over the FSI wall from 0.342 to 0.283
      max |u_0| at the worst point, and from 0.105 to 0.075 in the mean, with better fluid cells. After that
      the iteration stalls: 0.277 and 0.069 for X_3, then 0.315 and 0.066 for X_4. Near the dome the
      inflated position hardly depends on the reference, so X_k drifts inward by about 0.2 mm per step there
      and the fluid cells degrade. Under-relaxation (ω = 0.5) slows the drift but gains nothing.
    - **What we do:** recommend X_2, two steps, for the main run (07-iterative-predeformation.md). That is a
      deviation from VaSP's single step: the main run then starts from a different geometry than VaSP's
      pipeline gives it, closer to the zero-pressure geometry but still not at it.

## Flow scale (`aneurysm.py`, `vasp-generate-mesh`, sub-project 08)

23. **The mean flow rate is a fixed number, not the one the mesh generator computes.**
    - **VaSP:** `aneurysm.py` scales the waveform by `Q_mean = 1.25e-6` m³/s for any mesh
      (`offset_stenosis.py` uses 2.5e-6). Neither the code nor the docs give a source for the value. The
      docs say the waveform comes from the internal carotid arteries of older adults (Hoi et al. 2010),
      although its file is named `FC_MCA_10`.
    - **The mesh generator** writes its own value to `<mesh>_info.json`: `mean_flow_rate` = flow-rate
      factor × inlet area, with VaSP's default factor of 0.31 m/s (VaMPy's default is 0.27). The reader in
      `simulation_common.load_mesh_info` exists, but no simulation problem in v1.1 calls it, so the value
      is never used. The docs give no source for the factor either.
    - **Effect on our ICA inlet** (A ≈ 1.03e-5 m², diameter 3.6 mm):
      - `Q_mean` = 1.25e-6 m³/s is a mean velocity of 0.12 m/s, and a mean Reynolds number of about 125.
      - The generator's 0.31 m/s × A ≈ 3.2e-6 m³/s is 2.6 times that, a mean Reynolds number of about 320.
        On the meshes of sub-project 08, whose inlet is cut further upstream (11.53 mm²), it is
        3.58e-6 m³/s, 2.86 times (item 26).
      - 1.25e-6 m³/s looks like a value meant for a smaller vessel, such as the MCA that VaSP's example
        and coefficient file are named after.
    - **What we do:** `BCS=vasp` keeps 1.25e-6 m³/s, as VaSP's code does. Sub-project 08 adds runs at the
      generator's value, as the scale VaSP's pipeline itself computes for this geometry.

## Mesh generation and the full pipeline (`vasp-generate-mesh`, `vasp-generate-solid-probe`, sub-project 08)

24. **"No smoothing" still smooths the whole surface.**
    - **VaSP:** with flow extensions (the default), `run_pre_processing` passes the extended surface through
      `vmtk_smooth_surface(surface_extended, "laplace", iterations=200)` (morphman's default relaxation of
      0.01). It does so for every `--smoothing-method`, `no_smooth` included. The smoothing acts on the whole
      surface, not only on the extensions.
    - **Why that may not be the intent:** `no_smooth` is documented as leaving the surface as it is, and
      the extensions are the only new geometry. Laplacian smoothing shrinks a curved surface.
    - **Effect on our surface** (`mesh_check.py`, FSI wall inside the sphere): the lumen of all three 08
      meshes lies 37–38 µm inside the segmented surface in the mean (median 41 µm, 5th percentile 79 µm
      inside), up to 0.10 mm away. It is the same at every resolution, so it comes from the smoothing, not
      from the remeshing. The colleague's meshes (`final_mesh_*`) lie 5–9 µm from the same surface in the
      mean. The sac is about 3% smaller in area inside the sphere (220–222 mm² against 227–228 mm²).
    - **What we do:** keep VaSP's meshes as they are.
25. **The solid probes are drawn from a box, not from the FSI region.**
    - **VaSP:** `vasp-generate-solid-probe --fsi-region x_min x_max y_min y_max z_min z_max` takes 50 solid
      vertices at random from the box, with no seed. `aneurysm.py`'s FSI region is a sphere, so we pass its
      bounding box.
    - **Why that may not be the intent:** the probes are meant to watch the moving wall. The corners of the
      box hold clamped wall outside the sphere, and the draw changes from one call to the next.
    - **Effect:** 20, 29 and 14 of the 50 probes of the 200k, 400k and 800k meshes lie outside the sphere,
      where the wall is clamped and the displacement is 0. The probes differ between the meshes.
    - **What we do:** the same call, with numpy's seed 0 so that it can be repeated
      (`jobs/vasp_generate_meshes.sh`).
26. **The mean flow rate uses the area of the surface, not of the mesh.**
    - **VaSP:** `mean_flow_rate` = 0.31 m/s × `inlet_area` (item 23), where `inlet_area` is measured on the
      cap of the surface before meshing, in its units (mm², so `mean_flow_rate` is in units of 1e-6 m³/s).
      `--scale-factor-h5` scales only the mesh, not `_info.json` or the fluid probes. After meshing,
      `check_flatten_boundary` moves the nodes of each opening into a plane.
    - **Effect:** the discrete inlet is 1.7%, 0.7% and 0.1% smaller than `inlet_area` on the 200k, 400k
      and 800k meshes (11.34, 11.45 and 11.52 mm² against 11.53 mm²). The order of the outlet ids also
      changes between the meshes (VMTK's order), so `OUTLET_1` is the MCA on 200k and the ACA on 400k and
      800k. No QoI depends on it.
    - **What we do:** the generator's scale `qg` is VaSP's own number, 0.31 × 11.533e-6 = 3.5753e-6 m³/s,
      for all three meshes.
27. **The inflation's dt = 0.01 is too large at the generator's flow (we deviate).**
    - **VaSP:** `predeform.py` runs its pseudo-transient inflation with dt = 0.01 to T = 1, for any flow.
    - **Why that may not be the intent:** the time step only has to carry the run to the steady state, but
      the flow during the inflation is resolved in time with θ = 1, and its CFL number scales with the flow.
    - **Effect:** at the generator's scale (3.58e-6 m³/s, item 23) on `vasp08_200k`, max CFL reached about
      124 and max Re about 1200 by t = 0.24 s. Our solver (`mumps_on_solid`) failed there: with the
      Jacobian reused (t = 0.15) and with it reassembled in every Newton iteration (t = 0.24), FGMRES hit
      its 200 iterations. At VaSP's scale (1.25e-6 m³/s), dt = 0.01 works on all three meshes. turtleFSI's
      direct solver might not fail, but the step would be just as coarse.
    - **What we do:** the generator-scale inflations run at dt = 0.0025 (400 steps, CFL about 31), with
      the Jacobian reassembled in every Newton iteration. The ramps are in seconds, so they stay at
      [0, 0.2] and [0.2, 0.9] s. The steady-state line of the log covers its last 10 steps, which is now
      0.025 s; the change over the last 0.1 s comes from the export, which keeps the saves every 0.1 s.
      The inflations at VaSP's scale keep dt = 0.01.
    - **The main runs at the generator's scale** (dt = 1e-3) also needed a stronger fluid preconditioner:
      `mumps_on_solid` with ILU(1) instead of ILU(0) in the block Jacobi of the fluid velocity block
      (`fieldsplit_v_0_fieldsplit_f_sub_pc_factor_levels` = 1). With ILU(0), the 800k run failed at
      t = 0.204, near peak inflow, with FGMRES at its 200 iterations. This changes only the linear solver,
      not the discrete problem. The 400k run still failed with ILU(1), at t = 1.036 in early systole of the
      second cycle, and again with ASM(2) + ILU(1), at t = 1.040. At θ = 0.51 (item 28), with the mode
      damped, 400k failed at t = 1.038 and 200k at t = 1.183 (it had passed at θ = 0.501). In each case
      FGMRES hit 200 in one solve, on a Jacobian freshly reassembled for that Newton iteration. So these
      second-cycle failures are not the mode alone: 200k is a preconditioner failure, and 400k fails at a
      folded mesh-motion cell. See jobs/vasp08_submit.sh, and the Outcome and Addendum of 08.
28. **At the generator's flow, a numerical mode of about 125 Hz grows at dt = 1e-3.**
    - **VaSP:** the main runs of 08 use dt = 1e-3 at both flow scales, with θ = 0.501, as the 200k runs of
      07 did at VaSP's scale.
    - **Why that may not be enough:** at 2.86 times the flow (item 23), a mode of about 125–135 Hz shows in
      the force on the sac and the dome displacement. At dt = 1e-3 it has 8 steps per period, and it grows:
      the runs are unstable in this sense, not only under-resolved.
    - **Effect** (F_x rms after removing a 25 ms moving mean, in 0.1 s windows; Outcome of 08):
      - **At dt = 1e-3:** about 2 mN through the first cycle on 200k, 400k and 800k. From t ≈ 1.0 it grows
        about tenfold, to 16 mN on 200k and 23 mN on 800k.
      - **At dt = 1e-4 (200k):** it stays at 1.3 mN or less and decays.
      - **Second cycle of 200k, from dt = 1e-3 to dt = 1e-4:**
        - the time mean of |F| drops 27%, and wss_max differs by up to 32% at single times;
        - the cycle means of dV, p_mean and wss_mean change by 0.2–2.6%.
      - **On 800k** the mode also biases the cycle mean of wss_mean, by +7.6% against θ = 0.51 (below),
        since the wall shear stress is a magnitude and the oscillation adds to it.
      - **400k at dt = 1e-3** failed at t = 1.036 with block Jacobi + ILU(1) on the fluid velocity block,
        and at t = 1.040 with ASM(2) + ILU(1). We first put this down to the mode, but with the mode damped
        (θ = 0.51) it failed again at t = 1.038 (item 27).
      - **At VaSP's scale** there is no such mode at dt = 1e-3.
    - **Damping test** (200k qg, t = 0 to 1.4, means over [0.951, 1.4] against dt = 1e-4; Outcome of 08):
      - **θ = 0.51 at dt = 1e-3** (`THETA_SHIFT=0.01`): F_x rms at most 1.2 mN, as at dt = 1e-4. p_mean
        −1.2%, wss_mean +0.3%, wss_max −1.5%, |F| −0.7%.
      - **θ = 0.55 at dt = 1e-3:** at most 0.5 mN; p_mean −1.1%, wss_mean +0.8%, wss_max −2.5%.
      - **θ = 0.501 at dt = 2.5e-4:** at most 1.2 mN and within 0.7%, but 1.6 times the wall time of θ = 0.51.
      - dV within 0.1% (unshifted) in all three.
    - **What we do:**
      - The user chose θ = 0.51 at dt = 1e-3 for the qg main runs, and all three meshes were rerun so
        (`<name>_qg_th051_dt1e-3`). θ = 0.51 departs from VaSP's 0.501. It adds a first-order error of size
        (θ − 0.5)·dt, which the test puts at 1–1.5% on the cycle means.
      - **800k at θ = 0.51** (1489894) completed. In the first cycle it agrees with θ = 0.501 within 1.1%
        on every cycle mean. In the second cycle the mode is gone (F_x rms at most 1.8 mN), and against
        θ = 0.501: wss_mean −7.1%, |F| −35%, dV +1.7% (of the shifted volume), p_mean +0.2%.
      - **200k and 400k at θ = 0.51 failed** at t = 1.183 and 1.038, on the linear solver (item 27).
        The 200k damping test, the same discrete problem on another node, had passed t = 1.183.
      - The θ = 0.501 qg runs at dt = 1e-3 stay in the Outcome: their cycle means of dV and p_mean hold, and
        wss_mean holds on 200k but not on 800k. Their instantaneous F, u_n and wss_max are not converged
        in time.
29. **The solid probes of the imaged mesh fall outside the solid of X_1.**
    - **VaSP:** `vasp-generate-solid-probe` draws its probe points from vertices of the mesh it is given,
      which is the imaged mesh, before the pre-deformation. `predeform_mesh.py` writes only
      `<name>_predeformed.h5`. A main run on it reads `<name>_predeformed_solid_probe.json`
      (`simulation_common.load_solid_probe_points`), which nothing writes. So the user either copies the
      imaged mesh's file, which gives what we see here, or calls `vasp-generate-solid-probe` again on the
      predeformed mesh, which draws new random vertices. Our runs on X_1 do the first: the it1 directory
      links the imaged mesh's `_solid_probe.json`.
    - **Why that may not be the intent:** X_1 moves the wall inward by up to about 0.7 mm, more than the
      0.25 mm wall thickness, so a point on the imaged wall can end up in the fluid of X_1 or outside the
      mesh.
    - **Effect:** in every step of every run on X_1, some solid probes report `Displacement: (nan, nan, nan)`:

      | Run | NaN probes, of 50 |
      |---|---|
      | 200k qv, 200k qg (both dt) | 14 |
      | 400k qv, 400k qg | 10 |
      | 800k qv | 18 |
      | 800k qg | 20 |
      | old 200k X_1 (1484096) | 22 |
      | old 200k imaged (1482638) | 0 |

      - A point-location test on the qv X_1 meshes puts 20, 14 and 25 of the 50 probes (200k, 400k, 800k)
        outside the solid. All the NaN probes are among them; the others lie in the fluid or at a boundary.
        On the imaged meshes all 50 lie in the solid.
      - With the probes on the clamped wall (item 25), only about 12–19 of the 50 give a useful solid
        displacement on the qv X_1 meshes.
      - No QoI uses the probes.
    - **The fix:** take the same solid vertices at their X_1 positions, so that the probes move with the
      mesh.
