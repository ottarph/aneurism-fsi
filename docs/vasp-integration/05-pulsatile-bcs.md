# 05 – Pulsatile boundary conditions as in VaSP

Read [README.md](README.md) first for the overall plan and shared context. This sub-project edits
`aneurismFSI.py`, so do it after 01 and 04 have been merged.

## Goal

Add an option to run the VaSP aneurysm case's pulsatile boundary data with our solver, so that results can
be compared with turtleFSI and VaSP on the same mesh. The default stays the current steady set-up, so
existing runs and benchmarks are unchanged.

## The VaSP aneurysm case (`src/vasp/simulations/aneurysm.py`, v1.1)

| | VaSP aneurysm template | ours now |
|---|---|---|
| Inflow | Womersley profile at the inlet. Flow waveform from the Fourier coefficients in `FC_MCA_10`, scaled by `Q_mean = 1.25e-6` m³/s, period `T_Cycle = 0.951` s | Parabolic, mean velocity `U_in = 0.611` m/s, ramped linearly over `t_ramp_u` |
| Interface pressure | `InterfacePressure`, a Fourier series from `FC_Pressure` around `P_mean = 11200` Pa, ramped over [0, 0.2] s, applied on the solid side of the FSI interface | Constant `p_in_max = 5333` Pa, ramped over `t_ramp_p` |
| Fluid density | 1000 kg/m³ | 1025 kg/m³ |
| Time stepping | θ = 0.501 | `theta_value(...)` with the shift options |
| Solid | St. Venant–Kirchhoff, E = 1 MPa, ν = 0.45, ρ = 1000 kg/m³ | same |

VaSP builds the Womersley profile with `vampy.simulation.Womersley.make_womersley_bcs`. It takes the inlet
centre, radius and normal from `compute_boundary_geometry_acrn`. Both are legacy dolfin code.

## Tasks

1. **Womersley profile with numpy and scipy.**
   - Write a new module, for example `womersley.py`, that evaluates the analytic Womersley profile for a
     circular inlet, given:
     - Fourier coefficients of the flow rate;
     - period, viscosity and density;
     - inlet centre, radius and normal.
   - Use `scipy.special.jv` with complex arguments.
   - It must be a callable that `Function.interpolate` can use, with a cheap time update. Precompute the
     radial Bessel parts at the dof points, and each step only combine the Fourier modes.
   - We already compute the inlet centroid, the equivalent radius and the averaged normal (see "Parabolic
     inflow" in `solve()`). Reuse that code.
   - Write it from the formula, not by copying VaMPy or VaSP (GPL).
2. **Fourier-series interface pressure** with VaSP's ramp, as a time-dependent `Constant` updated each
   step.
3. **Coefficient files.** Read `FC_MCA_10` and `FC_Pressure` from a path argument, for example a VaSP
   checkout. Do not vendor them; see the licence note in the README. Find out VaSP's sign and scaling
   conventions for the coefficient pairs (`Cn = (An - Bn*1j) * Q_mean` for the flow) and document them.
4. **Options in `solve()` and `jobs/aneurismFSI.sh`.**
   - Add something like `inflow="parabolic" | "womersley"` and `interface_pressure="constant" | "fourier"`,
     with the extra parameters.
   - For the 04 log, print the interface pressure each step and a `ramp_factor = ... m^3/s` line if it
     applies.
5. **Verification without a full FSI run.**
   - Unit tests:
     - the Womersley profile's flux at each time equals the prescribed flow rate, to quadrature accuracy;
     - for a single steady mode it reduces to Poiseuille flow;
     - the pressure series reproduces `P_mean` as its time average over one cycle.
   - Plot one cycle of the inflow and the pressure and compare with VaSP's documented waveforms.
6. **Comparison run.** Optional, and only with the user's go-ahead.
   - Give an `sbatch` line for a 100k or 200k run over two cycles with these BCs, using `MUMPS_ON_SOLID` on
     the larger mesh. A cycle is about 9,510 steps at dt = 1e-4; see the timings in the job logs.
   - Do not submit it without asking.

## Done when

- `solve()` runs the steady set-up unchanged by default, and the pulsatile set-up with the new options.
- There are pytest tests for the Womersley flux and Poiseuille limit, and for the pressure mean.
- A T = 3 dt 100k smoke run with the pulsatile options works. Ask before running it.
- The docstring of `solve()` and the header of `jobs/aneurismFSI.sh` describe the new options.

## Outcome

- **`pulsatile_bcs.py`** is written from the formulas, with numpy and scipy, and copies no VaMPy or VaSP
  code. It has:
  - `read_fourier_coefficients`, which reads VaSP's `FC_*` files, with C_n = A_n − i B_n;
  - `fourier_series`;
  - `cosine_ramp`, VaSP's ramp;
  - `FourierPressure`;
  - `WomersleyProfile`. Its `modes(x)` evaluates the Bessel parts at the inlet dofs once, and
    `velocity(modes, t)` combines the modes each step with one small matrix product. The instance also
    works with `Function.interpolate`, after `set_time`.
- **Conventions,** checked against VaSP v1.1 and VaMPy, and written up in the module's docstring:
  - Q(t) = Q_mean Re Σ C_n e^{inωt}.
  - P(t) = P_mean |Σ C_n e^{inωt}|. VaSP takes the modulus, not the real part.
  - The cosine ramps are 1/2 − cos(πt/t_ramp)/2, over 0.25 s for the inflow and 0.2 s for the pressure.
  - The inlet centre, radius and normal are those of `compute_boundary_geometry_acrn`: the centroid,
    √(A/π) and the averaged normal. Those are the ones `solve()` already computed.
- **`solve()`** has new arguments:
  - `inflow="parabolic" | "womersley"`;
  - `interface_pressure="constant" | "fourier"`;
  - `flow_coefficients_path` and `pressure_coefficients_path`;
  - `Q_mean`, `P_mean`, `T_cycle` and `womersley_nu`.

  The pulsatile options reuse `t_ramp_u` and `t_ramp_p` as the lengths of the cosine ramps. The defaults
  are the steady set-up, and that code path is unchanged.
- **The VaSP log:** `cardiac_cycle` is `T_cycle`, `ramp_factor` is the cosine ramp of the pressure, and the
  parameter dict holds the pulsatile parameters.
- **`jobs/aneurismFSI.sh`:**
  - `BCS=vasp` sets the Womersley inflow and the Fourier pressure, the ramps of 0.25 s and 0.2 s,
    VaSP's fluid, rho_f = 1000 kg/m³ and ν = 3.5e-6 m²/s, and VaSP's θ = 0.501
    (`absolute_theta_shift=0.001`).
  - VaSP fixes θ = 0.501 at any dt, in `aneurysm.py` and as turtleFSI's default. turtleFSI's help text
    recommends 0.5 + dt, which 0.501 equals only at VaSP's template dt of 1e-3. Our default,
    0.5 + dt, gives 0.5001 at dt = 1e-4, so the steady set-up keeps that.
  - It reads the coefficient files from `VASP_FC_DIR`, by default `~/code/VaSP/src/vasp/simulations`.
    They are not vendored. eX3 has no GitHub access, so copy the two files there.
- **Deliberately not changed:**
  - The mesh motion stays ours.
- **VaSP's definitions, followed although they look wrong,** are in
  [measurement-caveats.md](measurement-caveats.md), items 12–15:
  - the Womersley numbers from μ instead of ν;
  - the modulus of the pressure series;
  - the dead-load pressure, where VaSP's docs describe a follower load;
  - the flux of the inflow, which is not corrected.
- **Scale of the flow.** `Q_mean = 1.25e-6 m³/s` is VaSP's value for its MCA aneurysm case. On our ICA
  inlet (A = 1.006e-5 m²) that is a mean velocity of 0.124 m/s. Our steady runs use 0.611 m/s, so a
  `BCS=vasp` run has about a fifth of their flow. `Q_MEAN` sets it.
- **Checks:**
  - `test_pulsatile_bcs.py` has 10 tests:
    - the flux of the profile equals Q(t) to 1e-10 on a tilted disc, for synthetic coefficients and for
      `FC_MCA_10`, with both viscosities;
    - a single steady mode is Poiseuille flow;
    - with tiny Womersley numbers the profile is Poiseuille flow of Q(t);
    - the real part of the series has the mean A_0;
    - the pressure is P_mean times the modulus, with the mean 1.0109 P_mean for `FC_Pressure`.
  - [figures/pulsatile_bcs.png](figures/pulsatile_bcs.png) (`figures/plot_pulsatile_bcs.py`) shows one cycle.
    The pressure spans 69.8–108.9 mmHg, which matches the "70–110 mmHg" of VaSP's docs. Q(t) spans
    0.72–2.03 mL/s.
  - **Trifurcation, T = 3 dt on 4 ranks:**
    - with VaSP's ramps, and without them so that the boundary data are at full amplitude;
    - the logged interface pressure matches the formula to rounding;
    - the inlet flux is 0.9966 Q(t) (item 15);
    - Newton converges in 1 iteration per step with the ramp and 4 without it.
  - **100k, T = 3 dt on 4 ranks, the same two runs:**
    - Both finish, and their QoIs are finite.
    - The inlet flux is 0.9992 Q(t).
    - The interface pressure matches the formula.
    - With the ramp, each step takes 1 Newton iteration and 2.4 s.
    - Without the ramp, the full load from rest takes 4 Newton iterations and 33 s per step. The minimum
      Jacobian falls to 0.987 by the third step.
    - p_mean responds to the interface pressure with the opposite sign, about −P, as in the steady runs
      (−30 Pa for P = 32 Pa).
    - `vasp-log-plotter` makes its 10 plots that need no probes.
