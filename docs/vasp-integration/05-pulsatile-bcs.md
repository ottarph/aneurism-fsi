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
