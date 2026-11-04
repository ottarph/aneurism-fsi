# 04 – VaSP-compatible run log

Read [README.md](README.md) first for the overall plan and shared context. This sub-project edits
`aneurismFSI.py`, so do it after 01 has been merged.

## Goal

`vasp-log-plotter` should work on the job logs of `aneurismFSI.py` runs. It plots:

- Newton convergence;
- CFL, velocity and Reynolds number statistics;
- the inlet flow rate;
- the time per step;
- probe values and the interface pressure.

## What the plotter parses

These patterns are from `src/vasp/postprocessing/log_plotter.py` in VaSP v1.1, around lines 71–82. Check
them against the source.

```
Solved for timestep (.*), t = (.*) in (.*) s
Newton iteration (.*): r \(atol\) = (.*) \(tol = .*\), r \(rel\) = (.*) \(tol = .*\)
\s*Flow Rate at Inlet: (.*)
\s*Velocity \(mean, min, max\): (.*), (.*), (.*)
\s*CFL \(mean, min, max\): (.*), (.*), (.*)
\s*Reynolds Numbers \(mean, min, max\): (.*), (.*), (.*)
Probe Point (.*): Velocity: \((.*), (.*), (.*)\) \| Pressure: (.*)
Probe Point (.*): Displacement: \((.*), (.*), (.*)\)
Instantaneous normal stress prescribed at the FSI interface (.*) Pa
ramp_factor = (.*) m\^3/s
Minimum jacobian: (.*)
```

The plotter also reads a parameter dictionary from the log (see its second parsing function, around
line 222). Find out what it needs, for example `dt` and the cycle length, and print a compatible dict at
start-up.

## Tasks

1. **Newton lines.** Print one Newton line per iterate, with the absolute and relative residual and the
   tolerances, from a SNES monitor in `aneurismFSI.py` (rank 0 only, `PETSc.Sys.Print`). We already record
   iterates with `xfsi_solver.tools.newton_log.NewtonLog`, so reuse that hook rather than adding a second
   residual computation.
2. **Step line.** Print the "Solved for timestep" line after each step, with wall time.
3. **Flow statistics.** Compute these cheaply each step, or every k steps (make k a parameter):
   - the flow rate at the inlet, which we already integrate over `ds(FacetTag.INLET)`;
   - the velocity magnitude statistics;
   - the CFL number, \(|v| \Delta t / h\) per fluid cell;
   - the cell Reynolds number, \(|v| h / \nu\).

   See `calculate_and_print_flow_properties` in VaSP's `simulation_common.py` for the definitions. Read it,
   but do not copy it (GPL). Measure the cost on 100k and keep it to a few percent of a step.
4. **Probes.** Probe points come from `<mesh>_probe_point.json` when it exists; check its units, see 01.
   Evaluate v and p there with dolfinx point evaluation, in parallel-safe form, every step or every k
   steps. Solid probes go in `<mesh>_solid_probe.json`, for displacement.
5. **Interface pressure.** Print the load on the interface each step. For now it is the ramped
   `p_in_max`; the format must also suit 05's pulsatile pressure.
6. **Logging switch.** Put this behind a `vasp_log` (or similar) argument of `solve()` and in
   `jobs/aneurismFSI.sh`, on by default if the cost is small.

## Done when

- `vasp-log-plotter <log> --plot-all`, or the equivalent flags, runs on the log of a T = 3 dt 100k smoke
  run (ask before running it) and produces every plot it can for our run.
- The overhead per step is measured on 100k and reported.
- The existing outputs are unchanged: the QoI file, the Newton log and the checkpoints.
