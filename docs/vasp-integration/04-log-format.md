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

## Outcome

Checked against VaSP v1.1, `src/vasp/postprocessing/log_plotter.py`.

- **What the plotter needs.**
  - It matches each pattern from the start of a line, so the lines are printed at column 0. The flow
    lines may be indented.
  - It plots every per-step series against the times of the `Solved for timestep` lines. So all per-step
    lines are printed together, every `vasp_log_every` steps.
  - It reads `T`, `cardiac_cycle` and `dt` from the first line of the log that starts with `{`. It only
    finds the end of the dict on a later line, so a dict on one line is never read. `format_parameters`
    puts one entry per line. For our steady set-up `cardiac_cycle = T`, so the whole run is one cycle;
    05 will set the real cycle.
- **Implementation.** `vasp_log.py`, switched by `solve(vasp_log=True, vasp_log_every=1)` and
  `VASP_LOG`/`VASP_LOG_EVERY` in `jobs/aneurismFSI.sh`.
  - **Definitions: VaSP's, not this brief's.** The log prints what VaSP's turtleFSI problems print, so the
    logs of the two solvers compare. [measurement-caveats.md](measurement-caveats.md) lists where these
    measure something other than their labels.
  - **Newton lines:** a second SNES monitor next to `NewtonLog`. As in turtleFSI, line k holds |F(x_k)|
    and the norm of the Newton increment from x_k, which SNES holds when it calls the monitor at k + 1. So
    the last iterate has no line, and nothing is computed twice.
  - **Flow statistics:** over all cells of the mesh, fluid and solid, of the cell averages of |v|:
    - CFL is |v| dt / h_min times the velocity degree, with h_min the smallest cell diameter of the mesh;
    - the Reynolds number is |v| D / ν, with D the diameter of a disc of the inlet area;
    - the flow rate is |∫ v·n| over the inlet;
    - the mean is over all cells, where VaSP takes the mean of the means of the ranks.
  - **`Minimum jacobian`:** the smallest cell average of det(I + ∇u) over the mesh, with u the displacement
    of both fluid and solid.
  - **Load:** `ramp_factor = ... m^3/s` is the dimensionless ramp of the interface pressure, p_in / p_in_max,
    with VaSP's label. The interface line prints `p_in`.
- **Probes.** `make_tagged_mesh.py` reads `<mesh>_probe_point.json` and `<mesh>_solid_probe.json` and
  writes them in metres to `_tags.json`. `solve()` takes them from there, or from `probe_points` and
  `solid_probe_points`.
  - **Units:** `vasp-generate-mesh` writes the fluid probes in the units of the surface model (mm) even
    with `-sch5 0.001`, while `vasp-generate-solid-probe` writes the solid probes in those of the mesh.
    The scale, 1 or 1e-3, is the one that puts the points inside the mesh; `--probe-scale` overrides it.
  - **Openings:** the probes at the centres of the openings are 7–18 µm outside the mesh, because
    `vasp-generate-mesh` flattens the openings after placing them. Points within 0.1 mm of the mesh are
    evaluated in the nearest cell.
  - **ICA meshes:** our ICA meshes have no probe files, so their logs have no probe lines.
- **Cost, T = 3 dt with MUMPS on 4 ranks.**

  | Mesh | VaSP log per step | Step | Share |
  |---|---|---|---|
  | 100k | 3.4 ms | 3.1 s | 0.1% |
  | trifurcation (54k cells, 31 fluid and 50 solid probes) | 2.7–4.4 ms | 1.6 s | 0.3% |

  With VaSP's definitions, the cell averages over the whole mesh and the gather of the displacement for the
  Jacobian raise this to 16.5 ms per step on the trifurcation (1%). It is still on by default.
- **Checks.**
  - The QoI file, the Newton log and the checkpoints are unchanged: the 100k QoIs agree with the run
    before 04 within the run-to-run noise (2e-11 relative).
  - `vasp-log-plotter <log> --plot-all --save` makes all 13 of its plots on the trifurcation log, and
    the 10 that need no probes on the 100k log.
  - `test_vasp_log.py` checks every line against the plotter's patterns and their values on a cube, and
    parses a log with the plotter's own functions when the VaSP environment is there.
