# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Run-log lines in the format that VaSP's ``vasp-log-plotter`` parses (VaSP v1.1,
``src/vasp/postprocessing/log_plotter.py``), so that it plots the logs of aneurismFSI.py runs.

``NewtonPrinter`` and ``VaspLog`` print to ``file``, a text stream that is only written on rank 0, or to
stdout when ``file`` is ``None``. aneurismFSI.solve writes them to a file of their own with
``vasp_log_path``, which keeps them out of the job log; the plotter then reads that file.

The plotter matches each line from its start, and plots every per-step series against the times of the
``Solved for timestep`` lines, so ``VaspLog.print_step`` prints all the per-step lines together. It reads
``T``, ``cardiac_cycle`` and ``dt`` from the first line of the log that starts with ``{``, a Python dict
literal, which ``format_parameters`` writes. The lines are

    {'T': ..., 'dt': ..., 'cardiac_cycle': ..., ...}                       once, at start-up
    Newton iteration <k>: r (atol) = <|F|> (tol = <atol>), r (rel) = <|dx|> (tol = <rtol>)
    Probe Point <i>: Velocity: (<vx>, <vy>, <vz>) | Pressure: <p>
    Probe Point <i>: Displacement: (<ux>, <uy>, <uz>)
      Flow Rate at Inlet: <Q>
      Velocity (mean, min, max): ...
      CFL (mean, min, max): ...
      Reynolds Numbers (mean, min, max): ...
    Minimum jacobian: <min det F of the displacement>
    Instantaneous normal stress prescribed at the FSI interface <p> Pa
    ramp_factor = <ramp factor of the interface pressure> m^3/s
    Solved for timestep <n>, t = <t> in <wall time of the step> s

The quantities are those that VaSP's turtleFSI problems print (``simulation_common.py`` and turtleFSI's
``newtonsolver.py``), so that the logs of the two solvers compare:

- Newton line k: the residual norm |F(x_k)| and the norm of the Newton increment x_{k+1} - x_k (an absolute
  norm, despite its label), printed when the increment is known. The tolerances are those of our SNES.
- Flow statistics: over all cells of the mesh, fluid and solid, of the cell averages of |v|. The CFL number
  is |v| dt / h_min times the velocity degree, with h_min the smallest cell diameter (longest edge) of the
  mesh, and the Reynolds number |v| D / nu, with D = sqrt(4 A / pi) of the inlet area A. The flow rate is
  |integral of v . n over the inlet|.
- Minimum jacobian: the smallest cell average of det(I + grad u) over the mesh, with u the displacement,
  the fluid mesh motion and the solid displacement.
- ``ramp_factor``: the dimensionless ramp of the interface pressure, with VaSP's label ``m^3/s``.

4778c49:docs/vasp-integration/measurement-caveats.md lists where these measure something other than their label.
"""

import dolfinx
import numpy as np
import ufl
from mpi4py import MPI


def format_parameters(parameters):
    """The parameter dict as a Python literal that the plotter's ``ast.literal_eval`` reads, one entry per
    line: numpy numbers become Python numbers, and other objects their ``str``."""

    def plain(value):
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [plain(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, bool | int | float | str):
            return value
        return str(value)

    # One entry per line, with the braces on lines of their own: the plotter only finds the end of a dict on
    # a line after the one where it starts
    entries = [f"    {key!r}: {value!r}," for key, value in plain(parameters).items()]
    return "\n".join(["{", *entries, "}"])


def cell_diameters(mesh, cells):
    """The longest edge of each of the tetrahedra ``cells`` of the affine ``mesh``."""
    x = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, mesh.topology.dim, cells)]
    edges = [x[:, j] - x[:, i] for i in range(4) for j in range(i + 1, 4)]
    return np.max(np.linalg.norm(np.stack(edges, axis=1), axis=2), axis=1)


class NewtonPrinter:
    """A SNES monitor that prints turtleFSI's Newton lines on rank 0: line k holds the residual norm of the
    iterate k, which SNES passes to its monitors, and the norm of the Newton update from it, which SNES holds
    when it calls the monitor at the iterate k + 1. So the line of the last iterate, whose update is never
    computed, is not printed, as in turtleFSI. The tolerances are those of the SNES. The lines go to ``file``,
    or to stdout if it is ``None``."""

    def __init__(self, comm, file=None):
        self.comm = comm
        self.file = file
        self.residual = None

    def __call__(self, snes, it, fnorm):
        if it > 0:
            increment = snes.getSolutionUpdate().norm()
            rtol, atol, _, _ = snes.getTolerances()
            if self.comm.rank == 0:
                print(
                    f"Newton iteration {it - 1}: r (atol) = {self.residual:.6e} (tol = {atol:.3e}), "
                    f"r (rel) = {increment:.6e} (tol = {rtol:.3e})",
                    file=self.file,
                    flush=True,
                )
        self.residual = fnorm


class CellAverages:
    """The averages of the scalar ``expression`` over the owned cells of ``mesh``, the L2 projection onto
    DG0, as VaSP's ``local_project`` onto DG0 computes them. Collective."""

    def __init__(self, expression, mesh):
        w = ufl.TestFunction(dolfinx.fem.functionspace(mesh, ("DG", 0)))
        dx = ufl.dx(domain=mesh)
        self.form = dolfinx.fem.form(expression * w * dx)
        self.n_owned = mesh.topology.index_map(mesh.topology.dim).size_local
        self.volume = dolfinx.fem.assemble_vector(dolfinx.fem.form(w * dx)).array[: self.n_owned].copy()

    def __call__(self):
        # Every cell integral is assembled on the rank that owns the cell, so the owned entries are whole
        return dolfinx.fem.assemble_vector(self.form).array[: self.n_owned] / self.volume


class PointEvaluator:
    """Evaluates functions on ``mesh`` at ``points``, in parallel: each point belongs to the lowest rank that
    owns a cell containing it. A point outside the mesh but within ``tolerance`` (in metres) of it, such as
    VaSP's probes at the centres of the openings, which vasp-generate-mesh flattens after placing them, is
    evaluated in the nearest cell; points farther out give ``nan``. Collective."""

    def __init__(self, mesh, points, tolerance=1e-4):
        self.comm = mesh.comm
        self.points = np.zeros((0, 3)) if points is None else np.asarray(points, dtype=float).reshape(-1, 3)
        tdim = mesh.topology.dim
        owned = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
        tree = dolfinx.geometry.bb_tree(mesh, tdim, padding=1e-12, entities=owned)
        candidates = dolfinx.geometry.compute_collisions_points(tree, self.points)
        colliding = dolfinx.geometry.compute_colliding_cells(mesh, candidates, self.points)
        cells = np.full(len(self.points), -1, dtype=np.int32)
        for i in range(len(self.points)):
            links = colliding.links(i)
            if len(links) > 0:
                cells[i] = links[0]
        owner = self._lowest_rank(cells >= 0)

        # The points in no cell: the nearest owned cell, on the rank where it is nearest
        outside = np.flatnonzero(owner == self.comm.size)
        distance = np.full(len(outside), np.inf)
        if len(outside) and len(owned):
            midpoints = dolfinx.geometry.create_midpoint_tree(mesh, tdim, owned)
            nearest = dolfinx.geometry.compute_closest_entity(tree, midpoints, mesh, self.points[outside])
            distance = np.sqrt(dolfinx.geometry.squared_distance(mesh, tdim, nearest, self.points[outside]))
            cells[outside] = nearest
        least = np.empty_like(distance)
        self.comm.Allreduce(distance, least, op=MPI.MIN)
        near = self._lowest_rank((distance == least) & (least <= tolerance))
        owner[outside] = near

        self.mine = np.flatnonzero(owner == self.comm.rank)
        self.cells = cells[self.mine]
        self.found = owner < self.comm.size

    def _lowest_rank(self, claimed):
        """For each point, the lowest rank where ``claimed`` is true, or the number of ranks if none."""
        claim = np.where(claimed, self.comm.rank, self.comm.size).astype(np.int64)
        lowest = np.empty_like(claim)
        self.comm.Allreduce(claim, lowest, op=MPI.MIN)
        return lowest

    def __call__(self, function):
        """The values of ``function`` at the points, an array of (n_points, value size) on rank 0, ``None``
        elsewhere."""
        size = function.function_space.value_size
        local = function.eval(self.points[self.mine], self.cells) if len(self.mine) else np.zeros((0, size))
        gathered = self.comm.gather((self.mine, np.asarray(local).reshape(-1, size)), root=0)
        if self.comm.rank != 0:
            return None
        values = np.full((len(self.points), size), np.nan)
        for indices, part in gathered:
            values[indices] = part
        return values


class VaspLog:
    """The per-step lines of the VaSP log of aneurismFSI.solve.

    ``v`` is the velocity and ``u`` the displacement on the parent mesh, ``p`` the pressure on the fluid
    mesh and ``u_s`` the solid displacement on the solid mesh. ``inlet_flux`` is a form of the integral of
    v . n over the inlet, ``inlet_area`` its area, and ``probe_points`` and ``solid_probe_points`` arrays of
    points, or ``None``. ``u`` must hold the current displacement when ``print_step`` is called. The lines go
    to ``file``, or to stdout if it is ``None``; the warning about probes outside the mesh always goes to
    stdout. Collective.
    """

    def __init__(self, v, p, u, u_s, inlet_flux, inlet_area, dt, nu, probe_points=None,
                 solid_probe_points=None, file=None):
        mesh = v.function_space.mesh
        self.comm = mesh.comm
        self.file = file
        tdim = mesh.topology.dim
        self.v, self.p, self.u_s = v, p, u_s
        self.inlet_flux = inlet_flux
        self.nu = nu
        self.inlet_diameter = np.sqrt(4.0 * inlet_area / np.pi)

        owned = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
        h_min = self.comm.allreduce(cell_diameters(mesh, owned).min(initial=np.inf), op=MPI.MIN)
        self.cfl_factor = dt / h_min * v.function_space.element.basix_element.degree
        self.n_cells = mesh.topology.index_map(tdim).size_global
        self.speed = CellAverages(ufl.sqrt(ufl.dot(v, v)), mesh)
        self.jacobian = CellAverages(ufl.det(ufl.Identity(mesh.geometry.dim) + ufl.grad(u)), mesh)

        self.velocity_probes = PointEvaluator(mesh, probe_points)
        self.pressure_probes = PointEvaluator(p.function_space.mesh, probe_points)
        self.solid_probes = PointEvaluator(u_s.function_space.mesh, solid_probe_points)
        missing = (~self.velocity_probes.found).sum() + (~self.solid_probes.found).sum()
        if missing and self.comm.rank == 0:
            print(f"VaSP log: {missing} probe points are outside the mesh and print as nan")

    def _stats(self, local):
        """Global (mean, min, max) of the cell values ``local``. VaSP takes the mean of the means of the
        ranks, which depends on the partition; this is the mean over the cells, the same on one rank."""
        total = self.comm.allreduce(local.sum(), op=MPI.SUM)
        low = self.comm.allreduce(local.min(initial=np.inf), op=MPI.MIN)
        high = self.comm.allreduce(local.max(initial=-np.inf), op=MPI.MAX)
        return np.array([total / self.n_cells, low, high])

    def print_step(self, step, t, step_time, interface_pressure, ramp_factor):
        """Print the lines of the time step ``step`` at time ``t``, which took ``step_time`` seconds, with the
        interface pressure ``interface_pressure`` and its ramp factor ``ramp_factor``. Collective."""
        velocity = self._stats(self.speed())
        cfl = velocity * self.cfl_factor
        reynolds = velocity * self.inlet_diameter / self.nu
        min_jacobian = self.comm.allreduce(self.jacobian().min(initial=np.inf), op=MPI.MIN)
        flow_rate = abs(self.comm.allreduce(dolfinx.fem.assemble_scalar(self.inlet_flux), op=MPI.SUM))
        velocities = self.velocity_probes(self.v)
        pressures = self.pressure_probes(self.p)
        displacements = self.solid_probes(self.u_s)
        if self.comm.rank != 0:
            return

        lines = []
        for i, (vel, pres) in enumerate(zip(velocities, pressures[:, 0], strict=True)):
            lines.append(
                f"Probe Point {i}: Velocity: ({vel[0]:.6e}, {vel[1]:.6e}, {vel[2]:.6e}) | Pressure: {pres:.6e}"
            )
        for i, disp in enumerate(displacements):
            lines.append(f"Probe Point {i}: Displacement: ({disp[0]:.6e}, {disp[1]:.6e}, {disp[2]:.6e})")
        lines += [
            "Flow Properties:",
            f"  Flow Rate at Inlet: {flow_rate:.6e}",
            "  Velocity (mean, min, max): {:.6e}, {:.6e}, {:.6e}".format(*velocity),
            "  CFL (mean, min, max): {:.6e}, {:.6e}, {:.6e}".format(*cfl),
            "  Reynolds Numbers (mean, min, max): {:.6e}, {:.6e}, {:.6e}".format(*reynolds),
            # VaSP prints "Minimum Jacobian", which its plotter's pattern "Minimum jacobian" does not match
            f"Minimum jacobian: {min_jacobian:.6e}",
            f"Instantaneous normal stress prescribed at the FSI interface {interface_pressure:.6e} Pa",
            f"ramp_factor = {ramp_factor:.6e} m^3/s",
            f"Solved for timestep {step}, t = {t:.6f} in {step_time:.4f} s",
        ]
        print("\n".join(lines), file=self.file, flush=True)
