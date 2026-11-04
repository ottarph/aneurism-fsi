# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Run-log lines in the format that VaSP's ``vasp-log-plotter`` parses (VaSP v1.1,
``src/vasp/postprocessing/log_plotter.py``), so that it plots the job logs of aneurismFSI.py runs.

The plotter matches each line from its start, and plots every per-step series against the times of the
``Solved for timestep`` lines, so ``VaspLog.print_step`` prints all the per-step lines together. It reads
``T``, ``cardiac_cycle`` and ``dt`` from the first line of the log that starts with ``{``, a Python dict
literal, which ``format_parameters`` writes. The lines are

    {'T': ..., 'dt': ..., 'cardiac_cycle': ..., ...}                       once, at start-up
    Newton iteration <k>: r (atol) = <|F|> (tol = <atol>), r (rel) = <|F| / |F_0|> (tol = <rtol>)
    Probe Point <i>: Velocity: (<vx>, <vy>, <vz>) | Pressure: <p>
    Probe Point <i>: Displacement: (<ux>, <uy>, <uz>)
      Flow Rate at Inlet: <Q>
      Velocity (mean, min, max): ...
      CFL (mean, min, max): ...
      Reynolds Numbers (mean, min, max): ...
    Minimum jacobian: <min det F of the fluid mesh motion>
    Instantaneous normal stress prescribed at the FSI interface <p> Pa
    ramp_factor = <prescribed inflow> m^3/s
    Solved for timestep <n>, t = <t> in <wall time of the step> s

The flow statistics are over the fluid cells, of |v| at the cell midpoints, with h the cell diameter
(longest edge): the CFL number |v| dt / h and the cell Reynolds number |v| h / nu. VaSP's turtleFSI problems
print other definitions under the same labels: the CFL number with the smallest h of the mesh times the
velocity degree, and the Reynolds number of the vessel, rho |v| D / mu with D the inlet diameter. The
minimum Jacobian is that of the fluid mesh motion, det(I + grad u_f) at the cell midpoints.
"""

import dolfinx
import numpy as np
import ufl
from mpi4py import MPI

# The midpoint of the reference tetrahedron
_MIDPOINT = np.array([[0.25, 0.25, 0.25]])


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
    """A SNES monitor that prints one Newton line per iterate, on rank 0, from the residual norm that SNES
    passes to its monitors, relative to that of the initial guess, with the SNES tolerances."""

    def __init__(self, comm):
        self.comm = comm
        self.initial = None

    def __call__(self, snes, it, fnorm):
        if it == 0:
            self.initial = fnorm
        rtol, atol, _, _ = snes.getTolerances()
        relative = fnorm / self.initial if self.initial else 0.0
        if self.comm.rank == 0:
            print(
                f"Newton iteration {it}: r (atol) = {fnorm:.6e} (tol = {atol:.3e}), "
                f"r (rel) = {relative:.6e} (tol = {rtol:.3e})",
                flush=True,
            )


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

    ``v`` is the velocity on the parent mesh, ``p`` the pressure on ``fluid_mesh``, ``u_f`` the fluid
    displacement on ``fluid_mesh`` and ``u_s`` the solid one on ``solid_mesh``. ``fluid_cells`` are the
    fluid cells of the parent mesh, ``inlet_flux`` a form of the inflow through the inlet, and
    ``probe_points`` and ``solid_probe_points`` arrays of points, or ``None``. Collective.
    """

    def __init__(self, v, p, u_f, u_s, fluid_cells, inlet_flux, dt, nu, probe_points=None,
                 solid_probe_points=None):
        mesh = v.function_space.mesh
        fluid_mesh = p.function_space.mesh
        self.comm = mesh.comm
        tdim = mesh.topology.dim
        self.v, self.p, self.u_f, self.u_s = v, p, u_f, u_s
        self.inlet_flux = inlet_flux
        self.dt, self.nu = dt, nu

        n_owned = mesh.topology.index_map(tdim).size_local
        self.cells = np.asarray(fluid_cells, dtype=np.int32)
        self.cells = self.cells[self.cells < n_owned]
        self.h = cell_diameters(mesh, self.cells)
        self.speed = dolfinx.fem.Expression(ufl.sqrt(ufl.dot(v, v)), _MIDPOINT)
        self.n_cells = self.comm.allreduce(len(self.cells), op=MPI.SUM)

        self.fluid_owned = np.arange(fluid_mesh.topology.index_map(tdim).size_local, dtype=np.int32)
        identity = ufl.Identity(fluid_mesh.geometry.dim)
        self.jacobian = dolfinx.fem.Expression(ufl.det(identity + ufl.grad(u_f)), _MIDPOINT)

        self.velocity_probes = PointEvaluator(mesh, probe_points)
        self.pressure_probes = PointEvaluator(fluid_mesh, probe_points)
        self.solid_probes = PointEvaluator(u_s.function_space.mesh, solid_probe_points)
        missing = (~self.velocity_probes.found).sum() + (~self.solid_probes.found).sum()
        if missing and self.comm.rank == 0:
            print(f"VaSP log: {missing} probe points are outside the mesh and print as nan")

    def _stats(self, local):
        """Global (mean, min, max) of the cell values ``local``."""
        total = self.comm.allreduce(local.sum(), op=MPI.SUM)
        low = self.comm.allreduce(local.min(initial=np.inf), op=MPI.MIN)
        high = self.comm.allreduce(local.max(initial=-np.inf), op=MPI.MAX)
        return total / self.n_cells, low, high

    def print_step(self, step, t, step_time, interface_pressure, prescribed_inflow):
        """Print the lines of the time step ``step`` at time ``t``, which took ``step_time`` seconds. Collective."""
        speed = self.speed.eval(self.v.function_space.mesh, self.cells).ravel()
        velocity = self._stats(speed)
        cfl = self._stats(speed * self.dt / self.h)
        reynolds = self._stats(speed * self.h / self.nu)
        jacobian = self.jacobian.eval(self.u_f.function_space.mesh, self.fluid_owned).ravel()
        min_jacobian = self.comm.allreduce(jacobian.min(initial=np.inf), op=MPI.MIN)
        flow_rate = self.comm.allreduce(dolfinx.fem.assemble_scalar(self.inlet_flux), op=MPI.SUM)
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
            f"Minimum jacobian: {min_jacobian:.6e}",
            f"Instantaneous normal stress prescribed at the FSI interface {interface_pressure:.6e} Pa",
            f"ramp_factor = {prescribed_inflow:.6e} m^3/s",
            f"Solved for timestep {step}, t = {t:.6f} in {step_time:.4f} s",
        ]
        print("\n".join(lines), flush=True)
