# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Pre-deformation by inverse elastostatics (sub-project 09).

The zero-pressure geometry X is the one that the mean load inflates to the imaged geometry x. VaSP's
pre-deformation, X_1 = x - u(x), is one step of a fixed-point iteration for it, which stalls after the second
step on 100k (sub-project 07). Inverse elastostatics (Govindjee and Mihalic; Gee et al. for arteries) writes the
equilibrium of the same wall on the known loaded geometry x and solves for X in one nonlinear solve.

**Formulation.** With w = X - x on the solid of the imaged mesh, f = I + grad_x w = dX/dx, F = f^-1 and
J = det F = 1 / det f, the St. Venant-Kirchhoff wall of aneurismFSI.solve (E_GL = (F^T F - I) / 2,
S = lambda tr(E_GL) I + 2 mu E_GL, sigma = J^-1 F S F^T) is in equilibrium on x when

    int_x sigma : grad_x v dx + P int_FSI t . v da + r_f(v) = 0

for all v that vanish where the forward problem clamps the wall: the RIGID facets (the end rings and the outer
surface outside the FSI sphere) and the NO_SLIP facets (the interface outside it), where u = 0 and so X = x.

- The interface pressure P, by default the cycle mean of the BCS=vasp pressure (11322 Pa), is a dead load as
  in VaSP's code and our forward residual ``p_in * inner(n, dv) * ds_fsi_solid`` (measurement-caveats.md,
  item 14): the force -P N dA on the reference area, with N the outward normal of the solid. On x, by
  Nanson's formula, N dA = det(f) f^-T n da, so t = det(f) f^-T n. With ``load="follower"`` the pressure acts
  on the deformed area, t = n, which is the same on x whatever X is.
- r_f is the load of the steady flow (``BCS=predeform``'s inflow of the flux Q_mean) on the wall. At the
  zero-pressure geometry the inflated lumen is x, so it is the flow on the rigid imaged lumen. It is taken as
  the forward solver applies it: the residual of the fluid momentum equation at the steady solution, tested
  with the velocity basis functions of the wall, which in the monolithic forward problem is what the solid
  equations at the interface dofs receive from the fluid. ``fluid_load`` measures it against P.

The displacement element is that of aneurismFSI.solve (P2), and the quadrature degree is capped as there (6).
Newton's method (PETSc SNES with MUMPS LU on the solid) ramps P in steps, halving a step that fails; the fluid
load is at full strength throughout. If a load cannot be reached (on 100k the problem has a fold, at 0.277 P
with the dead load and 0.606 P with the follower load; docs/vasp-integration/09-inverse-elastostatics.md),
X of the last converged load s is written instead, to ``<out>_load<s>.h5``, and the exit status is 2.
``--eigenvalues`` prints the eigenvalues of the Jacobian of smallest modulus at each converged load and where
their mode is. At the end, the vertex-only X is inflated forward (solid only) as a check.

**Whole mesh.** w is extended into the fluid by the mesh motion of the forward solver (harmonic, zero on the
rest of the fluid boundary), so X is a whole mesh, written as a copy of the legacy imaged mesh with X in
``mesh/coordinates`` (and ``domains``, ``boundaries``), one row per vertex in its order, as
``predeform_iterate.write_coordinates`` writes, and tagged with make_tagged_mesh.py as 06 and 07 did:

    mpirun -n 10 python inverse_predeform.py solve new_meshes/final_mesh_100k_tagged.xdmf \\
        meshes/final_mesh_100k.h5 <dir>/final_mesh_100k_predeformed.h5 [--load follower] [--no-fluid-load] \\
        [--fluid-load-file <dir>/fluid_load.npz] [--eigenvalues] [--vtx <dir>/w.bp]

Where the harmonic extension squeezes or inverts fluid cells, ``extend`` extends X - x of a written X again,
by the C0IP biharmonic mesh motion of xfsi_solver, keeping its solid vertices:

    mpirun -n 10 python inverse_predeform.py extend new_meshes/final_mesh_100k_tagged.xdmf \\
        meshes/final_mesh_100k.h5 <X.h5> <X_biharmonic.h5> [--extension harmonic]

**Fluid load from a forward inflation** (h5py only): the wall pressure and an estimate of the wall shear
stress of the steady state of a ``BCS=predeform`` run, from its ``save_deg=1`` export, against P:

    python inverse_predeform.py fluid-load meshes/final_mesh_100k.h5 <export of the inflation of x>

**How X maps to x** (h5py only): the principal stretches of X -> x per solid cell, and the turn of the FSI
wall, for any legacy mesh of X with the cells of x (also VaSP's or 07's):

    python inverse_predeform.py stretch meshes/final_mesh_100k.h5 <X.h5>
"""

import argparse
import sys
from functools import reduce
from pathlib import Path

import numpy as np

# The defaults of aneurismFSI.solve and jobs/aneurismFSI.sh (BCS=predeform)
E_WALL = 1.0e6
NU_WALL = 0.45
RHO_F = 1000.0
NU_F = 3.5e-3 / 1000.0
Q_MEAN = 1.25e-6
P_MEAN = 11200.0
T_CYCLE = 0.951
VASP_FC_DIR = Path.home() / "code" / "VaSP" / "src" / "vasp" / "simulations"
DEGREE = 2
QUADRATURE_DEGREE = 6

NEWTON_OPTIONS = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_atol": 1e-10,
    "snes_rtol": 1e-10,
    "snes_stol": 0.0,
    "snes_max_it": 30,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


def mean_pressure(fc_dir=VASP_FC_DIR, P_mean=P_MEAN, T_cycle=T_CYCLE):
    """P_final of BCS=predeform: the cycle mean of the Fourier interface pressure of BCS=vasp."""
    from pulsatile_bcs import FourierPressure, read_fourier_coefficients

    return FourierPressure(read_fourier_coefficients(Path(fc_dir) / "FC_Pressure"), T_cycle, P_mean, None).cycle_mean()


def lame(E, nu):
    """(lambda, mu) of Young's modulus and the Poisson ratio, as aneurismFSI.solve computes them."""
    from xfsi_solver.tools.parameters import lame_lambda

    mu = E / (2.0 * (1.0 + nu))
    return lame_lambda(mu, nu, None), mu


# --- Forms ---------------------------------------------------------------------------------------------------


def stvk_second_piola(F, lmbda, mu):
    import ufl

    Id = ufl.Identity(F.ufl_shape[0])
    E = 0.5 * (F.T * F - Id)
    return lmbda * ufl.tr(E) * Id + 2.0 * mu * E


def forward_residual(u, v, lmbda, mu, pressure, dx, ds, load="dead"):
    """The St. Venant-Kirchhoff equilibrium on the reference X, with the pressure on ``ds``: on the reference
    normal N for ``load="dead"`` (as aneurismFSI.solve), on the deformed one, J F^-T N, for ``"follower"``."""
    import ufl

    F = ufl.Identity(len(u)) + ufl.grad(u)
    N = ufl.FacetNormal(u.function_space.mesh)
    t = {"dead": N, "follower": ufl.det(F) * ufl.inv(F).T * N}[load]
    return ufl.inner(F * stvk_second_piola(F, lmbda, mu), ufl.grad(v)) * dx + pressure * ufl.inner(t, v) * ds


def inverse_residual(w, v, lmbda, mu, pressure, dx, ds, load="dead"):
    """The same equilibrium written on the deformed x, for w = X - x: sigma = J^-1 F S F^T with F = f^-1,
    f = I + grad w, and the pressure on det(f) f^-T n (the reference normal, dead) or on n (follower)."""
    import ufl

    f = ufl.Identity(len(w)) + ufl.grad(w)
    F = ufl.inv(f)
    sigma = ufl.det(f) * F * stvk_second_piola(F, lmbda, mu) * F.T
    n = ufl.FacetNormal(w.function_space.mesh)
    t = {"dead": ufl.det(f) * ufl.inv(f).T * n, "follower": n}[load]
    return ufl.inner(sigma, ufl.grad(v)) * dx + pressure * ufl.inner(t, v) * ds


# --- Newton with a load ramp -----------------------------------------------------------------------------------


class RampedNewton:
    """Newton's method (PETSc SNES) for ``residual`` in ``u``, with the load ``scale`` (a Constant multiplying
    the load terms of ``residual``) ramped from 0 to 1, and the constant vector ``extra`` (of the layout of u,
    or None) added: the residual is ``residual(u) + scale * extra``, or ``residual(u) + extra`` with
    ``scale_extra=False``. Steps that fail are halved, at most ``max_halvings`` times in a row."""

    def __init__(self, residual, u, bcs, scale, extra=None, options=None, prefix="inverse_",
                 quadrature_degree=QUADRATURE_DEGREE, scale_extra=True):
        import dolfinx.fem.petsc
        import ufl
        from petsc4py import PETSc
        from xfsi_solver.tools.quadrature import cap_quadrature_degree

        self.u, self.bcs, self.scale, self.extra, self.scale_extra = u, bcs, scale, extra, scale_extra
        residual = cap_quadrature_degree(residual, quadrature_degree)
        jacobian = cap_quadrature_degree(ufl.derivative(residual, u), quadrature_degree)
        self.F = dolfinx.fem.form(residual)
        self.J = dolfinx.fem.form(jacobian)
        self.b = dolfinx.fem.petsc.create_vector(u.function_space)
        self.A = dolfinx.fem.petsc.create_matrix(self.J)
        self.snes = PETSc.SNES().create(u.function_space.mesh.comm)
        self.snes.setOptionsPrefix(prefix)
        opts = PETSc.Options()
        for key, value in (NEWTON_OPTIONS | (options or {})).items():
            opts[prefix + key] = value
        self.snes.setFunction(self._residual, self.b)
        self.snes.setJacobian(self._jacobian, self.A, self.A)
        self.snes.setFromOptions()
        self.history = []

    def _residual(self, snes, x, b):
        import dolfinx.fem.petsc
        from petsc4py import PETSc

        x.copy(self.u.x.petsc_vec)  # SNES may pass another vector than u's
        self.u.x.scatter_forward()
        with b.localForm() as b_local:
            b_local.set(0.0)
        dolfinx.fem.petsc.assemble_vector(b, self.F)
        dolfinx.fem.petsc.apply_lifting(b, [self.J], [self.bcs], x0=[x], alpha=-1.0)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        if self.extra is not None:
            b.axpy(float(self.scale.value) if self.scale_extra else 1.0, self.extra)
        dolfinx.fem.petsc.set_bc(b, self.bcs, x, -1.0)

    def _jacobian(self, snes, x, A, P):
        import dolfinx.fem.petsc

        x.copy(self.u.x.petsc_vec)
        self.u.x.scatter_forward()
        A.zeroEntries()
        dolfinx.fem.petsc.assemble_matrix(A, self.J, bcs=self.bcs)
        A.assemble()

    def _solve_at(self, s):
        self.scale.value = s
        x = self.u.x.petsc_vec.copy()
        self.snes.solve(None, x)
        x.copy(self.u.x.petsc_vec)
        x.destroy()
        self.u.x.scatter_forward()
        reason = self.snes.getConvergedReason()
        return reason > 0, self.snes.getIterationNumber(), self.snes.getFunctionNorm()

    def solve(self, steps=1, max_halvings=6, verbose=True, callback=None, raise_on_failure=True, min_step=1e-4):
        """Ramp the load from 0 to 1 in ``steps`` equal steps, halving failed ones and doubling the step again
        (up to 1 / steps) after a success. ``callback(s)`` is called after each converged load s. A step that
        fails ``max_halvings`` times in a row, or fails with a step below ``min_step``, raises RuntimeError, or
        with ``raise_on_failure=False`` stops the ramp, with u at the last converged load, ``self.load_reached``."""
        from petsc4py import PETSc

        s, ds, halvings = 0.0, 1.0 / steps, 0
        self.load_reached = 0.0
        while s < 1.0 - 1e-12:
            target = min(s + ds, 1.0)
            saved = self.u.x.array.copy()
            converged, its, norm = self._solve_at(target)
            self.history.append((target, its, norm, converged))
            if verbose:
                PETSc.Sys.Print(
                    f"  load {target:.4f}: {'converged' if converged else 'FAILED'} in {its} Newton iterations, "
                    f"|r| = {norm:.3e} ({self.snes.getConvergedReason()})",
                    comm=self.u.function_space.mesh.comm,
                )
            if converged:
                s, halvings = target, 0
                self.load_reached = s
                ds = min(2.0 * ds, 1.0 / steps)
                if callback is not None:
                    callback(s)
            else:
                self.u.x.array[:] = saved
                self.scale.value = s
                halvings += 1
                if halvings > max_halvings or ds < min_step:
                    if raise_on_failure:
                        raise RuntimeError(f"Newton failed at the load {target:.4f}, after {max_halvings} halvings")
                    break
                ds /= 2.0
        return self.history

    def smallest_eigenvalues(self, num=3):
        """The ``num`` eigenvalues of the Jacobian at the current u of smallest modulus, by SLEPc's
        shift-and-invert about 0 with MUMPS, and the eigenvector of the smallest, as an array of the local
        values of u's space. The Dirichlet rows get a diagonal far above the rest, so that they stay out
        of the way."""
        import dolfinx.fem.petsc
        from petsc4py import PETSc
        from slepc4py import SLEPc

        self.u.x.scatter_forward()
        A = dolfinx.fem.petsc.assemble_matrix(self.J)
        A.assemble()
        big = 1e6 * A.getDiagonal().norm(PETSc.NormType.INFINITY)
        A.destroy()
        A = dolfinx.fem.petsc.assemble_matrix(self.J, bcs=self.bcs, diag=big)
        A.assemble()
        eps = SLEPc.EPS().create(self.u.function_space.mesh.comm)
        eps.setOperators(A)
        eps.setProblemType(SLEPc.EPS.ProblemType.NHEP)
        eps.setDimensions(num)
        eps.setTarget(0.0)
        eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
        st = eps.getST()
        st.setType(SLEPc.ST.Type.SINVERT)
        ksp = st.getKSP()
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        eps.setTolerances(1e-8, 200)
        eps.solve()
        values = [eps.getEigenvalue(i) for i in range(min(num, eps.getConverged()))]
        vr, vi = A.createVecs()
        vector = None
        if values:
            eps.getEigenvector(0, vr, vi)
            mode = dolfinx.fem.Function(self.u.function_space)
            vr.copy(mode.x.petsc_vec)
            mode.x.scatter_forward()
            vector = mode.x.array.copy()
        for obj in (vr, vi, eps, A):
            obj.destroy()
        return values, vector

    def destroy(self):
        self.snes.destroy()
        self.A.destroy()
        self.b.destroy()


# --- Dofs of a submesh in the parent mesh ------------------------------------------------------------------------


def parent_dofs(V_sub, V_parent, cell_map):
    """The local (unrolled) dof of ``V_parent`` at each local (unrolled) dof of ``V_sub``, a space of the same
    element on a submesh, whose cells map to the parent's by ``cell_map``. As in aneurismFSI.solve, the dofs of
    a submesh cell are in the same order as those of its parent cell."""
    tdim = V_sub.mesh.topology.dim
    cell_index_map = V_sub.mesh.topology.index_map(tdim)
    sub_cells = np.arange(cell_index_map.size_local + cell_index_map.num_ghosts, dtype=np.int32)
    parent_cells = cell_map.sub_topology_to_topology(sub_cells, inverse=False)
    index_map, bs = V_sub.dofmap.index_map, V_sub.dofmap.index_map_bs
    blocks = np.full(index_map.size_local + index_map.num_ghosts, -1, dtype=np.int64)
    blocks[V_sub.dofmap.list[sub_cells]] = V_parent.dofmap.list[parent_cells]
    if np.any(blocks < 0):
        raise RuntimeError("a dof of the submesh is in none of its local cells")
    return (bs * blocks[:, None] + np.arange(bs)).ravel()


def sub_to_parent(sub_values, dofs, parent, num_owned):
    """Set ``parent`` (a Function) to the values of a submesh function, given by its local values
    ``sub_values`` and ``parent_dofs`` ``dofs``, and to 0 off the submesh. Every dof is owned by one rank,
    so writing the owned values and adding them up in the parent sets each dof exactly once."""
    import dolfinx

    parent.x.array[:] = 0.0
    parent.x.array[dofs[:num_owned]] = sub_values[:num_owned]
    parent.x.scatter_reverse(dolfinx.la.InsertMode.add)
    parent.x.scatter_forward()


def num_owned_unrolled(V):
    return V.dofmap.index_map.size_local * V.dofmap.index_map_bs


# --- The aneurysm mesh -------------------------------------------------------------------------------------------


class TaggedMesh:
    """The tagged mesh of make_tagged_mesh.py, with its fluid and solid submeshes, as aneurismFSI.solve reads
    it."""

    def __init__(self, path, comm=None):
        import dolfinx
        from mpi4py import MPI

        from boundary_tags import CellTag

        comm = MPI.COMM_WORLD if comm is None else comm
        self.path = str(path)
        with dolfinx.io.XDMFFile(comm, str(path), "r") as infile:
            self.mesh = infile.read_mesh(name="mesh", ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
            self.cell_tags = infile.read_meshtags(self.mesh, name="cell_tags")
            self.mesh.topology.create_connectivity(self.mesh.topology.dim - 1, self.mesh.topology.dim)
            self.facet_tags = infile.read_meshtags(self.mesh, name="facet_tags")
        tdim = self.mesh.topology.dim
        for name, tag in (("fluid", CellTag.FLUID), ("solid", CellTag.SOLID)):
            sub, cell_map, vertex_map, _ = dolfinx.mesh.create_submesh(self.mesh, tdim, self.cell_tags.find(tag))
            sub.topology.create_connectivity(tdim - 1, tdim)
            tags = dolfinx.mesh.transfer_meshtags_to_submesh(self.facet_tags, sub, vertex_map, cell_map)
            setattr(self, f"{name}_mesh", sub)
            setattr(self, f"{name}_cell_map", cell_map)
            setattr(self, f"{name}_facet_tags", tags)


def facets(tags, *values):
    return reduce(np.union1d, [tags.find(v) for v in values])


def steady_flow(tm, Q_mean=Q_MEAN, rho=RHO_F, nu=NU_F, degree=DEGREE, quadrature_degree=QUADRATURE_DEGREE,
                steps=(0.25, 0.5, 1.0)):
    """The steady flow of BCS=predeform's inflow on the rigid fluid domain of ``tm``: Taylor-Hood (P``degree``,
    P``degree - 1``) on the fluid submesh, no-slip on the wall, traction-free outlets, and the parabolic inflow
    of aneurismFSI.solve (1 - r^2 / R^2 about the inlet centroid along the mean inlet normal, R = sqrt(A / pi),
    0 on the wall and rescaled to the flux Q_mean), with the fluid forms of aneurismFSI.solve for u_f = 0.
    Returns (v, p, the momentum residual form)."""
    import dolfinx
    import dolfinx.fem.petsc
    import ufl
    from mpi4py import MPI
    from petsc4py import PETSc
    from xfsi_solver.fsi.materials import Fluid
    from xfsi_solver.tools.quadrature import cap_quadrature_degree

    from boundary_tags import FacetTag

    mesh, tags = tm.fluid_mesh, tm.fluid_facet_tags
    comm, gdim, fdim = mesh.comm, mesh.geometry.dim, mesh.topology.dim - 1
    V = dolfinx.fem.functionspace(mesh, ("P", degree, (gdim,)))
    Q = dolfinx.fem.functionspace(mesh, ("P", degree - 1))
    v, p = dolfinx.fem.Function(V, name="v"), dolfinx.fem.Function(Q, name="p")
    dv, dq = ufl.TestFunctions(ufl.MixedFunctionSpace(V, Q))

    wall_dofs = dolfinx.fem.locate_dofs_topological(V, fdim, facets(tags, FacetTag.FSI, FacetTag.NO_SLIP))
    inlet_dofs = np.setdiff1d(dolfinx.fem.locate_dofs_topological(V, fdim, tags.find(FacetTag.INLET)), wall_dofs)
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=tags)

    def integrate_inlet(expr):
        return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * ds(FacetTag.INLET))), op=MPI.SUM)

    x = ufl.SpatialCoordinate(mesh)
    area = integrate_inlet(1.0)
    centroid = np.array([integrate_inlet(x[i]) for i in range(gdim)]) / area
    radius = np.sqrt(area / np.pi)
    n_bar = np.array([integrate_inlet(ufl.FacetNormal(mesh)[i]) for i in range(gdim)])
    n_bar /= np.linalg.norm(n_bar)

    def shape(points):
        r = points - centroid[:, None]
        r_squared = np.sum(r**2, axis=0) - (n_bar @ r) ** 2
        return -n_bar[:, None] * np.maximum(1.0 - r_squared / radius**2, 0.0)

    profile = dolfinx.fem.Function(V)
    profile.interpolate(shape)
    profile.x.array.reshape(-1, gdim)[wall_dofs] = 0.0
    profile.x.scatter_forward()
    profile.x.array[:] *= Q_mean / -integrate_inlet(ufl.dot(profile, ufl.FacetNormal(mesh)))
    inflow = dolfinx.fem.Function(V)
    bcs = [dolfinx.fem.dirichletbc(inflow, inlet_dofs), dolfinx.fem.dirichletbc(dolfinx.fem.Function(V), wall_dofs)]

    rho_c, nu_c = dolfinx.fem.Constant(mesh, rho), dolfinx.fem.Constant(mesh, nu)
    zero = dolfinx.fem.Function(V)  # u_f = 0: the rigid domain
    dx = ufl.Measure("dx", domain=mesh)
    momentum = (
        rho_c * ufl.inner(ufl.grad(v) * v, dv) * dx
        + ufl.inner(Fluid.NS_velocity(zero, v, nu_c, rho_c), ufl.grad(dv)) * dx
        + ufl.inner(Fluid.NS_pressure(p), ufl.grad(dv)) * dx
    )
    residual = cap_quadrature_degree(momentum + ufl.div(v) * dq * dx, quadrature_degree)
    problem = dolfinx.fem.petsc.NonlinearProblem(
        ufl.extract_blocks(residual), [v, p], bcs=bcs, kind="mpi", petsc_options_prefix="steady_flow_",
        petsc_options={
            "snes_type": "newtonls", "snes_linesearch_type": "none", "snes_atol": 1e-12, "snes_rtol": 1e-10,
            "snes_max_it": 30, "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
            "snes_error_if_not_converged": True,
        },
    )
    for s in steps:
        inflow.x.array[:] = s * profile.x.array
        problem.solve()
        PETSc.Sys.Print(
            f"  steady flow at {s:g} Q_mean: {problem.solver.getIterationNumber()} Newton iterations, "
            f"|r| = {problem.solver.getFunctionNorm():.3e}",
            comm=comm,
        )
    PETSc.Sys.Print(
        f"Steady flow: inlet area {area:.4e} m^2, flux {Q_mean:.4e} m^3/s, max |v| "
        f"{comm.allreduce(np.abs(v.x.array).max(initial=0.0), op=MPI.MAX):.4f} m/s",
        comm=comm,
    )
    return v, p, cap_quadrature_degree(momentum, quadrature_degree)


class InverseProblem:
    """The inverse problem on the solid of a TaggedMesh, as described in the module docstring."""

    def __init__(self, tm, pressure, load="dead", E=E_WALL, nu=NU_WALL, degree=DEGREE,
                 quadrature_degree=QUADRATURE_DEGREE):
        import dolfinx
        import ufl

        from boundary_tags import FacetTag

        self.tm, self.degree, self.quadrature_degree = tm, degree, quadrature_degree
        mesh, tags = tm.solid_mesh, tm.solid_facet_tags
        gdim, fdim = mesh.geometry.dim, mesh.topology.dim - 1
        self.U = dolfinx.fem.functionspace(mesh, ("P", degree, (gdim,)))
        self.w = dolfinx.fem.Function(self.U, name="w")
        clamped = dolfinx.fem.locate_dofs_topological(self.U, fdim, facets(tags, FacetTag.RIGID, FacetTag.NO_SLIP))
        self.bcs = [dolfinx.fem.dirichletbc(dolfinx.fem.Function(self.U), clamped)]
        self.scale = dolfinx.fem.Constant(mesh, 0.0)
        lmbda, mu = lame(E, nu)
        self.lame = (dolfinx.fem.Constant(mesh, lmbda), dolfinx.fem.Constant(mesh, mu))
        self.pressure, self.load = pressure, load
        dx = ufl.Measure("dx", domain=mesh)
        ds = ufl.Measure("ds", domain=mesh, subdomain_data=tags)(FacetTag.FSI)
        self.dx, self.ds_fsi = dx, ds
        self.residual = inverse_residual(
            self.w, ufl.TestFunction(self.U), *self.lame, self.scale * pressure, dx, ds, load,
        )
        self.extra = None
        self.V_parent = dolfinx.fem.functionspace(tm.mesh, ("P", degree, (gdim,)))
        self.solid_dofs = parent_dofs(self.U, self.V_parent, tm.solid_cell_map)

    def add_fluid_load(self, momentum, v):
        """The fluid's load on the wall: the momentum residual ``momentum`` of ``steady_flow``, assembled
        without boundary conditions, at the dofs of the solid. Returns its least-squares fit c P n . v and
        the norm of what is left, both relative to the pressure load."""
        import dolfinx
        import dolfinx.fem.petsc
        import ufl
        from petsc4py import PETSc

        V_f = v.function_space
        b_f = dolfinx.fem.petsc.assemble_vector(dolfinx.fem.form(momentum))
        b_f.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fluid_dofs = parent_dofs(V_f, self.V_parent, self.tm.fluid_cell_map)
        parent = dolfinx.fem.Function(self.V_parent)
        n_f = num_owned_unrolled(V_f)
        with b_f.localForm() as local:
            values = local.array.copy()
        sub_to_parent(values, fluid_dofs, parent, n_f)
        b_f.destroy()
        g = dolfinx.fem.Function(self.U)
        g.x.array[:] = parent.x.array[self.solid_dofs]
        dolfinx.fem.set_bc(g.x.array, self.bcs, alpha=0.0)
        self.fluid_load = g  # which owns the vector
        self.extra = g.x.petsc_vec

        # Against the pressure load P n . v on the FSI wall
        n = ufl.FacetNormal(self.U.mesh)
        L = dolfinx.fem.petsc.assemble_vector(
            dolfinx.fem.form(self.pressure * ufl.inner(n, ufl.TestFunction(self.U)) * self.ds_fsi)
        )
        L.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        dolfinx.fem.petsc.set_bc(L, self.bcs, alpha=0.0)
        c = self.extra.dot(L) / L.dot(L)
        rest = self.extra.copy()
        rest.axpy(-c, L)
        relative_rest = rest.norm() / L.norm()
        rest.destroy()
        L.destroy()
        PETSc.Sys.Print(
            f"Fluid load on the wall: {c:.4%} of the pressure load P n in the least-squares sense, and the rest "
            f"{relative_rest:.4%} of it (norms of the nodal force vectors)",
            comm=self.U.mesh.comm,
        )
        return c, relative_rest

    def save_fluid_load(self, path):
        """Write the fluid load at the solid nodes, with their coordinates, to ``path`` (.npz), so that a later
        run on any number of ranks can read it with ``load_fluid_load`` instead of solving the flow again."""
        comm = self.U.mesh.comm
        n = self.U.dofmap.index_map.size_local
        gathered = comm.gather((self.U.tabulate_dof_coordinates()[:n], self.fluid_load.x.array.reshape(-1, 3)[:n]))
        if comm.rank == 0:
            np.savez(path, points=np.concatenate([g[0] for g in gathered]),
                     values=np.concatenate([g[1] for g in gathered]))

    def load_fluid_load(self, path):
        import dolfinx
        from scipy.spatial import cKDTree

        data = np.load(path)
        points = self.U.tabulate_dof_coordinates()
        distance, src = cKDTree(data["points"]).query(points)
        if distance.max(initial=0.0) > 1e-9 * np.ptp(data["points"], axis=0).max():
            raise ValueError(f"{path} is not of this mesh")
        self.fluid_load = dolfinx.fem.Function(self.U)
        self.fluid_load.x.array[:] = data["values"][src].ravel()
        dolfinx.fem.set_bc(self.fluid_load.x.array, self.bcs, alpha=0.0)
        self.extra = self.fluid_load.x.petsc_vec

    def solve(self, steps=1, options=None, eigenvalues=False, raise_on_failure=True):
        """Ramp the load up and solve. With ``eigenvalues``, print the eigenvalues of the Jacobian of smallest
        modulus at each converged load, relative to those at no load, and keep the eigenvector of the smallest
        at the last converged load in ``self.mode``. Sets ``self.load_reached``; returns the Newton history."""
        import dolfinx
        from petsc4py import PETSc

        comm = self.U.mesh.comm
        # Only P is ramped: the flow, and so its load, is that of the full inflow throughout, as in the forward
        # BCS=predeform run, whose inflow is at full strength before the pressure ramp starts.
        newton = RampedNewton(
            self.residual, self.w, self.bcs, self.scale, self.extra, options, quadrature_degree=self.quadrature_degree,
            scale_extra=False,
        )
        PETSc.Sys.Print(f"Inverse problem: {self.U.dofmap.index_map.size_global * 3} dofs", comm=comm)
        self.mode, self.spectrum = None, []
        callback = None
        if eigenvalues:
            reference = abs(newton.smallest_eigenvalues()[0][0])
            PETSc.Sys.Print(f"  smallest |eigenvalue| of the Jacobian at no load: {reference:.4e}", comm=comm)

            def callback(s):
                values, vector = newton.smallest_eigenvalues()
                self.spectrum.append((s, [v / reference for v in values]))
                self.mode = dolfinx.fem.Function(self.U, name="mode")
                self.mode.x.array[:] = vector
                PETSc.Sys.Print(
                    "    eigenvalues of smallest modulus / that at no load: "
                    + ", ".join(f"{v.real / reference:.4g}{v.imag / reference:+.2g}j" for v in values)
                    + f"; {self.describe(np.linalg.norm(vector.reshape(-1, 3), axis=1), 'mode max')}",
                    comm=comm,
                )

        history = newton.solve(steps, callback=callback, raise_on_failure=raise_on_failure)
        self.load_reached = newton.load_reached
        newton.destroy()
        return history

    def describe(self, node_values, label, largest=True):
        """Where the largest (or smallest) of ``node_values`` (one per dof node of the solid space) is: the
        point, its distance from the centre of the FSI sphere and from the dome point."""

        import warnings

        from boundary_tags import read_tag_info

        n = self.U.dofmap.index_map.size_local
        points = self.U.tabulate_dof_coordinates()[:n]
        values = node_values[:n]
        comm = self.U.mesh.comm
        if n:
            i = np.argmax(values) if largest else np.argmin(values)
            local = (values[i] if largest else -values[i], comm.rank, points[i], values[i])
        else:
            local = (-np.inf, comm.rank, None, None)
        best = max(comm.allgather(local), key=lambda t: (t[0], -t[1]))
        _, _, point, value = best
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = read_tag_info(self.tm.path)
        from aneurysm_qoi import DOME_POINT

        dome = DOME_POINT if info.dome_point is None else info.dome_point
        to_centre = np.linalg.norm(point - np.asarray(info.fsi_center))
        to_dome = np.linalg.norm(point - np.asarray(dome))
        return (
            f"{label} {value:.4g} at ({point[0]:.5f}, {point[1]:.5f}, {point[2]:.5f}), {to_centre * 1e3:.2f} mm from "
            f"the centre of the FSI sphere (radius {info.fsi_radius * 1e3:.1f} mm), {to_dome * 1e3:.2f} mm from the "
            "dome point"
        )

    def det_at_nodes(self):
        """det(f) = dV_X / dV_x, interpolated into the solid displacement space's scalar nodes."""
        import dolfinx
        import ufl

        S = dolfinx.fem.functionspace(self.U.mesh, ("P", self.degree))
        d = dolfinx.fem.Function(S)
        det_f = ufl.det(ufl.Identity(3) + ufl.grad(self.w))
        d.interpolate(dolfinx.fem.Expression(det_f, S.element.interpolation_points))
        return d.x.array

    def min_det(self):
        """The smallest and largest det(f) = dV_X / dV_x at the cell midpoints of the solid: below 0 where X is
        inverted."""
        import dolfinx
        import ufl
        from mpi4py import MPI

        D = dolfinx.fem.functionspace(self.U.mesh, ("DG", 0))
        d = dolfinx.fem.Function(D)
        det_f = ufl.det(ufl.Identity(3) + ufl.grad(self.w))
        d.interpolate(dolfinx.fem.Expression(det_f, D.element.interpolation_points))
        n = D.dofmap.index_map.size_local
        comm = self.U.mesh.comm
        return comm.allreduce(d.x.array[:n].min(initial=np.inf), op=MPI.MIN), comm.allreduce(
            d.x.array[:n].max(initial=-np.inf), op=MPI.MAX
        )

    def midside_deviation(self, w):
        """The largest distance of the P2 nodes of x + w on the edges from the midpoints of the straight edges
        between its vertices, over the solid: the curvature of X that the legacy (vertex-only) mesh loses."""
        import dolfinx
        from mpi4py import MPI

        V1 = dolfinx.fem.functionspace(self.tm.mesh, ("P", 1, (3,)))
        w1, w12 = dolfinx.fem.Function(V1), dolfinx.fem.Function(w.function_space)
        w1.interpolate(w)
        w12.interpolate(w1)
        difference = np.linalg.norm((w.x.array - w12.x.array).reshape(-1, 3), axis=1)
        solid = np.unique(self.solid_dofs // 3)
        n = w.function_space.dofmap.index_map.size_local
        solid = solid[solid < n]
        return self.U.mesh.comm.allreduce(difference[solid].max(initial=0.0), op=MPI.MAX)

    def forward_check(self, load_factor, steps=4):
        """Inflate the solid of X forward, as the legacy mesh of X holds it (the vertices of x + w, straight
        edges), with ``load_factor`` P and the fluid load, and return max |X + u - x| over the vertices of the
        FSI wall and over the solid, in m. The solid mesh is moved to X and back."""
        import dolfinx
        import ufl
        from mpi4py import MPI

        from boundary_tags import FacetTag

        mesh = self.U.mesh
        V1 = dolfinx.fem.functionspace(mesh, ("P", 1, (3,)))
        w1, u1 = dolfinx.fem.Function(V1), dolfinx.fem.Function(V1)
        w1.interpolate(self.w)
        dofmap = mesh.geometry.dofmaps[0]
        w_nodes = np.zeros_like(mesh.geometry.x)
        w_nodes[dofmap] = w1.x.array.reshape(-1, 3)[V1.dofmap.list]
        x = mesh.geometry.x.copy()
        mesh.geometry.x[:] += w_nodes
        try:
            u = dolfinx.fem.Function(self.U, name="u")
            scale = dolfinx.fem.Constant(mesh, 0.0)
            residual = forward_residual(u, ufl.TestFunction(self.U), *self.lame, scale * load_factor * self.pressure,
                                        self.dx, self.ds_fsi, self.load)
            newton = RampedNewton(residual, u, self.bcs, scale, self.extra, prefix="forward_",
                                  quadrature_degree=self.quadrature_degree, scale_extra=False)
            newton.solve(steps, raise_on_failure=False, verbose=False)
            reached = newton.load_reached
            newton.destroy()
            u1.interpolate(u)
            u_nodes = np.zeros_like(x)
            u_nodes[dofmap] = u1.x.array.reshape(-1, 3)[V1.dofmap.list]
        finally:
            mesh.geometry.x[:] = x
        error = np.linalg.norm(w_nodes + u_nodes, axis=1)  # |X + u - x|
        fsi = np.unique(dolfinx.mesh.entities_to_geometry(mesh, 2, self.tm.solid_facet_tags.find(FacetTag.FSI)))
        comm = mesh.comm
        return (
            reached,
            comm.allreduce(error[fsi].max(initial=0.0), op=MPI.MAX),
            comm.allreduce(error.max(initial=0.0), op=MPI.MAX),
            comm.allreduce(np.linalg.norm(u_nodes, axis=1).max(initial=0.0), op=MPI.MAX),
        )

    def whole_mesh_displacement(self, mesh_motion_quadrature_degree=QUADRATURE_DEGREE, extension="harmonic"):
        """w on the parent mesh: on the solid, and extended into the fluid (``extend_into_fluid``)."""
        import dolfinx

        w_solid = dolfinx.fem.Function(self.V_parent)
        sub_to_parent(self.w.x.array, self.solid_dofs, w_solid, num_owned_unrolled(self.U))
        return extend_into_fluid(self.tm, w_solid, self.solid_dofs, num_owned_unrolled(self.U),
                                 mesh_motion_quadrature_degree, extension)


def extend_into_fluid(tm, w_solid, solid_dofs, num_owned_solid, quadrature_degree=QUADRATURE_DEGREE,
                      extension="harmonic"):
    """The parent-mesh function ``w_solid`` (given on the dofs ``solid_dofs`` of the solid, of which the first
    ``num_owned_solid`` are owned) on the solid, extended into the fluid by a mesh motion with its values on the
    fluid boundary (0 except on the FSI wall): ``"harmonic"``, that of aneurismFSI.solve, or ``"biharmonic"``,
    the C0IP biharmonic mesh motion of xfsi_solver."""
    import dolfinx
    from xfsi_solver.mesh_motion import (
        biharmonic_c0ip_mesh_motion,
        default_mesh_motion_solver_options,
        harmonic_mesh_motion,
    )

    V_parent = w_solid.function_space
    V_f = dolfinx.fem.functionspace(tm.fluid_mesh, V_parent.ufl_element())
    fluid_dofs = parent_dofs(V_f, V_parent, tm.fluid_cell_map)
    u_f, bc_func = dolfinx.fem.Function(V_f), dolfinx.fem.Function(V_f)
    bc_func.x.array[:] = w_solid.x.array[fluid_dofs]
    fdim = tm.fluid_mesh.topology.dim - 1
    boundary = dolfinx.mesh.exterior_facet_indices(tm.fluid_mesh.topology)
    bc_dofs = dolfinx.fem.locate_dofs_topological(V_f, fdim, boundary)
    bcs = [dolfinx.fem.dirichletbc(bc_func, bc_dofs)]
    if extension == "harmonic":
        mesh_motion = harmonic_mesh_motion(u_f, bcs, max_quadrature_degree=quadrature_degree)
    elif extension == "biharmonic":
        options = default_mesh_motion_solver_options(V_f.dofmap.index_map_bs)
        options["block_pc_type"] = "cholesky"
        mesh_motion = biharmonic_c0ip_mesh_motion(u_f, bcs, solver_options=options,
                                                  max_quadrature_degree=quadrature_degree)
    else:
        raise ValueError(f"extension must be 'harmonic' or 'biharmonic', not {extension!r}")
    mesh_motion.solve()
    mesh_motion.destroy()
    w_fluid = dolfinx.fem.Function(V_parent)
    sub_to_parent(u_f.x.array, fluid_dofs, w_fluid, num_owned_unrolled(V_f))

    # The solid's values on the solid dofs (also the interface), the fluid's elsewhere
    on_solid = dolfinx.fem.Function(V_parent)
    sub_to_parent(np.ones(len(solid_dofs)), solid_dofs, on_solid, num_owned_solid)
    w = dolfinx.fem.Function(V_parent, name="w")
    w.x.array[:] = np.where(on_solid.x.array > 0.5, w_solid.x.array, w_fluid.x.array)
    return w


def run_extend(args):
    """Extend the wall displacement X - x of an existing legacy mesh of X into the fluid again."""
    import dolfinx
    from mpi4py import MPI
    from petsc4py import PETSc
    from scipy.spatial import cKDTree

    from predeform_check import read_mesh

    comm = MPI.COMM_WORLD
    tm = TaggedMesh(args.tagged, comm)
    x, _, _ = read_mesh(args.legacy)
    X, _, _ = read_mesh(args.reference)
    V1 = dolfinx.fem.functionspace(tm.mesh, ("P", 1, (3,)))
    distance, index = cKDTree(x).query(V1.tabulate_dof_coordinates())
    if distance.max(initial=0.0) > 1e-9 * np.ptp(x, axis=0).max():
        raise ValueError(f"{args.tagged} is not the mesh of {args.legacy}")
    w1 = dolfinx.fem.Function(V1)
    w1.x.array[:] = (X - x)[index].ravel()
    V = dolfinx.fem.functionspace(tm.mesh, ("P", args.degree, (3,)))
    w_all = dolfinx.fem.Function(V)
    w_all.interpolate(w1)
    U = dolfinx.fem.functionspace(tm.solid_mesh, ("P", args.degree, (3,)))
    solid_dofs = parent_dofs(U, V, tm.solid_cell_map)
    w_solid = dolfinx.fem.Function(V)
    sub_to_parent(w_all.x.array[solid_dofs], solid_dofs, w_solid, num_owned_unrolled(U))
    w = extend_into_fluid(tm, w_solid, solid_dofs, num_owned_unrolled(U), args.quadrature_degree, args.extension)
    points, values = vertex_values(w)
    if comm.rank == 0:
        X_new = write_reference(args.legacy, args.out, points, values)
        on_wall = np.linalg.norm(X_new - X, axis=1)
        PETSc.Sys.Print(f"Wrote {args.out}: {args.extension} extension, max change of a vertex {on_wall.max():.3e} m")
    return 0


def vertex_values(w):
    """(coordinates, values) of the vector function ``w`` at the vertices of its (affine) mesh, gathered on
    rank 0 (None elsewhere)."""
    import dolfinx

    mesh = w.function_space.mesh
    gdim = mesh.geometry.dim
    V1 = dolfinx.fem.functionspace(mesh, ("P", 1, (gdim,)))
    w1 = dolfinx.fem.Function(V1)
    w1.interpolate(w)
    n = V1.dofmap.index_map.size_local
    points = V1.tabulate_dof_coordinates()[:n]
    values = w1.x.array.reshape(-1, gdim)[:n]
    gathered = mesh.comm.gather((points, values), root=0)
    if mesh.comm.rank != 0:
        return None, None
    return np.concatenate([g[0] for g in gathered]), np.concatenate([g[1] for g in gathered])


def write_reference(legacy, out, points, values):
    """Write X = x + w at the vertices of the legacy mesh ``legacy`` to a copy of it, ``out``, matching the
    vertices by their coordinates. Returns X."""
    from predeform_check import read_mesh
    from predeform_iterate import write_coordinates
    from vasp_export import match_points

    x, _, _ = read_mesh(legacy)
    src = match_points(points, x)
    if np.any(src < 0):
        raise ValueError(f"{np.count_nonzero(src < 0)} vertices of {legacy} are not in the tagged mesh")
    X = x + values[src]
    write_coordinates(legacy, out, X)
    return X


# --- Fluid load of a forward inflation (h5py only) ----------------------------------------------------------------


def fluid_load(imaged, folder, pressure, fsi_region=None, mu=RHO_F * NU_F):
    """The wall pressure and wall shear stress of the last step of a save_deg=1 export of an inflation, over
    the FSI wall of the imaged mesh. The shear is estimated from the P1 interpolant of the velocity in the
    fluid cells with a face on the wall, on the inflated geometry. Returns a dict of the statistics."""
    import h5py

    from predeform_check import FLUID_ID, read_mesh, wall_vertices
    from vasp_export import FSI_REGION

    x, cells, domains = read_mesh(imaged)

    def last(name):
        with h5py.File(Path(folder) / "Visualization" / f"{name}.h5", "r") as f:
            return f[f"VisualisationVector/{len(f['VisualisationVector']) - 1}"][:]

    p, v, u = last("pressure")[:, 0], last("velocity"), last("displacement")
    if len(p) != len(x):
        raise ValueError("export the inflation with --save-deg 1")
    fsi = wall_vertices(imaged, fsi_region or FSI_REGION)["FSI"]
    on_wall = np.zeros(len(x), dtype=bool)
    on_wall[fsi] = True
    y = x + u
    fluid = cells[domains == FLUID_ID]
    wall_cells = fluid[on_wall[fluid].sum(axis=1) == 3]
    # Order each cell with its wall face first, the interior vertex last
    wall_cells = np.take_along_axis(wall_cells, np.argsort(~on_wall[wall_cells], axis=1, kind="stable"), axis=1)
    corners = y[wall_cells]
    edges = corners[:, 1:] - corners[:, :1]
    gradients = np.linalg.solve(edges, v[wall_cells][:, 1:] - v[wall_cells][:, :1])  # [c, i, j] = d v_j / d x_i
    strain = 0.5 * (gradients + gradients.transpose(0, 2, 1))
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    traction = 2.0 * mu * np.einsum("cij,cj->ci", strain, normal)
    shear = np.linalg.norm(traction - np.sum(traction * normal, axis=1)[:, None] * normal, axis=1)
    stats = {
        "p_min": p[fsi].min(), "p_max": p[fsi].max(), "p_mean": p[fsi].mean(),
        "wss_max": shear.max(), "wss_mean": shear.mean(), "max_v": np.linalg.norm(v, axis=1).max(),
    }
    print(
        f"Steady state of {folder}, over the FSI wall ({len(fsi)} vertices, {len(wall_cells)} fluid cells on it):\n"
        f"  wall pressure {stats['p_min']:.2f} to {stats['p_max']:.2f} Pa, mean {stats['p_mean']:.2f} Pa: "
        f"{stats['p_min'] / pressure:.2%} to {stats['p_max'] / pressure:.2%} of P = {pressure:.1f} Pa, "
        f"mean {stats['p_mean'] / pressure:.2%}\n"
        f"  wall shear stress (P1 estimate) max {stats['wss_max']:.3f} Pa, mean {stats['wss_mean']:.3f} Pa: "
        f"{stats['wss_max'] / pressure:.2e} and {stats['wss_mean'] / pressure:.2e} of P; max |v| "
        f"{stats['max_v']:.3f} m/s"
    )
    return stats


def stretch(imaged, reference, fsi_region=None):
    """How X (``reference``, a legacy mesh with the cells of ``imaged``) maps to x, cell by cell over the solid:
    the principal stretches of F = dx/dX, and over the FSI wall the angle between the facet normals of X and x.
    Prints where the extremes are, relative to the FSI sphere. h5py and numpy only."""
    import h5py

    from predeform_check import INTERFACE_ID, SOLID_ID, read_mesh
    from predeform_iterate import fsi_facets
    from vasp_export import FSI_REGION

    region = fsi_region or FSI_REGION
    x, cells, domains = read_mesh(imaged)
    X, cells_X, _ = read_mesh(reference)
    if not np.array_equal(cells, cells_X):
        raise ValueError(f"{reference} does not have the cells of {imaged}")
    solid = cells[domains == SOLID_ID]
    D_x = (x[solid[:, 1:]] - x[solid[:, :1]]).transpose(0, 2, 1)  # columns are edges
    D_X = (X[solid[:, 1:]] - X[solid[:, :1]]).transpose(0, 2, 1)
    F = D_x @ np.linalg.inv(D_X)
    stretches = np.sqrt(np.linalg.eigvalsh(F.transpose(0, 2, 1) @ F))  # ascending
    centre = np.asarray(region[:3])
    midpoints = x[solid].mean(axis=1)
    inside = np.linalg.norm(midpoints - centre, axis=1) <= region[3]

    def where(i):
        return f"({midpoints[i][0]:.5f}, {midpoints[i][1]:.5f}, {midpoints[i][2]:.5f}), " \
            f"{np.linalg.norm(midpoints[i] - centre) * 1e3:.2f} mm from the centre of the FSI sphere"

    lo, hi = np.argmin(stretches[:, 0]), np.argmax(stretches[:, 2])
    print(
        f"Principal stretches of X -> x over the solid ({len(solid)} cells, {np.count_nonzero(inside)} in the FSI "
        f"sphere): {stretches[:, 0].min():.4f} to {stretches[:, 2].max():.4f}; smallest at {where(lo)}, largest "
        f"at {where(hi)}; det F {np.linalg.det(F).min():.4f} to {np.linalg.det(F).max():.4f}"
    )
    with h5py.File(imaged, "r") as f:
        facets = f["boundaries/topology"][:].astype(np.int64)
    wall = facets[fsi_facets(imaged, region)]

    def normals(points):
        n = np.cross(points[wall[:, 1]] - points[wall[:, 0]], points[wall[:, 2]] - points[wall[:, 0]])
        return n / np.linalg.norm(n, axis=1)[:, None]

    angle = np.degrees(np.arccos(np.clip(np.sum(normals(x) * normals(X), axis=1), -1.0, 1.0)))
    i = np.argmax(angle)
    m = x[wall[i]].mean(axis=0)
    print(
        f"Angle between the FSI facet normals of X and x ({len(wall)} facets, interface id {INTERFACE_ID}): max "
        f"{angle.max():.2f} deg at ({m[0]:.5f}, {m[1]:.5f}, {m[2]:.5f}), {np.linalg.norm(m - centre) * 1e3:.2f} mm "
        f"from the centre; mean {angle.mean():.2f} deg, {np.count_nonzero(angle > 30)} facets above 30 deg"
    )
    return stretches, angle


# --- Command line ------------------------------------------------------------------------------------------------


def run_solve(args):
    import dolfinx
    from mpi4py import MPI
    from petsc4py import PETSc

    comm = MPI.COMM_WORLD
    pressure = args.pressure if args.pressure is not None else mean_pressure(args.fc_dir, args.p_mean, args.t_cycle)
    PETSc.Sys.Print(
        f"Inverse elastostatics on {args.tagged}: P = {pressure:.6g} Pa ({args.load} load), E = {args.E:g} Pa, "
        f"nu = {args.nu}, P{args.degree}, quadrature degree {args.quadrature_degree}, "
        f"fluid load {'off' if args.no_fluid_load else 'on'}, {comm.size} ranks"
    )
    tm = TaggedMesh(args.tagged, comm)
    problem = InverseProblem(tm, pressure, args.load, args.E, args.nu, args.degree, args.quadrature_degree)
    t0 = MPI.Wtime()
    if args.fluid_load_file is not None and Path(args.fluid_load_file).exists() and not args.no_fluid_load:
        problem.load_fluid_load(args.fluid_load_file)
        PETSc.Sys.Print(f"Fluid load read from {args.fluid_load_file}")
    elif not args.no_fluid_load:
        v, _, momentum = steady_flow(tm, args.q_mean, degree=args.degree, quadrature_degree=args.quadrature_degree)
        problem.add_fluid_load(momentum, v)
        PETSc.Sys.Print(f"Steady flow and its load: {MPI.Wtime() - t0:.1f} s")
        if args.fluid_load_file is not None:
            problem.save_fluid_load(args.fluid_load_file)
    t1 = MPI.Wtime()
    history = problem.solve(args.steps, eigenvalues=args.eigenvalues, raise_on_failure=False)
    its = sum(h[1] for h in history)
    s = problem.load_reached
    PETSc.Sys.Print(
        f"Inverse solve: {len(history)} load steps ({sum(not h[3] for h in history)} failed), {its} Newton "
        f"iterations, {MPI.Wtime() - t1:.1f} s; reached {s:.4f} of the load"
    )
    det_min, det_max = problem.min_det()
    PETSc.Sys.Print(f"det(f) = dV_X / dV_x at the solid cell midpoints: {det_min:.4f} to {det_max:.4f}")
    PETSc.Sys.Print(problem.describe(problem.det_at_nodes(), "smallest det(f) at a node", largest=False))
    PETSc.Sys.Print(problem.describe(np.linalg.norm(problem.w.x.array.reshape(-1, 3), axis=1), "max |w| [m]"))
    t2 = MPI.Wtime()
    reached, fsi_error, solid_error, max_u = problem.forward_check(s)
    PETSc.Sys.Print(
        f"Forward check (solid only, X with straight edges, {s:.4f} P and the fluid load, reached {reached:.4f} of "
        f"it): max |u| = {max_u:.4e} m, max |X + u - x| = {fsi_error:.4e} m over the FSI wall, {solid_error:.4e} m "
        f"over the solid ({MPI.Wtime() - t2:.1f} s)"
    )
    w = problem.whole_mesh_displacement(args.quadrature_degree)
    PETSc.Sys.Print(
        f"Largest distance of a P2 edge node of X from its straight edge (lost in the legacy mesh): "
        f"{problem.midside_deviation(w):.3e} m"
    )
    out = Path(args.out)
    if s < 1.0:
        out = out.with_name(f"{out.stem}_load{s:.4f}{out.suffix}")
        PETSc.Sys.Print(f"The load was not reached: writing X of {s:.4f} P to {out}, not to {args.out}")
    if args.vtx:
        with dolfinx.io.VTXWriter(comm, args.vtx, [w], engine="BP4") as writer:
            writer.write(s)
        if problem.mode is not None:
            with dolfinx.io.VTXWriter(comm, str(Path(args.vtx).with_suffix("")) + "_mode.bp", [problem.mode],
                                      engine="BP4") as writer:
                writer.write(s)
    points, values = vertex_values(w)
    if comm.rank == 0:
        X = write_reference(args.legacy, out, points, values)
        shift = np.linalg.norm(values, axis=1)
        print(
            f"Wrote X to {out}: max |X - x| = {shift.max():.4e} m, at {np.count_nonzero(shift > 0)} of {len(X)} "
            "vertices"
        )
    return 0 if s >= 1.0 else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("solve", help="the zero-pressure geometry X of the imaged mesh")
    s.add_argument("tagged", help="tagged XDMF mesh of the imaged geometry x (make_tagged_mesh.py)")
    s.add_argument("legacy", help="legacy mesh of x, which the tagged mesh was made from")
    s.add_argument("out", help="legacy mesh of X to write")
    s.add_argument("--load", choices=("dead", "follower"), default="dead")
    s.add_argument("--pressure", type=float, help="P in Pa (default: the cycle mean of the BCS=vasp pressure)")
    s.add_argument("--fc-dir", default=VASP_FC_DIR, help="VaSP's src/vasp/simulations, for FC_Pressure")
    s.add_argument("--p-mean", type=float, default=P_MEAN)
    s.add_argument("--t-cycle", type=float, default=T_CYCLE)
    s.add_argument("--q-mean", type=float, default=Q_MEAN)
    s.add_argument("--no-fluid-load", action="store_true", help="leave out the load of the steady flow")
    s.add_argument("--fluid-load-file", help="read the fluid load from this .npz if it exists, else write it there")
    s.add_argument("--E", type=float, default=E_WALL)
    s.add_argument("--nu", type=float, default=NU_WALL)
    s.add_argument("--degree", type=int, default=DEGREE)
    s.add_argument("--quadrature-degree", type=int, default=QUADRATURE_DEGREE)
    s.add_argument("--steps", type=int, default=4, help="load steps (halved where Newton fails)")
    s.add_argument("--vtx", help="also write w on the whole mesh to this .bp (and the mode to <vtx>_mode.bp)")
    s.add_argument("--eigenvalues", action="store_true",
                   help="print the eigenvalues of the Jacobian of smallest modulus at each converged load")
    f = sub.add_parser("fluid-load", help="wall pressure and shear of an inflation against P (h5py only)")
    f.add_argument("imaged", help="legacy mesh of x")
    f.add_argument("folder", help="save_deg=1 export of the inflation of x")
    f.add_argument("--pressure", type=float)
    f.add_argument("--fc-dir", default=VASP_FC_DIR)
    f.add_argument("--fsi-region", type=float, nargs=4, metavar=("X", "Y", "Z", "R"))
    e = sub.add_parser("extend", help="extend X - x of a legacy mesh of X into the fluid again")
    e.add_argument("tagged", help="tagged XDMF mesh of x")
    e.add_argument("legacy", help="legacy mesh of x")
    e.add_argument("reference", help="legacy mesh of X, whose solid vertices are kept")
    e.add_argument("out", help="legacy mesh of X to write")
    e.add_argument("--extension", choices=("harmonic", "biharmonic"), default="biharmonic")
    e.add_argument("--degree", type=int, default=DEGREE)
    e.add_argument("--quadrature-degree", type=int, default=QUADRATURE_DEGREE)
    t = sub.add_parser("stretch", help="principal stretches of X -> x and the turn of the wall (h5py only)")
    t.add_argument("imaged", help="legacy mesh of x")
    t.add_argument("reference", help="legacy mesh of X")
    t.add_argument("--fsi-region", type=float, nargs=4, metavar=("X", "Y", "Z", "R"))
    args = parser.parse_args(argv)
    if args.command == "extend":
        return run_extend(args)
    if args.command == "stretch":
        stretch(args.imaged, args.reference, args.fsi_region)
        return 0
    if args.command == "solve":
        if Path(args.out).resolve() == Path(args.legacy).resolve():
            parser.error("out must be a new file")
        return run_solve(args)
    else:
        pressure = args.pressure if args.pressure is not None else mean_pressure(args.fc_dir)
        fluid_load(args.imaged, args.folder, pressure, args.fsi_region)


if __name__ == "__main__":
    sys.exit(main())
