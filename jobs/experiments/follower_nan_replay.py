"""Replay the failure of the follower-load continuation (job 1548504, NaN residual at t = 0.8629) from a
checkpoint, and record every Newton iterate near it.

The run is that of ``vs_preconditioners.py fsi`` with the same options; ``solve`` gets an ``iterate_callback``
that, after every residual assembly from ``--watch-from`` on, prints one line per iterate with:

- the residual norms of the v and p rows, their non-finite entries, and where the largest v row is;
- the non-finite entries of v, p, u_s and u_f;
- where |v - v_old| and |u_s - u_s_old| peak;
- the smallest det(I + grad u) on the solid and on the fluid mesh, sampled per cell, and where.

Locations are the reference coordinates of the node or cell midpoint, with the part (solid, fluid or interface
for nodes). From ``--dump-from`` on, and at the first non-finite residual whatever the time, every iterate is also
written, by default as VTX (one file per field: v, p, u_s, u_f and the per-cell minimum of det F on solid and fluid),
or with ``--dump-format vtkhdf`` as one VTKHDF file of u (u_s and u_f joined), v and p, which is much slower (each write
takes longer as the file grows, about a minute per write of 800k by 50 writes); and per rank an npz of the worst nodes
and cells. The run stops at the first non-finite residual, as the original did.

At iterate 0 of every watched step, where v still holds v_old, the velocity v_old at the node nearest ``--track-point``
and the largest |v_old| on the solid and interface nodes are recorded: v_old alternating in sign from step to step,
with a small displacement change, is the two-step (sawtooth) oscillation found at t = 0.86.
"""

import argparse
import json
import sys
from pathlib import Path

import basix
import dolfinx
import dolfinx.io
import numpy as np
import ufl
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vs_preconditioners import DT, cached_mesh_reader, simulation_options  # noqa: E402
from xfsi_solver.tools.vtkhdf import VTKHDFWriter  # noqa: E402

from aneurismFSI import solve  # noqa: E402
from boundary_tags import CellTag  # noqa: E402

COMM = MPI.COMM_WORLD
TOP = 50  # worst nodes and cells per rank in the npz dumps


def node_parts(V, cell_tags):
    """'s', 'f' or 'i' (interface) for each local node of V."""
    tdim = V.mesh.topology.dim
    in_solid = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, dtype=bool)
    in_fluid = np.zeros_like(in_solid)
    in_solid[dolfinx.fem.locate_dofs_topological(V, tdim, cell_tags.find(CellTag.SOLID))] = True
    in_fluid[dolfinx.fem.locate_dofs_topological(V, tdim, cell_tags.find(CellTag.FLUID))] = True
    parts = np.full(in_solid.shape, "f")
    parts[in_solid] = "s"
    parts[in_solid & in_fluid] = "i"
    return parts


def global_extreme(value, payload, maximum=True):
    """The (value, payload) of the rank with the largest (or smallest) value."""
    entries = COMM.allgather((value, payload))
    finite = [entry for entry in entries if np.isfinite(entry[0])]
    if not finite:
        return np.nan, None
    return (max if maximum else min)(finite, key=lambda entry: entry[0])


def fmt_point(point):
    return "(" + ", ".join(f"{1e3 * c:.3f}" for c in point) + ") mm" if point is not None else "-"


class Diagnostics:
    def __init__(self, output, watch_from, dump_from, lattice_degree, track_point, dump_format, track_only=False):
        self.output = output
        self.track_only = track_only
        self.dump_format = dump_format
        self.track_point = np.asarray(track_point) * 1e-3
        self.watch_from = watch_from
        self.dump_from = dump_from
        self.lattice_degree = lattice_degree
        self.ready = False
        self.iterate = 0
        self.last_t = None
        self.writers = None
        self.dumps = 0
        self.records = []

    def setup(self, state):
        v, p = state["v"], state["p"]
        self.V, self.P = v.function_space, p.function_space
        self.bs = self.V.dofmap.index_map_bs
        self.n_v = self.V.dofmap.index_map.size_local
        self.n_p = self.P.dofmap.index_map.size_local
        self.v_coords = self.V.tabulate_dof_coordinates()[: self.n_v]
        self.p_coords = self.P.tabulate_dof_coordinates()[: self.n_p]
        self.v_parts = node_parts(self.V, state["cell_tags"])[: self.n_v]
        self.U_s = state["u_s"].function_space
        self.U_f = state["u_f"].function_space
        self.n_us = self.U_s.dofmap.index_map.size_local
        self.us_coords = self.U_s.tabulate_dof_coordinates()[: self.n_us]
        self.J = {}
        for name, u in (("solid", state["u_s"]), ("fluid", state["u_f"])):
            mesh = u.function_space.mesh
            tdim = mesh.topology.dim
            cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
            points = basix.create_lattice(mesh.basix_cell(), self.lattice_degree, basix.LatticeType.equispaced, True)
            J = ufl.det(ufl.Identity(mesh.geometry.dim) + ufl.grad(u))
            DG0 = dolfinx.fem.functionspace(mesh, ("DG", 0))
            self.J[name] = {
                "expression": dolfinx.fem.Expression(J, points),
                "cells": cells,
                "midpoints": dolfinx.mesh.compute_midpoints(mesh, tdim, cells),
                "mesh": mesh,
                "min": dolfinx.fem.Function(DG0, name=f"J_min_{name}"),
            }
        self.p_previous = np.zeros(self.n_p)
        # The owned node nearest the tracked point, on the rank that holds the nearest one.
        distances = np.linalg.norm(self.v_coords - self.track_point, axis=1)
        k = int(np.argmin(distances)) if distances.size else -1
        nearest = COMM.allgather(distances[k] if k >= 0 else np.inf)
        self.track_rank = int(np.argmin(nearest))
        self.track_node = k if COMM.rank == self.track_rank else None
        self.track_where = COMM.bcast(
            (self.v_coords[k].tolist(), str(self.v_parts[k])) if COMM.rank == self.track_rank else None,
            root=self.track_rank,
        )
        self.wall = np.isin(self.v_parts, ["s", "i"])
        self.ready = True

    def open_writers(self, state):
        if self.dump_format == "vtx":
            # One VTX file per field: VTXWriter takes only functions of one mesh and one element.
            functions = [state[name] for name in ("v", "p", "u_s", "u_f")]
            functions += [self.J["solid"]["min"], self.J["fluid"]["min"]]
            self.writers = [
                dolfinx.io.VTXWriter(COMM, self.output / f"iterates_{function.name}.bp", [function], engine="BP4")
                for function in functions
            ]
            return
        # One VTKHDF file of u, v and p, as aneurismFSI writes its output; the mesh is written once.
        self.writers = [
            VTKHDFWriter(
                self.output / "iterates.vtkhdf",
                state["mesh"],
                (state["u"], state["v"], state["p"]),
                state["submeshes"],
                state["cell_tags"],
            )
        ]

    def track(self, state):
        """At iterate 0, where v still holds v_old: the converged velocity of the previous step at the tracked
        node, and the largest |v_old| on the wall, with where; printed and returned as a dict."""
        track = {}
        v_nodes = state["v_old"].x.array[: self.n_v * self.bs].reshape(-1, self.bs)
        track["track_v_old"] = COMM.bcast(
            v_nodes[self.track_node].tolist() if self.track_node is not None else None, root=self.track_rank
        )
        track["track_at"] = self.track_where
        speed = np.where(self.wall, np.linalg.norm(v_nodes, axis=1), -np.inf)
        k = int(np.argmax(speed)) if speed.size else None
        wall_max = global_extreme(
            speed[k] if k is not None else -np.inf,
            (self.v_coords[k].tolist(), str(self.v_parts[k])) if k is not None else None,
        )
        track["max_wall_v_old"] = wall_max[0]
        track["max_wall_v_old_at"] = wall_max[1]
        if COMM.rank == 0:
            print(
                f"    tracked v_old {np.round(np.array(track['track_v_old']) * 1e3, 3)} mm/s at "
                f"{fmt_point(track['track_at'][0])} {track['track_at'][1]}; max wall |v_old| "
                f"{wall_max[0]:.4e} m/s at {fmt_point(None if wall_max[1] is None else wall_max[1][0])}",
                flush=True,
            )
        return track

    def emit(self, record):
        """Keep the record, and append it to iterates.jsonl at once, so a run that is killed keeps them."""
        self.records.append(record)
        if COMM.rank == 0:
            with open(self.output / "iterates.jsonl", "a") as lines:
                lines.write(json.dumps(record) + "\n")

    def close(self):
        if self.writers is not None:
            for writer in self.writers:
                writer.close()
            self.writers = None
        if COMM.rank == 0 and self.records:
            (self.output / "iterates.json").write_text(json.dumps(self.records, indent=1) + "\n")

    def __call__(self, t, b, state):
        if t is None:
            return
        b_v, b_p = b.getNestSubVecs()
        norm_v, norm_p = b_v.norm(), b_p.norm()
        nonfinite = not (np.isfinite(norm_v) and np.isfinite(norm_p))
        if t < self.watch_from - 0.5 * DT and not nonfinite:
            return
        if not self.ready:
            self.setup(state)
        if t != self.last_t:
            self.iterate = 0
            self.last_t = t
            # The initial guess holds p of the previous step, so the change at iterate 0 is zero.
            self.p_previous[:] = state["p"].x.array[: self.n_p]
        else:
            self.iterate += 1
        if self.track_only and not nonfinite:
            # Only the tracking, at iterate 0; the full diagnostics only at a non-finite residual.
            if self.iterate == 0:
                record = {"t": round(t, 10), "iterate": 0, "residual_v": norm_v, "residual_p": norm_p}
                record.update(self.track(state))
                self.emit(record)
            return

        r_v = b_v.getArray(readonly=True).reshape(-1, self.bs)
        r_p = b_p.getArray(readonly=True)
        bad_v_nodes = np.flatnonzero(~np.isfinite(r_v).all(axis=1))
        bad_p = np.flatnonzero(~np.isfinite(r_p))
        n_bad_v = COMM.allreduce(bad_v_nodes.size)
        n_bad_p = COMM.allreduce(bad_p.size)
        bad_v_parts = {part: COMM.allreduce(int(np.count_nonzero(self.v_parts[bad_v_nodes] == part))) for part in "sfi"}
        r_v_node = np.linalg.norm(np.nan_to_num(r_v, nan=0.0, posinf=0.0, neginf=0.0), axis=1)
        k = int(np.argmax(r_v_node)) if r_v_node.size else None
        rmax = global_extreme(
            r_v_node[k] if k is not None else -np.inf,
            (self.v_coords[k], self.v_parts[k]) if k is not None else None,
        )

        fields = {name: state[name].x.array for name in ("v", "p", "u_s", "u_f")}
        nonfinite_fields = {
            name: COMM.allreduce(int(np.count_nonzero(~np.isfinite(array)))) for name, array in fields.items()
        }
        dv = np.linalg.norm(
            (state["v"].x.array - state["v_old"].x.array)[: self.n_v * self.bs].reshape(-1, self.bs), axis=1
        )
        k = int(np.nanargmax(dv)) if dv.size and np.isfinite(dv).any() else None
        dv_max = global_extreme(
            dv[k] if k is not None else -np.inf, (self.v_coords[k], self.v_parts[k]) if k is not None else None
        )
        dus = np.linalg.norm(
            (state["u_s"].x.array - state["u_s_old"].x.array)[: self.n_us * self.bs].reshape(-1, self.bs), axis=1
        )
        k = int(np.nanargmax(dus)) if dus.size and np.isfinite(dus).any() else None
        dus_max = global_extreme(dus[k] if k is not None else -np.inf, self.us_coords[k] if k is not None else None)
        p_now = state["p"].x.array[: self.n_p]
        dp = np.abs(p_now - self.p_previous)
        k = int(np.nanargmax(dp)) if dp.size and np.isfinite(dp).any() else None
        dp_max = global_extreme(dp[k] if k is not None else -np.inf, self.p_coords[k] if k is not None else None)
        self.p_previous[:] = p_now

        J_min = {}
        J_cells = {}
        for name, entry in self.J.items():
            values = entry["expression"].eval(entry["mesh"], entry["cells"])
            per_cell = np.min(values, axis=1) if values.size else np.zeros(0)
            J_cells[name] = per_cell
            entry["min"].x.array[: per_cell.size] = per_cell
            entry["min"].x.scatter_forward()
            k = int(np.nanargmin(per_cell)) if per_cell.size and np.isfinite(per_cell).any() else None
            J_min[name] = global_extreme(
                per_cell[k] if k is not None else np.inf,
                entry["midpoints"][k] if k is not None else None,
                maximum=False,
            )
            J_min[name] = (
                *J_min[name],
                COMM.allreduce(int(np.count_nonzero(per_cell <= 0))),
                COMM.allreduce(int(np.count_nonzero(~np.isfinite(per_cell)))),
            )

        track = self.track(state) if self.iterate == 0 else {}
        record = {
            "t": round(t, 10),
            "iterate": self.iterate,
            "residual_v": norm_v,
            "residual_p": norm_p,
            "nonfinite_residual_v_nodes": n_bad_v,
            "nonfinite_residual_v_nodes_by_part": bad_v_parts,
            "nonfinite_residual_p": n_bad_p,
            "max_residual_v_node": rmax[0],
            "max_residual_v_at": None if rmax[1] is None else [list(map(float, rmax[1][0])), str(rmax[1][1])],
            "nonfinite_fields": nonfinite_fields,
            "max_dv": dv_max[0],
            "max_dv_at": None if dv_max[1] is None else [list(map(float, dv_max[1][0])), str(dv_max[1][1])],
            "max_dus": dus_max[0],
            "max_dus_at": None if dus_max[1] is None else list(map(float, dus_max[1])),
            "max_dp_iterate": dp_max[0],
            "max_dp_at": None if dp_max[1] is None else list(map(float, dp_max[1])),
        }
        for name, (value, where, n_nonpositive, n_nonfinite) in J_min.items():
            record[f"J_min_{name}"] = value
            record[f"J_min_{name}_at"] = None if where is None else list(map(float, where))
            record[f"J_nonpositive_cells_{name}"] = n_nonpositive
            record[f"J_nonfinite_cells_{name}"] = n_nonfinite
        record.update(track)
        self.emit(record)
        if COMM.rank == 0:
            print(
                f"  [iterate {self.iterate}] |r_v| {norm_v:.4e} |r_p| {norm_p:.4e}"
                f" nonfinite rows v {n_bad_v} {bad_v_parts} p {n_bad_p};"
                f" max r_v {rmax[0]:.3e} at {fmt_point(None if rmax[1] is None else rmax[1][0])}"
                f" {'' if rmax[1] is None else rmax[1][1]}\n"
                f"    nonfinite v {nonfinite_fields['v']} p {nonfinite_fields['p']} u_s {nonfinite_fields['u_s']}"
                f" u_f {nonfinite_fields['u_f']};"
                f" max |v - v_old| {dv_max[0]:.4e} m/s at {fmt_point(None if dv_max[1] is None else dv_max[1][0])}"
                f" {'' if dv_max[1] is None else dv_max[1][1]};"
                f" max |u_s - u_s_old| {dus_max[0]:.4e} m at {fmt_point(dus_max[1])};"
                f" max |p - p_prev| {dp_max[0]:.4e} Pa at {fmt_point(dp_max[1])}\n"
                + "".join(
                    f"    J_min {name} {value:.6f} at {fmt_point(where)}, cells J <= 0: {n_np}, nonfinite: {n_nf}\n"
                    for name, (value, where, n_np, n_nf) in J_min.items()
                ),
                end="",
                flush=True,
            )

        if t >= self.dump_from - 0.5 * DT or nonfinite:
            self.dump(t, state, r_v_node, dv, dp, J_cells)

    def dump(self, t, state, r_v_node, dv, dp, J_cells):
        if self.writers is None:
            self.open_writers(state)
        stamp = self.dumps
        if self.dump_format == "vtkhdf":
            state["displacement"].gather()  # u <- u_s, u_f
        for writer in self.writers:
            writer.write(float(stamp))
        worst = {}

        def top(values, coords, largest=True, extra=None):
            finite = np.where(np.isfinite(values), values, np.inf if not largest else -np.inf)
            order = np.argsort(-finite if largest else finite)[:TOP]
            nonfinite = np.flatnonzero(~np.isfinite(values))[:TOP]
            chosen = np.unique(np.concatenate([order, nonfinite])).astype(int)
            out = {"values": values[chosen], "coords": coords[chosen]}
            if extra is not None:
                out["parts"] = extra[chosen]
            return out

        for key, item in {
            "residual_v": top(r_v_node, self.v_coords, extra=self.v_parts),
            "dv": top(dv, self.v_coords, extra=self.v_parts),
            "dp": top(dp, self.p_coords),
            "J_solid": top(J_cells["solid"], self.J["solid"]["midpoints"], largest=False),
            "J_fluid": top(J_cells["fluid"], self.J["fluid"]["midpoints"], largest=False),
        }.items():
            for name, array in item.items():
                worst[f"{key}_{name}"] = array
        dump_dir = self.output / "worst"
        if COMM.rank == 0:
            dump_dir.mkdir(exist_ok=True)
        COMM.Barrier()
        np.savez(dump_dir / f"dump{stamp:03d}-rank{COMM.rank}.npz", t=t, iterate=self.iterate, **worst)
        if COMM.rank == 0:
            with open(self.output / "dumps.txt", "a") as index:
                index.write(f"{stamp}\t{t:.4f}\t{self.iterate}\n")
        self.dumps += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--coefficients-dir", type=Path, required=True)
    parser.add_argument("--partition", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--start-time", type=float, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--pc", default="asm-lu")
    parser.add_argument("--snes-atol-dimensionless", type=float, default=2e-6)
    parser.add_argument("--ksp-rtol", type=float, default=2e-4)
    parser.add_argument("--interface-load", choices=("dead", "follower"), default="follower")
    parser.add_argument("--watch-from", type=float, default=0.0)
    parser.add_argument("--dump-from", type=float, default=np.inf)
    parser.add_argument("--lattice-degree", type=int, default=2)
    parser.add_argument("--track-point", type=float, nargs=3, default=(16.735, 23.840, 22.261), help="mm")
    parser.add_argument("--no-predict", action="store_true", help="predict_displacements=False")
    parser.add_argument("--dump-format", choices=("vtx", "vtkhdf"), default="vtx")
    parser.add_argument("--track-only", action="store_true", help="only the iterate-0 velocity tracking")
    parser.add_argument("--theta-shift", type=float, help="absolute_theta_shift (default 0.001, theta = 0.501)")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--snapshot-times", nargs="+", type=float, default=())
    parser.add_argument("--restart", action="store_true", help="continue from the checkpoints in the output folder")
    args = parser.parse_args()
    # The remaining options of vs_preconditioners.simulation_options, as the continuation ran them.
    run_args = argparse.Namespace(
        **vars(args),
        action="fsi",
        inner_iterations=1,
        iterative_mesh_motion=False,
    )
    if args.restart and (args.checkpoint is not None or args.checkpoint_every is None):
        parser.error("--restart needs --checkpoint-every and no --checkpoint")
    if COMM.rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    COMM.Barrier()
    options = simulation_options(run_args)
    if args.partition is not None:
        options["mesh_reader"] = cached_mesh_reader(args.partition)
    if args.no_predict:
        options["predict_displacements"] = False
    if args.theta_shift is not None:
        options["absolute_theta_shift"] = args.theta_shift
    if COMM.rank == 0:
        keys = ("absolute_theta_shift", "snes_atol_dimensionless", "interface_load", "T", "checkpoint_every", "restart")
        print(
            "Replay options: "
            + ", ".join(f"{key} = {options.get(key)}" for key in keys)
            + f", predict_displacements = {options.get('predict_displacements', True)}",
            flush=True,
        )
    diagnostics = Diagnostics(
        args.output,
        args.watch_from,
        args.dump_from,
        args.lattice_degree,
        args.track_point,
        args.dump_format,
        args.track_only,
    )
    options["iterate_callback"] = diagnostics
    try:
        solve(**options)
    finally:
        diagnostics.close()


if __name__ == "__main__":
    main()
