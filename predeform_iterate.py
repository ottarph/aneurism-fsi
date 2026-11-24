# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Iterated pre-deformation (sub-project 07), with h5py and numpy only.

VaSP's pre-deformation (sub-project 06) is one step of a fixed-point iteration for the zero-pressure geometry
X, the one that the mean load inflates to the imaged geometry x (Sellier's backward-displacement method):

    X_0 = x,    inflate X_k to the steady state (BCS=predeform) to get u_k,    X_{k+1} = x - u_k.

``vasp-predeform-mesh`` computes x - u_k if it is always passed the imaged mesh. This script does the same
update, optionally under-relaxed,

    X_{k+1} = X_k + omega (x - X_k - u_k),

which for omega = 1 is x - u_k. It writes a copy of the imaged mesh with X_{k+1} in ``mesh/coordinates``
and in ``domains/coordinates`` and ``boundaries/coordinates`` where they exist, as vasp-predeform-mesh does,
so the topology, the tags and the vertex order stay those of the imaged mesh:

    python predeform_iterate.py update meshes/final_mesh_100k.h5 <X_k.h5> <export of the run on X_k> <X_k+1.h5> \\
        [--omega 0.7] [--fsi-region x y z r]

``<export>`` is the ``save_deg=1`` export of vasp_export.py, as for vasp-predeform-mesh. The run on X_k
also gives the error of X_k, the residual X_k + u_k - x of the fixed point, which the update prints over
the FSI wall of the imaged mesh, relative to max |u_0| (``--first``, the export of the inflation of the
imaged mesh, default: max |u_k| itself), with the change of the FSI facets of X_k + 1 from those of the
imaged mesh (4778c49:docs/vasp-integration/measurement-caveats.md, item 21). jobs/predeform/predeform_iterate.sh runs the
whole loop.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from predeform_check import INTERFACE_ID, last_displacement, read_mesh, wall_vertices
from vasp_export import FSI_REGION, has_rigid_ends, read_fsi_region

COORDINATE_DATASETS = ("mesh/coordinates", "domains/coordinates", "boundaries/coordinates")


def relaxed_update(x, X_k, u_k, omega=1.0):
    """X_k + omega (x - X_k - u_k): for omega = 1 the backward-displacement update x - u_k."""
    return X_k + omega * (x - X_k - u_k)


def residual_norms(x, X_k, u_k):
    """|X_k + u_k - x| per vertex: how far the inflated X_k lands from the imaged geometry."""
    return np.linalg.norm(X_k + u_k - x, axis=1)


def fsi_facets(path, fsi_region):
    """The legacy interface facets (22) whose midpoint is in the FSI sphere, as boundary_tags.py splits them:
    a boolean mask over ``boundaries/topology``."""
    with h5py.File(path, "r") as f:
        x = f["mesh/coordinates"][:]
        facets = f["boundaries/topology"][:].astype(np.int64)
        values = f["boundaries/values"][:]
    inside = np.linalg.norm(x[facets].mean(axis=1) - np.asarray(fsi_region[:3]), axis=1) <= fsi_region[3]
    return (values == INTERFACE_ID) & inside


def write_coordinates(template, out, X):
    """A copy of ``template`` with X in every coordinate dataset it has."""
    with h5py.File(template, "r") as src, h5py.File(out, "w") as dst:
        for name in src:
            src.copy(src[name], dst, name=name)
        for name in COORDINATE_DATASETS:
            if name in dst:
                if dst[name].shape != X.shape:
                    raise ValueError(f"{name} of {template} has shape {dst[name].shape}, not {X.shape}")
                dst[name][...] = X


def update(imaged, current, folder, out, omega=1.0, first=None, fsi_region=FSI_REGION):
    """Write X_{k+1} to ``out`` and print the residual of X_k. Returns (max, mean) of |X_k + u_k - x| over
    the FSI wall of the imaged mesh, relative to max |u_0|."""
    x, cells, domains = read_mesh(imaged)
    X_k, cells_k, domains_k = read_mesh(current)
    if not (np.array_equal(cells, cells_k) and np.array_equal(domains, domains_k)):
        raise ValueError(f"{current} does not have the cells of {imaged}")
    with h5py.File(imaged, "r") as f:
        for name in COORDINATE_DATASETS[1:]:
            if name in f and not np.array_equal(f[name][:], x):
                raise ValueError(f"{name} of {imaged} differs from mesh/coordinates")
    u_k = last_displacement(folder)
    if u_k.shape != x.shape:
        raise ValueError(f"The displacement has shape {u_k.shape}, not {x.shape}: export it with --save-deg 1")
    u_0 = u_k if first is None else last_displacement(first)
    max_u_0 = np.linalg.norm(u_0, axis=1).max()

    error = residual_norms(x, X_k, u_k)
    fsi = wall_vertices(imaged, fsi_region)["FSI"]
    e = error[fsi]
    print(
        f"max |u_0| = {max_u_0:.4e} m, max |u_k| = {np.linalg.norm(u_k, axis=1).max():.4e} m, "
        f"max |x - X_k| = {np.linalg.norm(x - X_k, axis=1).max():.4e} m"
    )
    print(
        f"Residual of X_k, |X_k + u_k - x| over the FSI wall ({len(fsi)} vertices): max {e.max():.4e} m "
        f"({e.max() / max_u_0:.4f} of max |u_0|), mean {e.mean():.4e} m ({e.mean() / max_u_0:.4f}); "
        f"over all vertices max {error.max():.4e} m"
    )

    X_next = relaxed_update(x, X_k, u_k, omega)
    write_coordinates(imaged, out, X_next)
    step = np.linalg.norm(X_next - X_k, axis=1)
    print(f"Wrote X_k+1 (omega = {omega:g}) to {out}: max |X_k+1 - X_k| = {step.max():.4e} m")

    imaged_fsi, next_fsi = fsi_facets(imaged, fsi_region), fsi_facets(out, fsi_region)
    print(
        f"FSI facets: {np.count_nonzero(imaged_fsi)} on the imaged mesh, {np.count_nonzero(next_fsi)} on X_k+1, "
        f"{np.count_nonzero(imaged_fsi & ~next_fsi)} left and {np.count_nonzero(next_fsi & ~imaged_fsi)} joined"
    )
    return e.max() / max_u_0, e.mean() / max_u_0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    u = sub.add_parser("update", help="X_k+1 = X_k + omega (x - X_k - u_k), and the residual of X_k")
    u.add_argument("imaged", help="legacy mesh of the imaged geometry x")
    u.add_argument("current", help="legacy mesh of X_k")
    u.add_argument("folder", help="save_deg=1 export of the inflation of X_k")
    u.add_argument("out", help="legacy mesh of X_k+1 to write")
    u.add_argument("--omega", type=float, default=1.0)
    u.add_argument("--first", help="save_deg=1 export of the inflation of the imaged mesh, for max |u_0|")
    u.add_argument("--fsi-region", type=float, nargs=4, metavar=("X", "Y", "Z", "R"))
    u.add_argument("--tagged-mesh", help="tagged XDMF mesh whose _tags.json gives the FSI sphere")
    args = parser.parse_args()
    if args.tagged_mesh is not None and has_rigid_ends(args.tagged_mesh):
        # These scripts find the FSI wall of the legacy mesh by the FSI sphere
        parser.error(f"{args.tagged_mesh} has the wall rigid only near the openings, which is not supported here")
    fsi_region = args.fsi_region
    if fsi_region is None and args.tagged_mesh is not None:
        fsi_region = read_fsi_region(args.tagged_mesh)
    if Path(args.out).resolve() in (Path(args.imaged).resolve(), Path(args.current).resolve()):
        parser.error("out must be a new file")
    update(args.imaged, args.current, args.folder, args.out, args.omega, args.first, fsi_region or FSI_REGION)


if __name__ == "__main__":
    main()
