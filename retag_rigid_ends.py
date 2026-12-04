# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Retag a tagged mesh (from make_tagged_mesh.py, optimize_tagged_mesh.py or refine_tagged_mesh.py) so that the
wall is rigid only near the inlet and the outlets and elastic everywhere else:

    python retag_rigid_ends.py new_meshes/vasp08_800k_tagged.xdmf new_meshes/vasp08_800k_ends_tagged.xdmf
    mpirun -n 8 python retag_rigid_ends.py <tagged.xdmf> <retagged.xdmf> --diameters 1.0 --facets
    python retag_rigid_ends.py <tagged.xdmf> <retagged.xdmf> --opening-diameters 1=3.0   # 3 D on the inlet

The rigid region is a slab at each opening (boundary_tags.OpeningRegion): the points between the opening's plane
and ``--diameters`` equivalent diameters sqrt(4 A / pi) into the vessel, along the opening's inward normal, and
within ``--lateral`` diameters of its axis; ``--opening-diameters TAG=N`` (repeatable) sets the slab of the opening
with facet tag TAG (1 is the inlet) to N diameters instead. There the lumen wall is NO_SLIP and the outer surface
RIGID; elsewhere they are FSI and OUTER_FREE. The inlet and outlets keep their tags. The cell tags and the mesh
are unchanged.

The ``_tags.json`` of the source is copied with the region added as ``rigid_region``; its FSI sphere then only
marks the aneurysm (VaSP's fsi_region), and its dome stays that of the displacement QoIs. Printed: the openings,
the area of every wall tag before and after, and the distance of the aneurysm sphere from each slab.
"""

import argparse

import numpy as np
from mpi4py import MPI

from boundary_tags import (
    FacetTag,
    opening_region,
    read_tag_info,
    rigid_ends_facet_tags,
    tag_info_path,
    tagged_area,
    write_tag_info,
)
from meshread import write_facet_xdmf, write_xdmf
from refine_tagged_mesh import read_tagged_mesh

WALL_TAGS = (FacetTag.FSI, FacetTag.NO_SLIP, FacetTag.OUTER_FREE, FacetTag.RIGID)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="tagged XDMF mesh")
    parser.add_argument("outfile", help="retagged XDMF mesh to write")
    parser.add_argument("--diameters", type=float, default=1.0,
                        help="length of the rigid slab at each opening, in its diameters (default: 1)")
    parser.add_argument("--lateral", type=float, default=1.5,
                        help="reach of the slab from the opening's axis, in its diameters (default: 1.5)")
    parser.add_argument("--opening-diameters", action="append", default=[], metavar="TAG=N",
                        help="slab length at the opening with facet tag TAG (1: the inlet), in its diameters, "
                        "in place of --diameters; repeatable")
    parser.add_argument("--facets", action="store_true", help="also write <outfile>_facets.xdmf for ParaView")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD

    mesh, cell_tags, facet_tags = read_tagged_mesh(args.source, comm)
    info = read_tag_info(args.source)
    try:
        per_opening = {int(tag): float(n) for tag, n in (item.split("=") for item in args.opening_diameters)}
    except ValueError:
        parser.error(f"--opening-diameters takes TAG=N, got {args.opening_diameters}")
    region = opening_region(mesh, facet_tags, args.diameters, args.lateral, opening_diameters=per_opening)
    retagged = rigid_ends_facet_tags(mesh, facet_tags, region)

    mesh.name = "mesh"
    write_xdmf(args.outfile, mesh, retagged, cell_tags)
    if args.facets:
        write_facet_xdmf(args.outfile.removesuffix(".xdmf") + "_facets.xdmf", mesh, retagged)
    info.rigid_region = region.to_dict()
    info.plane_ends = False
    info.source_mesh = str(args.source)

    before = {tag: tagged_area(mesh, facet_tags, tag) for tag in WALL_TAGS}
    after = {tag: tagged_area(mesh, retagged, tag) for tag in WALL_TAGS}
    if comm.rank == 0:
        write_tag_info(args.outfile, info)
        print(f"Wrote {args.outfile} and {tag_info_path(args.outfile)}")
        center = np.asarray(info.fsi_center)
        for o in region.openings:
            c, n = np.asarray(o.centroid), np.asarray(o.normal)
            s = (center - c) @ n
            length = region.slab_diameters(o)
            print(
                f"  opening {o.tag}: diameter {o.diameter * 1e3:.3f} mm, centroid {np.round(c, 6).tolist()}, "
                f"normal {np.round(n, 3).tolist()}; rigid slab {length:g} D = {length * o.diameter * 1e3:.2f} mm long; "
                f"aneurysm sphere centre {s * 1e3:.1f} mm along the axis, "
                f"{np.linalg.norm(center - c) * 1e3:.1f} mm away"
            )
        print("  wall area (mm^2), before -> after:")
        for tag in WALL_TAGS:
            print(f"    {tag.name:<11} {before[tag] * 1e6:9.2f} -> {after[tag] * 1e6:9.2f}")
        for pair in ((FacetTag.FSI, FacetTag.NO_SLIP), (FacetTag.OUTER_FREE, FacetTag.RIGID)):
            total_before, total_after = (sum(d[t] for t in pair) for d in (before, after))
            if not np.isclose(total_before, total_after, rtol=1e-10):
                raise SystemExit(f"area of {pair} changed: {total_before} -> {total_after}")


if __name__ == "__main__":
    main()
