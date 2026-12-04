"""Convert a legacy turtleFSI or VaSP mesh to XDMF with cell tags and BC facet tags.

    python make_tagged_mesh.py meshes/final_mesh_100k.h5 new_meshes/final_mesh_100k_tagged.xdmf

The legacy ids come from the VaSP ``<mesh>_info.json`` next to the mesh if there is one (or ``--mesh-info``),
else the openings are told apart by area, the largest being the inlet; see boundary_tags.py. The wall deforms
inside the FSI region, the sphere ``--fsi-region x y z r`` (in metres, after ``--scale``), by default that of
the ICA aneurysm meshes. For a mesh made by ``vasp-generate-mesh`` from a surface in mm, pass ``--scale 1e-3``
unless it was made with ``--scale-factor-h5 0.001`` (as in VaSP's tutorials); the inlet area that is printed
shows which. A mesh from ``vasp-predeform-mesh`` goes through like the mesh it was made from.
By default (``--plane-ends``), only the solid end rings are rigid and the whole lumen and outer wall can move;
the FSI sphere then only identifies the aneurysm for the displacement QoIs, and aneurismFSI.solve defaults to
``pin_v_r=False`` and the tapered end Robin spring on such a mesh. ``--no-plane-ends`` splits the wall at the FSI
sphere instead, rigid outside it, as before (and as retag_rigid_ends.py then reshapes into rigid slabs).

Next to the output, ``*_tags.json`` records the FSI region, the dome point and normal of the displacement QoIs
(those of the ICA aneurysm with the default region, else ``--dome-point`` or the FSI vertex farthest from the
clamped wall), the outlet tags, and VaSP's fluid and solid probe points (``<mesh>_probe_point.json`` and
``<mesh>_solid_probe.json``) in metres, if there are any. aneurismFSI.solve reads it.

With --facets, the tagged facets are also written on their own to *_facets.xdmf, which opens directly in
ParaView.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from aneurysm_qoi import DOME_NORMAL, DOME_POINT, dome_from_mesh
from boundary_tags import (
    SPHERE_CENTER,
    SPHERE_RADIUS,
    FacetTag,
    TagInfo,
    bc_cell_tags,
    bc_facet_tags,
    is_outlet_tag,
    legacy_ids,
    mesh_info_path,
    present_values,
    probe_scale,
    tag_info_path,
    tagged_area,
    vasp_file,
    write_tag_info,
)
from meshread import read_legacy_mesh, write_facet_xdmf, write_xdmf

# A plausible range of the equivalent diameter of the inlet of a blood vessel model, in metres
INLET_DIAMETER_RANGE = (0.2e-3, 40e-3)


def tag_name(value):
    if value in FacetTag._value2member_map_:
        return FacetTag(value).name
    return f"OUTLET_{value - 100 + 1}" if is_outlet_tag(value) else str(value)


def check_units(inlet_area, info_path):
    """Print the inlet area and equivalent diameter, and warn if they do not look like metres. VaSP's info
    file has the inlet area of the surface model, before ``--scale-factor-h5``."""
    diameter = 2.0 * np.sqrt(inlet_area / np.pi)
    lines = [f"Inlet area {inlet_area:.4e} m^2, equivalent diameter {diameter * 1e3:.3g} mm"]
    if info_path is not None:
        with open(info_path) as f:
            info_area = json.load(f).get("inlet_area")
        if info_area:
            lines.append(f"  {info_path.name} has inlet area {info_area:.4g}: the mesh length unit is "
                         f"{np.sqrt(inlet_area / info_area):.3g} times that of the surface model")
    if not INLET_DIAMETER_RANGE[0] <= diameter <= INLET_DIAMETER_RANGE[1]:
        lines.append(f"  WARNING: an inlet of {diameter * 1e3:.3g} mm is implausible: is the mesh in mm? "
                     "Then pass --scale 1e-3")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("infile", help="legacy FEniCS .h5 mesh")
    parser.add_argument("outfile", help="output .xdmf file")
    parser.add_argument(
        "--facets", action="store_true",
        help="also write the facet tags alone to *_facets.xdmf for viewing in ParaView",
    )
    parser.add_argument(
        "--fsi-region", nargs=4, type=float, metavar=("X", "Y", "Z", "R"),
        help=f"centre and radius of the FSI sphere in metres (default: {(*SPHERE_CENTER, SPHERE_RADIUS)})",
    )
    parser.add_argument(
        "--plane-ends", action=argparse.BooleanOptionalAction, default=True,
        help="pin only the solid end rings and release the whole wall (default); --no-plane-ends: rigid outside the "
        "FSI sphere",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="multiply the coordinates by this (default 1)")
    parser.add_argument("--mesh-info", help="VaSP _info.json (default: <infile stem>_info.json if it exists)")
    parser.add_argument(
        "--dome-point", nargs=3, type=float, metavar=("X", "Y", "Z"),
        help="dome of the displacement QoIs in metres (default: see above)",
    )
    parser.add_argument(
        "--probe-scale", type=float,
        help="multiply VaSP's probe points by this (default: 1 or 1e-3, whichever puts them in the mesh)",
    )
    args = parser.parse_args()

    domain, legacy_ct, legacy_ft = read_legacy_mesh(args.infile, scale=args.scale)
    info_path = mesh_info_path(args.infile) if args.mesh_info is None else Path(args.mesh_info)
    ids = legacy_ids(domain, legacy_ft, mesh_info=info_path)
    center, radius = (SPHERE_CENTER, SPHERE_RADIUS) if args.fsi_region is None else (
        tuple(args.fsi_region[:3]), args.fsi_region[3])

    ft = bc_facet_tags(domain, legacy_ft, ids, center, radius, plane_ends=args.plane_ends)
    ct = bc_cell_tags(domain, legacy_ct, ids.fluid_volume, ids.solid_volume)
    if not (present_values(domain, ft) == FacetTag.FSI).any():
        raise ValueError(f"no FSI facets: the FSI region {center}, r = {radius} misses the wall")
    write_xdmf(args.outfile, domain, ft, ct)
    if args.facets:
        facet_file = args.outfile.removesuffix(".xdmf") + "_facets.xdmf"
        write_facet_xdmf(facet_file, domain, ft)

    if args.dome_point is not None:
        # The QoIs take the node nearest the given point, and the normal at the vertex nearest it
        dome_point = args.dome_point
        dome_normal = dome_from_mesh(domain, ft, ct, near=np.array(dome_point))[1].tolist()
    elif args.fsi_region is None:
        dome_point, dome_normal = DOME_POINT.tolist(), DOME_NORMAL.tolist()
    else:
        # The sphere still identifies the dome when the whole lumen is coupled.
        dome_tags = bc_facet_tags(domain, legacy_ft, ids, center, radius) if args.plane_ends else ft
        if not (present_values(domain, dome_tags) == FacetTag.FSI).any():
            raise ValueError(f"cannot locate the dome: the FSI region {center}, r = {radius} misses the wall")
        dome_point, dome_normal = (x.tolist() for x in dome_from_mesh(domain, dome_tags, ct))
    outlets = [tag for tag in present_values(domain, ft) if is_outlet_tag(tag)]
    probes = {}
    for key, suffix in (("probe_points", "_probe_point.json"), ("solid_probe_points", "_solid_probe.json")):
        path = vasp_file(args.infile, suffix)
        if path is None:
            continue
        with open(path) as f:
            points = np.asarray(json.load(f), dtype=float).reshape(-1, 3)
        scale = probe_scale(domain, points) if args.probe_scale is None else args.probe_scale
        probes[key] = (scale * points).tolist()
        if domain.comm.rank == 0:
            print(f"{len(points)} probe points from {path}, scaled by {scale:g}")
    info = TagInfo(
        fsi_center=tuple(float(c) for c in center), fsi_radius=float(radius),
        dome_point=tuple(dome_point), dome_normal=tuple(dome_normal), outlet_tags=[int(t) for t in outlets],
        legacy_ids=asdict(ids), source_mesh=str(args.infile), scale=args.scale, plane_ends=args.plane_ends, **probes,
    )
    if domain.comm.rank == 0:
        write_tag_info(args.outfile, info)

    # Owned facets only, so ghosts are not counted twice
    n_owned = domain.topology.index_map(ft.dim).size_local
    owned = ft.values[ft.indices < n_owned]
    # The inlet, the outlets, then the walls
    tags = sorted(
        set(present_values(domain, ft)) | set(FacetTag), key=lambda t: (t > FacetTag.INLET, not is_outlet_tag(t), t)
    )
    counts = {tag: domain.comm.allreduce(int((owned == tag).sum())) for tag in tags}
    inlet_area = tagged_area(domain, ft, FacetTag.INLET)
    if domain.comm.rank == 0:
        print(f"Wrote {args.outfile}")
        if args.facets:
            print(f"Wrote {facet_file}")
        print(f"Wrote {tag_info_path(args.outfile)}")
        source = f"from {info_path}" if ids.source == "mesh_info" else "by area"
        print(f"Legacy ids {source}: inlet {ids.inlet}, outlets {list(ids.outlets)}")
        for tag, n in counts.items():
            print(f"  {tag_name(tag):<11} {n:>6} facets")
        print(check_units(inlet_area, None if ids.source != "mesh_info" else info_path))
        print(f"FSI region: centre {center}, radius {radius}; dome {np.round(dome_point, 7).tolist()}")


if __name__ == "__main__":
    main()
