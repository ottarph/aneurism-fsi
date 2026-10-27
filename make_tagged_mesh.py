"""Convert a legacy turtleFSI mesh to XDMF with cell tags and BC facet tags.

    python make_tagged_mesh.py meshes/final_mesh_100k.h5 new_meshes/final_mesh_100k_tagged.xdmf

With --facets, the tagged facets are also written on their own to
*_facets.xdmf, which opens directly in ParaView.
"""
import argparse

from boundary_tags import FacetTag, bc_facet_tags
from meshread import read_legacy_mesh, write_facet_xdmf, write_xdmf


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("infile", help="legacy FEniCS .h5 mesh")
    parser.add_argument("outfile", help="output .xdmf file")
    parser.add_argument(
        "--facets", action="store_true",
        help="also write the facet tags alone to *_facets.xdmf for viewing in ParaView",
    )
    args = parser.parse_args()

    domain, ct, legacy_ft = read_legacy_mesh(args.infile)
    ft = bc_facet_tags(domain, legacy_ft)
    write_xdmf(args.outfile, domain, ft, ct)
    if args.facets:
        facet_file = args.outfile.removesuffix(".xdmf") + "_facets.xdmf"
        write_facet_xdmf(facet_file, domain, ft)

    # Owned facets only, so ghosts are not counted twice
    n_owned = domain.topology.index_map(ft.dim).size_local
    owned = ft.values[ft.indices < n_owned]
    counts = {tag.name: domain.comm.allreduce(int((owned == tag).sum())) for tag in FacetTag}
    if domain.comm.rank == 0:
        print(f"Wrote {args.outfile}")
        if args.facets:
            print(f"Wrote {facet_file}")
        for name, n in counts.items():
            print(f"  {name:<11} {n:>6} facets")


if __name__ == "__main__":
    main()
