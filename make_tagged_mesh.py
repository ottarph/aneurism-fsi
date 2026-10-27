"""Convert a legacy turtleFSI mesh to XDMF with cell tags and BC facet tags.

    python make_tagged_mesh.py meshes/final_mesh_100k.h5 new_meshes/final_mesh_100k_tagged.xdmf
"""
import argparse

from boundary_tags import FacetTag, bc_facet_tags
from meshread import read_legacy_mesh, write_xdmf


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("infile", help="legacy FEniCS .h5 mesh")
    parser.add_argument("outfile", help="output .xdmf file")
    args = parser.parse_args()

    domain, ct, legacy_ft = read_legacy_mesh(args.infile)
    ft = bc_facet_tags(domain, legacy_ft)
    write_xdmf(args.outfile, domain, ft, ct)

    # Owned facets only, so ghosts are not counted twice
    n_owned = domain.topology.index_map(ft.dim).size_local
    owned = ft.values[ft.indices < n_owned]
    counts = {tag.name: domain.comm.allreduce(int((owned == tag).sum())) for tag in FacetTag}
    if domain.comm.rank == 0:
        print(f"Wrote {args.outfile}")
        for name, n in counts.items():
            print(f"  {name:<11} {n:>6} facets")


if __name__ == "__main__":
    main()
