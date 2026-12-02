"""Compare end-profile turning and predeformed-cell quality in the tapered Robin study."""

import argparse
import json
import re
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from boundary_tags import read_tag_info
from predeform_check import last_displacement, read_mesh, signed_volumes
from predeform_iterate import write_coordinates

AZIMUTHS = 48
STEP = 0.1e-3
HALF_WINDOW = 4  # 0.4 mm on either side of the station, on both meshes


def input_geometry(mesh, tags):
    x, cells, domains = read_mesh(mesh)
    with h5py.File(mesh, "r") as file:
        facets = file["boundaries/topology"][:]
        markers = file["boundaries/values"][:]
    info = read_tag_info(tags)
    return x, cells, domains, facets, markers, info.legacy_ids, info.opening_region()


def opening_name(opening, region):
    if opening.tag == 1:
        return "inlet"
    smallest_outlet = min(o.diameter for o in region.openings if o.tag != 1)
    return "small outlet" if opening.diameter == smallest_outlet else "large outlet"


def audit(mesh, tags, outfile):
    """Check for cross-branch support and a lateral cut inside either axial taper."""
    x, _, _, f, m, ids, region = input_geometry(mesh, tags)
    outer = f[m == ids["outer"]]
    coordinates = x[outer]
    ring_nodes = np.unique(f[m == ids["solid_ends"]])
    opening_centers = np.asarray([opening.centroid for opening in region.openings])
    nearest = np.linalg.norm(x[ring_nodes, None] - opening_centers, axis=-1).argmin(axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained", sharey=True)
    for length in (1, 2):
        footprint_count = np.zeros(len(outer), dtype=int)
        for i, (opening, ax) in enumerate(zip(region.openings, axes, strict=True)):
            n, d = np.asarray(opening.normal), opening.diameter
            offset = (coordinates - opening.centroid) / d
            axial = offset @ n
            radial = np.linalg.norm(offset - axial[..., None] * n, axis=-1)
            possible = (axial.max(axis=1) >= -region.behind) & (axial.min(axis=1) < length)
            # Faces strictly enclosed by the lateral limit cannot cross it, since the tube is convex.
            clipped = possible & (radial.min(axis=1) <= region.lateral) & (radial.max(axis=1) > region.lateral)
            active = possible & (radial.max(axis=1) <= region.lateral)
            footprint_count += active
            if clipped.any():
                raise ValueError(f"{np.count_nonzero(clipped)} {opening_name(opening, region)} faces may cross "
                                 f"the lateral cutoff inside the {length} D taper")
            # All supported facets must connect to the outer edge of this opening's end ring.
            vertices, local = np.unique(outer[active].ravel(), return_inverse=True)
            edges = local.reshape(-1, 3)
            graph = coo_matrix(
                (np.ones(edges.size), (edges.ravel(), np.roll(edges, -1, axis=1).ravel())),
                shape=(len(vertices), len(vertices)),
            )
            components = connected_components(graph, directed=False, return_labels=False)
            ring_contact = nearest[np.isin(ring_nodes, vertices)]
            if components != 1 or not len(ring_contact) or not np.all(ring_contact == i):
                raise ValueError(f"Unexpected topology of the {opening_name(opening, region)} {length} D footprint")
            ring_s = (x[np.intersect1d(vertices, ring_nodes)] - opening.centroid) @ n / d
            s = axial[active].mean(axis=1)
            ax.scatter(s, np.clip(1.0 - s / length, 0.0, 1.0), s=3, alpha=0.4, label=f"{length} D")
            ax.set(title=f"{opening_name(opening, region)} ({d * 1e3:.2f} mm)", xlabel="Distance / D")
            print(f"{opening_name(opening, region):12s} {length} D: {active.sum()} connected outer-wall faces, "
                  f"max radial extent {radial[active].max():.3f} D, "
                  f"outer rim s/D in [{ring_s.min():.3f}, {ring_s.max():.3f}]")
        if np.any(footprint_count > 1):
            raise ValueError(f"Overlapping outer-wall supports for the {length} D taper")
    axes[0].set_ylabel("Added stiffness / peak stiffness")
    axes[-1].legend()
    fig.savefig(outfile, dpi=150)


def profile_points(x, faces, opening):
    """Return triangle vertices and barycentric weights at fixed axial and azimuthal ray hits."""
    center = np.asarray(opening.centroid)
    n = np.asarray(opening.normal)
    a = np.eye(3)[np.argmin(np.abs(n))]
    a -= np.dot(a, n) * n
    a /= np.linalg.norm(a)
    theta = np.linspace(0.0, 2.0 * np.pi, AZIMUTHS, endpoint=False)
    rays = np.cos(theta)[:, None] * a + np.sin(theta)[:, None] * np.cross(n, a)

    triangles = x[faces]
    span = (triangles - center) @ n
    # Half-step offset avoids the exactly coplanar opening ring.
    stations = np.arange(0.5 * STEP, 2.5 * opening.diameter + HALF_WINDOW * STEP, STEP)
    indices = np.full((len(stations), AZIMUTHS, 3), -1)
    weights = np.full(indices.shape, np.nan)
    for i, s in enumerate(stations):
        near = (span.min(axis=1) <= s) & (span.max(axis=1) >= s)
        region_faces, tri = faces[near], triangles[near]
        if not len(tri):
            continue
        v0, v1, v2 = tri.transpose(1, 0, 2)
        e1, e2 = v1 - v0, v2 - v0
        p = np.cross(rays[:, None, :], e2[None, :, :])
        det = np.einsum("rfc,fc->rf", p, e1)
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = center + s * n - v0
            q = np.cross(delta, e1)
            b = np.einsum("rfc,fc->rf", p, delta) / det
            c = (rays @ q.T) / det
            distance = np.einsum("fc,fc->f", e2, q) / det
        hit = ((b >= -1e-10) & (c >= -1e-10) & (b + c <= 1.0 + 1e-10)
               & (distance > 0.0) & (distance < 1.5 * opening.diameter))
        closest = np.argmin(np.where(hit, distance, np.inf), axis=1)
        valid = np.flatnonzero(hit[np.arange(AZIMUTHS), closest])
        closest = closest[valid]
        indices[i, valid] = region_faces[closest]
        b, c = b[valid, closest], c[valid, closest]
        weights[i, valid] = np.column_stack((1.0 - b - c, b, c))
    return stations, rays, indices, weights


def turning(points, rays, normal):
    """Signed change in tangent angle between the two axial secants at each station."""
    h = HALF_WINDOW
    left = points[h:-h] - points[:-2 * h]
    right = points[2 * h:] - points[h:-h]

    def angle(secant):
        return np.arctan2(np.einsum("sac,ac->sa", secant, rays), secant @ normal)

    result = angle(right) - angle(left)
    return np.arctan2(np.sin(result), np.cos(result))


def profile_metrics(x, displacement, faces, opening):
    stations, rays, indices, weights = profile_points(x, faces, opening)

    def sample(values):
        return np.einsum("sajc,saj->sac", values[indices], weights)

    ref, delta = sample(x), sample(displacement)
    center_stations = stations[HALF_WINDOW:-HALF_WINDOW]
    normal = np.asarray(opening.normal)
    reference_turning = turning(ref, rays, normal)

    def change(positions):
        diff = turning(positions, rays, normal) - reference_turning
        return np.abs(np.rad2deg(np.arctan2(np.sin(diff), np.cos(diff))))

    inflation, predeformation = change(ref + delta), change(ref - delta)
    coverage = np.isfinite(inflation).sum(axis=1)
    if np.any(coverage < 0.9 * AZIMUTHS):
        ind = np.flatnonzero(coverage < 0.9 * AZIMUTHS)
        raise ValueError(f"Opening {opening.tag}: axial rays missed the reference lumen in stations "
                         f"{(center_stations[ind] * 1e3).round(2).tolist()} mm")
    p95 = np.nanpercentile(inflation, 95, axis=1)
    peak = np.nanmax(inflation, axis=1)
    p95_pre = np.nanpercentile(predeformation, 95, axis=1)
    h = HALF_WINDOW * STEP
    zones = {
        "rim": center_stations <= 2 * h,
        "old_seam": np.abs(center_stations - opening.diameter) <= h,
        "two_d": np.abs(center_stations - 2 * opening.diameter) <= h,
    }
    return {
        "diameter_mm": opening.diameter * 1e3,
        "azimuths_min": int(coverage.min()),
        "station_mm": (center_stations * 1e3).tolist(),
        "p95_deg": p95.tolist(),
        "p95_deg_x1": p95_pre.tolist(),
        "peak_deg": peak.tolist(),
        "max_p95_deg": float(p95.max()),
        "max_p95_deg_x1": float(p95_pre.max()),
        "peak_max_deg": float(peak.max()),
        "max_p95_at_mm": float(center_stations[p95.argmax()] * 1e3),
        "peak_at_mm": float(center_stations[peak.argmax()] * 1e3),
        "near_end_max_radial_um": float(np.nanmax(np.abs(np.einsum(
            "sac,ac->sa", delta[stations < 0.5 * opening.diameter], rays
        ))) * 1e6),
        "zone_p95_deg": {name: float(p95[mask].max()) for name, mask in zones.items()},
    }


def score(mesh, tags, export, qoi, log, outfile, predeformed_mesh):
    x, cells, domains, faces, markers, ids, region = input_geometry(mesh, tags)
    u = last_displacement(export)
    if u.shape != x.shape or not np.isfinite(u).all():
        raise ValueError("Displacement needs one finite vector per legacy mesh vertex")
    v_ratio = signed_volumes(x - u, cells) / signed_volumes(x, cells)
    fluid = domains == ids["fluid_volume"]
    lumen = faces[markers == ids["interface"]]
    caps = faces[np.isin(markers, [ids["inlet"], *ids["outlets"], ids["solid_ends"]])]
    us = np.linalg.norm(u, axis=1)
    qoi_data = np.loadtxt(qoi)
    steady_text = re.search(r"Steady state:.*?([0-9.]+e[-+]\d+) of max", Path(log).read_text())
    fluid_mid = x[cells[fluid]].mean(axis=1)
    sections = {}
    for opening in region.openings:
        metrics = profile_metrics(x, u, lumen, opening)
        off = fluid_mid - opening.centroid
        n = np.asarray(opening.normal)
        s = off @ n
        transverse = np.linalg.norm(off - s[:, None] * n, axis=1)
        local = (s >= 0.0) & (s <= 2.5 * opening.diameter) & (transverse <= 1.5 * opening.diameter)
        ratios = v_ratio[fluid][local]
        metrics["fluid_volume_ratio_min"] = float(ratios.min())
        metrics["fluid_volume_ratio_p01"] = float(np.percentile(ratios, 1))
        sections[opening_name(opening, region)] = metrics
    result = {
        "t": float(qoi_data[-1, 0]),
        "dome_um": float(1e6 * np.linalg.norm(qoi_data[-1, 7:10])),
        "dome_normal_um": float(1e6 * qoi_data[-1, 10]),
        "max_u_um": float(1e6 * us.max()),
        "cap_max_um": float(1e6 * us[np.unique(caps)].max()),
        "steady_relative": float(steady_text[1]) if steady_text else None,
        "det_f_solid_min": float(qoi_data[:, 12].min()),
        "det_f_fluid_min": float(qoi_data[:, 14].min()),
        "x1_inversions": int(np.count_nonzero(v_ratio <= 0.0)),
        "x1_min_volume_ratio": float(v_ratio.min()),
        "worst_p95_deg": max(row["max_p95_deg"] for row in sections.values()),
        "worst_p95_deg_x1": max(row["max_p95_deg_x1"] for row in sections.values()),
        "worst_peak_deg": max(row["peak_max_deg"] for row in sections.values()),
        "worst_opening_fluid_p01": min(row["fluid_volume_ratio_p01"] for row in sections.values()),
        "openings": sections,
    }
    if predeformed_mesh is not None:
        write_coordinates(mesh, predeformed_mesh, x - u)
    Path(outfile).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    audit_parser = sub.add_parser("audit")
    audit_parser.add_argument("mesh")
    audit_parser.add_argument("tags")
    audit_parser.add_argument("outfile")
    score_parser = sub.add_parser("score")
    score_parser.add_argument("mesh")
    score_parser.add_argument("tags")
    score_parser.add_argument("export")
    score_parser.add_argument("qoi")
    score_parser.add_argument("log")
    score_parser.add_argument("outfile")
    score_parser.add_argument("--predeformed-mesh")
    args = vars(parser.parse_args())
    action = args.pop("action")
    {"audit": audit, "score": score}[action](**args)


if __name__ == "__main__":
    main()
