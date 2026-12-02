"""Rank screened end conditions and summarize the outcome of the workstation study."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

CASES = {
    "rigid": "Rigid 1 D",
    "plane": "Plane pins",
    "robin_1d_3e7": "1 D, 30 MPa/m",
    "robin_1d_1e8": "1 D, 100 MPa/m",
    "robin_2d_3e7": "2 D, 30 MPa/m",
    "robin_2d_1e8": "2 D, 100 MPa/m",
}


def acceptance(row, rigid):
    failures = []
    if abs(row["t"] - 1) > 1e-9 or row["steady_relative"] is None or row["steady_relative"] > 1e-3:
        failures.append("final load or settling")
    if row["cap_max_um"] > 1e-3:
        failures.append("cap moved")
    if min(row["det_f_solid_min"], row["det_f_fluid_min"]) <= 0 or row["x1_inversions"]:
        failures.append("cell inversion")
    if abs(row["dome_um"] / rigid["dome_um"] - 1) > 0.05:
        failures.append("dome shift")
    if row["worst_p95_deg"] > 0.5 * rigid["worst_p95_deg"]:
        failures.append("turning reduction under 50%")
    if row["worst_peak_deg"] > 0.9 * rigid["worst_peak_deg"]:
        failures.append("comparable peak")
    return failures


def read_scores(out, size):
    data = {}
    for case in CASES:
        path = out / f"{case}_{size}.json"
        if path.is_file():
            data[case] = json.loads(path.read_text())
    return data


def best_taper(data):
    rigid = data["rigid"]
    passing = (case for case in data if case.startswith("robin_") and not acceptance(data[case], rigid))
    return min(passing, key=lambda case: (data[case]["worst_p95_deg"], -data[case]["worst_opening_fluid_p01"]),
               default=None)


def plot(out, size, data):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex="col", layout="constrained")
    for name, (top, bottom) in zip(("inlet", "small outlet", "large outlet"), axes.T, strict=True):
        for case, row in data.items():
            opening = row["openings"][name]
            opts = {"label": CASES[case]}
            if case in ("rigid", "plane"):
                opts["linestyle"] = "--"
            top.plot(opening["station_mm"], opening["p95_deg"], **opts)
            bottom.plot(opening["station_mm"], opening["p95_deg_x1"], **opts)
        top.axvline(data["rigid"]["openings"][name]["diameter_mm"], color="0.65", lw=1, ls=":")
        bottom.axvline(data["rigid"]["openings"][name]["diameter_mm"], color="0.65", lw=1, ls=":")
        top.set_title(name)
        bottom.set_xlabel("Inward distance (mm)")
    axes[0, 0].set_ylabel("Inflated p95 turn change (°)")
    axes[1, 0].set_ylabel("X₁ p95 turn change (°)")
    axes[0, -1].legend(fontsize=8)
    fig.savefig(out / f"wall_turning_{size}.png", dpi=160)
    plt.close(fig)


def condition(out, winner, fine):
    rigid, plane = fine["rigid"], fine.get("plane")
    candidate = fine.get(winner)
    plane_passes = plane is not None and not acceptance(plane, rigid)
    candidate_passes = candidate is not None and not acceptance(candidate, rigid)
    if candidate_passes and plane_passes:
        better_turn = candidate["worst_p95_deg"] <= 0.9 * plane["worst_p95_deg"]
        similar_turn = candidate["worst_p95_deg"] <= 1.1 * plane["worst_p95_deg"]
        better_quality = candidate["worst_opening_fluid_p01"] >= 1.1 * plane["worst_opening_fluid_p01"]
        if better_turn or (similar_turn and better_quality):
            return f"The {CASES[winner]} taper passed on 800k and improved on plane-only pinning."
    if plane_passes:
        return "Plane-only pinning passed on 800k. Use it for smoothing these inflation meshes."
    if candidate_passes:
        return f"The {CASES[winner]} taper passed on 800k."
    if (out / "logs/plane_800k.txt").exists() and plane is None:
        return "The 800k plane-only validation did not produce a score. No boundary condition is confirmed."
    return "No tested end condition passed the 800k acceptance screen."


def report(out, stage, inbox=None, commit=None):
    coarse = read_scores(out, "400k")
    winner = best_taper(coarse)
    lines = [
        "# Tapered Robin inflation on the workstation",
        "",
        "Both meshes use the butterfly-subdivided reference surface. The 400k mesh has 366,540 cells "
        "and the 800k mesh has 740,813 cells. The local workstation runs used 12 and 16 MPI ranks, respectively, "
        "with the medium Mooney–Rivlin wall and follower pressure. The pressure reached 12.091 kPa and the flow "
        "was 1.25 mL/s. The step was 0.01 s and the target time was 1 s.",
        "",
    ]
    fine = read_scores(out, "800k")
    if stage == "final":
        lines.extend((condition(out, winner, fine), ""))
    if winner:
        lines.extend((f"The passing 400k taper with the lowest 95th-percentile turning score was **{CASES[winner]}**.", ""))
    else:
        lines.extend(("No 400k taper with a completed score met all acceptance criteria.", ""))

    lines.extend((
        "The turning score is the largest station-wise 95th percentile over the three openings, using 48 "
        "azimuths and secants extending 0.4 mm to either side of each station. The angles are changes "
        "relative to the imaged lumen. The screen requires at least 50% lower inflated p95, at least "
        "10% lower inflated peak, dome displacement within 5%, settling below 0.1% over the last ten "
        "steps, opening movement below 1 nm, and positive sampled det(F) and X₁ tetrahedron volumes.",
        "",
    ))
    for size, data in (("400k", coarse), ("800k", fine)):
        if size == "800k" and stage != "final":
            break
        plot(out, size, data)
        lines.extend((
            f"## {size}",
            "",
            "| Case | Inflated p95 (°) | Inflated peak (°) | X₁ p95 (°) | Dome (µm) | "
            "Min. det F, solid / fluid | X₁ min. V/V₀ | X₁ inversions | Screen |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ))
        cases = CASES if size == "400k" else ("rigid", "plane", *((winner,) if winner else ()))
        for case in cases:
            if case not in data:
                lines.append(f"| {CASES[case]} | | | | | | | | no score |")
                continue
            row = data[case]
            status = ", ".join(acceptance(row, data["rigid"])) if case != "rigid" else "reference"
            lines.append(
                f"| {CASES[case]} | {row['worst_p95_deg']:.2f} | {row['worst_peak_deg']:.2f} | "
                f"{row['worst_p95_deg_x1']:.2f} | {row['dome_um']:.1f} | {row['det_f_solid_min']:.3f} / "
                f"{row['det_f_fluid_min']:.3f} | {row['x1_min_volume_ratio']:.3f} | "
                f"{row['x1_inversions']} | {status or 'pass'} |"
            )
        lines.extend((
            "",
            "| Case | Opening | Inflated p95 (°) | Peak position (mm) | Near-end radial motion (µm) | "
            "X₁ fluid V/V₀ min. / p01 |",
            "|---|---|---:|---:|---:|---:|",
        ))
        for case, row in data.items():
            for name, opening in row["openings"].items():
                lines.append(
                    f"| {CASES[case]} | {name} | {opening['max_p95_deg']:.2f} | {opening['peak_at_mm']:.2f} | "
                    f"{opening['near_end_max_radial_um']:.1f} | {opening['fluid_volume_ratio_min']:.3f} / "
                    f"{opening['fluid_volume_ratio_p01']:.3f} |"
                )
        lines.append("")
    if stage == "final":
        lines.append("These results cover mean-load inflation and the one-step predeformed geometry.")
        lines.append("")
    lines.extend(("## Run and output records", ""))
    status_path = out / "status.tsv"
    if status_path.exists():
        lines.extend(("| Run | Status | Last recorded time (s) | Wall time (s) |",
                      "|---|---|---:|---:|"))
        for record in status_path.read_text().splitlines()[1:]:
            name, status, time, elapsed = record.split("\t")
            lines.append(f"| {name} | {status} | {time} | {elapsed} |")
        lines.append("")
    lines.append(f"Outputs, logs, per-opening metrics and profile figures are in {out}.")
    lines.append("")
    body = "\n".join(lines)
    (out / f"{stage}.md").write_text(body)
    if inbox is not None:
        try:
            publish_inbox(inbox, stage, commit, body)
        except OSError as exc:
            print(f"Inbox write failed for the {stage} report: {exc}", file=sys.stderr)
    if stage == "screen":
        print(winner or "")


def publish_inbox(inbox, stage, commit, body):
    today = date.today().isoformat()
    title = (
        "Tapered Robin inflation screen on the 400k butterfly mesh" if stage == "screen"
        else "Tapered Robin and plane-only inflation comparison on the 400k and 800k butterfly meshes"
    )
    header = [
        "---",
        f"title: {title}",
        f"date: {today}",
        "kind: finding",
        "sources:",
        f"  - aneurism-fsi@{commit}:aneurismFSI.py",
        f"  - aneurism-fsi@{commit}:jobs/experiments/tapered_robin.sh",
        f"  - aneurism-fsi@{commit}:jobs/experiments/tapered_robin_campaign.sh",
        f"  - aneurism-fsi@{commit}:tapered_robin_check.py",
        f"  - aneurism-fsi@{commit}:tapered_robin_report.py",
        "  - aneurism-fsi@0272639:jobs/fsi/aneurismFSI.sh",
        "pages:",
        "  - aneurysm/predeformation.md",
        "---",
        "",
        "",
    ]
    provenance = (
        "The saved rigid cases used aneurism-fsi 0272639 and the new cases used the committed campaign code "
        "cited in this entry. All solves used fenicsx_fsi_solver 2073c70. The released cases used MUMPS on "
        "the full solid block, backflow beta = 1, and a VaSP background spring and damper of 1e5 Pa/m and "
        "10 Pa s/m. The baseline used its original rigid and elastic solid split.\n\n"
    )
    destination = inbox / f"{today}-tapered-robin-inflation-{stage}.md"
    with destination.open("x") as file:
        file.write("\n".join(header) + provenance + body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("screen", "final"))
    parser.add_argument("--inbox", type=Path)
    parser.add_argument("--commit")
    args = parser.parse_args()
    if args.inbox is not None and args.commit is None:
        parser.error("--inbox requires --commit")
    report(args.out, args.stage, args.inbox, args.commit)


if __name__ == "__main__":
    main()
