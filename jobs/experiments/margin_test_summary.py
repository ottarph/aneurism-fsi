"""Summarize the runs of jobs/experiments/margin_test.sh: per run, the velocity split (MUMPS on v_s and the
preconditioner of v_r), the Newton and FGMRES iterations, the time per step, the memory from sacct,
and the largest QoI difference from the direct run of the same mesh.

    python jobs/experiments/margin_test_summary.py [--runs ~/aneurismFSI/runs] [--logs ~/aneurismFSI/logs] [--prefix mtest]

The QoI difference of a column is max_t |q - q_direct| / max_t |q_direct| over the steps after the
start time, so a column that passes through zero is not blown up. The time per step leaves out the
first step, which sets up the mesh motion and, on 100k, meets the transient of the plug inflow of
the checkpoint. It still includes the steps that reassemble the Jacobian, which MUMPS refactorizes,
so compare it together with the number of assemblies. The hours to T = 1 are that time per step over
the 10,000 steps of dt = 1e-4 from rest, without setup and output; for a warm-up run, whose steps are
mostly during the ramps, they are too low.
"""

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np

STEP_RE = re.compile(r"step time ([\d.]+) s, linear iterations (\d+) in (\d+) solves")
SPLIT_RE = re.compile(
    r"Velocity split: (\d+) solid dofs within ([\d.e+-]+) mm of the (?:sphere|elastic wall) \(MUMPS\), (\d+) other"
)
ASSEMBLIES_RE = re.compile(r"Jacobian assemblies: (\d+) in (\d+) Newton iterations")
DISPLACEMENT_QOIS = ("u_x", "u_y", "u_z", "u_n", "dV")
FLOW_QOIS = ("F_x", "F_y", "F_z", "p_mean", "wss_mean", "wss_max")


def latest_log(logs, name):
    """The log of the latest job of the run, and its job id, from logs/<name>_<job id>.txt."""
    candidates = sorted(logs.glob(f"{name}_*.txt"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if not candidates:
        return None, None
    return candidates[-1], candidates[-1].stem.rsplit("_", 1)[1]


def parse_log(log):
    text = log.read_text()
    steps = np.array([[float(x) for x in m.groups()] for m in STEP_RE.finditer(text)]).reshape(-1, 3)
    split = SPLIT_RE.search(text)
    assemblies = ASSEMBLIES_RE.search(text)
    return {
        "steps": len(steps),
        "s_per_step": steps[1:, 0].mean() if len(steps) > 1 else np.nan,
        "newton_per_step": steps[:, 2].mean() if len(steps) else np.nan,
        "fgmres_per_solve": steps[:, 1].sum() / max(steps[:, 2].sum(), 1) if len(steps) else np.nan,
        "mumps_dofs": int(split.group(1)) if split else None,
        "r_dofs": int(split.group(3)) if split else None,
        "assemblies": int(assemblies.group(1)) if assemblies else None,
        "finished": "Elapsed time:" in text,
    }


def _or_blank(value):
    return "" if value is None else value


def to_gb(rss):
    """sacct's MaxRSS or AveRSS, e.g. 1026812K, or bytes without a suffix, in GB."""
    if not rss:
        return np.nan
    factor = {"K": 1e-6, "M": 1e-3, "G": 1.0}.get(rss[-1], 1e-9)
    return float(rss.rstrip("KMG")) * factor


def memory(job_id):
    """The peak memory of the solve step (<job id>.0) of a job: the largest rank's and the sum over
    the ranks of their mean, both in GB."""
    try:
        out = subprocess.run(
            ["sacct", "-j", f"{job_id}.0", "-n", "-P", "-o", "MaxRSS,AveRSS,NTasks"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return np.nan, np.nan
    if not out:
        return np.nan, np.nan
    max_rss, ave_rss, ntasks = out[0].split("|")
    return to_gb(max_rss), to_gb(ave_rss) * int(ntasks)


def read_qois(run_dir, name):
    path = run_dir / "qoi" / f"{name}.txt"
    if not path.exists():
        return None
    with open(path) as f:
        header = f.readline().lstrip("#").split()
    data = np.atleast_2d(np.loadtxt(path))
    return {key: data[:, i] for i, key in enumerate(header)}


def qoi_difference(qois, reference, keys):
    """The largest relative difference over keys, on the steps after the start time that both runs
    have, with the key it is attained for."""
    t0 = min(reference["t"])
    common, i, j = np.intersect1d(np.round(qois["t"], 8), np.round(reference["t"], 8), return_indices=True)
    keep = common > t0 + 1e-8
    i, j = i[keep], j[keep]
    if not len(i):
        return np.nan, ""
    differences = {
        key: np.max(np.abs(qois[key][i] - reference[key][j])) / max(np.max(np.abs(reference[key][j])), 1e-300)
        for key in keys
    }
    key = max(differences, key=differences.get)
    return differences[key], key


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path.home() / "aneurismFSI" / "runs")
    parser.add_argument("--logs", type=Path, default=Path.home() / "aneurismFSI" / "logs")
    parser.add_argument("--prefix", default="mtest")
    args = parser.parse_args()

    # Run names are <prefix>_<mesh>_<variant>_n<ranks>, where the variant may contain underscores
    names = sorted(p.name for p in args.runs.glob(f"{args.prefix}_*") if p.is_dir())
    references = {}
    for name in names:
        parts = name.split("_")
        if "_".join(parts[2:-1]) == "direct":
            references[parts[1]] = read_qois(args.runs / name, name)

    width = max([26, *map(len, names)])
    columns = (
        f"{'run':<{width}} {'steps':>5} {'MUMPS dofs':>10} {'v_r dofs':>11} {'Newton/step':>11} "
        f"{'FGMRES/solve':>12} {'assemblies':>10} {'s/step':>7} {'h to T=1':>8} {'max rank GB':>11} {'total GB':>8} "
        f"{'Δ displacement':>20} {'Δ flow':>20}"
    )
    print(columns)
    print("-" * len(columns))
    for name in names:
        mesh = name.split("_")[1]
        log, job_id = latest_log(args.logs, name)
        if log is None:
            print(f"{name:<{width}} no log")
            continue
        info = parse_log(log)
        max_rank_gb, total_gb = memory(job_id)
        qois = read_qois(args.runs / name, name)
        reference = references.get(mesh)
        if qois is None or reference is None:
            displacement = flow = (np.nan, "")
        else:
            displacement = qoi_difference(qois, reference, DISPLACEMENT_QOIS)
            flow = qoi_difference(qois, reference, FLOW_QOIS)
        print(
            f"{name:<{width}} {info['steps']:>5} {_or_blank(info['mumps_dofs']):>10} {_or_blank(info['r_dofs']):>11} "
            f"{info['newton_per_step']:>11.1f} {info['fgmres_per_solve']:>12.1f} {_or_blank(info['assemblies']):>10} "
            f"{info['s_per_step']:>7.2f} {info['s_per_step'] * 10_000 / 3600:>8.1f} "
            f"{max_rank_gb:>11.2f} {total_gb:>8.1f} "
            f"{displacement[0]:>12.1e} {displacement[1]:>7} {flow[0]:>12.1e} {flow[1]:>7}"
            + ("" if info["finished"] else "  (not finished)")
        )


if __name__ == "__main__":
    main()
