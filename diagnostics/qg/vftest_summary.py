"""Summarise the v_f preconditioner test logs: how far each got, FGMRES per solve, Newton per step, s/step."""
import glob
import re
import statistics as st

for name in ["base", "asm", "bjilu1", "asm1ilu0", "gamg", "hyp", "air", "lu"]:
    logs = sorted(glob.glob(f"/home/hellanottar/aneurismFSI/logs/vf-{name}_*.txt"))
    if not logs:
        print(f"{name:5s} no log")
        continue
    text = open(logs[-1]).read()
    steps = re.findall(r"Solved for timestep (\d+), t = ([\d.]+) in ([\d.]+) s", text)
    its = [int(m) for m in re.findall(r"Linear solver_ solve (?:converged|did not converge) due to \w+ iterations (\d+)", text)]
    newton = re.findall(r"Newton iteration (\d+):", text)
    # Newton iterations per step: count "Newton iteration 0" occurrences as steps
    n_steps_started = sum(1 for n in newton if n == "0")
    err = re.search(r"RuntimeError: (.*)", text)
    oom = re.search(r"(oom|Killed|out of memory|MUMPS.*error.*)", text, re.I)
    elapsed = re.search(r"Elapsed time: ([\d.]+) s", text)
    times = [float(s[2]) for s in steps]
    last_t = steps[-1][1] if steps else "-"
    print(
        f"{name:5s} last t {last_t}  steps {len(steps)}  "
        f"FGMRES/solve mean {st.mean(its):.1f} max {max(its)}  " if its else f"{name:5s} no solves  ",
        end="",
    )
    if steps:
        print(
            f"Newton/step {len(newton) / max(n_steps_started, 1):.2f}  s/step mean {st.mean(times):.1f} "
            f"(after first 3: {st.mean(times[3:]) if len(times) > 3 else float('nan'):.1f})  "
            f"elapsed {elapsed.group(1) if elapsed else '-'}",
            end="",
        )
    print()
    if err:
        print(f"      error: {err.group(1)[:150]}")
    elif oom:
        print(f"      note: {oom.group(1)[:150]}")
    # FGMRES its per solve over the last steps around the old failure point
    tail = re.findall(r"\nt = (0\.2[0-9]+)\n(.*?)(?=\nt = |\Z)", text, re.S)
    if tail:
        rows = []
        for t, block in tail[:: max(1, len(tail) // 8)]:
            b_its = re.findall(r"iterations (\d+)", block)
            rows.append(f"{t}:{'/'.join(b_its[:6])}")
        print("      " + "  ".join(rows))
