# Knowledge library

What is known about this code (results, decisions, runs, pitfalls) is kept in a separate, private library at
`~/fsi-library`, not in this repository. Look things up there first: start at its `index.md`, and search its
`inbox/` as well. The VaSP integration's briefs, results and measurement caveats that used to be in
`docs/vasp-integration/` are summarised there, and the originals can be read from git history
(`git show 4778c49:docs/vasp-integration/<file>`); comments in the code cite them in that form. Two user-level
skills hold the procedures: `fsi-lookup` for looking things up, and `fsi-record-finding` for writing an inbox entry.

- A `notes/` or `docs/` working log may be used sparingly on a feature branch, for a long task. It must never be
  merged into `main`: before the branch is merged, move its conclusions to the library's inbox (cite the log by
  commit if needed) and delete the log in a commit on the branch. Merge with a merge commit, so that the cited
  commits stay reachable.
- When you learn something a future session would need (a result with its numbers, a decision and why, an approach
  that failed, a pitfall, a run worth finding again), commit the code under test, then write one file per finding
  to `~/fsi-library/inbox/` as described in `~/fsi-library/inbox/README.md` (use the `fsi-record-finding` skill).
- Don't edit the library's pages and don't commit there; a librarian merges the inbox.
- Never cite an inbox entry (its file name) in code comments, job scripts, commit messages or pull requests: the
  librarian deletes each entry when it merges it, so the reference goes dead. Cite the source the finding rests on
  (`<repo>@<sha>:<path>`) with the numbers, or, once merged, the library page and section, for example
  `~/fsi-library/aneurysm/full-pipeline.md, "<section>"` (find it with `git -C ~/fsi-library log --grep "<file name>"`).
- Before running tests or MPI simulations, read the library's `infrastructure/running-simulations.md`.

# Environment

On the workstation the dependencies come from the conda environment `fenicsx-env`, built from the solver's
`environment.yml` plus its `requirements-pip.txt` (installed with `pip install --no-deps`); see the solver's README.
The solver clone is installed editable in a virtualenv `.venv/` in this checkout, made from `fenicsx-env`'s Python
with `--system-site-packages`:

```bash
~/miniforge3/envs/fenicsx-env/bin/python -m venv --clear --system-site-packages .venv
.venv/bin/pip install --no-deps -e external/fenicsx_fsi_solver
readlink -f .venv/bin/python  # must be fenicsx-env's Python
```

Always pass `--clear`: over an existing `.venv/`, `venv` without it rewrites `pyvenv.cfg` but keeps the old
`bin/python` link, so the venv silently keeps running the interpreter it was first built on.

Run commands through the conda environment with the venv's Python, so that `mpirun` and the environment's variables
are those of `fenicsx-env`, for example:

```bash
conda run --no-capture-output -n fenicsx-env .venv/bin/python -m pytest
conda run --no-capture-output -n fenicsx-env mpirun -n <ranks> .venv/bin/python -u aneurismFSI.py
```

- Each checkout and each git worktree has its own `.venv/` and its own solver clone in `external/`, at the pinned
  commit. A worktree also needs links to the meshes (`meshes/`, `new_meshes/`) of the main checkout.
- Never install anything else into `fenicsx-env` with pip, and always use `--no-deps`: h5py must stay conda's MPI
  build. Ask the user before changing `fenicsx-env`; the solver repository uses it too.
- VaSP's tools run in their own conda environment `vasp` (below), not in `fenicsx-env`.
- `pytest-xdist` is installed in `fenicsx-env`: `pytest -n 8` runs the tests in 8 serial worker processes (`-n auto`
  uses one per CPU), which speeds up the whole suite, not a single test. The full suite of this repository takes about
  45 s serially and 12 s with `-n 8`. Follow the core-count rules for MPI runs when choosing `-n`, and have tests
  write only under `tmp_path`, never to a fixed path, so workers cannot collide.

# Repository

- The solver is pinned: `external/external_commits.txt` records the branch and commit of the
  `fenicsx_fsi_solver` clone in `external/` (ignored by git), and `jobs/fsi/aneurismFSI.sh` refuses to run from any
  other commit. Record both commits for every result.
- `jobs/` is laid out by pipeline stage: `mesh/`, `predeform/`, `fsi/`, `post/` and `vis/`, with `jobs/pipeline.sh`
  submitting a case (`jobs/cases/<case>.sh`) as Slurm jobs chained by dependencies; `jobs/aneurism_submit.sh` is the
  case of the large run and submits it. One-off studies are in `jobs/experiments/`.
- `envs/vasp-env-explicit.txt` is the exact package list of the conda environment `vasp` (VaSP v1.1), on the
  workstation and on eX3: `conda create -n vasp --file envs/vasp-env-explicit.txt`.
