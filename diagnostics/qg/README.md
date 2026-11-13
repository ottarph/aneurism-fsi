# Diagnostics of the higher-flow (qg) runs of sub-project 08

This branch, `vasp/08-qg-diagnostics`, keeps the code behind the investigation of the second-cycle failures of the
qg main runs (sub-project 08, `docs/vasp-integration/08-full-pipeline.md` on `vasp/08-full-pipeline`), and of the
profiling of the 800k qg run that followed. **It is not for merging.** It is kept so that the findings in the
knowledge library can cite the code that produced them.

- `aneurismFSI.py` here is the debug copy that ran on eX3 from `~/aneurismFSI/dpdebug/repo` (a copy of
  8045369 outside the repository). It differs from 8045369 only by four hooks, each off unless its environment
  variable is set:
  - `DEBUG_DP_TIMES`, `DEBUG_DP_DIR`: write the pressure part of every Newton update at those times, and print
    where it is large and how much of it G sees;
  - `DEBUG_FD` (with `DEBUG_DP_TIMES`, `DEBUG_FD_UPDATES`, `DEBUG_FD_EPS`, `DEBUG_FD_TERMS`): compare J d with
    finite differences of the residual along the Newton step, with u_f frozen and with u_f following v through
    the mesh motion, and split the difference by momentum term;
  - `DEBUG_RES_TIMES`, `DEBUG_RES_DIR`: at every Newton iteration at those times, print where the residual is
    concentrated and write |F_v| per node;
  - `DEBUG_EXACT_J` (`all` or `two`): use J d + C M R d_v as the KSP operator (the dependence of the fluid terms on
    u_f through the mesh motion added, all terms or the two largest), with the preconditioner still built from J.
  The hooks were added one after another; this is their final state, with which every run below can be repeated.
- The job scripts call `jobs/aneurismFSI.sh` with `REPO` pointing at the debug copy, or at the eX3 checkout.
  Paths in them are those of eX3 (user `hellanottar`).

| Script | Jobs (eX3) | What it did |
|---|---|---|
| `vftest_submit.sh`, `vftest_summary.py` | 1484684–89 | v_f preconditioners on 800k qg after its failure at t = 0.204 (ILU(1) chosen) |
| `damptest_submit.sh`, `damposc.py` | 1485132–34 | damping test on 200k qg: theta 0.51 and 0.55 at dt = 1e-3, theta 0.501 at dt = 2.5e-4 |
| `qg_th051_submit.sh` | 1489892–94 | the theta = 0.51 qg main runs (200k, 400k, 800k) |
| `kspfix_submit.sh`, `kspfail.py` | 1491791–96 | restarts of the failed 200k/400k theta = 0.51 runs from checkpoints: control, `ksp_gmres_restart` 100, `snes_max_linear_solve_fail` 100; `kspfail.py` reads the Jacobian age from a log |
| `schur_submit.sh` | 1491827–32 | Schur variants with MUMPS LU inside (selfp, scaled and unscaled LSC) |
| `dpdebug_pressure_updates.sh` | 1491839, 1491840 | pressure updates of the stalled selfp+LU Newton (`DEBUG_DP_TIMES`) |
| `dpdebug_fd.sh` | 1491842 | finite-difference check of J on 200k at t = 1.176 (`DEBUG_FD`) |
| `dpdebug_fd_terms.sh` | 1493531 | the same, split by term (`DEBUG_FD_TERMS`) |
| `dpdebug_exact_jacobian.sh` | 1493632–34 | exact Jacobian product prototype (`DEBUG_EXACT_J`) on 200k and 400k |
| `backflow.py`, `backflow_job.sh` | 1493683–85 | backflow at the outlets of the states before the failures |
| `dpdebug_residual_location.sh` | 1494215 | where the residual of the 400k stall at t = 1.040–1.041 sits (`DEBUG_RES_TIMES`) |
| `cell_quality.py`, `cq_job.sh` | 1495964 | shape and flow of the cells around that point on 400k |
| `deformed_quality.py` | none (workstation, on downloaded checkpoints and snapshots) | cell shape moved by u, and min det(I + grad u) of the P2 mesh-motion map, on 400k, 200k and 800k |
| `submit_800k_qg_1e-4.sh` | 1494200 | 800k qg, dt = 1e-4, theta = 0.5001, two cycles, snapshots only |
| `submit_800k_qg_1e-4_t104.sh` | 1495982 | 800k qg dt = 1e-4 from t = 0.951 with snapshots every 1 ms over 1.036–1.045 |
| `compare_800k_qg.py` | none | QoIs of 1494200 against the dt = 1e-3 runs at theta 0.51 (1489894) and 0.501 (1484136/1484728) |
| `reassembly_stats.py`, `reassembly_plot.py` | none | Jacobian rebuilds over the Newton log of 1494200 |
| `submit_800k_qg_logview.sh`, `logview_stats.py`, `parse_logview.py` | 1496341, 1496603 | -log_view profile of 300 steps from t = 1.0461 |
| `submit_800k_qg_g03.sh` | 1500847 | the same window with `GAMMA_REASSEMBLE=0.3` |
| `submit_800k_qg_lift.sh`, `submit_800k_qg_inlet.sh` | 1501181, 1501370 | the same window after the lifting changes 11b5c89 and 0bad80b, with per-rank -log_view detail |
| `per_rank_stages.py`, `stage_balance.py` | none | per-rank stage times from `-log_view :FILE:ascii_info_detail` |
| `partition_counts.py`, `partition_job.sh`, `partition_correlate.py` | 1501210 | per-rank partition of the 800k X_1 mesh on 56 ranks, against per-rank stage times |

The profiling jobs (1496341 on) ran the code of `vasp-pipeline-integration` and its successors 115a0e4, 11b5c89
and 0bad80b (branch `claude/vasp-pipeline-integration-63682e`), not the debug copy.
