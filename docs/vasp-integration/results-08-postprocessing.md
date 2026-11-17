# VaSP post-processing over the second cardiac cycle of the 800k runs

VaSP v1.1's post-processing ran on three runs of sub-project 08 ([08-full-pipeline.md](08-full-pipeline.md)), over
their second cardiac cycle, t ∈ [0.951, 1.902] (T_cycle = 0.951 s), on eX3, 2026-11-13/14. This is the "statistics
over a long window" that sub-project 03 ([results-600k-800k.md](results-600k-800k.md)) left open. The inflow is now
pulsatile, so the cycle-averaged indices (TAWSS, OSI, RRT, ECAP, TWSSG) mean what they are meant to mean.

## Runs

All three use the VaSP-generated mesh `vasp08_800k`, pre-deformed once (X_1, `predeform_vasp08_800k_<q>_iterations/it1/`),
with BCS=vasp, `mumps_on_solid` and 56 ranks. All have field output at 1 kHz.

| Run (`~/aneurismFSI/runs/`) | Flow | θ | dt | VTX | Job |
|---|---|---|---|---|---|
| `vasp08_800k_qv_dt1e-3` | qv: Q_mean = 1.25e-6 m³/s (VaSP's) | 0.501 | 1e-3 | every step | 1484084 |
| `vasp08_800k_qg_th051_dt1e-3` | qg: Q_mean = 3.57526e-6 m³/s (the generator's) | 0.51 | 1e-3 | every step | 1489894 |
| `vasp08_800k_qg_dt1e-4_cycle2` | qg | 0.5001 | 1e-4 | every 10 steps | 1501543 (new) |

**The new run** repeats the second cycle of `vasp08_800k_qg_dt1e-4` (job 1494200, which wrote no VTX), starting from its
snapshot `t0.9510`, and writes VTX every 10 steps.
- **Job:** 1501543 on xeonmaxq (n022), 56 ranks, code at 0bad80b.
- **Cost:** 9510 steps in 7 h 28 min, so 2.79 s/step. It took 2.82 Newton iterations per step and assembled the
  Jacobian 556 times.
- **Start state:** the same as the original's. The QoIs at t = 0.951 are identical.
- **Agreement with the original:** the QoIs agree to 1e-5 of their range over the first steps, and to 1e-3 until
  t ≈ 1.09–1.12.
  - After that, the systolic fluctuations decorrelate: 0bad80b lifts the residual by the inflow, which changes the
    round-off.
  - The cycle means still agree: p_mean within 0.27%, wss_mean 0.07%, u_n 0.13%, dV 0.02%.
  - F_x differs by 10%, but its mean is small next to its range.
- **Disk:** its VTX takes 64.5 GiB.

## What was made

Each run has a VaSP run folder `~/aneurismFSI_vasp/<run>/` on eX3. Three job scripts made it:
- [jobs/vasp_export.sh](../../jobs/vasp_export.sh) converted the run, with `T_MIN=0.951`, `MESH` set to the legacy
  `it1/vasp08_800k_predeformed.h5` and `TAGGED_MESH` to its tagged mesh.
- [jobs/vasp_postprocess.sh](../../jobs/vasp_postprocess.sh) ran the steps refine, separate, hdf5, hemo, stress,
  spectrum and spectrograms. It left out hipass.
- [jobs/vasp_crosscheck.sh](../../jobs/vasp_crosscheck.sh) ran [vasp_crosscheck.py](../../vasp_crosscheck.py) and
  [vasp_indices_summary.py](../../vasp_indices_summary.py). These write `crosscheck.{json,png}` and
  `indices_summary.json` into the folder.

Each folder holds 952 steps, t = 0.951 to 1.902, every 1 ms:

- `Visualization/`: the converted input. v and u are on the P2 nodes, p on the vertices. The NaN padding entries
  before t = 0.951 take no space.
- `Mesh/`: `mesh.h5` and VaSP's refined and separated meshes.
- `Visualization_separate_domain/`: u on the fluid and d on the solid, P1 on the refined meshes. This is the
  input of hemo and stress.
- `Hemodynamic_indices/`: the WSS of every step, and TAWSS, OSI, RRT, ECAP and TWSSG over the cycle (XDMF).
- `StressStrain/`:
  - the Green–Lagrange strain and the true stress of every step, as full tensors;
  - their maximum principal values of every step;
  - the cycle means of the principal values.
- `npz_0.951..._to_1.90175..._save_deg_{1,2}/`: VaSP's matrices for the spectral tools. They hold d, v and p at
  every node and every step.
- `Spectrograms/`: for each of d, v and p, the PSD (PNG and CSV), spectrogram, chromagram and SBI.
  - They are taken over 1000 random nodes in `fsi_region`.
  - `fsi_region` is the aneurysm sphere, (0.024, 0.02, 0.03) with r = 8 mm, from the mesh's `_tags.json`.

The small outputs (`Spectrograms/`, the JSON files, the cross-check figures and the QoI files) are also on the
workstation, in `~/aneurismFSI_vasp/c2_postproc/` (11 MB).

## Results

The indices on the FSI wall (the aneurysm sac, 3881 facets, 202 mm²), over the second cycle. Each cell is the area
mean, with the largest nodal value in brackets:

| | qv, θ = 0.501, dt = 1e-3 | qg, θ = 0.51, dt = 1e-3 | qg, θ = 0.5001, dt = 1e-4 |
|---|---|---|---|
| TAWSS [Pa] | 1.72 (22.8) | 11.47 (99.4) | 11.43 (99.5) |
| OSI | 0.019 (0.49) | 0.040 (0.45) | 0.039 (0.44) |
| RRT [1/Pa] | 1.40 (192) | 0.157 (4.4) | 0.158 (4.4) |
| ECAP [1/Pa] | 0.047 (2.8) | 0.0081 (0.22) | 0.0082 (0.24) |
| TWSSG [Pa/s] | 11.4 (113) | 974 (4590) | 1171 (6160) |

![Dome displacement and VaSP's spectra of the three runs](figures/vasp08_800k_cycle2_compare.png)

*Left: the normal displacement of the dome (QoIs) over the cycle. Middle and right: VaSP's PSD of the displacement d
and of the velocity v. Each is the mean over VaSP's 1000 random nodes in the sphere, plotted as the natural log of
the power (VaSP writes `np.log`), in 1.05 Hz bins. Made with [vasp_compare_runs.py](../../vasp_compare_runs.py).*

- **qv against qg.**
  - The flow is 2.86 times higher at qg. It raises TAWSS on the sac 6.7 times and TWSSG 85 times.
  - OSI doubles on average, but it is small in both runs: the WSS rarely turns within the cycle.
  - RRT and ECAP fall accordingly.
  - Below 20 Hz, the cardiac harmonics dominate, and the wall moves about as much in both runs.
  - Above 20 Hz, the qg wall has e^12–e^13 (about 2e5–4e5) times the power of the qv wall, about 500 times the
    amplitude.
  - The velocity PSD of qg falls by only e^3 from 1–20 Hz to 100–200 Hz. That of qv falls by e^17. qv is close to
    laminar: its d and v spectra show only narrow lines at 126, 203 and 285 Hz, which are wall modes that the
    pulse rings.
- **θ = 0.51 at dt = 1e-3 against θ = 0.5001 at dt = 1e-4 (both qg).**
  - TAWSS, RRT and ECAP agree to 0.5%, and OSI to 2%.
  - TWSSG is 17% lower at θ = 0.51. The temporal gradient carries the high frequencies, which θ = 0.51 damps.
  - The spectra agree to within e^1 below 200 Hz. That includes the wall's main peak at 125–135 Hz. This peak is
    in the dt = 1e-4 run too (at 133.6 Hz, spread over 126–156 Hz), so it is not an artefact of dt = 1e-3.
  - Above 200 Hz, θ = 0.51 damps:
    - the velocity PSD is e^2 lower near 400 Hz and e^8 lower near 500 Hz;
    - the displacement PSD is e^3 lower over 250–450 Hz and e^12 lower near 500 Hz.
  - So θ = 0.51 at dt = 1e-3 serves for the indices other than TWSSG, and for spectra up to about 200 Hz.
- **Dominant frequencies:** the local maxima of VaSP's PSD above 25 Hz, largest first.

  | | d (wall displacement) | p | v |
  |---|---|---|---|
  | qv, θ = 0.501, dt = 1e-3 | 126, 37, 203, 31, 138 Hz | 37, 31, 27 Hz | 203, 126, 285 Hz |
  | qg, θ = 0.51, dt = 1e-3 | 127, 139, 134, 30 Hz | 29, 35, 42, 48 Hz | 29, 37, 48 Hz |
  | qg, θ = 0.5001, dt = 1e-4 | 134, 129, 149, 141, 156 Hz | 39, 31, 135, 34 Hz | 29, 37, 45 Hz |

  - Below 25 Hz, the cardiac harmonics (1.05 Hz and its multiples) dominate every spectrum.
  - The qv d spectrogram (`Spectrograms/d_*_spectrogram.png`) shows the lines at 125–135 Hz and 205 Hz
    throughout the cycle, falling slightly in frequency during diastole.

## Cross-check against our QoIs

`vasp_crosscheck.py`, over all 952 steps of each run:

| | qv, dt = 1e-3 | qg, θ = 0.51 | qg, dt = 1e-4 |
|---|---|---|---|
| dome displacement, converted and VaSP's matrix, max \|u − u_QoI\| / max \|u_QoI\| | 2.8e-13 | 2.4e-13 | 2.3e-13 |
| periodogram of u_n, VaSP's matrix against the QoI | 1.8e-13 | 3.4e-14 | 1.8e-13 |
| VaSP's mean WSS on the sac / `wss_mean` − 1 | +8.2% to +11.7% | +7.8% to +11.4% | +7.8% to +11.3% |

- **The converter's node order and units are right.** The displacement agrees to round-off.
- **The WSS offset is the configuration, as in 03, but larger.**
  - On the 20-step test window, `--wss-configurations` computed our WSS both ways from the same fields. On the
    reference configuration it agrees with VaSP's to 1.5e-5. On the current configuration it agrees with
    `wss_mean` exactly.
  - The offset grows with the inflation of the wall: about 8% at end-diastole, 11% at peak systole.
  - In the steady runs of 03 it was about 5%, at a 5.3 kPa interface pressure. Here the pulsatile pressure has a
    mean of 11.2 kPa.

## Disk use

In GiB (du), on eX3:

| Folder | qv, dt = 1e-3 | qg, θ = 0.51 | qg, dt = 1e-4 | all three |
|---|---|---|---|---|
| `StressStrain/` | 161.1 | 161.1 | 161.1 | 483.4 |
| of which full tensors (`GreenLagrangeStrain.h5`, `TrueStress.h5`) | 136.2 | 136.2 | 136.2 | 408.5 |
| `npz_*` (save_deg 2 and 1) | 51.7 | 51.7 | 51.8 | 155.2 |
| `Visualization/` | 44.4 | 44.4 | 44.4 | 133.3 |
| `Visualization_separate_domain/` | 23.3 | 23.3 | 23.3 | 69.8 |
| `Hemodynamic_indices/` (3.7 of it `WSS.h5`) | 3.7 | 3.7 | 3.7 | 11.1 |
| `Mesh/` (1.2 of it refined and separated meshes) | 1.3 | 1.3 | 1.3 | 3.9 |
| `Spectrograms/`, JSON, PNG | < 0.01 | < 0.01 | < 0.01 | < 0.01 |
| **VaSP run folder** | **285.5** | **285.5** | **285.6** | **856.6** |

Besides the run folders, this work made:
- the VTX of the new FSI run (`vasp08_800k_qg_dt1e-4_cycle2/pv/`): 64.5 GiB, and 0.9 GiB more in the rest of
  that run folder;
- the 20-step test folder `~/aneurismFSI_vasp/test_vasp08_800k_qv_dt1e-3`: 8.1 GiB;
- the conda environment `~/miniforge3/envs/vasp`: 3.2 GiB.

**In total about 933 GiB.** The input VTX of the two dt = 1e-3 runs (`pv/`, 128.8 GiB each, both cycles) is older,
not part of this work.

## What can be deleted

Nothing is deleted yet. Each candidate below is something this work made. Each says what deleting it frees and
what it costs to get back.

| Delete | Frees (all three runs) | What is lost, and how to get it back |
|---|---|---|
| `~/aneurismFSI_vasp/test_vasp08_800k_qv_dt1e-3` | 8.1 GiB | Nothing: it was the 20-step test of the environment, and the full qv run covers its window. |
| `npz_*` | 155 GiB | VaSP's matrices of d, v and p. The spectrum step rebuilds them from `Visualization/`, in about 1.5 h per run (serial). The spectrograms and hipass reuse them, so a rerun of those also rebuilds them first. |
| `Visualization_separate_domain/` | 70 GiB | The input of hemo and stress. `create-hdf5` rebuilds it from `Visualization/` and `Mesh/`, in about 10 min per run. |
| `Visualization/` | 133 GiB | The converted input. `vasp_export.sh` rebuilds it from the run's VTX, in about 20 min per run, so the VTX must be kept. Without it, refine, hdf5 and the spectral tools cannot be rerun, and ParaView cannot show the fields in VaSP's layout. |
| `Mesh/mesh_refined*.h5`, `mesh_{fluid,solid}.h5` | 3.6 GiB | refine and separate rebuild them in about 3 min. hemo, stress and hdf5 need them. |
| `StressStrain/GreenLagrangeStrain.h5`, `TrueStress.h5` | 409 GiB | The full strain and stress tensors of every step. The maximum principal values of every step (25 GiB per run) and their means stay. stress rebuilds the tensors in about 30 min per run (16 ranks), from `Visualization_separate_domain/`. Without them there are no spectra of stress or strain (VaSP's `--quantity stress/strain`). |

- **The intermediate files:** the first four rows together free 366 GiB. They leave the results (`Hemodynamic_indices/`,
  `StressStrain/`, `Spectrograms/`, the JSON files): 166.1 GiB per run, 498 GiB in all, plus the VTX.
  Every deleted file can be remade from the VTX: export, refine/separate, hdf5 and spectrum take about 2.5 h per run.
- **The full tensors:** deleting them as well frees another 409 GiB, leaving about 30 GiB per run. They can only be
  remade with all of hdf5's inputs back, about 1 h per run.
- **Keep the VTX of the new run** (64.5 GiB). It is the only field output of the dt = 1e-4 second cycle.

## Time per stage

On eX3 defq (2 × 32 cores per node), with 16 ranks for hemo and stress and the rest serial:

| Stage | qv, dt = 1e-3 | qg, θ = 0.51 | qg, dt = 1e-4 | per step |
|---|---|---|---|---|
| `vasp_export.py` (952 steps) | 1269 s | 1251 s | 950 s | 1.0–1.3 s |
| `vasp-refine-mesh` | 60 s | 61 s | 78 s | |
| `vasp-separate-mesh` | 96 s | 97 s | 114 s | |
| `vasp-create-hdf5` | 668 s | 676 s | 587 s | 0.6–0.7 s |
| `vasp-compute-hemo` | 12890 s (node of its own); rerun 15445 s (shared) | 12824 s; rerun 13795 s (shared) | 15472 s (shared) | 11 s, 13–16 s shared |
| `vasp-compute-stress` | 1730 s | 1731 s | 1889 s | 1.8–2.0 s |
| spectrum d, v, p | 2622, 2285, 76 s | 2292, 2869, 82 s | 2831, 2594, 85 s | 2.4–3.0 s (d, v) |
| spectrograms d, v, p | 279, 222, 23 s | 251, 344, 23 s | 264, 225, 24 s | |
| `vasp_crosscheck.sh` | 221 s | 246 s | 265 s | |

- **vasp-compute-hemo** has three phases:
  - **Setup:** about 20 min.
  - **First step:** it factorizes the DG1 projection onto the wall, for about another 15 min. This is VaSP's
    `SurfaceProjector`: an LU of a mass matrix over the DG1 space of the whole fluid mesh, by MUMPS, with a serial
    METIS ordering on rank 0.
  - **Then:** about 11 s per step on a node of its own, and 13–16 s on a node shared with other jobs.
- **The spectral tools** are serial. Most of their time goes into reading 952 steps of d or v at all 1M nodes into
  a matrix and writing it to `npz_*` (7.2 GiB per component).
- **Without the reruns,** a run takes about 4.5 h after its FSI run: export 20 min, prep 15 min, hemo 3.5–4.3 h,
  stress 30 min, spectra 1.5 h. The spectra can run alongside hemo, since they only read `Visualization/`.

## Caveats

- **WSS is on the reference configuration.** See the cross-check above and [measurement-caveats.md](measurement-caveats.md),
  item 9. All of VaSP's indices are those of the undeformed wall: the pre-deformed X_1, not the loaded wall. Against
  our current-configuration WSS, they are 8–12% high here.
- **TAWSS is a nodal mean** of |WSS| (item 10). Its area mean is 10.1–10.4% above the time mean of `wss_mean`. Most
  of that difference is the configuration.
- **VaSP's frequency axis is 0.18% low.** VaSP takes fs = (number of samples) / (t1 − t0). Its tools use 949 of the
  952 steps (t = 0.952 to 1.900), so fs = 998.2 Hz instead of 1000 Hz (item 11). The bins are 1.05 Hz.
- **Sampling is 1 kHz, with the Nyquist frequency at 500 Hz.**
  - The 10 kHz QoIs of the dt = 1e-4 run put only a small part of their power above 500 Hz (over the cycle, mean
    removed): 4e-7 for u_n, 2e-7 for p_mean, 3e-7 for wss_mean, 7e-4 for wss_max.
  - Pointwise velocities near 500 Hz may still hold aliased power, as noted in 03. The dt = 1e-4 run is sampled at
    every 10th step without a low-pass filter.
  - At θ = 0.51 and dt = 1e-3, the numerical damping above 200 Hz (see Results) bounds what lies near the Nyquist
    frequency anyway.
- **VaSP's spectra pool fluid and solid nodes.** d and v are taken at 1000 random nodes of the refined mesh in the
  sphere, fluid and solid alike. So d is partly mesh motion.
- **qv has a larger θ than the dt = 1e-4 run.** qv ran at θ = 0.501 with dt = 1e-3, where qg grew a 125 Hz numerical
  mode ([08-full-pipeline.md](08-full-pipeline.md)).
  - qv shows no sign of such a mode. Its 126 Hz line is narrow and weak, e^14 below that of qg.
  - qv was not rerun at dt = 1e-4 to rule it out.

## Problems found on the way, fixed in the job scripts

- **VaSP's matrix for the spectral tools had a last column of zeros.**
  - `create_transformed_matrix` allocates int((t1 − t0)/dt) − 1 columns and fills round(t1/dt) − 2 − round(t0/dt)
    of them.
  - With t0 = 0.9510000000000001 and t1 = 1.9020000000000001 from the XDMF, the first count is one more than the
    second. Every series then ended in a jump to 0. The cross-check found it: the dome series of the matrix matched
    the QoIs at 949 columns, and not at the 950th.
  - The spectral tools now get `--end-time T1 - dt/4`, which makes the two counts equal. That was checked for this
    window and for those of 03. The spectra here were rerun with it.
- **vasp-compute-hemo appends to an existing `WSS.xdmf`.** A rerun after an interrupted run listed the interrupted
  steps first: 963 entries for 952 steps. hemo and stress now delete their folders first, and hemo was rerun on all
  three runs. The indices were the same.
- **eX3's login nodes limit virtual memory to 16 GiB (`ulimit -v`), and sbatch passes that on.** The spectrum of d
  could not allocate its 7.2 GiB matrices. The VaSP job scripts now have `#SBATCH --propagate=NONE`.
- **The conda environment cannot be installed from srl-login1,** which inspects TLS. It was installed from
  srl-login3 with the workstation's explicit package list; see [vasp-env.md](vasp-env.md).
- **`vasp_export.py` wrote rho_f = 1025** into `default_variables.json` for these runs. That is the density of the
  steady set-up; the BCS=vasp runs have 1000. None of the steps here reads it (hemo uses only μ_f), so the results
  stand. Fixed after this report: the exporter now takes rho_f and mu_f from the run record (`run_info.txt`).
  The folders exported before the fix still hold 1025.
