# VaSP post-processing of the 600k and 800k runs: first results

Sub-project 03 ([03-postprocessing-run.md](03-postprocessing-run.md)). This ran VaSP v1.1's post-processing
end to end on our eX3 runs. It used the job scripts [jobs/vasp_export.sh](../../jobs/vasp_export.sh) and
[jobs/vasp_postprocess.sh](../../jobs/vasp_postprocess.sh), in the environment of
[vasp-env.md](vasp-env.md), and checked the results against our own QoIs with
[vasp_crosscheck.py](../../vasp_crosscheck.py).

**Our inflow is steady, not pulsatile.** The inlet velocity is a parabolic profile ramped to a constant
U = 0.611 m/s, and the interface pressure is a constant 5333 Pa (see [README.md](README.md)). The flow in
the sac is unsteady from t ≈ 0.1 on, but there is no cardiac cycle. VaSP's indices are built for
pulsatile flow and averaged over cycles: OSI, RRT and ECAP compare the mean WSS vector with the mean WSS
magnitude over a cycle. Here they compare them over the window, so they measure how much the
flow-induced fluctuations turn the WSS within 0.1 s. They cannot be compared with the OSI of the
literature. TAWSS is a plain time average over the window.

## What ran, and on which data

- **Data:** the trimmed windows of the eX3 runs in `~/aneurismFSI_trimmed`, t ∈ [0.9, 1.0]. That is 101
  VTX steps 1e-3 apart (dt = 1e-4, VTX every 10 steps). The full runs (53 and 72 GB) stay on eX3.
- **Where:** all of it ran on the workstation, not on eX3, with at most 8 MPI ranks.
- **Statistics over t ≥ 0.2,** as the brief asks for, wait for later. They need the full series, so they
  are best run on eX3, where the runs are:

  ```bash
  sbatch --export=ALL,RUN=$HOME/aneurismFSI/runs/aneurismFSI_final_mesh_600k,T_MIN=0.2 jobs/vasp_export.sh
  ```

  then `jobs/vasp_postprocess.sh`, once VaSP's environment is installed there (it isn't yet).
- **Runs:** 100k (the test of the scripts), 600k and 800k.
  - **Steps:** each went through every step of `jobs/vasp_postprocess.sh`, all with exit code 0:
    - the mesh refinement and separation, and `vasp-create-hdf5`;
    - `vasp-compute-hemo` and `vasp-compute-stress` on 8 ranks;
    - the spectrum, spectrograms and chromagrams of d, v and p;
    - the band-pass filtered displacement in 25–100, 100–250 and 250–450 Hz.
  - **The tagged meshes have no `_tags.json`:** they were tagged before sub-project 01. So `fsi_region` is
    the ICA sphere of `boundary_tags.py`, (0.024, 0.02, 0.03), r = 8 mm.

### Time and disk

Wall-clock time per step on the workstation (8 ranks for hemo and stress, the rest serial):

| Step | 100k | 600k | 800k |
|---|---|---|---|
| `vasp_export.py` | 2 s | 16 s | 24 s |
| refine, separate, create-hdf5 | 14 s | 68 s | 93 s |
| `vasp-compute-hemo` | 145 s | 1471 s | 2618 s |
| `vasp-compute-stress` | 46 s | 110 s | 117 s |
| spectrum (d, v, p) | 29 s | 159 s | 224 s |
| spectrograms (d, v, p) | 13 s | 30 s | 38 s |
| hi-pass (d, 3 bands) | 401 s | 2337 s | 3241 s |
| **disk** | 5.1 GB | 25 GB | 34 GB |

Two steps take most of the time:
- `vasp-create-hi-pass-viz` is serial and filters every node of the refined mesh in each band. On a full
  run, leave it out (`STEPS` without `hipass`) or run it on a short window.
- `vasp-compute-hemo` sets up an LU factorization of a projection onto DG1 on the whole fluid mesh. That
  setup grows fast with the mesh: on 800k it took 29 of the 44 min, then about 8.5 s per step on 8
  ranks. On a full run, the per-step part dominates.

`StressStrain/` dominates the disk: it holds the strain and stress tensors of every step, 12 GB on 600k.
On 600k, the converted input is 3.8 GB (35 MB per step), and VaSP writes 21 GB more, about 200 MB per
step. A full run of 800 steps (t ≥ 0.2) on 600k would then need about 30 GB for the conversion and
some 170 GB for VaSP's results. Leaving out `hipass` saves about 10% of that.

### Where the results are

On the workstation, outside git, in `~/aneurismFSI_vasp/<N>/` (N = 100k, 600k, 800k):

- `Visualization/`: the converted input.
- `Hemodynamic_indices/`: WSS of every step, TAWSS, OSI, RRT, ECAP and TWSSG (XDMF).
- `StressStrain/`: strain and stress.
- `Spectrograms/`: spectra, spectrograms and chromagrams (PNG and CSV).
- `Visualization_hi_pass/`: the band-pass filtered displacements (XDMF).
- `npz_*`: VaSP's matrices of the time series.

The logs of every step are in `~/aneurismFSI_vasp/logs/`. The cross-check's figures and numbers are in
`~/aneurismFSI_vasp/crosscheck/`. The QoI files of 600k and 800k were copied from eX3 to
`~/aneurismFSI_vasp/qoi/`.

## Cross-check against our QoIs

`vasp_crosscheck.py <folder> <tagged mesh> <QoI file> --wss-configurations 0 50 100` compares three
things.

**Displacement of the dome.** This is the P2 node on the FSI wall nearest the dome point, as
`aneurysm_qoi.py` takes it. Its series agrees with `u_x`, `u_y` and `u_z` of the QoIs to rounding, both
in the converted `displacement.h5` and in the matrix VaSP's spectral tools build from it. So the node
order and the units of the converter are right.

| | 100k | 600k | 800k |
|---|---|---|---|
| dome node, from the dome point | 0 µm | 84 µm | 76 µm |
| max \|u − u_QoI\| / max \|u_QoI\| | 3.0e-13 | 2.8e-13 | 2.7e-13 |
| periodogram of u_n, VaSP vs QoI | 1.2e-12 | 1.5e-12 | 8.3e-13 |
| peak of the u_n spectrum | 112 Hz | 122 Hz | 204 Hz |

**WSS on the FSI wall: VaSP's is 4.9–5.9% higher than `wss_mean`, at every step and on every mesh.**
That is because VaSP takes the velocity gradient on the reference fluid mesh, and `aneurysm_qoi.py` takes it on the
current one, with F = I + ∇u_f. The wall moves by up to 0.45 mm here. `--wss-configurations` computes our
WSS both ways, with dolfinx, from the same converted P2 fields:

| t = 0.9 | 100k | 600k | 800k |
|---|---|---|---|
| QoI `wss_mean` | 21.4652 Pa | 22.0861 Pa | 21.8604 Pa |
| ours, current configuration | 21.4652 Pa | 22.0861 Pa | 21.8604 Pa |
| ours, reference configuration | 22.6563 Pa | 23.2954 Pa | 23.0367 Pa |
| VaSP's WSS, averaged over the FSI facets | 22.6572 Pa | 23.2953 Pa | 23.0364 Pa |

On the reference configuration, ours and VaSP's agree to 3e-4 or better. The rest is VaSP's projection
onto DG1. The same holds at t = 0.95 and 1.0. So VaSP's WSS indices (TAWSS, OSI, RRT, ECAP, TWSSG) are
those of the undeformed geometry. That is VaSP's convention for turtleFSI's runs as well.

| On the FSI wall, t ∈ [0.9, 1.0] | 100k | 600k | 800k |
|---|---|---|---|
| TAWSS, area mean (max) | 23.2 (151) Pa | 23.4 (190) Pa | 23.3 (185) Pa |
| OSI, area mean (max) | 0.041 (0.43) | 0.043 (0.47) | 0.052 (0.47) |
| RRT, area mean | 0.094 1/Pa | 0.097 1/Pa | 0.097 1/Pa |
| TWSSG, area mean | 3.7e3 Pa/s | 4.6e3 Pa/s | 5.0e3 Pa/s |

The area mean of TAWSS is a few percent above the time mean of the per-step mean. VaSP stores TAWSS as
the nodal mean of |WSS| in DG1, and |·| does not commute with the interpolation.

![Cross-check of 600k](figures/crosscheck_600k.png)

*600k:*
- *Left:* mean WSS on the sac, VaSP (dots) and `wss_mean` (line), with the 5.5% offset.
- *Middle:* normal displacement of the dome, VaSP's matrix (dots) on our `u_n` (line).
- *Right:* periodogram of u_n: our QoI every solver step (10 kHz, black), at the VTX steps (1 kHz,
  dashed), and VaSP's (dots).

The 800k figure is [figures/crosscheck_800k.png](figures/crosscheck_800k.png).

## What a 0.1 s window at 1 kHz allows

- **Resolution.** 0.1 s gives a frequency resolution of 1/T = 10 Hz. With VaSP's Blackman-Harris window,
  a peak is about 4 bins wide, so two peaks need to be about 30–40 Hz apart to be told apart.
  - Nothing below 20 Hz is resolved. VaSP's spectrograms high-pass at 25 Hz anyway.
  - The spectrograms (VaSP's default of 4 windows per second gives 3 windows over 0.1 s) have 32-sample
    segments: about 31 Hz resolution and some 8 time bins. That is enough to see that the spectrum does
    not change much within the window, and not much more.
  - The chromagram and the SBI need many more windows to mean anything.
- **VaSP's frequency axis is 2% low.** VaSP takes the sampling rate as fs = (number of samples) / (t1 − t0)
  = 98 / 0.1 s = 980 Hz, not 1000 Hz. Its tools use 98 of the 101 steps, starting at round(t0/dt) and
  ending 2 before t1. So its spectra run in 10 Hz bins up to 490 Hz, and a peak at 112 Hz shows as
  110 Hz. Over the full run (t ≥ 0.2, 800 steps), this error falls to 0.25%.
- **Nyquist frequency.** At 500 Hz, it is well above the modes found: the dome displacement peaks at
  110–120 Hz on 100k to 600k and at 200 Hz on 800k. VaSP reports wall modes of about 70–170 Hz for the
  stenosis and up to a few hundred Hz for aneurysms.
  - The QoIs are written every solver step, at 10 kHz, so they show how much power lies above 500 Hz.
    Over t ∈ [0.2, 1.0] (and the same over [0.9, 1.0]), with the mean removed:

    | Fraction of the power above 500 Hz | 100k | 200k | 600k | 800k |
    |---|---|---|---|---|
    | u_n (dome displacement) | 2e-4 | 5e-5 | 6e-5 | 3e-5 |
    | dV (sac volume) | 5e-7 | 3e-7 | 2e-7 | 9e-8 |
    | p_mean | 4e-5 | 2e-5 | 9e-6 | 5e-6 |
    | F_y (force on the sac) | 8e-4 | 3e-4 | 3e-4 | 1e-4 |
    | wss_mean | 1.2e-3 | 8e-4 | 1.6e-3 | 4e-4 |

  - So the wall motion is sampled well enough, and so are the sac-averaged pressure and WSS. This is
    not proven for pointwise velocities. Averaging over the sac suppresses small-scale fluctuations, and
    VaSP's velocity spectrum (1000 random fluid nodes in the sphere) falls by only a factor of about 15
    from 20 Hz to 480 Hz. Velocity spectra above about 250 Hz may hold aliased power.
  - Checking the velocity needs a later run that writes VTX every step or every second step over a
    window, say 0.1 s after t = 0.5. VTX takes about 52 MB per step on 600k, so that is about 50 GB at
    every step (10 kHz), or 26 GB at every second step (5 kHz).
- **Band-pass bands.** VaSP's default band for `vasp-create-hi-pass-viz`, 25–1000 Hz, is above the
  Nyquist frequency. The job script uses 25–100, 100–250 and 250–450 Hz.
- **Spectrogram colours.** VaSP's default colour ranges are tuned for its own cases: −42 to −30 for d in
  log power. Our dome moves about 0.12 mm, so the d spectrogram saturates. Set `--min-color` and
  `--max-color` for figures meant to be read.

## Next steps

1. Install VaSP's environment on eX3, as in [vasp-env.md](vasp-env.md). Then run both job scripts there
   on the full 600k and 800k runs with `T_MIN=0.2`, for the statistics of the brief.
2. For the velocity spectra, a window of dense VTX output, see above.
3. Sub-project 05 (pulsatile inflow and pressure) makes the cycle-averaged indices meaningful.
