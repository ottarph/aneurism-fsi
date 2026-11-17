# 03 – Run VaSP post-processing on our runs

Read [README.md](README.md) first for the overall plan and shared context. This sub-project needs 02
(`vasp_export.py`).

## Goal

Run VaSP's post-processing end to end on our production runs, in a way that can be repeated. That means
a VaSP environment where the data is, job scripts for each step, and the first set of results for the
600k and 800k runs.

## Tasks

1. **VaSP environment.**
   - Install VaSP v1.1 from its own instructions (https://kvslab.github.io/VaSP/) in a separate conda
     environment, on the machine that holds the data. That is eX3 for the production runs.
   - Write down exactly how it was installed in `docs/vasp-integration/vasp-env.md`.
   - Check the install with VaSP's own offset-stenosis tutorial, which runs on a laptop, before using it
     on our data.
2. **Conversion job.** Add a Slurm script to `jobs/` that runs `vasp_export.py` on a run directory for a
   time window. It runs in serial, streaming. Measure the time and disk use per step and record them.
3. **Post-processing job.** Add a Slurm script that runs these steps in order, in the VaSP environment:
   - `vasp-refine-mesh` and `vasp-separate-mesh` (serial; `adapt` does not run in parallel);
   - `vasp-create-hdf5`;
   - `vasp-compute-hemo` and `vasp-compute-stress`;
   - `vasp-create-spectrum`, `vasp-create-spectrograms-chromagrams` and `vasp-create-hi-pass-viz`.

   Look up each command's arguments in VaSP's `--help` and its tutorials, and pin them in the script.
4. **Analysis window.**
   - The flow is unsteady after t ≈ 0.1. Use t ≥ 0.2 for the statistics, as for the mesh comparison.
   - Our VTX output is every 10 steps with dt = 1e-4, so the sampling rate is 1 kHz and the Nyquist
     frequency is 500 Hz.
   - The wall vibration modes VaSP reports are about 70–170 Hz for the stenosis and up to a few hundred Hz
     for aneurysms. Check that 500 Hz is enough. If it is not, a later run needs denser output in a
     window.
   - Our inflow is steady, not pulsatile, so cycle-averaged indices such as OSI mean something different.
     Say so wherever results are written up.
5. **Cross-check against our own QoIs.**
   - `aneurysm_qoi.py` already computes the mean and maximum WSS on the sac, and the dome displacement,
     every step.
   - Compare VaSP's WSS field, averaged over the same FSI facets, with `wss_mean` at a few times.
   - Compare VaSP's displacement spectrum at the dome with a scipy periodogram of our `u_n` QoI.

   Disagreement here usually means the converter's node order or units are wrong.

## Done when

- `jobs/` has the conversion and post-processing scripts, with headers that explain how to use them, like
  `jobs/aneurismFSI.sh`.
- `docs/vasp-integration/vasp-env.md` describes the environment.
- VaSP results exist for at least the 600k run over a window of t ≥ 0.2. Report their location on eX3; do
  not commit large output.
- A short write-up in `docs/vasp-integration/results-600k-800k.md` with figures, kept small, or paths to
  them, and the outcome of the cross-check against our QoIs.
