# VaSP's vaspx tools on the 5M run, on eX3

- `pilot_5m.sh`: each tool on 50 steps (t = 1.2 to 1.2245), on xeonmaxq, timing and memory per tool.
- `pilot_5m_iso.sh`: `iso_animation.py` on the same run folder, 4 frames.
- `spectrograms_500hz_5m.sh`: the spectrograms of A and B again, up to 500 Hz.
- `full_5m_a.sh`, `full_5m_b.sh`, `full_5m_c.sh`, `full_5m_d.sh`: cycle 2 with the twin's settings, sharing `env_5m.sh`;
  submit them from a folder that holds all of them. D is the hi-pass of d, which hung twice while writing to D1 from
  defq (in B, and alone), so it runs on genoaxq, with a watchdog that stops it when the output stalls. C renders:
  `sbatch full_5m_c.sh maps strain` after A, `sbatch full_5m_c.sh d` after D.

The environment (`~/miniforge3/envs/vasp-fx` plus the venv `~/aneurismFSI_vasp/tools/vasp-fx-venv` on eX3):

1. On srl-login3 (srl-login1 can't reach conda-forge), from the workstation's `conda list -p
   ~/miniforge3/envs/fenicsx-0.12 --explicit`: `conda create -p ~/miniforge3/envs/vasp-fx --file <list>`.
2. DOLFINx 0.12 is built from source on the workstation, so it is not in that list: copy `lib/libdolfinx.so*` and
   `site-packages/{basix,dolfinx,ffcx,ufl}` with their `dist-info` into the env. Their RPATHs name the workstation's
   env, so the jobs set `LD_LIBRARY_PATH=$E/lib/python3.13/site-packages/basix/lib:$E/lib`.
3. `python -m venv --system-site-packages` on the env, and copy into it io4dolfinx 2.4.0, scifem 0.27.1 (compiled
   against that DOLFINx) and fenicsx-compat 0.8.0 from the workstation's VaSP venv (pip on srl-login1 fails on TLS).
4. VaSP `fenicsx-refactor` e5e8be8 as source, through a `.pth`, with VaSP's `dist-info/METADATA` (its `__init__`
   reads it), and `vasp-e5e8be8-empty-read.patch` applied.

Run folders go on /global/D1: parallel HDF5 writes fail on /home (NFS). Jobs that run pvbatch need
`--propagate=NONE`: the login node's `ulimit -v` (16 GB) otherwise reaches the batch shell.
