# The VaSP environment

VaSP v1.1 runs on legacy FEniCS (dolfin 2019.1) with VMTK, so it gets a conda environment of its own, next
to ours (dolfinx 0.11). Our code never imports `dolfin`. The two environments share only files: see
[README.md](README.md).

## How it was made

On the workstation `miroslav-wkst` (Linux x86_64, miniforge, conda 26.3.2), on 2026-11-04:

```bash
conda create -n vasp -c conda-forge --override-channels vasp=1.1
```

This is VaSP's own instruction (https://kvslab.github.io/VaSP/conda.html) with the version pinned, and
with only conda-forge, so that no package comes from the `defaults` channel. It resolved to these versions
of the packages that matter:

| Package | Version |
|---|---|
| python | 3.10.13 |
| vasp | 1.1 |
| fenics-dolfin | 2019.1.0 |
| turtlefsi | 2.4 |
| vampy | 1.0.5 |
| morphman | 1.3 |
| vmtk | 1.5.0 |
| vtk | 9.1.0 |
| petsc | 3.18.4 |
| openmpi | 4.1.6 |
| h5py | 3.8.0 (no MPI) |
| numpy | 1.26.4 |
| scipy | 1.15.2 |
| pandas | 2.3.3 |
| matplotlib-base | 3.10.1 |

`conda list -n vasp --explicit` gives the full list. The environment has no adios2, so `vasp_export.py`
runs in our environment, and only VaSP's commands run in this one.

## On eX3

Installed on 2026-11-13 in `~/miniforge3/envs/vasp` (the job scripts' default `VASP_ENV`), with exactly the
workstation's 299 packages:

```bash
conda list -n vasp --explicit --md5 > vasp-env-explicit.txt   # on the workstation
conda create -y -n vasp --file vasp-env-explicit.txt          # on srl-login3, from ~/miniforge3
```

The list is [vasp-env-explicit.txt](vasp-env-explicit.txt).

- **Install from srl-login3, not srl-login1.** On srl-login1, a Fortinet firewall inspects TLS and signs
  conda-forge's certificate with its own CA. conda fails with `CERTIFICATE_VERIFY_FAILED`: "self-signed
  certificate in certificate chain" with conda's default store or the system bundle, or "Missing Authority
  Key Identifier" for the Python 3.13 of miniforge, whose strict X.509 check rejects that CA. The cluster's
  `miniconda3` modules fail the same way. srl-login3 gets conda-forge's real certificate. It is not
  reachable from the workstation directly: `ssh -J ex3-login1 hellanottar@srl-login3`.
- **Pin the package list.** `conda create -n vasp -c conda-forge --override-channels vasp=1.1` on
  srl-login3 resolved to the same VaSP, dolfin, turtleFSI, VMTK, VTK, numpy, scipy and h5py, but to PETSc
  3.17.4 and Open MPI 4.1.4 (3.18.4 and 4.1.6 on the workstation), and other compilers. The explicit list
  removes that difference. It takes about 20 min, most of it linking 3.2 GB of files on NFS.
- The compute nodes need no network: the environment is used from `/home`.

## Running VaSP's commands

- **Put the environment first on `PATH`; don't use `conda run`.** `conda run -n vasp <cmd> -v ...` takes
  options such as `-v` of the tools as its own. The job script does

  ```bash
  export PATH=$HOME/miniforge3/envs/vasp/bin:$PATH
  ```

  `conda activate vasp` works as well in an interactive shell.
- **One thread per MPI rank:** `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Without them, each rank's
  BLAS starts threads of its own. On this workstation, 4 ranks took about 30 cores.
- **MPI** is the environment's Open MPI, `mpirun -n <N> vasp-compute-hemo ...`. Only `vasp-compute-hemo`
  and `vasp-compute-stress` (and turtleFSI) run in parallel. The mesh and h5py tools assert a serial run.
  On a workstation without ptrace rights, Open MPI warns `cma-permission-denied`; set
  `OMPI_MCA_btl_vader_single_copy_mechanism=none` to silence it. It is harmless.
- **`PYTHONUNBUFFERED=1`** shows the progress in log files as it happens.
- Every command prints `WARNING: Oasis is not installed` and a `pkg_resources` deprecation warning. Both
  are harmless: Oasis is only needed for VaSP's CFD-only simulations.

[jobs/vasp_postprocess.sh](../../jobs/vasp_postprocess.sh) does all of this.

## Problems found in VaSP v1.1 and its conda package

- **`vasp-create-spectrum` fails on any input.** Its `main()` reads `args.point_id`, but its parser
  defines `--point-ids`. It is the same on VaSP's master as of 2026-11. The job script runs the same
  `main()` through `python -c` with the attribute added, and leaves VaSP unchanged:

  ```bash
  python -c "from vasp.postprocessing.postprocessing_h5py import create_spectrum as c, spectrograms as s
  r = s.read_command_line_spec
  s.read_command_line_spec = lambda: (a := r(), setattr(a, 'point_id', a.point_ids), a)[2]
  c.main()" --folder <run> --quantity d --start-time <t0> --end-time <t1>
  ```

- **The spectral tools need `--component mag` for `--quantity p`.** The default, `all`, looks for the x,
  y and z components of a scalar.
- **The conda package has no `FC_MCA_10` and `FC_Pressure`.** These are the Fourier coefficients of the
  inflow and the pressure that the simulation problems (`aneurysm.py`, `offset_stenosis.py`, ...) load
  from their own folder. So the problems do not run from the installed package. Copy the files from a
  VaSP checkout (`src/vasp/simulations/`) next to a copy of the problem file. Sub-project 05 reads them
  from a checkout anyway.
- **`vasp-generate-mesh` crashes with a segmentation fault (exit code 139) when it exits**, after it has
  written every output and printed the mesh summary. The outputs are complete; the crash comes from
  VTK's teardown.

## Check with the offset-stenosis tutorial

VaSP's first tutorial (https://kvslab.github.io/VaSP/offset_stenosis.html) meshes a synthetic stenosis,
runs turtleFSI to t = 0.951 with dt = 0.001, and post-processes it. On this workstation it ran as far as
was practical, in `~/vasp_tutorial` (outside git), with the run shortened to 10 steps on 4 ranks:

```bash
curl -L -o offset_stenosis.stl "https://zenodo.org/records/10792796/files/offset_stenosis.stl?download=1"
vasp-generate-mesh -i offset_stenosis.stl -f True -fli 0 -flo 4 -c 3.8 -nbf 1 -nbs 1 -sch5 0.001
vasp-generate-solid-probe --mesh-path offset_stenosis.h5 --fsi-region -0.0002 0.016 -0.0035 0.0035 -0.0035 0.0035
cp <VaSP checkout>/src/vasp/simulations/{offset_stenosis.py,FC_MCA_10,FC_Pressure} .
mpirun -np 4 turtleFSI -p offset_stenosis --mesh_path=$PWD/offset_stenosis.h5 -T 0.01 --checkpoint-step 1000
vasp-refine-mesh --folder offset_stenosis_results/1
vasp-separate-mesh --folder offset_stenosis_results/1
vasp-create-hdf5 --folder offset_stenosis_results/1
mpirun -n 4 vasp-compute-hemo --folder offset_stenosis_results/1
mpirun -n 4 vasp-compute-stress --folder offset_stenosis_results/1
```

Results:
- **Mesh:** 20,829 cells, made in 12 s (with the segmentation fault at exit).
- **turtleFSI:** 10 steps in 3 min 48 s on 4 ranks.
- **Post-processing:** every command exited with 0, in 16 s together. `vasp-refine-mesh` had to renumber
  its refined mesh to match turtleFSI's parallel output ("The node numbering in the refined mesh has been
  corrected"). For our converted runs it finds the numbering already right.
- **Layout:** turtleFSI's `Visualization/*.h5` have the layout `vasp_export.py` writes.
  - `velocity.h5` holds the P2 nodes; `pressure.h5` holds the vertices of the unrefined mesh, one value
    each.
  - The series starts at t = dt with `save_step = 1`.
  - The only difference is the integer type of the topology: int32 for turtleFSI, uint64 for ours. VaSP
    does not read it.
- **Not run:** the spectral tools, since 10 steps are too few for a spectrum. They ran on our converted
  runs instead.
