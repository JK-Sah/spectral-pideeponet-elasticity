# Finishing the R2 runs on the OSPool

The earlier runs were made on a cluster that was no longer available for the last
ones. Its trained checkpoints and logs are not in this repository; every result file is in
`results_revision/r2/`. The runs below were prepared for the OSPool with
this kit and in the end made on Kaggle (`cluster/kaggle/`):

| Jobs | What | Resource |
|---|---|---|
| 2 | regenerate the non-sine forcing data (`gen_forcing.sub`) | CPU |
| 34 | unfinished R2 training runs (FNO weights for the rough field, forcing families and training sizes; one finite-strain seed) | 33 GPU, 1 CPU |
| 17 | one retraining per architecture in the timing tables, since the checkpoints stayed on the RIT cluster | 5 GPU, 12 CPU |
| 20 | timing: each benchmark replicated on 5 execution points (`timing.sub`) | CPU, AVX2 |

`python cluster/ospool/make_lists.py` (from the code directory) rebuilds
`jobs.txt`, the queue lists, `ckpts_<bench>.json` and `code.tar.gz` from what is
still missing in `results_revision/r2/`.

## Steps (after the account is approved)

1. On the access point: `mkdir -p ~/r2/{data,logs,results}`; copy this folder's
   files to `~/r2/`; copy `hetero_smooth.npz`, `hetero_rough.npz` (from
   `code/data/`) and `nonlinear.npz` to `~/r2/data/`; `touch ~/r2/data/NONE`.
2. Build the container on the access point, setting the cache variables the
   OSPool container guide asks for first:
   `apptainer build --ignore-proot r2_env_v1.sif r2_env.def`, then move it to
   `/ospool/apXX/data/USERNAME/` and replace `apXX` and `USERNAME` in the four
   `.sub` files.
3. `condor_submit gen_forcing.sub`. When it finishes, check that
   `results/gen/forcing_<kind>_classical.json` reproduces
   `results_revision/r1/aux/forcing_<kind>_classical.json` (closed-form error
   0.05778 for bumps, 0.11237 for patches), which confirms the regenerated data
   are the data the earlier runs used.
4. `condor_submit train_cpu.sub` and `condor_submit train_gpu.sub`.
5. When the `tr_*` runs are back in `results/timing_ckpt/`, `condor_submit timing.sub`.
6. Copy `results/<folder>/*.json` into `results_revision/r2/<folder>/` and
   `results/timing/` into `results_revision/r2/timing_ospool/`; rerun
   `python r2_collect.py`.

The container pins the RIT environment's versions (NumPy 2.0.2, SciPy 1.13.1,
PyTorch 2.8.0). The OSPool cannot give an exclusive node, so each timing job
times every method of its benchmark in one job and the five replicates show the
spread between machines.
